"""Shared 8+8+1 JEPA features for compositor heads."""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from . import semantic_targets
from .raster import NATIVE_HW


FEATURES = semantic_targets.moving.vj_views
HW = NATIVE_HW
WINDOW = 17
MODE_OFFSETS = {
    "8+8+1": tuple(range(-16, 1)),
    "16x2": tuple(range(-14, 1, 2)),
    "16-8-1": (-15, -7, 0),
    "1x1": (0,),
}


def concatenate(blocks: torch.Tensor) -> torch.Tensor:
    """Combine older, recent and anchor grids at matching spatial locations."""
    if blocks.ndim != 4 or blocks.shape[1:] != (3, 1008, 768):
        raise ValueError("Expected [batch, 3, 1008, 768] ordered history features")
    return blocks.transpose(1, 2).flatten(2)


def frame_indices(stride=1):
    if stride not in (1, 2):
        raise ValueError("Use every frame or every second frame in each 8-frame block")
    return tuple(tuple(range(start + stride - 1, start + 8, stride)) for start in (0, 8))


def encode_blocks(encoder, grid, frames, stride=1, older=None):
    indices = frame_indices(stride)
    selected = indices if older is None else indices[1:]
    slots = [i for block in selected for i in block]
    device = str(grid.device)
    video = torch.from_numpy(np.stack([frames[i] for i in (*slots, 16)])).to(grid.device)
    n = len(selected)
    history = FEATURES.encode(
        encoder, video[:-1].reshape(n, 8 // stride, *FEATURES.BASE, 3), grid.expand(n, -1, -1, -1), device, pool=False
    ).half()
    oldest = history[:1] if older is None else older
    recent = history[-1:]
    anchor = FEATURES.encode(encoder, video[None, -1:], grid, device, pool=False)
    return Bundle(torch.stack((oldest, recent, anchor.half()), dim=1), anchor)


@dataclass(frozen=True)
class Bundle:
    blocks: torch.Tensor
    # HDR spatially pools the original anchor values before converting to half.
    anchor: torch.Tensor

    def concatenated(self):
        return concatenate(self.blocks)

    def one_grid(self):
        """Compatibility input for earlier clip heads with one 768-channel grid."""
        old, recent, anchor = self.blocks.float().unbind(dim=1)
        return ((8 * old + 8 * recent + anchor) / 17).to(self.blocks.dtype)


class SlidingHistory:
    """Build one bundle per frame, carrying each recent grid forward eight frames."""

    def __init__(self, encoder, grid, stride=1):
        frame_indices(stride)
        self.encoder, self.grid, self.stride = encoder, grid, stride
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=WINDOW)
        self.resized = {}
        self.recent = {}
        self.index = -1
        self.last_anchor = -1

    @torch.inference_mode()
    def push(self, image):
        if image.shape != (*HW, 3) or image.dtype != np.uint8:
            raise ValueError("Expected native 720p RGB bytes")
        self.index += 1
        self.frames.append(image)
        if len(self.frames) < WINDOW:
            return None
        return self.encode_window(self.index, self.frames)

    @torch.inference_mode()
    def encode_window(self, anchor, images):
        """Encode 17 consecutive decoded frames, even if earlier outputs were skipped."""
        if len(images) != WINDOW or anchor < WINDOW - 1 or anchor <= self.last_anchor:
            raise ValueError("Expected an advancing anchor with 17 consecutive RGB frames")
        first = anchor - WINDOW + 1
        resized = {}
        for index, image in enumerate(images, start=first):
            if image.shape != (*HW, 3) or image.dtype != np.uint8:
                raise ValueError("Expected native 720p RGB bytes")
            cached = self.resized.get(index)
            resized[index] = (
                cached if cached is not None else cv2.resize(image, FEATURES.BASE[::-1], interpolation=cv2.INTER_AREA)
            )
        old_anchor = anchor - 8
        bundle = encode_blocks(
            self.encoder, self.grid, list(resized.values()), self.stride, self.recent.get(old_anchor)
        )
        self.recent = {index: grid for index, grid in self.recent.items() if index > old_anchor}
        self.recent[anchor] = bundle.blocks[:, 1]
        self.resized, self.last_anchor = resized, anchor
        return bundle


def history_span(mode):
    return 1 - MODE_OFFSETS[mode][0]


class SampledHistory:
    """A single sparse clip, selected image frames, or the current image alone."""

    def __init__(self, encoder, grid, mode):
        self.encoder, self.grid, self.mode = encoder, grid, mode
        self.offsets = MODE_OFFSETS[mode]
        self.span = history_span(mode)
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.span)
        self.cached = {}
        self.index = -1
        self.last_anchor = -1

    def push(self, image):
        self.frames.append(image)
        self.index += 1
        return self.encode_window(self.index, self.frames) if len(self.frames) == self.span else None

    @torch.inference_mode()
    def encode_window(self, anchor, images):
        if len(images) != self.span or anchor < self.span - 1 or anchor <= self.last_anchor:
            raise ValueError("Expected the consecutive RGB window for the selected JEPA mode")
        frames = {anchor + offset: images[self.span - 1 + offset] for offset in self.offsets}
        self.cached = {index: value for index, value in self.cached.items() if index >= anchor - self.span + 1}
        ids = [i for i in frames if i not in self.cached]
        rgb = []
        for index in ids:
            image = frames[index]
            if image.shape != (*HW, 3) or image.dtype != np.uint8:
                raise ValueError("Expected native 720p RGB bytes")
            rgb.append(cv2.resize(image, FEATURES.BASE[::-1], interpolation=cv2.INTER_AREA))
        grid, device = self.grid, str(self.grid.device)
        if self.mode == "16x2":
            clips = torch.from_numpy(np.stack(rgb))
            current = FEATURES.encode(self.encoder, clips[None], grid, device, pool=False)
            blocks = current.half()[:, None].expand(-1, 3, -1, -1)
        else:
            if ids:
                clips = torch.from_numpy(np.stack(rgb))
                grids = FEATURES.encode(
                    self.encoder, clips[:, None], grid.expand(len(ids), -1, -1, -1), device, pool=False
                )
                self.cached.update(zip(ids, grids.unbind(), strict=True))
            current = self.cached[anchor][None]
            tokens = torch.stack([self.cached[index] for index in frames]).half()[None]
            blocks = tokens.expand(-1, 3, -1, -1) if len(frames) == 1 else tokens
        self.last_anchor = anchor
        return Bundle(blocks, current)
