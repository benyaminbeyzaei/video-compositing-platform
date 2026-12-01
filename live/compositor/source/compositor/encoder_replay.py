"""One CUDA graph per frozen, fixed-size live encoder."""

from threading import Lock

import torch


class EncoderReplay:
    def __init__(self, model, forward, shape):
        self.model = model
        self.forward = forward
        self.device = next(model.parameters()).device
        self.shape = shape
        self.graph = None
        self.disabled = False
        self.lock = Lock()

    def __call__(self, tensor):
        if (
            self.disabled
            or not tensor.is_cuda
            or tensor.device != self.device
            or self.model.training
            or not torch.is_inference_mode_enabled()
            or tensor.shape != self.shape
            or tensor.dtype != torch.float32
        ):
            return self.forward(tensor)
        with torch.cuda.device(self.device), self.lock:
            stream = torch.cuda.current_stream()
            if self.disabled or torch.cuda.is_current_stream_capturing():
                return self.forward(tensor)
            if self.graph is None:
                # Retain at most one capture. Leave room for downstream dense
                # outputs and the foreground shader on constrained devices.
                free, _ = torch.cuda.mem_get_info(self.device)
                if free < 512 * 1024**2:
                    self.disabled = True
                    return self.forward(tensor)
                try:
                    self._capture(tensor, stream)
                except RuntimeError:
                    self.disabled = True
                    return self.forward(tensor)
            if stream != self.owner or tensor.stride() != self.input.stride():
                return self.forward(tensor)
            self.input.copy_(tensor)
            self.graph.replay()
            # Histories and application callbacks can retain earlier outputs.
            return self.output.clone()

    def _capture(self, tensor, stream):
        static_input = tensor.clone(memory_format=torch.preserve_format)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(stream)
        with torch.cuda.stream(side):
            for _ in range(3):
                self.forward(static_input)
            side.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                output = self.forward(static_input)
            finally:
                graph.capture_end()
        stream.wait_stream(side)
        self.graph, self.input, self.output, self.owner = graph, static_input, output, stream
