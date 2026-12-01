# Matte stage, birefnet method: alpha per frame from the BiRefNet model (general, MIT; ONNX export, on the GPU when
# onnxruntime-gpu sees one, else the CPU).
import numpy as np
from PIL import Image

from matte import write
from models import THREADS

VERSION = 1
BIREFNET = ("onnx-community/BiRefNet-ONNX", "onnx/model.onnx")  # BiRefNet general, MIT


def birefnet_alpha(frames):
    """Alpha per frame from the BiRefNet model (ONNX export, onnxruntime) at its 1024 x 1024 input size."""
    import onnxruntime
    from huggingface_hub import hf_hub_download

    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = THREADS
    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in onnxruntime.get_available_providers()
    ]
    if "CUDAExecutionProvider" in providers:
        onnxruntime.preload_dlls()  # the CUDA and cuDNN libraries of torch's pip packages; else ORT falls back to the CPU
    model = onnxruntime.InferenceSession(hf_hub_download(*BIREFNET), opts, providers=providers)
    print("  birefnet on", model.get_providers()[0])
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    h, w = frames.shape[1:3]
    out = []
    for f in frames:
        x = np.asarray(Image.fromarray(f).resize((1024, 1024), Image.BILINEAR)) / 255.0
        y = model.run(None, {"input_image": ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
        y = 1 / (1 + np.exp(-y))  # the export gives logits
        out.append(np.asarray(Image.fromarray(y.astype(np.float32)).resize((w, h), Image.BILINEAR)))
    return np.clip(np.stack(out), 0, 1)


def run(inputs, out, params):
    write(inputs, out, params, "birefnet", birefnet_alpha)
