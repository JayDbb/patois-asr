from __future__ import annotations

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def use_fp16(device: torch.device | None = None) -> bool:
    # fp16/bf16 training is reliable on CUDA; MPS stays fp32 for stability.
    device = device or get_device()
    return device.type == "cuda"


def get_torch_dtype(device: torch.device | None = None) -> torch.dtype:
    device = device or get_device()
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32
