"""Shared device policy for the optional local models."""

import os

import torch


def resolve_device(requested=None):
    choice = requested or os.getenv("KSK_DEVICE", "auto").lower()
    if choice == "cpu":
        return choice
    if choice in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if choice in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if choice == "auto":
        return "cpu"
    raise ValueError(f"Unavailable KSK_DEVICE={choice}. Try KSK_DEVICE=cpu.")


def model_dtype(device):
    if device == "mps":
        return torch.float16
    if device == "cuda":
        bf16 = torch.cuda.is_bf16_supported()
    else:
        caps = getattr(torch.cpu, "get_capabilities", dict)()
        bf16 = caps.get("avx512_bf16") or caps.get("amx_bf16")
    return torch.bfloat16 if bf16 else torch.float32
