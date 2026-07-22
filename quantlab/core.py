"""Shared quantization primitives and error metrics.

Everything operates on float64 NumPy arrays. A "quantized" tensor is
represented by its integer grid values plus the scale(s) needed to map
back to real values, so techniques can be compared on equal footing.
"""
from __future__ import annotations

import numpy as np


def symmetric_scale(w: np.ndarray, bits: int, axis=None) -> np.ndarray:
    """Scale factor(s) mapping w onto a symmetric 2^bits-level integer grid.

    axis=None  -> one scale for the whole tensor (per-tensor).
    axis=int   -> one scale per slice along that axis (per-channel).
    """
    qmax = 2 ** (bits - 1) - 1
    if axis is None:
        amax = np.max(np.abs(w))
        return np.maximum(amax / qmax, 1e-12)
    amax = np.max(np.abs(w), axis=axis, keepdims=True)
    return np.maximum(amax / qmax, 1e-12)


def quantize(w: np.ndarray, scale: np.ndarray, bits: int) -> np.ndarray:
    """Round-to-nearest onto the integer grid, clipped to representable range."""
    qmax = 2 ** (bits - 1) - 1
    return np.clip(np.round(w / scale), -qmax - 1, qmax)


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return q * scale


def fake_quant(w: np.ndarray, bits: int, axis=None) -> np.ndarray:
    """Quantize-then-dequantize in one step (the PTQ/QAT workhorse)."""
    s = symmetric_scale(w, bits, axis)
    return dequantize(quantize(w, s, bits), s)


# ---------------------------------------------------------------------------
# Error metrics
# ---------------------------------------------------------------------------

def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def sqnr_db(signal: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB (higher is better)."""
    noise = np.sum((signal - approx) ** 2)
    if noise == 0:
        return float("inf")
    return float(10.0 * np.log10(np.sum(signal ** 2) / noise))


def memory_mb(n_params: int, bits: float) -> float:
    return n_params * bits / 8 / 1024 / 1024
