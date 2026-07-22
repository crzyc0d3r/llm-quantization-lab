"""AWQ-style activation-aware weight quantization.

Key observation: a small fraction (~1%) of weight channels are "salient"
— they multiply activations that are consistently large, so rounding
them coarsely hurts the output far more than other channels. AWQ
protects them WITHOUT mixed precision: scale salient channels up before
rounding, and fold the exact inverse scale into the activations, so the
layer's function is mathematically unchanged but the salient weights
occupy more of the integer grid.

    W X = (W diag(s)) (diag(1/s) X)

The per-channel scale is s_j = (importance_j)^alpha with importance
measured from mean |activation| on calibration data, and alpha picked by
a small grid search minimizing output error. The stored weights are
plain INT4 — no FP16 escape hatch — which is why this format is the
serving-friendly default in engines like vLLM.

Reference: Lin et al., "AWQ: Activation-aware Weight Quantization for
LLM Compression and Acceleration" (github.com/mit-han-lab/llm-awq).
"""
from __future__ import annotations

import numpy as np

from .core import dequantize, quantize, symmetric_scale


def _quantize_scaled(w: np.ndarray, s_ch: np.ndarray, bits: int):
    w_scaled = w * s_ch[None, :]
    s = symmetric_scale(w_scaled, bits, axis=1)
    q = quantize(w_scaled, s, bits)
    return dequantize(q, s), s


def awq_quantize(w: np.ndarray, x_calib: np.ndarray, bits: int,
                 alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Quantize w (out_dim, in_dim) using calibration activations
    x_calib (in_dim, n_samples).

    Returns (w_hat_scaled, channel_scales, alpha) where the effective
    dequantized weight is w_hat_scaled / channel_scales (already folded
    in by `awq_forward` via the activation side).
    """
    importance = np.mean(np.abs(x_calib), axis=1)  # per input channel
    importance = np.maximum(importance, 1e-8)
    ref = w @ x_calib

    best = None
    for alpha in alphas:
        s_ch = importance ** alpha
        s_ch = s_ch / np.exp(np.mean(np.log(s_ch)))  # normalize (geo-mean 1)
        w_hat, _ = _quantize_scaled(w, s_ch, bits)
        # Function-preserving forward: activations divided by s_ch.
        out = w_hat @ (x_calib / s_ch[:, None])
        err = np.mean((ref - out) ** 2)
        if best is None or err < best[0]:
            best = (err, alpha, s_ch, w_hat)

    _, alpha, s_ch, w_hat = best
    return w_hat, s_ch, alpha


def awq_forward(w_hat_scaled: np.ndarray, s_ch: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y = (W diag(s))_quantized  @  diag(1/s) x"""
    return w_hat_scaled @ (x / s_ch[:, None])


def salient_channels(x_calib: np.ndarray, top_frac: float = 0.01) -> np.ndarray:
    """Indices of the top `top_frac` channels by mean |activation|."""
    importance = np.mean(np.abs(x_calib), axis=1)
    k = max(1, int(round(top_frac * importance.size)))
    return np.argsort(importance)[::-1][:k]
