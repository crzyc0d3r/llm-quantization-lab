"""LLM.int8()-style mixed-precision matmul decomposition.

Past a certain model scale, a tiny set of hidden dimensions (~0.1%)
systematically carries activation values 20–100x larger than the rest.
Quantizing those dimensions with everyone else stretches the scale
factor and destroys precision (see `rtn.outlier_collapse_demo`).

The fix here is surgical: split every matmul by input dimension.
Outlier dimensions stay in full precision; the remaining ~99.9% run as
INT8 x INT8 with vector-wise scales; the two partial results are added.

    y = W[:, out] @ X[out, :]          (kept full precision)
      + dq( q(W[:, reg]) @ q(X[reg, :]) )   (INT8 path)

This is what `load_in_8bit=True` does in `bitsandbytes` — great for
fitting a model on small GPUs for local dev / QLoRA, at the price of a
slower, split kernel.

Reference: Dettmers et al., "LLM.int8(): 8-bit Matrix Multiplication
for Transformers at Scale" (github.com/bitsandbytes-foundation/bitsandbytes).
"""
from __future__ import annotations

import numpy as np

from .core import quantize, symmetric_scale


def find_outlier_dims(x: np.ndarray, threshold: float = 6.0) -> np.ndarray:
    """Input dimensions where any calibration activation exceeds `threshold`
    (the heuristic used by the original systematic-outlier analysis)."""
    return np.where(np.max(np.abs(x), axis=1) > threshold)[0]


def int8_matmul(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Vector-wise INT8 matmul: per-row scales for W, per-column for X."""
    sw = symmetric_scale(w, 8, axis=1)            # (out, 1)
    sx = symmetric_scale(x, 8, axis=0)            # (1, n)
    qw = quantize(w, sw, 8)
    qx = quantize(x, sx, 8)
    # Integer accumulate, then rescale: dq(A@B) = (qA@qB) * sw * sx
    return (qw @ qx) * sw * sx


def llm_int8_forward(w: np.ndarray, x: np.ndarray, threshold: float = 6.0):
    """Mixed-precision forward pass. Returns (y, outlier_dims)."""
    outliers = find_outlier_dims(x, threshold)
    regular = np.setdiff1d(np.arange(x.shape[0]), outliers)

    y = np.zeros((w.shape[0], x.shape[1]))
    if outliers.size:
        y += w[:, outliers] @ x[outliers, :]          # FP path
    if regular.size:
        y += int8_matmul(w[:, regular], x[regular, :])  # INT8 path
    return y, outliers
