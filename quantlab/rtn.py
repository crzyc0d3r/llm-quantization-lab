"""Round-To-Nearest (RTN): the baseline post-training quantization.

Scale the tensor onto the integer grid and round every value to its
nearest level. No calibration data, no error correction — which is
exactly why a single activation/weight outlier can wreck it: the outlier
stretches the dynamic range, the scale factor grows, and all the small
values collapse onto a handful of grid levels.
"""
from __future__ import annotations

import numpy as np

from .core import dequantize, quantize, symmetric_scale


def rtn_quantize(w: np.ndarray, bits: int, per_channel: bool = False):
    """Quantize w with plain RTN. Returns (w_hat, scales)."""
    axis = 1 if per_channel else None  # one scale per output row
    s = symmetric_scale(w, bits, axis)
    q = quantize(w, s, bits)
    return dequantize(q, s), s


def outlier_collapse_demo(bits: int = 8, n: int = 4096, outlier: float = 60.0, seed: int = 0):
    """Reproduce the classic failure: one huge value among ~unit values.

    Returns (sqnr_clean_db, sqnr_outlier_db) for per-tensor RTN at `bits`.
    """
    from .core import sqnr_db

    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, n)

    s = symmetric_scale(x, bits)
    x_hat = dequantize(quantize(x, s, bits), s)
    clean = sqnr_db(x, x_hat)

    x_out = x.copy()
    x_out[0] = outlier  # a single magnitude-`outlier` activation
    s2 = symmetric_scale(x_out, bits)
    x_out_hat = dequantize(quantize(x_out, s2, bits), s2)
    dirty = sqnr_db(x_out, x_out_hat)

    return clean, dirty
