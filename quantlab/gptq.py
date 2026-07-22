"""GPTQ-style quantization: quantize a little, then compensate.

Columns of the weight matrix are quantized one at a time. After each
column is rounded, the rounding error is measured and the *not yet
quantized* columns are nudged so the layer's output on calibration data
stays as close as possible to the full-precision output. The update
direction comes from the inverse Hessian of the layer reconstruction
problem, H = X X^T built from calibration activations.

This is the classic single-pass formulation (no Cholesky blocking or
lazy batching, which are speed optimizations in production kernels).
Reference: Frantar et al., "GPTQ: Accurate Post-Training Quantization
for Generative Pre-trained Transformers".
"""
from __future__ import annotations

import numpy as np

from .core import dequantize, quantize, symmetric_scale


def gptq_quantize(w: np.ndarray, x_calib: np.ndarray, bits: int, percdamp: float = 0.01):
    """Quantize w (out_dim, in_dim) against calibration activations
    x_calib (in_dim, n_samples). Returns (w_hat, scales).
    """
    w_work = w.astype(np.float64).copy()
    out_dim, in_dim = w_work.shape

    # Per-output-channel scales, fixed up front from the original weights.
    s = symmetric_scale(w_work, bits, axis=1)  # (out_dim, 1)

    # Hessian of the least-squares reconstruction objective + damping.
    h = x_calib @ x_calib.T
    damp = percdamp * np.mean(np.diag(h)) + 1e-8
    h[np.diag_indices(in_dim)] += damp
    h_inv = np.linalg.inv(h)

    q_hat = np.zeros_like(w_work)
    for j in range(in_dim):
        col = w_work[:, j]
        q = quantize(col[:, None], s, bits)[:, 0]
        col_hat = dequantize(q[:, None], s)[:, 0]
        q_hat[:, j] = col_hat

        # Distribute this column's rounding error over the remaining columns.
        err = (col - col_hat) / h_inv[j, j]
        if j + 1 < in_dim:
            w_work[:, j + 1:] -= np.outer(err, h_inv[j, j + 1:])

    return q_hat, s
