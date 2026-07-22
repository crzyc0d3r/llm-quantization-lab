"""Quantization-Aware Training on a tiny MLP (pure NumPy, manual backprop).

Instead of quantizing after training and hoping for the best, QAT makes
the network *live with* quantization during training: every forward pass
fake-quantizes the weights (quantize -> dequantize at the target bit
width) while the optimizer keeps updating the underlying full-precision
weights. Gradients flow through the rounding op via the straight-through
estimator (STE): d(fake_quant(w))/dw ≈ 1.

The same recipe (a short fine-tune with fake-quant forwards, often with
distillation from the full-precision model) is how production int4
checkpoints close most of the PTQ quality gap.
"""
from __future__ import annotations

import numpy as np

from .core import fake_quant


def make_moons(n: int, noise: float, rng: np.random.Generator):
    """Two interleaved half-circles — small but non-linearly separable."""
    n2 = n // 2
    t = rng.uniform(0, np.pi, n2)
    x1 = np.stack([np.cos(t), np.sin(t)], axis=1)
    x2 = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], axis=1)
    x = np.vstack([x1, x2]) + rng.normal(0, noise, (2 * n2, 2))
    y = np.concatenate([np.zeros(n2, int), np.ones(n2, int)])
    idx = rng.permutation(len(y))
    return x[idx], y[idx]


class TinyMLP:
    """2-16-2 MLP with ReLU; optionally fake-quantizes weights each forward."""

    def __init__(self, rng: np.random.Generator, hidden: int = 16):
        self.w1 = rng.normal(0, 0.8, (2, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = rng.normal(0, 0.8, (hidden, 2))
        self.b2 = np.zeros(2)

    def _weights(self, bits):
        if bits is None:
            return self.w1, self.w2
        # Per-output-channel scales (axis=0), as real QAT recipes use.
        return fake_quant(self.w1, bits, axis=0), fake_quant(self.w2, bits, axis=0)

    def forward(self, x, bits=None):
        w1, w2 = self._weights(bits)
        h_pre = x @ w1 + self.b1
        h = np.maximum(h_pre, 0)
        logits = h @ w2 + self.b2
        return logits, (x, h_pre, h, w1, w2)

    def loss_grads(self, x, y, bits=None):
        logits, (x_, h_pre, h, w1, w2) = self.forward(x, bits)
        z = logits - logits.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        n = len(y)
        loss = -np.mean(np.log(p[np.arange(n), y] + 1e-12))

        dlogits = p.copy()
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        # STE: gradients w.r.t. fake-quantized weights are applied to the
        # full-precision master weights unchanged.
        gw2 = h.T @ dlogits
        gb2 = dlogits.sum(axis=0)
        dh = dlogits @ w2.T
        dh_pre = dh * (h_pre > 0)
        gw1 = x_.T @ dh_pre
        gb1 = dh_pre.sum(axis=0)
        return loss, (gw1, gb1, gw2, gb2)

    def step(self, grads, lr):
        gw1, gb1, gw2, gb2 = grads
        self.w1 -= lr * gw1
        self.b1 -= lr * gb1
        self.w2 -= lr * gw2
        self.b2 -= lr * gb2

    def accuracy(self, x, y, bits=None):
        logits, _ = self.forward(x, bits)
        return float(np.mean(np.argmax(logits, axis=1) == y))


def run_qat_experiment(bits: int = 2, seed: int = 0):
    """Train FP32 -> measure PTQ at `bits` -> QAT fine-tune at `bits`.

    Returns dict with fp32 / ptq / qat test accuracies.
    """
    rng = np.random.default_rng(seed)
    x_tr, y_tr = make_moons(600, 0.18, rng)
    x_te, y_te = make_moons(400, 0.18, rng)

    model = TinyMLP(rng)
    for _ in range(1500):                       # full-precision pretraining
        loss, g = model.loss_grads(x_tr, y_tr)
        model.step(g, lr=0.5)
    acc_fp = model.accuracy(x_te, y_te)
    acc_ptq = model.accuracy(x_te, y_te, bits=bits)   # PTQ: just round

    for _ in range(1500):                       # QAT fine-tune (STE)
        loss, g = model.loss_grads(x_tr, y_tr, bits=bits)
        model.step(g, lr=0.2)
    acc_qat = model.accuracy(x_te, y_te, bits=bits)

    return {"fp32": acc_fp, "ptq": acc_ptq, "qat": acc_qat, "bits": bits}
