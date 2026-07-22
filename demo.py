"""Run all five quantization techniques on the same synthetic layer and
compare them head-to-head.

The synthetic layer mimics the structure that makes real LLM layers hard
to quantize: mostly well-behaved weights/activations, plus a handful of
input dimensions whose activations are 20-100x larger than the rest
(systematic outlier features).

Usage:
    python demo.py            # full comparison, INT4 weights (INT8 for LLM.int8)
    python demo.py --bits 3   # try a different weight bit-width
"""
from __future__ import annotations

import argparse

import numpy as np

from quantlab import (
    awq_forward, awq_quantize, gptq_quantize, llm_int8_forward, memory_mb,
    outlier_collapse_demo, rtn_quantize, run_qat_experiment, sqnr_db,
)

OUT_DIM, IN_DIM, N_CALIB, N_TEST = 256, 256, 128, 128


def make_layer(rng):
    """Weight matrix + activations with systematic outlier dimensions."""
    w = rng.normal(0, 0.05, (OUT_DIM, IN_DIM))
    x_calib = rng.normal(0, 1.0, (IN_DIM, N_CALIB))
    x_test = rng.normal(0, 1.0, (IN_DIM, N_TEST))
    # ~0.8% of hidden dims carry activations tens of times larger.
    outlier_dims = rng.choice(IN_DIM, size=2, replace=False)
    for d in outlier_dims:
        boost = rng.uniform(25, 60)
        x_calib[d] *= boost
        x_test[d] *= boost
    return w, x_calib, x_test, outlier_dims


def report_row(name, bits, calib_pair, test_pair, note):
    c = f"{sqnr_db(*calib_pair):.1f}" if calib_pair else "   -"
    t = f"{sqnr_db(*test_pair):.1f}"
    print(f"{name:<22} {bits:<6} {c:>11} {t:>12}   {note}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4, help="weight bit-width for RTN/GPTQ/AWQ")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("PART 1 - Why naive quantization breaks: one outlier collapses the grid")
    print("=" * 78)
    clean, dirty = outlier_collapse_demo(bits=8)
    print(f"INT8 RTN on 4096 ~N(0,1) activations            : {clean:6.1f} dB SQNR")
    print(f"same, with ONE magnitude-60 outlier inserted    : {dirty:6.1f} dB SQNR")
    print("-> the outlier stretches the scale factor; everything else rounds to ~few levels\n")

    w, x_calib, x_test, outlier_dims = make_layer(rng)
    y_ref_c, y_ref_t = w @ x_calib, w @ x_test
    b = args.bits

    print("=" * 78)
    print(f"PART 2 - Five techniques on one layer ({OUT_DIM}x{IN_DIM}, "
          f"outlier dims: {sorted(outlier_dims.tolist())})")
    print("=" * 78)
    print(f"{'method':<22} {'bits':<6} {'SQNR calib':>11} {'SQNR heldout':>12}   notes (dB, higher=better)")
    print("-" * 78)

    w_rtn_t, _ = rtn_quantize(w, b, per_channel=False)
    report_row("RTN (per-tensor)", b, (y_ref_c, w_rtn_t @ x_calib),
               (y_ref_t, w_rtn_t @ x_test), "no calibration, one scale")

    w_rtn_c, _ = rtn_quantize(w, b, per_channel=True)
    report_row("RTN (per-channel)", b, (y_ref_c, w_rtn_c @ x_calib),
               (y_ref_t, w_rtn_c @ x_test), "no calibration, row scales")

    w_gptq, _ = gptq_quantize(w, x_calib, b)
    report_row("GPTQ-style", b, (y_ref_c, w_gptq @ x_calib),
               (y_ref_t, w_gptq @ x_test), "error compensation via H^-1")

    w_awq, s_ch, alpha = awq_quantize(w, x_calib, b)
    report_row("AWQ-style", b, (y_ref_c, awq_forward(w_awq, s_ch, x_calib)),
               (y_ref_t, awq_forward(w_awq, s_ch, x_test)),
               f"salient-channel scaling, alpha={alpha}")

    y_int8, found = llm_int8_forward(w, x_test, threshold=6.0)
    report_row("LLM.int8()-style", "8+16", None, (y_ref_t, y_int8),
               f"{found.size} outlier dims kept FP")

    print("\nnote how GPTQ shines on its calibration set but gives some of it back on")
    print("held-out data - the known caveat of calibration-based error compensation.")

    fp16 = memory_mb(w.size, 16)
    print(f"\nmemory for this layer: FP16 {fp16:.3f} MB -> INT{b} "
          f"{memory_mb(w.size, b):.3f} MB ({16 / b:.1f}x smaller)")
    print("(a 70B model: ~140 GB in FP16 -> ~35 GB at 4-bit)\n")

    print("\n" + "=" * 78)
    print("PART 3 - QAT: train through the rounding instead of suffering it")
    print("=" * 78)
    # 2-bit on purpose: at 4-bit this tiny MLP barely notices PTQ; 2-bit is
    # where post-training rounding visibly breaks and QAT earns its keep.
    res = run_qat_experiment(bits=2)
    print(f"tiny MLP (two moons), weights at INT{res['bits']}:")
    print(f"  FP32 accuracy                    : {res['fp32']:.3f}")
    print(f"  PTQ  (round after training)      : {res['ptq']:.3f}")
    print(f"  QAT  (fake-quant fine-tune, STE) : {res['qat']:.3f}")
    print("-> QAT recovers (most of) the drop by letting SGD route around the grid.")


if __name__ == "__main__":
    main()
