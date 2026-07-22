# llm-quantization-lab

Five LLM weight-quantization techniques — **RTN, GPTQ, AWQ, LLM.int8(), and QAT** — implemented from scratch in pure NumPy and compared head-to-head on the same synthetic transformer layer.

## What this is and why

Quantization maps FP16 weights onto a small integer grid (`2^b` levels — 16 at 4-bit) using a scale factor derived from the tensor's dynamic range. That's how a 70B model shrinks from ~140 GB to ~35 GB. The catch: past roughly 6-7B parameters, a tiny fraction (~0.1%) of hidden dimensions systematically carries activations 20-100x larger than everything else. One magnitude-60 value among unit-scale values stretches the scale factor so far that the rest of the tensor collapses onto a handful of grid levels.

Every serious quantization method is a different answer to that outlier problem:

| Technique | Core idea | Calibration data? | Storage |
|---|---|---|---|
| **RTN** | Scale and round to nearest. The baseline — and the victim of outliers. | no | pure INT-b |
| **GPTQ** | Quantize a few weights at a time; nudge not-yet-quantized weights (via the inverse Hessian of calibration activations) to cancel accumulated rounding error. | yes | pure INT-b |
| **AWQ** | Find the ~1% salient channels from calibration activations; pre-scale them up before rounding with the exact inverse folded into activations, so the function is unchanged. Serving-friendly plain INT4 (standard in vLLM). | yes | pure INT-b |
| **LLM.int8()** | Split every matmul: outlier dims run in FP16, the other ~99.9% as vector-wise INT8; add the partial results. This is `load_in_8bit` in bitsandbytes. | no (runtime detection) | INT8 + FP16 slivers |
| **QAT** | Fake-quantize weights on every forward pass during a short fine-tune (straight-through estimator), so training routes around the grid. How production int4 checkpoints close the PTQ gap. | training data | pure INT-b |

The demo makes each trade-off measurable: outlier-induced SQNR collapse, per-tensor vs per-channel scales, GPTQ's error compensation, AWQ's alpha grid search, LLM.int8()'s mixed-precision decomposition, and PTQ-vs-QAT accuracy on a small MLP.

## Code map

| File | Responsibility |
|---|---|
| `quantlab/core.py` | Shared primitives: symmetric scales (per-tensor / per-channel), quantize/dequantize/fake-quant, MSE / SQNR / memory metrics. Everything else builds on this. |
| `quantlab/rtn.py` | Round-to-nearest baseline + `outlier_collapse_demo` (one huge activation vs SQNR). |
| `quantlab/gptq.py` | GPTQ-style sequential quantization with inverse-Hessian error compensation (classic single-pass formulation). |
| `quantlab/awq.py` | AWQ-style activation-aware channel scaling with alpha grid search; function-preserving scaled forward. |
| `quantlab/llm_int8.py` | Outlier-dimension detection, vector-wise INT8 matmul, mixed-precision decomposition forward. |
| `quantlab/qat.py` | Tiny MLP with manual backprop; FP32 pretrain → PTQ → QAT fine-tune with STE. |
| `demo.py` | Builds a synthetic outlier-ridden layer, runs all five techniques, prints the comparison table. |

How the pieces fit: `core.py` supplies the grid math; each technique module implements one intervention strategy on top of it; `demo.py` feeds all of them the same weights + calibration activations and scores every output against the FP reference.

```mermaid
flowchart LR
    A["synthetic layer<br/>W (256x256) + activations<br/>with outlier dims"] --> B[core.py<br/>grid / scales / metrics]
    B --> C1[rtn.py]
    B --> C2[gptq.py<br/>+ calibration H^-1]
    B --> C3[awq.py<br/>+ salient scaling]
    B --> C4[llm_int8.py<br/>FP16/INT8 split]
    B --> C5[qat.py<br/>fake-quant training]
    C1 & C2 & C3 & C4 & C5 --> D["demo.py<br/>SQNR / MSE / memory table"]
```

## Run it

```bash
pip install -r requirements.txt
python demo.py            # INT4 weights (INT8 for the LLM.int8 path)
python demo.py --bits 3   # stress the techniques at lower bit-width
```

Expected shape of results: per-channel RTN > per-tensor RTN; GPTQ and AWQ beat plain RTN at the same bit-width; LLM.int8() stays near-lossless despite outliers; QAT recovers most of the PTQ accuracy drop.

## References (upstream implementations)

- GPTQ: Frantar et al. — https://github.com/IST-DASLab/gptq
- AWQ: Lin et al. — https://github.com/mit-han-lab/llm-awq (INT4 format served by https://github.com/vllm-project/vllm)
- LLM.int8(): Dettmers et al. — https://github.com/bitsandbytes-foundation/bitsandbytes (`load_in_8bit=True`)
- QAT at scale: Google's Gemma 3 QAT checkpoints (int4 near full-precision quality at ~3x lower memory, distilled in ~5k steps)

These files are teaching-scale reimplementations; use the upstream kernels for real models.
