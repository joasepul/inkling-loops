---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags:
  - looped-transformer
  - recurrent-depth
  - test-time-compute
  - lora
---

# Inkling-2-Mini-Loops (v4b)

A small adapter for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). With it, the
model's looped core can run for **any number of passes K** without breaking. Extra passes are stable, and on
serial-depth tasks they help.

The released model loops layers 6–17 exactly 3 times. Run it at K=4 and it falls apart. On chain-of-thought GSM8K it
drops from 0.953 to 0.047, with 91% of generations repeating until the token limit. The cause is a **period-3 limit
cycle**: trained only at K=3, the loop learned a clock instead of a fixed point. This adapter removes the cycle and
teaches the loop that more passes mean more hops.

## Results (single seed; greedy; K = number of loop passes)

**CoT GSM8K** (128 test problems, full reasoning):

| | K=3 | K=4 | K=6 | K=8 |
|---|---|---|---|---|
| Inkling-2-Mini (released) | 0.953 | **0.047** | 0.938 | n/a |
| **this adapter** | **0.961** | **0.961** | **0.961** | **0.945** |

**No-CoT accuracy at each model's best K** (in brackets: at K=12):

| | released (best K = 3) | this adapter |
|---|---|---|
| MMLU (570) | .800 | .798 |
| ARC-Challenge (400) | .935 | .955 |
| HellaSwag (400) | .720 | .705 |
| BBH boolean expressions | .744 (.548) | **.808 (.808)**, rising monotonically from K=1 to K=12 |
| BBH logical deduction 3/5/7 | .757 (.584) | **.815** (.777) |
| BBH tracking shuffled objects | .248 (.227) | **.379** (.292) |
| MuSiQue 2–4 hop, gold paragraphs | .418 (.233) | **.522** (.473) |

**Synthetic k-hop pointer chains:** at K=3 the released model solves chains of a few hops. This adapter solves
16-hop chains at .96 (K=5) and 32-hop chains at .75 (K=8). Accuracy rises with K until it plateaus.

The full write-up, with negative results, ablations, and how this compares with Inkblot-2-mini and the TML
variable-loop checkpoint, is in the accompanying blog post and research log.

## What was trained

Training starts from the released model, with everything else frozen. The trainable parts are:

- the loop-control weights (message gates and message queries of the looped core), trained in full: 28.4M
- LoRA r=64 on the looped core's attention projections: 17.5M
- a 256-dim bottleneck MLP adapter beside each looped MoE block: 14.2M

That is 60.1M parameters (about 0.23% of the 26.4B-parameter model; 240 MB in fp32). Training ran for 400 steps on
one A40, with a mix of:

- **Variable depth:** text batches run K ~ U[3, 8] passes, supervised at every pass ≥ 3; truncated BPTT over the
  last 6 passes.
- **Self-distillation:** on text, the per-pass loss is 0.3 × CE + 0.7 × KL to the released model's own K=3 output, so
  nothing is lost at the depth the model already worked at. A monotonicity hinge (weight 1.0) penalizes any pass
  whose loss exceeds the previous pass's.
- **Depth-aligned pointer chains** (every 4th step): a chain of n ≤ 12 hops runs n + {0, 1, 2} passes and is
  supervised at every pass ≥ n, so the answer must exist by pass n and stay. No-CoT arithmetic on every 6th step.
- **The model's own correct K=3 chain-of-thought traces** (50% of text batches), which keep CoT length and quality
  at every K.

## Usage

```bash
pip install "transformers>=5.24" torch safetensors huggingface_hub
python example.py --K 6 --prompt "What is 17 * 23? Think step by step."
```

`example.py` and `loopmodel.py` are in this repo. They load the released base model, add the adapter modules, load
`adapter.safetensors`, and set `config.loop_num_passes = K`. K=4–8 is the recommended range; K=3 reproduces the base
model's behaviour closely.

## Caveats

- **Precision.** The headline numbers use bf16 activations with dequantized NVFP4/MXFP8 expert weights (W4A16). The
  base model's config asks for quantized activations too. Emulating that changes nothing beyond noise (see below),
  but we have not run on a native NVFP4 kernel.
- **Not a strict upgrade.** Per item, v4b solves many questions the base model misses, and misses some it solves:
  82 vs 43 on logical deduction. Differences of 1–2 points on one benchmark are within noise.
- **One seed** of this exact recipe (v4a, a sibling run without the CoT traces, behaves the same).
- **Text only.** The vision tower is untouched and untested.
- **Benchmarks.** Lettered/teacher-forced scoring, with no CoT except GSM8K. MuSiQue uses strict exact match with gold
  paragraphs only.

## Activation quantization

We re-ran the benchmarks with the expert-GEMM inputs fake-quantized exactly as `hf_quant_config.json` specifies:

- **NVFP4, layers 0–19:** per-token amax, blocks of 16, e4m3 block scales, and the "four over six" MAE rule for
  choosing scales.
- **MXFP8, layers 20–23:** blocks of 32, power-of-two scales.

Every change is within noise:

| | released K=3, bf16 → quantized | this adapter, best K, bf16 → quantized |
|---|---|---|
| MMLU | .804 → .804 | .804 → .802 |
| ARC-C | .935 → .940 | .953 → .950 |
| HellaSwag | .695 → .725 | .718 → .705 |
| BBH logical deduction | .760 → .751 | .813 → .816 |
| BBH boolean expressions | .720 → .712 | .792 → .800 |

Quantized, the released model still collapses at K=4 (MMLU .804 → .691), and the adapter stays flat across K.
