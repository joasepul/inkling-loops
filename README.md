# Each Loop Is a Hop: Fixing Depth Extrapolation in Inkling-2-Mini

**Blog post:** [joasepul.github.io/inkling-loops](https://joasepul.github.io/inkling-loops/) · **Adapter weights (240 MB):** [joseveda/Inkling-2-Mini-Loops](https://huggingface.co/joseveda/Inkling-2-Mini-Loops)

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a 26.4B-total / 3.4B-active looped MoE transformer whose middle 12 layers (layers 6–17) run **three times** per token. Increase the loop count from `K=3` to `K=4` at inference time and it collapses: WikiText-103 perplexity jumps `7.6 → 11.6` and CoT GSM8K drops `95% → 5%` (91% repetition).

The cause is a **period-3 limit cycle** induced by fixed-`K=3` training (a failure mode we also replicate on [LoopRes-Qwen3-1.7B](https://huggingface.co/oahzxl/LoopRes-Qwen3-1.7B)). This repo contains the diagnostic probes, training code, benchmarks, and a **60.1M-parameter adapter (0.23% of weights, 400 steps on one A40)** that removes the cycle, preserves `K=3` benchmarks and full-length CoT across `K=3..8`, and turns extra loop passes into ~3–4 hops of serial reasoning per pass.

![Variable chains before and after](blog/figs/fig9_hops_before_after.png)

## Headline Comparison

| | Inkling-2-Mini (original) | Variable-loop sibling | Inkblot-2-mini | **Fixed model (released)** |
|---|---|---|---|---|
| **Loop dynamics** | Period-3 limit cycle | Lazy fixed point (flat from K=2) | Breaks K=4, drifts K≥5 | Refines K=3–8, then converges |
| **MMLU / ARC / HellaSwag** (best) | **.800 / .935 / .720** | .753 / .932 / .667 | .791 / .938 / .645 *(decays K≥5)* | **.798 / .955 / .705** *(holds to K=12)* |
| **CoT GSM8K** (K=3 / 4 / 6 / 8) | 95 / **5** / 94 / n/a | 95 / 95 / 95 / 97% | 95 / 97 / 94 / 93% | **96 / 96 / 96 / 95%** |
| **Variable chains** (max depth) | 4 hops (.61 at K=3), crashes at K=4 | 2 hops (.56); ≤.03 at ≥4 hops | 4 hops (.68), decays K≥5 | **16 hops (.96), 32 hops (.75)** |
| **BBH Bool / Logic / Track** (no CoT, best) | .74 / .76 / .25 *(cycles)* | .68 / .71 / .22 *(flat; chance track)* | .72 / .75 / .24 *(decays)* | **.81 (monotone) / .82 / .38** |
| **Clean short format** (K=3 / 4 / 12) | 28 / 11 / 18 | 21 / 22 / 19 | 28 / 26 / 17 | **28 / 28 / 28** |

## Quickstart (Inference with the Released Adapter)

Download `adapter.safetensors` from [joseveda/Inkling-2-Mini-Loops](https://huggingface.co/joseveda/Inkling-2-Mini-Loops) into `release/` (or run directly from the HF repo):

```bash
pip install "transformers>=5.24" torch safetensors huggingface_hub
python3 release/example.py --K 6 --prompt "What is 17 * 23? Think step by step."
```

`K = 4..8` is the recommended operating range (`K = 3` closely reproduces the released base model).

## Repository Layout

| Path | Description |
|---|---|
| `blog/` | Blog post source (`draft.md`), figure generator (`figs.py`), zero-dependency HTML builder (`build_page.py`), provenance map (`AUDIT.md`), figures (`figs/`), and built GitHub Pages site (`site/`) |
| `release/` | Standalone inference script (`example.py`), model loader (`loopmodel.py`), and Hugging Face adapter card (`README.md`) |
| `loopmodel.py` | Packed NVFP4/MXFP8 loader, chunked grouped-GEMM fast path, activation-quantization emulation, LoRA + parallel bottleneck MLP adapters, and `LoopRunner` with per-pass readout |
| `train.py`, `v4_runs.sh` | Variable-depth KL-anchored + depth-aligned chain training (`0.3·CE + 0.7·KL + hinge`, TBPTT over last 6 passes) |
| `steps.py`, `arith.py`, `natural.py`, `make_mix.py` | Variable-binding chain generator, arithmetic splits, natural-task datasets, and replay mix builder |
| `bench.py`, `bench_hops.py`, `gen_eval.py`, `gen_traces.py`, `gen_samples.py` | Multiple-choice (MMLU, ARC-C, HellaSwag, ProofWriter, CLUTRR), multi-hop (BBH, MuSiQue), CoT GSM8K generation, and self-trace generation |
| `probe.py`, `pairwise.py`, `dynamics_ckpt.py`, `halting.py`, `latency.py`, `loopres_depth.py` | Period-3 cycle diagnostics, hidden-state cosine/update dynamics, label-free halting rules, inference latency vs. `K`, and LoopRes-Qwen3-1.7B off-depth evaluation |
| `count_clean.py`, `analyze_items.py` | Short-format compliance counter and per-item settle-`K` / flip / pairwise analysis |
| `docs/related_work.md` | Literature review on looped/recurrent-depth transformers, path independence, and early exiting |
| `REPRODUCE.md` | Environment setup and commands to reproduce training, evaluation, and figures |

## License

Apache 2.0.
