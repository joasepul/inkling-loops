# Auditing the Blog Post

Provenance map for rebuilding the blog post and tracing every number to its evaluation script and result file.

## Where Things Are

| What | Path |
|---|---|
| Post source (Markdown, Jekyll front matter) | `blog/draft.md` |
| Built standalone HTML page (GitHub Pages) | `blog/site/index.html` + `blog/site/figs/` |
| Zero-dependency HTML builder | `blog/build_page.py` |
| Figure script (reads result JSONs; writes every plotted value to `blog/figs/tables.md`) | `blog/figs.py` |
| Figures (schematic SVGs + 10 PNGs) | `blog/figs/fig0_*.svg`, `blog/figs/fig1..fig10*.png`, `blog/figs/fig11_ablation.svg` |
| Reproduction guide | `REPRODUCE.md` |
| Literature & citation notes | `docs/related_work.md` |
| Released adapter | [joseveda/Inkling-2-Mini-Loops](https://huggingface.co/joseveda/Inkling-2-Mini-Loops) (`adapter.safetensors` = `v4b` step 400, sha256 prefix `3c56bd199ae1028d`) |

## Rebuild

```bash
python3 blog/figs.py                                           # figures + blog/figs/tables.md (requires matplotlib)
python3 blog/build_page.py blog/draft.md blog/site/index.html  # zero external dependencies
cp blog/figs/*.png blog/figs/*.svg blog/site/figs/
python3 count_clean.py                                         # 28-item clean-format table
python3 analyze_items.py                                       # flips / settled / pairwise counts
```

## Model Names: Post vs. Code/Files

| Post | Code / Checkpoint |
|---|---|
| Original Inkling-2-Mini | `orig`, `thinkingmachines/Inkling-2-Mini` |
| Variable-loop sibling | `var`, `thinkingmachines/TML-d24-varloop-research` |
| First attempt (sibling base) | `main`, `MAIN`, `v2_main` (seed 0), `v2_main_s1` (seed 1) |
| Fixed model (released) | `v4b`, `v4b_s0` step 400 (`release/adapter.safetensors`) |
| Fixed model, no CoT traces | `v4a`, `v4a_s0` step 400 |
| Contraction ablation | `v4d`, `v4d_s0` (`--contract 0.1`) |
| Inkblot-2-mini | `inkblot`, `Ex0bit/Inkblot-2-mini` |
| Early cycle-removal runs | `E2` (per-pass loss), `E3` (final-loop-only loss), `E8` (+ arithmetic) |

## Section-by-Section Sources

| Post Section | Headline Numbers | Source Script / Result File |
|---|---|---|
| Three loops good, four broken | WikiText-103 ppl K=1..10 (`18.3, 13.6, 7.6, 11.6, ...`) | `probe.py` (`12 × 1024` test tokens) |
| What each loop computes; Past three loops | Hop × K grids (200/cell); `cos(h_1,h_3)=0.06`, clusters `{3,6,9}`, gate ratio `1.0 → 0.58` | `eval_steps.py` → `results/hops_orig.json`, `pairwise.py`, `results/dyn_orig.json`; `fig1` |
| Why it happens (varloop & LoopRes) | `varloop` flat ppl `7.70–7.78`, 2 hops `.56`; LoopRes NLL `0.294 / 0.333 / 0.901 / 1.469`; GSM8K strict `.72/.64/.08/.00` (lenient `.76/.68/.14/.00`), finished `72%/8%` | `results/hops_var.json`, `loopres_depth.py` → `results/loopres_nll.json`, `results/loopres_gsm4k_s{3..6}.json`; `fig6` |
| Unwinding the cycle | `E2` 50 steps kills cycle, 300 steps ppl `8.05..7.82`; `E3` ppl `7.37@K4`, arith `.38/.92/.31`; `E8` flat arith `.99/.36` | `train.py`, `eval_arith.py` |
| Teaching "more loops = more hops" | `MAIN` hop table (K up to 20); `K=1` & `K=3` controls; seed-1 spread up to 6–7 pts | `results/hops_main400.json`, `results/bench_main400.json`, `bench_v2_main_s1_400.json` |
| Applying the recipe to Inkling-2-Mini | `alpha=0.3` (`0.3 CE + 0.7 KL`), `lam=1.0` hinge, text `U[3,8]`, chains `n+U{0,1,2}` (`≤14`), TBPTT 6, 400 steps, `trace_frac=0.5`; param split `28.42M` gates+query / `17.50M` LoRA / `14.16M` MLP (`60.08M` = 0.23% of 26.4B) | `v4_runs.sh`, `train.py`, safetensors metadata in `adapter.safetensors`; `fig0_arch.svg` |
| Variable chains | `12@K3 .94`, `16@K5 .96`, `24@K6–7 .87 (.61@K16)`, `32@K8 .75 (.53@K16)` | `results/hops_v4b400.json`, `results/hops_inkblot.json`; `fig9`, `fig3` |
| Standard benchmarks | MMLU/ARC-C/HellaSwag (reference path, K=1..12) + CLUTRR | `bench.py` → `results/bench_orig.json`, `bench_v4b_s0_400.json`, `bench_v4a_s0_400.json`, `bench_inkblot.json`; `fig4` |
| CoT GSM8K & Inkblot | `orig 95/5/94/n/a`, `v4b 96/96/96/95`, `Inkblot 95/97/94/93`, 91% rep / 1,410 tok at `orig K=4`, ~200 tok for `v4b` | `gen_eval.py` → `gen_*.json` + `results/gen_inkblot_k8.json`; `fig2` |
| Real multi-step benchmarks | BBH Bool/Logic/Track & MuSiQue (`67→74→81%` bool); 28-item clean format; flips `4.46` vs `0.55`, `82/43` vs `orig`, `83/750` `v4a` vs `v4b` | `bench_hops.py` → `results/bhops_*.json`, `results/bhopsi_*.json` → `analyze_items.py`; `gen_samples.py` → `results/samples_*.json` → `count_clean.py`; `fig5`, `fig10` |
| Inside the loop | Pairwise `cos_end` matrices & relative state change `reldelta` | `dynamics_ckpt.py` → `results/dyn_{orig,var,inkblot,v4a400,v4b400}.json`; `fig8`, `fig7` |
| What didn't work | Label-free halting (oracle +5–11 pts); `v4d` contraction ablation | `halting.py`, `bench_v4d_s0_400.json`, `hops_v4d200.json` |
| Inference cost vs. loop count | Greedy decode ms/tok, tok/s, peak VRAM at `K = 1, 3, 4, 6, 8` (bs=1, 16) | `latency.py` → `results/latency_v4b.json` |
| Ablation (`v4b` knockout & `v5_minimal`) | `v4b` full vs `no_mlp` vs `no_lora` vs `v5_minimal` (45.92M, `--adapter_dim 0 --lam 0.0 --arith_every 0`) on A40 | `compare_v5.py` → `results/ablate_knockout_v4b.json`, `results/{hops,bhops,bench,dyn,gen}_v5_minimal*.json`, `results/v5_minimal_vs_v4b.md`; `fig11_ablation.svg` |
| Notes (precision) | Activation quantization (`NVFP4` / `MXFP8` emulation): `≤2.0` pts across all `K=1..8` for `v4b`, `≤3.0` pts for `orig K=3`, up to `5.25` pts off-depth `orig` | `bench.py --fast --actq` → `results/aq_*_{bf,aq}.json` |

## Methodological Caveats

- **Single seed** for the `v4` runs (`v4a`, `v4b`, `v4d`). Seed variance (up to 6–7 points on single benchmarks) is estimated from `MAIN` seed 0 vs. seed 1.
- **Fast expert path (`--fast`).** `bhops`, `bhopsi`, `aq`, and `latency` use the chunked grouped-GEMM expert path. Accuracy parity against the per-expert reference path was verified within the model's own bf16 batch-size noise floor (changing batch size alone flips 2–4% of individual MC answers).
- **LoopRes off-depth keys.** `LoopRes-Qwen3-1.7B` has per-step keys for steps 1–3 only; steps `>3` were evaluated under both `clamp` (reuse step 3) and `cycle` (cycle 1–3). GSM8K uses `n=50`, greedy decoding, and a 4,096-token cap; both strict (`</think>` required) and lenient (fallback number extraction) accuracies are plotted in `fig6`.
- **MuSiQue strict EM** scores exact string match against reference answers with gold paragraphs provided (no alias credit).
- **Citations:** All 30 references (including arXiv IDs and full titles) were verified against primary sources.
