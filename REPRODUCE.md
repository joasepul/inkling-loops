# Reproducing the Experiments

## Environment

Python 3.12 with PyTorch and `transformers>=5.24`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch "transformers>=5.24.1" accelerate safetensors "huggingface_hub[cli]" datasets matplotlib
```

Base models:
- `thinkingmachines/Inkling-2-Mini`
- `thinkingmachines/TML-d24-varloop-research` (variable-loop sibling)
- `Ex0bit/Inkblot-2-mini` (community baseline)
- `oahzxl/LoopRes-Qwen3-1.7B` (run in the LoopRes repo environment with `transformers==5.2`)

## Training the Released Adapter (`v4b`)

1. Build the general replay mix (FineWeb-Edu, Python, GSM8K, UltraChat):
   ```bash
   python3 make_mix.py --out data/mix_v1.pt
   ```
2. Generate the base model's own `K=3` CoT traces (1,500 GSM8K train + 500 MATH L1–3):
   ```bash
   python3 gen_traces.py --K 3 --max_new 768 --bs 64 --expert_cache --out data/traces_k3.pt
   ```
3. Train for 400 steps on a single 44+ GB GPU (A40 / A100):
   ```bash
   ./v4_runs.sh v4b_s0
   ```
   (Use `./v4_runs.sh v4a_s0` for the no-CoT-traces ablation, or `./v4_runs.sh v4d_s0` for the contraction-penalty ablation.)

## Evaluation & Diagnostics

- **Period-3 cycle diagnostics (WikiText-103 ppl, gate ratios, pass×pass cosines):**
  ```bash
  python3 probe.py
  python3 pairwise.py
  python3 dynamics_ckpt.py --ckpt <path/to/adapter.safetensors> --P 12 --out results/dyn_v4b400.json
  ```
- **Variable-binding chains:**
  ```bash
  python3 eval_steps.py --ckpt <path/to/adapter.safetensors> --kmax 16 --n_per 100 --out results/hops_v4b400.json
  ```
- **Standard benchmarks (MMLU, ARC-C, HellaSwag, ProofWriter, CLUTRR) & activation-quantization parity:**
  ```bash
  python3 bench.py --ckpt <path/to/adapter.safetensors> --kmax 12 --out results/bench_v4b.json
  python3 bench.py --ckpt <path/to/adapter.safetensors> --kmax 8 --fast --actq --out results/aq_bench_v4b_aq.json
  ```
- **Published multi-step benchmarks (BBH Boolean / Logic / Track, MuSiQue, no CoT) & item-level analysis:**
  ```bash
  python3 bench_hops.py --ckpt <path/to/adapter.safetensors> --kmax 12 --fast --save_items --out results/bhopsi_v4b.json
  python3 analyze_items.py
  python3 gen_samples.py --ckpt <path/to/adapter.safetensors> --out results/samples_v4b.json
  python3 count_clean.py
  ```
- **CoT GSM8K generation & inference latency vs. `K`:**
  ```bash
  python3 gen_eval.py --ckpt <path/to/adapter.safetensors> --Ks 3,4,6,8 --n 128 --out results/gen_v4b.json
  python3 latency.py --ckpt <path/to/adapter.safetensors> --out results/latency_v4b.json
  ```
- **LoopRes-Qwen3-1.7B off-depth replication:**
  ```bash
  python3 loopres_depth.py --out results/loopres_nll.json --gen_steps ""
  python3 loopres_depth.py --steps "" --gen_steps 3 --n 50 --max_new 4096 --bs 10 --out results/loopres_gsm4k_s3.json
  ```

## Rebuilding the Blog & Figures

```bash
python3 blog/figs.py                                           # regenerates blog/figs/*.png + blog/figs/tables.md
python3 blog/build_page.py blog/draft.md blog/site/index.html  # zero external dependencies
cp blog/figs/*.png blog/figs/*.svg blog/site/figs/
```
