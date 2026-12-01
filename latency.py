"""Wall-clock cost of raising the loop count K (2026-12-01, audit request). Greedy decode of `--new` tokens from a
fixed ~100-token prompt, batch sizes 1 and 16, K in --Ks. Uses our research inference path (packed NVFP4/MXFP8 experts
dequantized on the fly; --fast = chunked grouped-GEMM path), so absolute numbers are NOT production kernels; the
ratio between K values is the useful quantity (12 of 24 layers are looped, so each extra loop adds ~half a forward).
usage: latency.py --ckpt C --out results/latency_x.json [--Ks 1,3,4,6,8] [--bs 1,16] [--new 200]
"""
import argparse, json, time, torch
from transformers import AutoTokenizer
import loopmodel
from loopmodel import load, load_trained, resolve_repo

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default=""); ap.add_argument("--Ks", default="1,3,4,6,8")
ap.add_argument("--bs", default="1,16"); ap.add_argument("--new", type=int, default=200); ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--fast", action="store_true"); ap.add_argument("--out", required=True)
a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
loopmodel.TRANSIENT["on"] = a.fast
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path)
if a.ckpt: load_trained(model, a.ckpt)
prompt = ("Explain, step by step, how a binary search finds an element in a sorted list of one million numbers, "
          "and how many comparisons it needs in the worst case. ") * 3
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
res = {"repo": a.repo, "ckpt": a.ckpt, "fast": a.fast, "new_tokens": a.new, "prompt_tokens": ids.shape[1], "runs": []}
for bs in map(int, a.bs.split(",")):
    x = ids.repeat(bs, 1)
    for K in map(int, a.Ks.split(",")):
        model.config.loop_num_passes = K; model.model.config.loop_num_passes = K
        with torch.no_grad():
            model.generate(input_ids=x, max_new_tokens=8, min_new_tokens=8, do_sample=False)  # warm-up / compile
            ts = []
            for _ in range(a.reps):
                torch.cuda.synchronize(); t0 = time.time()
                out = model.generate(input_ids=x, max_new_tokens=a.new, min_new_tokens=a.new, do_sample=False)
                torch.cuda.synchronize(); ts.append(time.time() - t0)
        t = min(ts); n = out.shape[1] - x.shape[1]
        r = {"bs": bs, "K": K, "seconds": t, "new_tokens": n, "tok_per_s": bs * n / t, "ms_per_step": 1000 * t / n,
             "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        res["runs"].append(r); torch.cuda.reset_peak_memory_stats()
        print(f"bs {bs:2d} K {K:2d}: {r['ms_per_step']:.1f} ms/step, {r['tok_per_s']:.1f} tok/s, peak {r['peak_gb']:.1f} GB", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
