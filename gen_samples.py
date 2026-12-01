"""Generated answers (greedy, no CoT, short) on the same multi-hop items for one model at several K (2026-11-30).
Same prompts as bench_hops.py; first `--n` items per depth group (fixed order, seed 0). For reading where models differ.
usage: gen_samples.py --out results/samples_x.json [--repo R | --ckpt C] [--Ks 3,4,12] [--n 4] [--max_new 32]"""
import argparse, json, torch
from transformers import AutoTokenizer
import loopmodel
from loopmodel import load, load_trained, resolve_repo
from bench import Fmt, LETTERS
import bench_hops

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default=""); ap.add_argument("--Ks", default="3,4,12")
ap.add_argument("--tasks", default="musique,bbh_logic,bbh_bool"); ap.add_argument("--n", type=int, default=4)
ap.add_argument("--max_new", type=int, default=32); ap.add_argument("--out", required=True)
a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
loopmodel.TRANSIENT["on"] = True
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path)
if a.ckpt: load_trained(model, a.ckpt)
fmt = Fmt(tok); T = bench_hops.load_tasks(a.tasks.split(","), 150)
items = []
for t, its in T.items():
    seen = {}
    for i, it in enumerate(its):
        if seen.get(it["group"], 0) < a.n:
            seen[it["group"]] = seen.get(it["group"], 0) + 1
            gold = it.get("target") or (it["choices"][it["gold"]] if "gold" in it else None)
            items.append(dict(task=t, idx=i, group=it["group"], gold=gold, prompt=it["prompt"]))
out = {"repo": a.repo, "ckpt": a.ckpt, "items": items, "gen": {}}
for K in map(int, a.Ks.split(",")):
    model.config.loop_num_passes = K; model.model.config.loop_num_passes = K
    gens = []
    for it in items:
        x = torch.tensor([fmt.prompt_ids(it["prompt"])]).cuda()
        with torch.no_grad():
            g = model.generate(input_ids=x, max_new_tokens=a.max_new, do_sample=False, eos_token_id=fmt.end, pad_token_id=fmt.pad)
        gens.append(tok.decode(g[0, x.shape[1]:], skip_special_tokens=False))
    out["gen"][K] = gens; print(f"K={K} done", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
