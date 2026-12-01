"""Self-generated chain-of-thought traces for v4 training (train splits only; no test prompts).

For each prompt (GSM8K train + MATH train, chat format, reasoning_effort low) the model at K passes generates a
completion; we store prompt ids, completion ids, whether it finished, and whether its final answer is correct.
Used by train.py --data traces (KL to the K=3 teacher on these sequences = distillation on the model's own reasoning
distribution, and optionally CE on correct traces from deeper K = rejection-sampling self-improvement).

usage: gen_traces.py --out data/traces_k3.pt [--repo ...] [--ckpt ...] --K 3 --n_gsm 1500 --n_math 500 [--sample]
"""
import argparse, random, time, re
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from loopmodel import load, load_trained, resolve_repo, materialize_experts
from gen_eval import generate, score, INSTR, special_ids


def math_gold(sol):
    m = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", sol)
    return m[-1].strip() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default="")
    ap.add_argument("--K", type=int, default=3); ap.add_argument("--n_gsm", type=int, default=1500)
    ap.add_argument("--n_math", type=int, default=500); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_new", type=int, default=1024); ap.add_argument("--effort", default="low")
    ap.add_argument("--expert_cache", action="store_true", help="bf16 expert cache (80 GB GPU; ~10x faster decode)")
    ap.add_argument("--sample", action="store_true", help="temperature 0.7 sampling instead of greedy")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: keep items i, i+n, ... of the (seeded) item list")
    a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
    rng = random.Random(a.seed)
    items = []
    g = load_dataset("openai/gsm8k", "main", split="train")
    for i in rng.sample(range(len(g)), a.n_gsm):
        items.append(dict(task="gsm8k", q=g[i]["question"], gold=g[i]["answer"].split("####")[-1].strip().replace(",", "")))
    if a.n_math:
        subj = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
        m = [r for s in subj for r in load_dataset("EleutherAI/hendrycks_math", s, split="train")]
        m = [r for r in m if r["level"] in ("Level 1", "Level 2", "Level 3") and math_gold(r["solution"])]
        for i in rng.sample(range(len(m)), a.n_math):
            items.append(dict(task="math500", q=m[i]["problem"], gold=math_gold(m[i]["solution"])))
    si, sn = map(int, a.shard.split("/")); items = items[si::sn]
    model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path)
    if a.ckpt: load_trained(model, a.ckpt)
    if a.expert_cache: materialize_experts(model)
    model.config.loop_num_passes = a.K; model.model.config.loop_num_passes = a.K
    ids = special_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else ids["end"]
    enc = [tok(tok.apply_chat_template([{"role": "user", "content": it["q"] + INSTR[it["task"]]}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort=a.effort), add_special_tokens=False).input_ids
           for it in items]
    order = sorted(range(len(items)), key=lambda i: len(enc[i]))
    kw = dict(do_sample=True, temperature=0.7, top_p=0.95) if a.sample else {}
    if a.sample: torch.manual_seed(a.seed)
    t0 = time.time()
    gens = generate(model, enc, order, a.bs, a.max_new, pad, ids, log=f"K={a.K}", t0=t0, **kw)
    rows = []
    for it, p, (gen, done, span) in zip(items, enc, gens):
        ans = tok.decode(gen[span[0]:span[1]], skip_special_tokens=False) if span else ""
        rows.append(dict(task=it["task"], prompt=p, completion=gen, done=done, correct=score(it["task"], ans, it["gold"])))
    acc = {t: sum(r["correct"] for r in rows if r["task"] == t) / max(1, sum(r["task"] == t for r in rows)) for t in ("gsm8k", "math500")}
    meta = dict(shard=a.shard, repo=a.repo, ckpt=a.ckpt, K=a.K, effort=a.effort, max_new=a.max_new, sample=a.sample, seed=a.seed,
                n=len(rows), acc=acc, done=sum(r["done"] for r in rows) / len(rows),
                mean_completion=sum(len(r["completion"]) for r in rows) / len(rows), secs=time.time() - t0)
    print("META", meta, flush=True)
    torch.save(dict(meta=meta, rows=rows), a.out)


if __name__ == "__main__":
    main()
