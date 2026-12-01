"""Natural multi-hop benchmarks vs number of passes K (2026-11-30). Do loops = hops on real, published tasks?

Same machinery as bench.py (one K=kmax forward, readout at every pass; no CoT; reasoning_effort="none"; answer directly).
Tasks (groups give the depth knob where the benchmark has one):
  bbh_track   lukaemon/bbh tracking_shuffled_objects_{three,five,seven}_objects (250 each): follow N pairwise swaps.
              Group = number of objects = number of swaps. Lettered MC (A-G); chance 1/3, 1/5, 1/7.
  bbh_logic   lukaemon/bbh logical_deduction_{three,five,seven}_objects (250 each): order N objects from clues. Lettered MC.
  bbh_lies    lukaemon/bbh web_of_lies (250): truth value propagated through a 5-person chain. Yes/No; chance .5.
  bbh_bool    lukaemon/bbh boolean_expressions (250): nested not/and/or. True/False; chance .5.
  bbh_arith   lukaemon/bbh multistep_arithmetic_two (250): nested integer arithmetic; strict teacher-forced exact match.
  musique     dgslibisey/MuSiQue validation, answerable only, n_per per hop count (2/3/4; constructed so each hop is
              needed). Context = the gold supporting paragraphs only (shuffled), so retrieval is not the bottleneck.
              Strict teacher-forced exact match on the gold answer string (lower bound; aliases not credited).
BBH prompts keep the benchmark's own "Options: (A) ..." text; we append an instruction to answer with the letter only
(or Yes/No, True/False, the number) and score the letter token without the parentheses.

usage: bench_hops.py --out results/bhops_x.json [--ckpt ...] [--repo ...] [--kmax 12] [--tasks ...] [--n_per 150]
"""
import argparse, json, random, re, time
from collections import defaultdict
from datasets import load_dataset
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, load_trained, resolve_repo
from bench import Fmt, eval_task, LETTERS

NUM = {"three": 3, "five": 5, "seven": 7}


def load_tasks(names, n_per, seed=0):
    rng = random.Random(seed); out = {}
    for t, cfg in (("bbh_track", "tracking_shuffled_objects_{}_objects"), ("bbh_logic", "logical_deduction_{}_objects")):
        if t not in names: continue
        items = []
        for w, k in NUM.items():
            for r in load_dataset("lukaemon/bbh", cfg.format(w), split="test"):
                gold = LETTERS.index(r["target"].strip("() "))
                items.append(dict(group=f"n{k}", prompt=r["input"] + "\n\nAnswer with only the letter of the correct option.",
                                  choices=list(LETTERS[:k]), gold=gold))
        out[t] = items
    if "bbh_lies" in names:
        out["bbh_lies"] = [dict(group="lies", prompt=r["input"] + "\n\nAnswer with only Yes or No.", choices=["Yes", "No"],
                                gold=0 if r["target"].strip() == "Yes" else 1)
                           for r in load_dataset("lukaemon/bbh", "web_of_lies", split="test")]
    if "bbh_bool" in names:
        out["bbh_bool"] = [dict(group="bool", prompt=f"Evaluate: {r['input']}\n\nAnswer with only True or False.",
                                choices=["True", "False"], gold=0 if r["target"].strip() == "True" else 1)
                           for r in load_dataset("lukaemon/bbh", "boolean_expressions", split="test")]
    if "bbh_arith" in names:
        out["bbh_arith"] = [dict(group="arith", prompt=f"Compute: {r['input']}\n\nReply with only the final number, no working.",
                                 target=r["target"].strip())
                            for r in load_dataset("lukaemon/bbh", "multistep_arithmetic_two", split="test")]
    if "musique" in names:
        by = defaultdict(list)
        for r in load_dataset("dgslibisey/MuSiQue", split="validation"):
            if not r["answerable"]: continue
            h = int(re.match(r"(\d)hop", r["id"]).group(1)); by[h].append(r)
        items = []
        for h in sorted(by):
            pool = by[h]; rng.shuffle(pool)
            for r in pool[:n_per]:
                paras = [p for p in r["paragraphs"] if p["is_supporting"]]; rng.shuffle(paras)
                ctx = "\n\n".join(f"{p['title']}: {p['paragraph_text']}" for p in paras)
                items.append(dict(group=f"h{h}", target=r["answer"].strip(),
                                  prompt=f"{ctx}\n\nQuestion: {r['question']}\n\nReply with only the answer, as a short phrase."))
        out["musique"] = items
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default=""); ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--tasks", default="bbh_track,bbh_logic,bbh_lies,bbh_bool,bbh_arith,musique")
    ap.add_argument("--n_per", type=int, default=150, help="MuSiQue questions per hop count")
    ap.add_argument("--fast", action="store_true", help="loopmodel TRANSIENT path; parity checked 2026-11-30 (README)")
    ap.add_argument("--save_items", action="store_true", help="per-item correct/pred/conf at every K")
    ap.add_argument("--actq", action="store_true", help="with --fast: fake-quantize expert GEMM inputs (NVFP4/MXFP8)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
    if a.fast:
        import loopmodel; loopmodel.TRANSIENT["on"] = True; loopmodel.ACTQ["on"] = a.actq
    model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model, ckpt=False)
    meta = load_trained(model, a.ckpt) if a.ckpt else {}
    fmt = Fmt(tok); tasks = load_tasks(a.tasks.split(","), a.n_per)
    res = {"repo": a.repo, "ckpt": a.ckpt, "train_config": meta, "kmax": a.kmax, "n": {t: len(v) for t, v in tasks.items()},
           "acc": {}, "by_group": {}}
    for t, items in tasks.items():
        t0 = time.time(); acc, by, per = eval_task(R, fmt, items, a.kmax)
        res["acc"][t], res["by_group"][t] = acc, by
        if a.save_items: res.setdefault("items", {})[t] = per
        print(f"{t:10s} n={len(items):4d} {time.time()-t0:5.0f}s |", " ".join(f"{acc[K]:.3f}" for K in sorted(acc)), flush=True)
        if len(by[1]) > 1:
            for g in sorted(by[1]):
                print(f"   {g:4s}", " ".join(f"{by[K][g]:.2f}" for K in sorted(by)), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
