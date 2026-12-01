"""Natural-task benchmarks vs number of passes K (does looping help outside the synthetic binding-chain task?).

One K=kmax forward per batch with readout at every pass (exact: pass p does not depend on K), for a base model or any
train.py checkpoint (base repo resolved from checkpoint metadata, see loopmodel.resolve_repo).

Tasks (all no-CoT, chat template with reasoning_effort="none", model turn opened with <|message_model|><|content_text|>
exactly like arith.py; answer must be given directly):
  mmlu        cais/mmlu test, 10 per subject (570), lettered A-D; score = argmax over the 4 letter tokens
  arc         allenai/ai2_arc ARC-Challenge test, first n; lettered (A-E / 1-5 keys mapped to letters)
  hellaswag   Rowan/hellaswag validation (test has no labels), first n; lettered endings A-D
  gsm8k       openai/gsm8k test, first n; final number only, teacher-forced exact match (= greedy output is exactly
              the number then <|end_message|>, see arith.py). Strict; measures direct (no-CoT) answering.
  proofwriter tasksource/proofwriter test, config depth-5 (OWA), True/False questions only, balanced, n_per per QDep
              0..5; choice between " True"/" False" tokens. Chance 0.5. QDep = number of reasoning steps.
  clutrr      tasksource/clutrr test, n_per per hop count 2..10; lettered 18-way MC over the relation words (A-R).
              Chance 1/18. --clutrr_lp: score relation words by full-sequence log-prob instead (18x slower).
Letter/True-False tasks: single-token choices, so one sequence per example and we compare the logits of the choice
tokens at the answer position (restricted argmax). CLUTRR: one sequence per (example, relation).

usage: bench.py --out results/bench_x.json [--ckpt ...] [--repo ...] [--kmax 12] [--tasks mmlu,arc,...] [--n 400]
"""
import argparse, json, random, time, ast
from collections import defaultdict
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, load_trained, resolve_repo

LETTERS = "ABCDEFGHIJKLMNOPQR"  # up to 18 options (CLUTRR)


def mc_prompt(q, choices, instr="Answer with only the letter of the correct option."):
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{q}\n\n{opts}\n\n{instr}"


def pw_prompt(r):
    """ProofWriter True/False prompt (shared by bench.py eval and natural.py training)."""
    return (f"{r['theory']}\n\nBased only on the statements above, is the following statement true or false?\n"
            f"{r['question']}\n\nAnswer with only True or False.")


def clutrr_prompt(r, rels):
    """CLUTRR lettered 18-way prompt (shared by bench.py eval and natural.py training); answer = LETTERS[label]."""
    return mc_prompt(f"{r['story']}\n\n{r['query']} ({r['tail']} is {r['head']}'s ...)", rels)


def load_tasks(names, n, n_per, seed=0, lp=False):
    """{task: [dict(group, prompt, choices=[str], gold=int) or dict(group, prompt, target=str)]}"""
    rng = random.Random(seed); out = {}
    if "mmlu" in names:
        d = load_dataset("cais/mmlu", "all", split="test"); by = defaultdict(list)
        for r in d: by[r["subject"]].append(r)
        items = []
        for s in sorted(by):
            for r in by[s][:10]:
                items.append(dict(group=s, prompt=mc_prompt(r["question"], r["choices"]), choices=list(LETTERS[:len(r["choices"])]), gold=r["answer"]))
        out["mmlu"] = items
    if "arc" in names:
        d = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"); items = []
        for r in d:
            labs = r["choices"]["label"]
            if len(labs) > 5 or r["answerKey"] not in labs: continue
            items.append(dict(group="arc", prompt=mc_prompt(r["question"], r["choices"]["text"]),
                              choices=list(LETTERS[:len(labs)]), gold=labs.index(r["answerKey"])))
        out["arc"] = items[:n]
    if "hellaswag" in names:
        d = load_dataset("Rowan/hellaswag", split="validation"); items = []
        for r in d.select(range(n)):
            q = f"Choose the most plausible continuation.\n\nContext: {r['ctx']}"
            items.append(dict(group=r["activity_label"], prompt=mc_prompt(q, r["endings"]), choices=list("ABCD"), gold=int(r["label"])))
        out["hellaswag"] = items
    if "gsm8k" in names:
        d = load_dataset("openai/gsm8k", "main", split="test"); items = []
        for r in d.select(range(n)):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            items.append(dict(group="gsm8k", prompt=f"{r['question']}\n\nReply with only the final number, no working.", target=ans))
        out["gsm8k"] = items
    if "proofwriter" in names:
        d = load_dataset("tasksource/proofwriter", split="test")
        d = d.filter(lambda r: r["config"] == "depth-5" and r["answer"] in ("True", "False"))
        by = defaultdict(list)
        for r in d: by[(int(r["QDep"]), r["answer"])].append(r)
        items = []
        for q in range(6):
            for a in ("True", "False"):
                pool = by[(q, a)]; rng.shuffle(pool)
                for r in pool[:n_per // 2]:
                    items.append(dict(group=f"d{q}", prompt=pw_prompt(r), choices=["True", "False"], gold=0 if a == "True" else 1))
        out["proofwriter"] = items
    if "clutrr" in names:
        d = load_dataset("tasksource/clutrr", split="test"); rels = d.features["label"].names
        by = defaultdict(list)
        for r in d: by[int(r["hops"])].append(r)
        items = []
        for h in sorted(by):
            pool = list(by[h]); rng.shuffle(pool)
            for r in pool[:n_per]:
                if lp:  # full-sequence log-prob of each relation word (slow: one sequence per relation)
                    p = (f"{r['story']}\n\n{r['query']} Answer with only the relation word, one of: {', '.join(rels)}.\n"
                         f"(Answer as: {r['tail']} is {r['head']}'s ___.)")
                    items.append(dict(group=f"h{h}", prompt=p, choices=rels, gold=int(r["label"]), multi=True))
                else:   # lettered 18-way multiple choice: one sequence per example
                    items.append(dict(group=f"h{h}", prompt=clutrr_prompt(r, rels), choices=list(LETTERS[:len(rels)]),
                                      gold=int(r["label"])))
        out["clutrr"] = items
    return out


class Fmt:
    def __init__(self, tok):
        self.tok = tok; self.end = tok.convert_tokens_to_ids("<|end_message|>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.end

    def prompt_ids(self, text):
        base = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True, reasoning_effort="none")
        return self.tok(base + "<|message_model|><|content_text|>", add_special_tokens=False).input_ids

    def ans_ids(self, s):
        return self.tok(s, add_special_tokens=False).input_ids


TOK_BUDGET = {"v": 4000}


@torch.no_grad()
def run_seqs(R, seqs, kmax, fmt, tok_budget=None):
    """seqs: list of (input_ids list, start, kind, payload). For each read-out pass K returns per-seq values:
       kind 'choice': payload = list of candidate token ids at position start (logit index start-1) -> argmax index
       kind 'lp'    : payload = target token count n; returns summed log-prob of tokens start..start+n-1
       kind 'em'    : same, returns 1.0 iff every target token is the argmax."""
    tok_budget = tok_budget or TOK_BUDGET["v"]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    res = {K: [None] * len(seqs) for K in range(1, kmax + 1)}
    i = 0
    while i < len(order):
        L = len(seqs[order[i]][0]); j = i
        while j < len(order) and (j - i + 1) * len(seqs[order[j]][0]) <= tok_budget:
            j += 1
        j = max(j, i + 1); idx = order[i:j]; L = max(len(seqs[k][0]) for k in idx)
        ids = torch.full((len(idx), L), fmt.pad, dtype=torch.long)
        for r, k in enumerate(idx):
            ids[r, :len(seqs[k][0])] = torch.tensor(seqs[k][0])
        ids = ids.cuda()

        def fn(logits):
            vals = []
            for r, k in enumerate(idx):
                s, kind, pay = seqs[k][1], seqs[k][2], seqs[k][3]
                if kind == "choice":  # (argmax index, max prob over the candidate set)
                    pc = torch.softmax(logits[r, s - 1, pay].float(), -1)
                    vals.append((int(pc.argmax()), float(pc.max())))
                else:
                    lg = torch.log_softmax(logits[r, s - 1:s - 1 + pay].float(), -1)
                    tgt = ids[r, s:s + pay]
                    if kind == "lp":
                        vals.append(float(lg.gather(-1, tgt[:, None]).sum()))
                    else:  # (exact match, min over target tokens of the top-1 prob)
                        vals.append((float((lg.argmax(-1) == tgt).all()), float(lg.max(-1).values.exp().min())))
            return vals
        out = R.forward(ids, kmax, readout=set(range(1, kmax + 1)), readout_fn=fn)
        for K in res:
            for r, k in enumerate(idx):
                res[K][k] = out[K][r]
        i = j
    return res


def eval_task(R, fmt, items, kmax):
    seqs, owner = [], []
    for e, it in enumerate(items):
        p = fmt.prompt_ids(it["prompt"])
        if "target" in it:
            t = fmt.ans_ids(it["target"]) + [fmt.end]
            seqs.append((p + t, len(p), "em", len(t))); owner.append((e, None))
        elif it.get("multi"):
            for c, ch in enumerate(it["choices"]):
                t = fmt.ans_ids(ch) + [fmt.end]
                seqs.append((p + t, len(p), "lp", len(t))); owner.append((e, c))
        else:
            cand = []
            for ch in it["choices"]:
                t = fmt.ans_ids(ch); assert len(t) == 1, (ch, t); cand.append(t[0])
            seqs.append((p + [cand[0]], len(p), "choice", cand)); owner.append((e, None))
    res = run_seqs(R, seqs, kmax, fmt)
    acc, by = {}, {}
    per = {"correct": {}, "pred": {}, "conf": {}}  # per K, per item (for offline halting analysis)
    for K in res:
        correct = [0.0] * len(items); pred = [0] * len(items); conf = [0.0] * len(items); lps = defaultdict(list)
        for (e, c), v in zip(owner, res[K]):
            it = items[e]
            if "target" in it: correct[e], conf[e] = v; pred[e] = int(v[0])
            elif c is None: pred[e], conf[e] = v; correct[e] = float(v[0] == it["gold"])
            else: lps[e].append(v)
        for e, v in lps.items():  # multi-token choices: argmax summed log-prob; conf = softmax over choices
            pv = torch.softmax(torch.tensor(v), -1); c = int(pv.argmax())
            pred[e], conf[e] = c, float(pv.max()); correct[e] = float(c == items[e]["gold"])
        per["correct"][K], per["pred"][K], per["conf"][K] = correct, pred, conf
        acc[K] = sum(correct) / len(correct)
        g = defaultdict(list)
        for e, it in enumerate(items): g[it["group"]].append(correct[e])
        by[K] = {k: sum(v) / len(v) for k, v in g.items()}
    per["group"] = [it["group"] for it in items]
    return acc, by, per


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="", help="base model; default = the repo recorded in --ckpt, else Inkling-2-Mini")
    ap.add_argument("--ckpt", default=""); ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--tasks", default="mmlu,arc,hellaswag,gsm8k,proofwriter,clutrr")
    ap.add_argument("--n", type=int, default=400, help="examples for arc/hellaswag/gsm8k")
    ap.add_argument("--n_per", type=int, default=60, help="per depth group for proofwriter (QDep 0-5) / clutrr (hops 2-10)")
    ap.add_argument("--clutrr_lp", action="store_true", help="score CLUTRR by relation-word log-prob instead of lettered MC")
    ap.add_argument("--save_items", action="store_true", help="store per-item correct/pred/conf at every K (halting.py)")
    ap.add_argument("--tok_budget", type=int, default=4000, help="tokens per forward batch (changes GEMM shapes only)")
    ap.add_argument("--fast", action="store_true", help="loopmodel TRANSIENT path (chunked compiled dequant + grouped GEMMs)")
    ap.add_argument("--actq", action="store_true", help="with --fast: fake-quantize expert GEMM inputs (NVFP4/MXFP8)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
    if a.fast:
        import loopmodel; loopmodel.TRANSIENT["on"] = True; loopmodel.ACTQ["on"] = a.actq
    TOK_BUDGET["v"] = a.tok_budget
    model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model, ckpt=False)
    meta = load_trained(model, a.ckpt) if a.ckpt else {}
    fmt = Fmt(tok); tasks = load_tasks(a.tasks.split(","), a.n, a.n_per, lp=a.clutrr_lp)
    res = {"repo": a.repo, "ckpt": a.ckpt, "train_config": meta, "kmax": a.kmax, "n": {t: len(v) for t, v in tasks.items()},
           "acc": {}, "by_group": {}}
    for t, items in tasks.items():
        t0 = time.time(); acc, by, per = eval_task(R, fmt, items, a.kmax)
        res["acc"][t], res["by_group"][t] = acc, by
        if a.save_items: res.setdefault("items", {})[t] = per
        print(f"{t:12s} n={len(items):4d} {time.time()-t0:5.0f}s |", " ".join(f"{acc[K]:.3f}" for K in sorted(acc)), flush=True)
        if t in ("proofwriter", "clutrr"):
            for g in sorted(by[1], key=lambda s: int(s[1:])):
                print(f"   {g:4s}", " ".join(f"{by[K][g]:.2f}" for K in sorted(by)), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
