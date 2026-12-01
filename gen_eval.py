"""Generative (chain-of-thought) evaluation vs number of loop passes K, using the stock HF cached forward
(Inkling2LoopForCausalLM.generate with config.loop_num_passes = K) on our packed loader + train.py checkpoints
(LoRA / adapters are module wrappers/hooks, so they apply in the native forward too).

Greedy decoding, model thinks (reasoning_effort, default "low") then answers; we stop a row once it has opened a text
content block and emitted <|end_message|>. Score = last number in the final text block == gold.
Also reports: completion rate (row stopped before max_new), repetition rate (some 20-token n-gram occurs >= 4 times),
mean generated tokens.

  --parity : no generation; compares native forward logits with LoopRunner at K = 1..6 on a few prompts (must be ~0).
usage: gen_eval.py --out results/gen_x.json [--ckpt ...] [--repo ...] [--Ks 3,4,6] [--task gsm8k] [--n 128]
"""
import argparse, json, re, time, random
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from loopmodel import load, LoopRunner, load_trained, resolve_repo, materialize_experts


def gsm8k_items(n, seed=0):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    return [dict(q=ds[i]["question"], gold=ds[i]["answer"].split("####")[-1].strip().replace(",", "")) for i in idx]


def math500_items(n, seed=0):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    return [dict(q=ds[i]["problem"], gold=ds[i]["answer"].strip()) for i in idx]


INSTR = {"gsm8k": "\n\nGive the final answer as a plain number on the last line.",
         "math500": "\n\nPut the final answer in \\boxed{}."}


def last_boxed(text):
    """Contents of the last \boxed{...} (any brace nesting), or None."""
    k = text.rfind("\\boxed{")
    if k < 0: return None
    i, depth = k + 7, 1
    while i < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0); i += 1
    return text[k + 7:i - 1] if depth == 0 else None


NUM = r"(?<![\^\d.])-?\d[\d,]*(?:\.\d+)?"


def gsm8k_pred(text):
    """Final numeric answer: \boxed{} > 'answer is' / '####' > last number on the last non-empty line > last number."""
    text = text.replace("\u2212", "-")
    b = last_boxed(text)
    cands = []
    if b is not None: cands = re.findall(NUM, b)
    if not cands:
        m = re.findall(r"(?:answer is|answer:|####)\s*\$?\s*(" + NUM + ")", text, flags=re.I)
        if m: cands = m[-1:]
    if not cands:
        lines = [l for l in text.strip().split("\n") if l.strip()]
        if lines: cands = re.findall(NUM, lines[-1])
    if not cands: cands = re.findall(NUM, text)
    return cands[-1].replace(",", "") if cands else None


def math_norm(s):
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\left|\\right|\\!|\\,|\;|\s|\$|\^\\circ|\^\{\\circ\}|\\%|%", "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    return s.rstrip(".")


def score(task, text, gold):
    if task == "gsm8k":
        p = gsm8k_pred(text)
        if p is None: return 0.0
        try: return float(abs(float(p) - float(gold)) < 1e-6)
        except ValueError: return 0.0
    b = last_boxed(text)
    if b is None: return 0.0
    pb, gb = math_norm(b), math_norm(gold)
    return float(bool(pb) and pb == gb)


def repeated(ids, n=20, k=4):
    c = {}
    for i in range(0, max(0, len(ids) - n + 1)):
        t = tuple(ids[i:i + n]); c[t] = c.get(t, 0) + 1
        if c[t] >= k: return True
    return False


class StopAfterText(StoppingCriteria):
    """Row is finished when (a) a text block opened right after <|message_model|> has been closed by <|end_message|>,
    or (b) it emits a turn-ending / new-turn token (<|content_model_end_sampling|>, <|message_user|>, <|message_system|>)."""
    def __init__(self, ids, plen):
        self.ids, self.plen = ids, plen
        self.halt = torch.tensor(sorted(ids["halt"]))

    def __call__(self, input_ids, scores, **kw):
        gen = input_ids[:, self.plen:]
        if gen.shape[1] < 2: return torch.zeros(gen.shape[0], dtype=torch.bool, device=gen.device)
        opened = ((gen[:, 1:] == self.ids["text"]) & (gen[:, :-1] == self.ids["model"])).any(1)
        last = gen[:, -1]
        return (opened & (last == self.ids["end"])) | torch.isin(last, self.halt.to(last.device))


def special_ids(tok):
    c = tok.convert_tokens_to_ids
    return dict(text=c("<|content_text|>"), end=c("<|end_message|>"), model=c("<|message_model|>"),
                halt={c("<|content_model_end_sampling|>"), c("<|message_user|>"), c("<|message_system|>")})


def trim(gen, ids):
    """Cut a generated row at its stop point. Returns (row, finished, answer_text_token_span or None)."""
    for j, t in enumerate(gen):
        if t in ids["halt"]:
            return gen[:j], False, None
        if t == ids["text"] and j > 0 and gen[j - 1] == ids["model"]:
            for k in range(j + 1, len(gen)):
                if gen[k] in ids["halt"]: return gen[:k], False, (j + 1, k)
                if gen[k] == ids["end"]: return gen[:k + 1], True, (j + 1, k)
            return gen, False, (j + 1, len(gen))
    return gen, False, None


@torch.no_grad()
def generate(model, enc, order, bs, max_new, pad, ids, log="", t0=None, **gen_kw):
    """Greedy (or gen_kw-sampled) generation for token-id prompts enc, batched in `order` with left padding.
    Returns [(row trimmed at its stop point, finished, answer span)] aligned with enc. Finished rows keep generating
    (eos is disabled) until the whole batch stops; trim() cuts them at their own stop point."""
    out = [None] * len(enc); t0 = t0 or time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]; L = max(len(enc[i]) for i in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long); am = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):  # left padding
            x[r, L - len(enc[i]):] = torch.tensor(enc[i]); am[r, L - len(enc[i]):] = 1
        g = model.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new,
                           do_sample=gen_kw.get("do_sample", False), pad_token_id=pad, eos_token_id=None,
                           stopping_criteria=StoppingCriteriaList([StopAfterText(ids, L)]),
                           **{k: v for k, v in gen_kw.items() if k != "do_sample"})
        for r, i in enumerate(idx):
            out[i] = trim(g[r, L:].tolist(), ids)
        if log: print(f"{log} {b + len(idx)}/{len(order)} {time.time() - t0:.0f}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default="")
    ap.add_argument("--Ks", default="3,4,6"); ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--n", type=int, default=128); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_new", type=int, default=1536); ap.add_argument("--effort", default="low")
    ap.add_argument("--expert_cache", action="store_true", help="bf16 expert cache (80 GB GPU; ~10x faster decode)")
    ap.add_argument("--fast", action="store_true", help="loopmodel TRANSIENT path (32 GB GPUs; no bf16 cache)")
    ap.add_argument("--parity", action="store_true"); ap.add_argument("--check_cache", action="store_true"); ap.add_argument("--out", default="")
    a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
    if a.fast:
        import loopmodel; loopmodel.TRANSIENT["on"] = True
    model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path)
    meta = load_trained(model, a.ckpt) if a.ckpt else {}
    if a.check_cache:  # logits: packed on-the-fly dequant vs bf16 cache (loop path) vs bf16 cache (grouped GEMM path)
        import loopmodel
        texts = ["The capital of France is a city that", "def fib(n):\n    if n < 2:\n        return", "Q: 17*23 = ? A: Let's"]
        xs = [tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda() for t in texts]
        model.config.loop_num_passes = 3; model.model.config.loop_num_passes = 3
        with torch.no_grad():
            ref = [model(input_ids=x, use_cache=False).logits.float() for x in xs]
            for t, x, r in zip(texts, xs, ref):  # noise floor: same exact path, row 0 of a batch of 3 (other GEMM shapes)
                l = model(input_ids=x.repeat(3, 1), use_cache=False).logits.float()[:1]
                print(f"check_cache noise-floor(batch3) {t[:16]!r}: max|dlogit| {(l - r).abs().max().item():.4f} "
                      f"top1-agree {(l.argmax(-1) == r.argmax(-1)).float().mean().item():.3f}", flush=True)
            materialize_experts(model)
            for g in (False, True):
                loopmodel.GROUPED["on"] = g
                for t, x, r in zip(texts, xs, ref):
                    l = model(input_ids=x, use_cache=False).logits.float()
                    print(f"check_cache grouped={g} {t[:16]!r}: max|dlogit| {(l - r).abs().max().item():.4f} "
                          f"top1-agree {(l.argmax(-1) == r.argmax(-1)).float().mean().item():.3f}", flush=True)
        return
    if a.expert_cache: materialize_experts(model)
    ids = special_ids(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else ids["end"]

    def set_K(K):
        model.config.loop_num_passes = K; model.model.config.loop_num_passes = K

    if a.parity:
        R = LoopRunner(model, ckpt=False)
        texts = ["The capital of France is", "def fib(n):\n    return", "Q: 17*23 = ? A:"]
        for t in texts:
            t_ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            for K in range(1, 7):
                set_K(K)
                with torch.no_grad():
                    ln = model(input_ids=t_ids, use_cache=False).logits.float()
                    lr = R.forward(t_ids, K, readout={K})[K].float()
                d = (ln - lr).abs().max().item(); agree = (ln.argmax(-1) == lr.argmax(-1)).float().mean().item()
                print(f"parity {t[:20]!r:24s} K={K} max|dlogit|={d:.4f} top1-agree={agree:.3f}", flush=True)
        # cached generation (incl. left padding) vs a full-recompute greedy rollout with LoopRunner, 24 tokens
        q = tok.apply_chat_template([{"role": "user", "content": "What is 17*23? Think briefly."}], tokenize=False,
                                    add_generation_prompt=True, reasoning_effort="low")
        p_ids = tok(q, add_special_tokens=False).input_ids
        short = tok(tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True,
                                            reasoning_effort="low"), add_special_tokens=False).input_ids
        for K in (3, 4, 6):
            set_K(K)
            ref = list(p_ids)
            with torch.no_grad():
                for _ in range(24):
                    lg = R.forward(torch.tensor([ref]).cuda(), K, readout={K})[K]
                    ref.append(int(lg[0, -1].argmax()))
            ref = ref[len(p_ids):]
            g1 = generate(model, [p_ids], [0], 1, 24, pad, ids)[0]
            g2 = generate(model, [p_ids, short], [0, 1], 2, 24, pad, ids)[0]  # batched with a shorter (left-padded) row
            raw = lambda gg: gg[0]
            n1 = sum(a == b for a, b in zip(raw(g1), ref)); n2 = sum(a == b for a, b in zip(raw(g2), ref))
            print(f"parity_gen K={K}: cached unpadded match {n1}/{min(len(raw(g1)), 24)}, "
                  f"cached in padded batch match {n2}/{min(len(raw(g2)), 24)} (stops early if the row finished)", flush=True)
        return

    items = gsm8k_items(a.n) if a.task == "gsm8k" else math500_items(a.n)
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["q"] + INSTR[a.task]}], tokenize=False,
                                       add_generation_prompt=True, reasoning_effort=a.effort) for it in items]
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    order = sorted(range(len(items)), key=lambda i: len(enc[i]))
    res = {"repo": a.repo, "ckpt": a.ckpt, "train_config": meta, "task": a.task, "n": len(items), "effort": a.effort,
           "max_new": a.max_new, "by_K": {}, "samples": {}}
    for K in [int(k) for k in a.Ks.split(",")]:
        set_K(K); t0 = time.time()
        gens = generate(model, enc, order, a.bs, a.max_new, pad, ids, log=f"  K={K}", t0=t0)
        out_text, ntok, done, rep = [], [], [], []
        for gen, d, span in gens:
            ntok.append(len(gen)); done.append(d); rep.append(repeated(gen))
            # answer = the model's text block (partial if unfinished); thinking is never scored
            out_text.append(tok.decode(gen[span[0]:span[1]], skip_special_tokens=False) if span else "")
        corr = [score(a.task, out_text[i], items[i]["gold"]) for i in range(len(items))]
        r = dict(acc=sum(corr) / len(corr), completion=sum(done) / len(done), repetition=sum(rep) / len(rep),
                 mean_tokens=sum(ntok) / len(ntok), secs=time.time() - t0, correct=corr, done=done, rep=rep, ntok=ntok)
        res["by_K"][K] = r; res["samples"][K] = [dict(gold=items[i]["gold"], text=out_text[i][-400:]) for i in range(min(6, len(items)))]
        print(f"{a.task} K={K}: acc {r['acc']:.3f} complete {r['completion']:.2f} rep {r['repetition']:.2f} "
              f"tokens {r['mean_tokens']:.0f} ({r['secs']:.0f}s)", flush=True)
        if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
