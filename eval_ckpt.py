"""Evaluate an original or post-trained model at K = 1..kmax passes, beyond the WikiText training domain:
  1. ppl on 12 x 1024-token FineWeb-Edu documents (different domain from WikiText training data)
  2. no-CoT arithmetic accuracy (same 120 problems and prompt as gen.py: direct-answer prefill, greedy, 12 new tokens)
  3. greedy samples for 3 open prompts
Decoding recomputes the full prefix each token (LoopRunner has no KV cache); prompts are short so this is cheap.

usage: eval_ckpt.py --out results/x.json [--ckpt ckpt/run/stepN.safetensors] [--repo ...] [--pass_emb none|index|progress]
"""
import argparse, json, math, random, re, torch, torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, resolve_repo

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="", help="base model; default = the repo recorded in --ckpt, else Inkling-2-Mini")
ap.add_argument("--ckpt", default="")
ap.add_argument("--pass_emb", default="none", choices=["none", "index", "progress"])
ap.add_argument("--kmax", type=int, default=8)
ap.add_argument("--out", required=True)
a = ap.parse_args()
a.repo = resolve_repo(a.repo, a.ckpt)

model, cfg, path, _ = load(a.repo)
tok = AutoTokenizer.from_pretrained(path)
R = LoopRunner(model)
if a.ckpt:
    sd = load_file(a.ckpt)
    params = dict(model.named_parameters())
    for n, t in sd.items():
        if n.startswith("pass_emb."):
            continue
        params[n].data = t.to(device=params[n].device, dtype=torch.float32)  # trained values are fp32 masters
    if a.pass_emb != "none":
        raise NotImplementedError("pass-embedding checkpoints: evaluate via train.py's evaluate() for now")
Ks = list(range(1, a.kmax + 1))
res = {"repo": a.repo, "ckpt": a.ckpt, "Ks": Ks}

# 1. FineWeb-Edu ppl
fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
docs = []
for ex in fw:
    ids = tok(ex["text"], return_tensors="pt").input_ids[0]
    if len(ids) >= 1024:
        docs.append(ids[:1024])
    if len(docs) == 12:
        break
nll = {K: [] for K in Ks}
with torch.no_grad():
    for x in docs:
        x = x[None].cuda(); y = x[0, 1:]
        out = R.forward(x, a.kmax, readout=set(Ks), readout_fn=lambda lg: F.cross_entropy(lg[0, :-1], y).item())
        for K in Ks:
            nll[K].append(out[K])
res["fineweb_ppl"] = {K: math.exp(sum(v) / len(v)) for K, v in nll.items()}
print("fineweb ppl", {K: round(v, 3) for K, v in res["fineweb_ppl"].items()}, flush=True)

# 2. arithmetic (identical problem generator to gen.py)
rng = random.Random(0); probs = []
for i in range(120):
    kind = i % 3
    if kind == 0: x, y = rng.randint(12, 99), rng.randint(12, 99); q, ans = f"{x}*{y}", x * y
    elif kind == 1: x, y, z = rng.randint(10, 99), rng.randint(10, 99), rng.randint(3, 9); q, ans = f"({x}+{y})*{z}", (x + y) * z
    else: x, y, z = rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999); q, ans = f"{x}+{y}-{z}", x + y - z
    probs.append((kind, q, ans))
def prompt(text):
    base = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    return base + "<|message_model|><|content_text|>"
EOS = {tok.convert_tokens_to_ids("<|end_message|>"), cfg.eos_token_id if hasattr(cfg, "eos_token_id") else -1}
@torch.no_grad()
def greedy(text, K, n):
    ids = tok(prompt(text), return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    gen = []
    for _ in range(n):
        nxt = R.forward(ids, K, readout_fn=lambda lg: lg[0, -1].argmax().item())[K]
        if nxt in EOS:
            break
        gen.append(nxt); ids = torch.cat([ids, torch.tensor([[nxt]], device="cuda")], 1)
    return tok.decode(gen)
res["arith_acc"], res["arith_by_kind"], res["arith_raw"], res["samples"] = {}, {}, {}, {}
open_q = ["Explain in three sentences why the sky is blue.",
          "Alice is older than Bob. Bob is older than Carol. Who is the youngest? Answer in one word, then explain briefly.",
          "Write a Python function that returns the n-th Fibonacci number."]
for K in Ks:
    outs = [greedy(f"Compute {q}. Reply with only the final number, no working.", K, 12) for _, q, _ in probs]
    ok = []
    for (kind, q, ans), o in zip(probs, outs):
        m = re.search(r"-?\d[\d,]*", o)
        ok.append((kind, bool(m) and int(m.group().replace(",", "")) == ans))
    res["arith_acc"][K] = sum(c for _, c in ok) / len(ok)
    res["arith_by_kind"][K] = {k: sum(c for kk, c in ok if kk == k) / sum(1 for kk, _ in ok if kk == k) for k in range(3)}
    res["arith_raw"][K] = outs
    res["samples"][K] = [greedy(q, K, 100) for q in open_q]
    print(f"K={K} arith={res['arith_acc'][K]:.3f} {res['arith_by_kind'][K]}", flush=True)
    for s in res["samples"][K]:
        print("   >", s[:200].replace("\n", " | "), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
