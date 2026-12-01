"""No-CoT arithmetic accuracy and qualitative greedy samples vs number of loop passes K."""
import argparse, json, random, re, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
ap.add_argument("--Ks", default="1,2,3,4,5,6,8,10")
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--out", default="results/gen.json")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
tm = next(m for m in model.modules() if hasattr(m, "message_input")); cfg = tm.config
rng = random.Random(0)
probs = []
for i in range(a.n):
    kind = i % 3
    if kind == 0: x, y = rng.randint(12, 99), rng.randint(12, 99); q, ans = f"{x}*{y}", x * y
    elif kind == 1: x, y, z = rng.randint(10, 99), rng.randint(10, 99), rng.randint(3, 9); q, ans = f"({x}+{y})*{z}", (x + y) * z
    else: x, y, z = rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999); q, ans = f"{x}+{y}-{z}", x + y - z
    probs.append((kind, q, ans))
def prompt(text, direct=True):
    base = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort="none")
    # force the answer channel (no thinking): open the model turn with a text content block
    return base + ("<|message_model|><|content_text|>" if direct else "")
@torch.no_grad()
def gen(texts, n, direct=True):
    enc = tok([prompt(t, direct) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    out = model.generate(**enc, max_new_tokens=n, do_sample=False)
    return [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True) for o in out]
tok.padding_side = "left"
print(repr(prompt("hi")), flush=True)
res = {"acc": {}, "acc_by_kind": {}, "samples": {}}
open_q = ["Explain in three sentences why the sky is blue.",
          "Alice is older than Bob. Bob is older than Carol. Who is the youngest? Answer in one word, then explain briefly.",
          "Write a Python function that returns the n-th Fibonacci number."]
for K in [int(k) for k in a.Ks.split(",")]:
    cfg.loop_num_passes = K
    outs = []
    for i in range(0, len(probs), 24):
        outs += gen([f"Compute {q}. Reply with only the final number, no working." for _, q, _ in probs[i:i + 24]], 12)
    ok = []
    for (kind, q, ans), o in zip(probs, outs):
        m = re.search(r"-?\d[\d,]*", o); ok.append((kind, bool(m) and int(m.group().replace(",", "")) == ans))
    res["acc"][K] = sum(c for _, c in ok) / len(ok)
    res["acc_by_kind"][K] = {k: sum(c for kk, c in ok if kk == k) / sum(1 for kk, _ in ok if kk == k) for k in range(3)}
    res["samples"][K] = gen(open_q, 160)
    res.setdefault("arith_raw", {})[K] = outs[:6]
    print(f"K={K} acc={res['acc'][K]:.3f} {res['acc_by_kind'][K]}", flush=True)
    for s in res["samples"][K]: print("   >", s[:300].replace("\n", " | "), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
