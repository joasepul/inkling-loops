"""Does a looped model trained with final-loop-only loss at a fixed loop count survive other loop counts? (2026-11-30)
Model: oahzxl/LoopRes-Qwen3-1.7B (arXiv 2611.31094; trained at steps=3 over core layers 7-21, CE on the last step only).
Run inside the LoopRes repo's venv with PYTHONPATH=~/code/LoopRes (transformers 5.2, their model code unchanged).

Loop count s: steps 1..s use per-step parameters (loop/content keys of every core sub-layer, block and update keys).
The checkpoint has them for steps 0-2 only. For s > 3 two rules for the extra steps t >= 3:
  clamp: reuse step 2's parameters ("keep iterating the last trained step")
  cycle: reuse step t mod 3's parameters
The coda's KV-cache layer index is moved past the last step (as the model's __init__ does for config.steps).
Measures at each s:
  reply_nll  mean NLL of reply tokens on 48 of their SFT conversations (Qwen3-8B subset; training distribution),
             first 2048 tokens of each conversation
  wiki_ppl   WikiText-103 test, 24 chunks x 1024 tokens
  gsm8k      CoT GSM8K test (first n), their chat template (thinking on), greedy, max_new tokens; answer = last
             \\boxed{} after </think> else the last number. Only for --gen_steps.
usage: loopres_depth.py --out results/loopres_depth.json [--steps 1,2,3,4,5,6,8] [--gen_steps 2,3,4,5,6] [--n 64]
"""
import argparse, json, re, time
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM
import loopres  # noqa: F401  (registers the model type)
from loopres.data import load_tokenizer, chat_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="oahzxl/LoopRes-Qwen3-1.7B")
ap.add_argument("--steps", default="1,2,3,4,5,6,8"); ap.add_argument("--modes", default="clamp,cycle")
ap.add_argument("--gen_steps", default="2,3,4,5,6"); ap.add_argument("--gen_mode", default="clamp")
ap.add_argument("--n", type=int, default=64); ap.add_argument("--max_new", type=int, default=4096)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--out", required=True)
ap.add_argument("--mem_frac", type=float, default=0, help="cap this process's share of VRAM to avoid VRAM-full driver errors")
a = ap.parse_args()
if a.mem_frac: torch.cuda.set_per_process_memory_fraction(a.mem_frac)

tok = load_tokenizer(a.repo)
model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.bfloat16).cuda().eval()
M = model.model; first, last = M.config.loop_layers; T0 = M.config.steps  # trained steps (3)
CORE = ("attn_loop_key", "mlp_loop_key", "attn_content_key", "mlp_content_key")
orig = {"core": {i: {n: list(getattr(M.layers[i], n)) for n in CORE} for i in range(first, last)},
        "block": [M.block_keys[t] for t in range(T0)], "update": [M.update_keys[t] for t in range(T0)]}


def set_steps(s, mode):
    src = [t if t < T0 else (T0 - 1 if mode == "clamp" else t % T0) for t in range(s)]
    for i in range(first, last):
        for n in CORE:
            setattr(M.layers[i], n, nn.ParameterList([orig["core"][i][n][t] for t in src]))
    M.block_keys = nn.ModuleList([orig["block"][t] for t in src])
    M.update_keys = nn.ModuleList([orig["update"][t] for t in src])
    M.config.steps = s; model.config.steps = s
    for i in range(last, len(M.layers)):
        M.layers[i].self_attn.layer_idx = i + (s - 1) * (last - first)


# ---- data ----
sft = load_dataset("oahzxl/LoopRes-Qwen3-SFT", "Qwen3-8B", split="train", streaming=True)
convs = []
for r in sft:
    if len(convs) >= 48: break
    if r.get("mode") and "think" not in str(r["mode"]).lower() and False: continue
    p = chat_prompt(tok, [{"role": "user", "content": r["question"]}])
    full = tok.apply_chat_template([{"role": "user", "content": r["question"]}, {"role": "assistant", "content": r["generation"]}], tokenize=False)
    pi = tok(p, add_special_tokens=False).input_ids; fi = tok(full, add_special_tokens=False).input_ids[:2048]
    if len(fi) > len(pi) + 64: convs.append((fi, len(pi)))
wt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
wids = tok(wt[:400000], add_special_tokens=False).input_ids
wchunks = [wids[i * 1024:(i + 1) * 1024] for i in range(24)]
gsm = list(load_dataset("openai/gsm8k", "main", split="test").select(range(a.n)))


@torch.no_grad()
def nll(seqs):  # seqs: [(ids, start)] -> mean NLL over positions >= start
    tot, cnt = 0.0, 0
    for ids, st in seqs:
        x = torch.tensor([ids], device="cuda")
        lg = model(input_ids=x, use_cache=False).logits[0, :-1].float()
        l = F.cross_entropy(lg[st - 1:], x[0, st:], reduction="sum")
        tot += l.item(); cnt += len(ids) - st
    return tot / cnt


def answer(text):
    t = text.split("</think>")[-1]
    b = re.findall(r"\\boxed\{([^{}]*)\}", t)
    s = b[-1] if b else (re.findall(r"-?\d[\d,]*\.?\d*", t) or [""])[-1]
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try: return float(s)
    except ValueError: return None


@torch.no_grad()
def gsm8k(s):
    prompts = [chat_prompt(tok, [{"role": "user", "content": r["question"] + "\nPut the final answer in \\boxed{}."}]) for r in gsm]
    gold = [float(r["answer"].split("####")[-1].strip().replace(",", "")) for r in gsm]
    tok.padding_side = "left"; part = f"{a.out}.partial_s{s}"  # resume after a crash: finished batches are kept
    try: outs = json.load(open(part))
    except FileNotFoundError: outs = []
    for b in range(len(outs), len(prompts), a.bs):
        enc = tok(prompts[b:b + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        g = model.generate(**enc, do_sample=False, max_new_tokens=a.max_new)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
        json.dump(outs, open(part, "w")); print(f"  batch {b}: {len(outs)}/{len(prompts)} done", flush=True)
        torch.cuda.empty_cache()
    preds = [answer(o) for o in outs]
    acc = sum(p is not None and abs(p - g) < 1e-6 for p, g in zip(preds, gold)) / len(gold)
    done = sum("</think>" in o for o in outs) / len(outs)
    toks = sum(len(tok(o, add_special_tokens=False).input_ids) for o in outs) / len(outs)
    return {"acc": acc, "think_closed": done, "mean_tokens": toks, "samples": outs[:4]}


res = {"repo": a.repo, "trained_steps": T0, "nll": {}, "gsm8k": {}}
for mode in (a.modes.split(",") if a.steps else []):
    for s in map(int, a.steps.split(",")):
        if s <= T0 and mode != a.modes.split(",")[0]: continue  # identical for s <= 3
        set_steps(s, mode); t0 = time.time()
        r = {"reply_nll": nll(convs), "wiki_ppl": float(torch.tensor(nll([(c, 1) for c in wchunks])).exp())}
        res["nll"][f"{mode}_{s}"] = r
        print(f"{mode:5s} steps={s}: reply_nll {r['reply_nll']:.4f}  wiki_ppl {r['wiki_ppl']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
for s in (map(int, a.gen_steps.split(",")) if a.gen_steps else []):
    set_steps(s, a.gen_mode); t0 = time.time(); r = gsm8k(s); res["gsm8k"][f"{a.gen_mode}_{s}"] = r
    print(f"gsm8k {a.gen_mode} steps={s}: acc {r['acc']:.3f} think_closed {r['think_closed']:.2f} tokens {r['mean_tokens']:.0f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
