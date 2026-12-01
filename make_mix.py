"""Build the broad training/eval data mix (v1) once, tokenised with the Inkling tokenizer, so every run trains on
byte-identical data. Output: data/mix_v1.pt = {"train": LongTensor (N, seqlen), "train_src": list[str] (row source),
"eval": {src: LongTensor (n_eval, seqlen)}, "meta": {...}}.

Sources (all public, ungated; pods have no HF token):
  fineweb : HuggingFaceFW/fineweb-edu sample-10BT (streamed; general educational web text)
  code    : codeparrot/codeparrot-clean-valid (Python source files)
  math    : --math gsm8k (v1): openai/gsm8k main (chat format: question -> worked solution; "<<a*b=c>>" calculator tags
            stripped, "#### n" rendered as "The answer is n."); --math hendrycks (v2): EleutherAI/hendrycks_math
            (problem -> solution, chat format), so GSM8K stays a clean benchmark
  chat    : HuggingFaceH4/ultrachat_200k (multi-turn conversations, Inkling chat template, reasoning_effort="none")
Raw-text documents are joined with "\n\n"; chat-formatted examples already end with the template's end token. Each
source is packed into fixed `seqlen` chunks. Eval rows come from disjoint data: later stream positions (fineweb),
the last files (code), gsm8k test split, ultrachat test_sft split.
Default mix: 40% fineweb, 15% code, 20% math, 25% chat of N_TRAIN rows (row order shuffled with seed 0).
"""
import argparse, json, os, random, re, torch
from datasets import load_dataset
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--n_train", type=int, default=1500); ap.add_argument("--n_eval", type=int, default=4)
ap.add_argument("--seqlen", type=int, default=1024); ap.add_argument("--out", default="data/mix_v1.pt")
ap.add_argument("--math", choices=["gsm8k", "hendrycks"], default="gsm8k",
                help="math source: gsm8k (v1) or EleutherAI/hendrycks_math (v2 mix: keeps GSM8K out of training so it is a clean eval)")
a = ap.parse_args()
FRAC = {"fineweb": 0.40, "code": 0.15, "math": 0.20, "chat": 0.25}
path = snapshot_download("thinkingmachines/Inkling-2-Mini", allow_patterns=["*.json", "tiktoken/*", "*.jinja"])
tok = AutoTokenizer.from_pretrained(path)
L = a.seqlen


def pack(texts, n_rows):
    """Concatenate tokenised texts and cut into n_rows chunks of L tokens (stops early once enough tokens)."""
    buf, rows = [], []
    for t in texts:
        buf += tok(t, add_special_tokens=False).input_ids
        while len(buf) >= L and len(rows) < n_rows:
            rows.append(torch.tensor(buf[:L])); buf = buf[L:]
        if len(rows) >= n_rows:
            break
    assert len(rows) == n_rows, f"only {len(rows)} rows"
    return torch.stack(rows)


def chat(msgs):
    return tok.apply_chat_template(msgs, tokenize=False, reasoning_effort="none")


def gsm(ex):
    sol = re.sub(r"<<[^>]*>>", "", ex["answer"])
    sol = re.sub(r"####\s*(.+)$", r"The answer is \1.", sol.strip())
    return chat([{"role": "user", "content": ex["question"]}, {"role": "assistant", "content": sol}])


n = {s: round(f * a.n_train) for s, f in FRAC.items()}
n["fineweb"] += a.n_train - sum(n.values())
train, evals = {}, {}

fw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
fw_texts = (ex["text"] + "\n\n" for ex in fw)
train["fineweb"] = pack(fw_texts, n["fineweb"])
evals["fineweb"] = pack(fw_texts, a.n_eval)           # same generator: continues after the training documents

cp = load_dataset("codeparrot/codeparrot-clean-valid", split="train")
code = [ex["content"] + "\n\n" for ex in cp.select(range(20000))]
train["code"] = pack(code[:15000], n["code"])
evals["code"] = pack(code[15000:], a.n_eval)

if a.math == "gsm8k":
    g_tr = load_dataset("openai/gsm8k", "main", split="train"); g_te = load_dataset("openai/gsm8k", "main", split="test")
    train["math"] = pack((gsm(ex) for ex in g_tr), n["math"])
    evals["math"] = pack((gsm(ex) for ex in g_te), a.n_eval)
else:  # competition math (problem -> worked solution), all 7 subjects interleaved by a fixed shuffle
    from datasets import concatenate_datasets
    subs = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra', 'number_theory', 'prealgebra', 'precalculus']
    hm = lambda ex: chat([{"role": "user", "content": ex["problem"]}, {"role": "assistant", "content": ex["solution"]}])
    h_tr = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split="train") for c in subs]).shuffle(seed=0)
    h_te = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split="test") for c in subs]).shuffle(seed=0)
    train["math"] = pack((hm(ex) for ex in h_tr), n["math"])
    evals["math"] = pack((hm(ex) for ex in h_te), a.n_eval)

u_tr = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft"); u_te = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
train["chat"] = pack((chat(ex["messages"]) for ex in u_tr), n["chat"])
evals["chat"] = pack((chat(ex["messages"]) for ex in u_te), a.n_eval)

rows = [(s, r) for s, t in train.items() for r in t]
random.Random(0).shuffle(rows)
out = {"train": torch.stack([r for _, r in rows]), "train_src": [s for s, _ in rows], "eval": evals,
       "meta": {"math": a.math, "frac": FRAC, "n_train": n, "n_eval": a.n_eval, "seqlen": L, "tokenizer": path}}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
torch.save(out, a.out)
print(json.dumps(out["meta"], default=str))
for s in train:
    print(s, "train", tuple(train[s].shape), "eval", tuple(evals[s].shape), "| sample:", repr(tok.decode(train[s][0][:60]))[:160])
