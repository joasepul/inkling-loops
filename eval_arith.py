"""Teacher-forced exact-match no-CoT arithmetic (arith.py ID + OOD splits) vs K for a base model or a train.py
checkpoint. usage: eval_arith.py --out results/x.json [--repo R] [--ckpt ckpt/run/stepN.safetensors]
Pass-embedding checkpoints are not supported here (their eval is inside train.py)."""
import argparse, json, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, resolve_repo
import arith
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="", help="base model; default = the repo recorded in --ckpt, else Inkling-2-Mini"); ap.add_argument("--ckpt", default="")
ap.add_argument("--kmax", type=int, default=10); ap.add_argument("--n_eval", type=int, default=100); ap.add_argument("--out", required=True)
a = ap.parse_args()
a.repo = resolve_repo(a.repo, a.ckpt)
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model)
if a.ckpt:
    sd = load_file(a.ckpt); params = dict(model.named_parameters())
    assert not any(k.startswith("pass_emb.") for k in sd), "pass-embedding checkpoint: use train.py eval"
    for n, t in sd.items():
        params[n].data = t.to(device=params[n].device, dtype=torch.float32)
fmt = arith.ArithFormatter(tok); id_eval, ood_eval, _ = arith.make_splits(n_eval=a.n_eval)
res = {"repo": a.repo, "ckpt": a.ckpt}
for name, probs in (("arith_id", id_eval), ("arith_ood", ood_eval)):
    r = arith.evaluate_arith(R, fmt, probs, kmax=a.kmax)
    res[name], res[name + "_by_kind"] = r["acc"], r["by_kind"]
    print(name, {K: round(v, 3) for K, v in r["acc"].items()}, flush=True)
    print("  by kind", {K: {k: round(x, 2) for k, x in d.items()} for K, d in r["by_kind"].items()}, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
