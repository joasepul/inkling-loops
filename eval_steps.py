"""P0: does depth help? Binding-chain (steps.py) exact match over a grid of hop counts n x passes K, for a base model
or any train.py checkpoint (v1 loop-control or v2 LoRA/adapter checkpoints, via loopmodel.load_trained).
One K=kmax forward per batch with readout at every pass (exact: pass p does not depend on K).

usage: eval_steps.py --out results/steps_x.json [--repo R] [--ckpt ckpt/run/stepN.safetensors] [--kmax 16] [--n_per 50]
"""
import argparse, json
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, load_trained, resolve_repo
import steps

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="", help="base model; default = the repo recorded in --ckpt, else Inkling-2-Mini"); ap.add_argument("--ckpt", default="")
ap.add_argument("--kmax", type=int, default=16); ap.add_argument("--n_per", type=int, default=50)
ap.add_argument("--out", required=True)
ap.add_argument("--ns", default="1,2,3,4,6,8,12,16", help="comma-separated hop counts (default = train.py eval set)")
a = ap.parse_args()
a.repo = resolve_repo(a.repo, a.ckpt)
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model)
meta = load_trained(model, a.ckpt) if a.ckpt else {}
ns = tuple(int(x) for x in a.ns.split(","))
ev, _ = steps.make_eval(ns=ns, n_per=a.n_per)  # default ns/seed = train.py's eval problems (the RNG stream depends on ns)
acc = steps.evaluate_steps(R, steps.StepFormatter(tok), ev, a.kmax)
for n, d in acc.items():
    print(f"n={n:2d}", " ".join(f"{d[K]:.2f}" for K in sorted(d)), flush=True)
json.dump({"repo": a.repo, "ckpt": a.ckpt, "train_config": meta, "kmax": a.kmax, "n_per": a.n_per, "ns": list(ns), "steps_acc": acc},
          open(a.out, "w"), indent=1)
