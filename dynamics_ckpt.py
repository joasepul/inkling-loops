"""Loop dynamics of an original or post-trained model (packed loader, so it works for train.py checkpoints):
one K=P forward, end-of-core state h_p (output of the last loop layer, LE-1) recorded at every pass p.
Reports, averaged over tokens (and sequences):
  cos_end[p][q]  cosine(h_p, h_q)                         -> cycle (off-diagonal stripes) vs fixed point (cos -> 1)
  reldelta[p]    ||h_p - h_{p-1}|| / ||h_p||  (p >= 2)    -> contraction: should shrink toward 0 at a fixed point
Two inputs: the 4 x 512-token WikiText-103 test chunks used by pairwise.py (all positions), and 50 ID arithmetic
problems (arith.py split, teacher-forced; target positions only, i.e. where the answer is being computed).
Directly comparable to pairwise.py's cos_end for the original model (same chunks, same layer, same metric).

usage: dynamics_ckpt.py --out results/dyn_x.json [--repo R] [--ckpt ckpt/run/stepN.safetensors] [--P 10]
"""
import argparse, json, torch, torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file
from transformers import AutoTokenizer
from loopmodel import load, LoopRunner, load_trained, resolve_repo
import arith

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="", help="base model; default = the repo recorded in --ckpt, else Inkling-2-Mini"); ap.add_argument("--ckpt", default="")
ap.add_argument("--P", type=int, default=10); ap.add_argument("--out", required=True)
a = ap.parse_args()
a.repo = resolve_repo(a.repo, a.ckpt)
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model)
if a.ckpt:
    load_trained(model, a.ckpt)  # handles v1 loop-control and v2+ LoRA/adapter checkpoints (2026-11-30 fix)
LE = cfg.loop_layer_index_end
ends = []  # no_grad -> no checkpoint recompute, so the hook fires exactly once per pass, in pass order
model.model.layers[LE - 1].register_forward_hook(lambda m, i, o: ends.append((o[0] if isinstance(o, tuple) else o).float()))


@torch.no_grad()
def dyn(ids, mask=None):
    """ids (B,T); mask (B,T) bool of positions to average over (None = all). Returns (cos PxP, reldelta[P-1])."""
    ends.clear()
    R.forward(ids, a.P, readout_fn=lambda lg: None)
    assert len(ends) == a.P, len(ends)
    H = torch.stack(ends)                                   # (P,B,T,D)
    m = torch.ones(H.shape[1:3], dtype=torch.bool, device=H.device) if mask is None else mask
    E = F.normalize(H, dim=-1)[:, m]                        # (P,N,D) selected positions
    C = torch.einsum("pnd,qnd->pq", E, E) / E.shape[1]
    Hs = H[:, m]
    rd = ((Hs[1:] - Hs[:-1]).norm(dim=-1) / Hs[1:].norm(dim=-1)).mean(-1)
    return C.cpu(), rd.cpu(), E.shape[1]


res = {"repo": a.repo, "ckpt": a.ckpt, "P": a.P}
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n".join(t for t in ds["text"] if t.strip()), return_tensors="pt").input_ids[0]
C = torch.zeros(a.P, a.P); rd = torch.zeros(a.P - 1); n = 4
for s in range(n):
    c, r, _ = dyn(ids[20000 + s * 512: 20000 + (s + 1) * 512][None].cuda())
    C += c / n; rd += r / n
res["wikitext"] = {"cos_end": C.tolist(), "reldelta": rd.tolist()}
fmt = arith.ArithFormatter(tok); id_eval, _, _ = arith.make_splits(n_eval=100)
probs = id_eval[::6][:50]                                   # 50 problems spread over the 3 ID kinds
x, tmask, _ = fmt.batch(probs)
pos = torch.zeros_like(x, dtype=torch.bool); pos[:, :-1] = tmask  # positions whose logits predict answer tokens
c, r, N = dyn(x, pos)
res["arith"] = {"cos_end": c.tolist(), "reldelta": r.tolist(), "n_positions": N}
for k in ("wikitext", "arith"):
    print(k, "cos(p, p-1):", [round(res[k]["cos_end"][p][p - 1], 3) for p in range(1, a.P)])
    print(k, "cos(p, P):  ", [round(res[k]["cos_end"][p][a.P - 1], 3) for p in range(a.P)])
    print(k, "reldelta:   ", [round(v, 3) for v in res[k]["reldelta"]], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
