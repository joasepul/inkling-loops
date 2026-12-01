"""Parity + speed of the transient grouped-GEMM expert path (loopmodel.TRANSIENT) vs the per-expert loop (2026-11-30).
Same batch of real prompts (BBH + MuSiQue, as bench_hops), K=1..kmax readout of the last-position logits.
Reports per K: max |dlogit|, top-1 agreement, and wall time per full K=kmax forward for each path.
Reference noise floor (gen_eval --check_cache): changing only the batch composition moves logits by 0.77-3.47 max |d|
with top-1 agreement 1.0, so differences of that size are bf16 summation-order noise, not a bug.
usage: speed_check.py [--repo R] [--ckpt C] [--kmax 12] [--n 24]"""
import argparse, time, torch
from transformers import AutoTokenizer
import loopmodel
from loopmodel import load, LoopRunner, load_trained, resolve_repo
from bench import Fmt
import bench_hops

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=""); ap.add_argument("--ckpt", default="")
ap.add_argument("--kmax", type=int, default=12); ap.add_argument("--n", type=int, default=24)
a = ap.parse_args(); a.repo = resolve_repo(a.repo, a.ckpt)
model, cfg, path, _ = load(a.repo); tok = AutoTokenizer.from_pretrained(path); R = LoopRunner(model, ckpt=False)
if a.ckpt: load_trained(model, a.ckpt)
fmt = Fmt(tok)
T = bench_hops.load_tasks(["bbh_track", "musique"], 50)
prompts = [it["prompt"] for it in T["bbh_track"][::60][: a.n // 2]] + [it["prompt"] for it in T["musique"][::40][: a.n // 2]]
seqs = [fmt.prompt_ids(p) for p in prompts]; L = max(map(len, seqs))
ids = torch.full((len(seqs), L), fmt.pad, dtype=torch.long)
last = torch.tensor([len(s) - 1 for s in seqs])
for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s)
ids = ids.cuda(); print(f"batch {tuple(ids.shape)} = {ids.numel()} tokens, kmax {a.kmax}", flush=True)


@torch.no_grad()
def run(perm=False):
    """perm: same rows in reversed batch order (different GEMM row layout per expert), un-permuted after = noise floor."""
    x = ids.flip(0) if perm else ids; lp = last.flip(0) if perm else last
    fn = lambda lg: lg[torch.arange(len(seqs)), lp].float().cpu()
    torch.cuda.synchronize(); t = time.time()
    out = R.forward(x, a.kmax, readout=set(range(1, a.kmax + 1)), readout_fn=fn)
    torch.cuda.synchronize()
    if perm: out = {K: v.flip(0) for K, v in out.items()}
    return out, time.time() - t


res = {}
for name, on, comp, perm in (("loop", False, False, False), ("loop_perm", False, False, True),
                             ("chunk_eager", True, False, False), ("chunk_compiled", True, True, False)):
    loopmodel.TRANSIENT.update(on=on, compile=comp)
    run(perm)  # warm-up (and compile)
    torch.cuda.reset_peak_memory_stats()
    out, sec = run(perm); res[name] = out
    print(f"{name:15s} {sec:7.2f} s per K={a.kmax} forward   peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
print("max|dlogit| / top1-agree vs loop:      " + "   ".join(f"{n:>15s}" for n in ("loop_perm", "chunk_eager", "chunk_compiled")))
for K in range(1, a.kmax + 1):
    cells = []
    for n in ("loop_perm", "chunk_eager", "chunk_compiled"):
        d = (res["loop"][K] - res[n][K]).abs().max().item()
        ag = (res["loop"][K].argmax(-1) == res[n][K].argmax(-1)).float().mean().item()
        cells.append(f"{d:7.3f} / {ag:.3f}")
    print(f"K={K:2d}                                   " + "   ".join(f"{c:>15s}" for c in cells), flush=True)
