"""Probe what happens inside Inkling-2-Mini when the looped core (layers 6-17) runs K != 3 passes.
Per-K (separate full forwards): NLL, KL to K=3, top-1 agreement with K=3.
Per-pass (from the K=KMAX forward; pass p's states don't depend on K): end-of-pass hidden RMS,
cosine / relative change vs previous pass, message-gate values, expert-routing overlap, message attention."""
import argparse, json, math, collections, torch, torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer
import transformers.models.inkling2_loop.modeling_inkling2_loop as M
from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
ap.add_argument("--kmax", type=int, default=10)
ap.add_argument("--nseq", type=int, default=12)
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--out", default="results/probe.json")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
model.eval()
tm = next(m for m in model.modules() if hasattr(m, "message_input"))
cfg = tm.config
LS, LE = cfg.loop_layer_index_start, cfg.loop_layer_index_end
print("loop", LS, LE, cfg.loop_num_passes, flush=True)

# ---------------- instrumentation ----------------
S = {"on": False, "pass": 0}
rec = collections.defaultdict(list)  # key -> list of (pass, value)

def pre_loop_first(mod, args):  # called at start of every pass through the core
    S["pass"] += 1
tm.layers[LS].register_forward_pre_hook(pre_loop_first)
def pre_model(mod, args, kwargs):
    S["pass"] = 0
tm.register_forward_pre_hook(pre_model, with_kwargs=True)

def rms(x): return x.float().pow(2).mean(-1).sqrt()

end_states = {}
def layer_hook(idx):
    def h(mod, args, out):
        if not S["on"]: return
        o = out[0] if isinstance(out, tuple) else out
        p = S["pass"] if LS <= idx < LE else 0
        rec[f"rms_L{idx}"].append((p, rms(o).mean().item()))
        if idx == LE - 1:
            end_states[p] = o.detach().float()[0]
    return h
for i, l in enumerate(tm.layers): l.register_forward_hook(layer_hook(i))

orig_gate = M.Inkling2LoopMessageGate.forward
def gate_fwd(self, hidden_states, message):
    out = orig_gate(self, hidden_states, message)
    if S["on"]:
        g = torch.cat([self.norm(hidden_states), self.norm(message)], -1)
        g = self.down_proj(g.to(self.down_proj.weight.dtype)).float()
        f = torch.tanh(self.forget_gate_proj(g)); m = torch.tanh(self.message_gate_proj(g))
        keep = ((1 - f) * hidden_states.float()); msg = m * message.float()
        p = S["pass"]
        rec["forget_mean"].append((p, f.mean().item()))
        rec["msggate_absmean"].append((p, m.abs().mean().item()))
        rec["msg_over_keep"].append((p, (msg.norm(dim=-1) / keep.norm(dim=-1).clamp_min(1e-6)).mean().item()))
        rec["message_rms"].append((p, rms(message).mean().item()))
        rec["gate_out_rms"].append((p, rms(out).mean().item()))
    return out
M.Inkling2LoopMessageGate.forward = gate_fwd

orig_mi = M.Inkling2LoopMessageAttentionResidual.forward
def mi_fwd(self, block_states, partial_block_states, loop_layer_idx):
    out = orig_mi(self, block_states, partial_block_states, loop_layer_idx)
    if S["on"]:
        st = self.norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], -2).float())
        q = self.query[loop_layer_idx].float()  # (4, H)
        w = torch.softmax(torch.einsum("bthd,qd->btqh", st, q) * st.shape[-1] ** -0.5, -1)
        rec["msg_attn_w"].append((S["pass"], w.mean((0, 1, 2)).tolist()))
    return out
M.Inkling2LoopMessageAttentionResidual.forward = mi_fwd

routes = {}
def router_hook(idx):
    def h(mod, args, out):
        if not S["on"]: return
        routes[(idx, S["pass"] if LS <= idx < LE else 0)] = out[2].detach()
    return h
for i, l in enumerate(tm.layers):
    if LS <= i < LE: l.mlp.gate.register_forward_hook(router_hook(i))

# ---------------- data ----------------
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
text = "\n".join(t for t in ds["text"] if t.strip())
ids = tok(text, return_tensors="pt").input_ids[0]
seqs = [ids[i * a.seqlen:(i + 1) * a.seqlen] for i in range(a.nseq)]

@torch.no_grad()
def run(x, K):
    cfg.loop_num_passes = K
    return model(input_ids=x[None].cuda(), use_cache=False).logits[0].float()

Ks = list(range(1, a.kmax + 1))
nll = {K: [] for K in Ks}; kl = {K: [] for K in Ks}; agree = {K: [] for K in Ks}
per_pass = collections.defaultdict(lambda: collections.defaultdict(list))
for si, x in enumerate(seqs):
    ref = F.log_softmax(run(x, 3), -1)
    tgt = x[1:].cuda()
    for K in Ks:
        S["on"] = (K == a.kmax); rec.clear(); end_states.clear(); routes.clear()
        lp = F.log_softmax(run(x, K), -1); S["on"] = False
        nll[K].append(F.nll_loss(lp[:-1], tgt).item())
        kl[K].append((ref.exp() * (ref - lp)).sum(-1).mean().item())
        agree[K].append((lp.argmax(-1) == ref.argmax(-1)).float().mean().item())
    # per-pass stats from the K=kmax run
    for k, v in rec.items():
        if k == "msg_attn_w":
            agg = collections.defaultdict(list)
            for p, w in v: agg[p].append(w)
            for p, ws in agg.items(): per_pass[k][p].append([sum(c) / len(c) for c in zip(*ws)])
        else:
            agg = collections.defaultdict(list)
            for p, val in v: agg[p].append(val)
            for p, vals in agg.items(): per_pass[k][p].append(sum(vals) / len(vals))
    for p in range(2, a.kmax + 1):
        h0, h1 = end_states[p - 1], end_states[p]
        per_pass["cos_prev"][p].append(F.cosine_similarity(h0, h1, dim=-1).mean().item())
        per_pass["reldelta_prev"][p].append(((h1 - h0).norm(dim=-1) / h0.norm(dim=-1)).mean().item())
        h3 = end_states[3]
        per_pass["cos_to_p3"][p].append(F.cosine_similarity(h3, h1, dim=-1).mean().item())
        jac = []
        for i in range(LS, LE):
            r0, r1 = routes[(i, p - 1)], routes[(i, p)]
            inter = (r0.unsqueeze(-1) == r1.unsqueeze(-2)).any(-1).sum(-1).float()
            jac.append((inter / (2 * r0.shape[-1] - inter)).mean().item())
        per_pass["route_jaccard_prev"][p].append(sum(jac) / len(jac))
        per_pass["route_jaccard_prev_bylayer"][p].append(jac)
    for p in range(1, a.kmax + 1):
        per_pass["end_rms"][p].append(rms(end_states[p]).mean().item())
    print(f"seq {si}: " + " ".join(f"K{K}={nll[K][-1]:.3f}" for K in Ks), flush=True)

def mean(v):
    if isinstance(v[0], list): return [sum(c) / len(c) for c in zip(*v)]
    return sum(v) / len(v)
out = {
    "model": a.model, "Ks": Ks,
    "nll": {K: mean(v) for K, v in nll.items()}, "ppl": {K: math.exp(mean(v)) for K, v in nll.items()},
    "kl_to_K3": {K: mean(v) for K, v in kl.items()}, "top1_agree_K3": {K: mean(v) for K, v in agree.items()},
    "per_pass": {k: {p: mean(v) for p, v in d.items()} for k, d in per_pass.items()},
    "per_layer_rms": {k: {p: v for p, v in collections.defaultdict(list).items()} for k in []},
}
import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: out[k] for k in ["ppl", "kl_to_K3", "top1_agree_K3"]}, indent=1))
for k, d in out["per_pass"].items():
    if "bylayer" in k or k == "msg_attn_w": continue
    print(k, {p: round(v, 4) for p, v in sorted(d.items())})
print("msg_attn_w", out["per_pass"].get("msg_attn_w"))
