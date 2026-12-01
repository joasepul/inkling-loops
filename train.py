"""Post-train Inkling-2-Mini's loop-control parameters so output quality improves monotonically with the number of
passes K through the looped core (layers 6-17), instead of the period-3 cycle of the original model.

Per training step (one sequence of `seqlen` tokens):
  P ~ Uniform{pmin..pmax} passes are run; passes p in R (all 1..P, or only P with --final_only) are read out through
  the post-loop layers + LM head. With CE_p = next-token cross-entropy of pass p and KL_p = KL(teacher || pass p),
  where the teacher is the ORIGINAL model at K=3 (original loop-control params swapped in, no grad):

      loss = sum_{p in R} w_p * [alpha * CE_p + (1 - alpha) * KL_p]  +  lam * sum_{p, p+1 in R} relu(CE_{p+1} - CE_p)
      w_p  = p^(-wdecay) / sum_q q^(-wdecay)          (wdecay > 0 weights early passes more, ACN-style)

E8 (--arith_every N): every N-th step instead uses a batch of no-CoT arithmetic problems (arith.py, ID kinds only,
eval problems excluded) with loss = sum_p w_p * CE_p(answer tokens) + hinge (no teacher term). With --eval_arith,
every eval also reports teacher-forced exact-match accuracy vs K on ID and harder OOD arithmetic.

Trainable: message gates (q/k/v/mlp per loop layer: down_proj, forget_gate_proj, message_gate_proj) and the
message-reading queries (message_input.query); optionally the loop layers' block-attention-residual queries
(--train_queries) and a zero-initialised pass/progress embedding (--pass_emb, experiment E7). Everything else frozen.

v2 options (2026-11-29; defaults reproduce v1 runs exactly):
  --lora_rank / --adapter_dim : LoRA on loop-layer attention projections and a parallel bottleneck MLP per loop layer
                                (loopmodel.add_adapters; zero-effect init; turned off inside Teacher()). --freeze_control
                                trains only these.
  --data mix                  : text steps use make_mix.py rows (fineweb/code/math/chat); evals add held-out ppl per source.
  --tbptt N                   : gradients only through the last N passes; readout restricted to those passes.
  --p_dist loguniform         : P = round(exp(U(log pmin, log pmax+.5))) clipped to [pmin, pmax].
  --step_every N              : steps with (step-1) % N == 0 (and not arithmetic) use binding-chain batches (steps.py),
                                answer-token CE; with --step_align, P = n + U{0..step_extra} and passes p >= n are supervised.
  --alpha 1                   : the teacher forward is skipped entirely (its KL term has weight 0 anyway).
  Distillation into fewer passes = --pmin S --pmax S --final_only with the K=3 teacher (e.g. S=1: one pass).

v3 options (2026-11-29; defaults reproduce v2 runs exactly):
  --step_hpp H                : binding-chain alignment at H hops per pass: n hops get m = ceil(n/H) (+0..step_extra)
                                passes and passes p >= m are supervised (H=1 = v2 behaviour).
  --step_eval_ns              : hop counts of the binding-chain eval set (default = v2 set 1,2,3,4,6,8,12,16).
  --nat_every N               : steps with (step-2) % N == 0 (and not arithmetic / binding chain) use a natural.py batch
                                (ProofWriter QDep<=3 / CLUTRR hops 2-4, train splits), answer-token CE, depth-aligned like
                                --step_align with H=1: n = reasoning depth, P = n + U{0..step_extra}, passes p >= n supervised.
"""
import argparse, json, math, os, random, subprocess, time
import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from transformers import AutoTokenizer
import transformers.models.inkling2_loop.modeling_inkling2_loop as M
from loopmodel import load, LoopRunner, add_adapters, ADAPT
import arith, steps
import natural

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run name; results/<run>, ckpt/<run>, HF branch <run>")
ap.add_argument("--repo", default="thinkingmachines/Inkling-2-Mini")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--pmin", type=int, default=4)
ap.add_argument("--pmax", type=int, default=8)
ap.add_argument("--alpha", type=float, default=0.5, help="weight of CE vs KL-to-teacher (1 = CE only, 0 = KL only)")
ap.add_argument("--lam", type=float, default=1.0, help="weight of the monotonicity hinge")
ap.add_argument("--wdecay", type=float, default=0.5, help="pass weights w_p ∝ p^-wdecay (0 = uniform)")
ap.add_argument("--final_only", action="store_true", help="loss only on the last pass P (no per-pass supervision)")
ap.add_argument("--pass_emb", choices=["none", "progress", "index"], default="none",
                help="E7: depth coordinate t fed to gates: progress t=p/K, index t=p/3")
ap.add_argument("--train_queries", action="store_true", help="also train loop layers' attention_input/mlp_input queries")
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--eval_kmax", type=int, default=10)
ap.add_argument("--n_eval", type=int, default=12, help="number of eval sequences (12 = probe.py set; smaller only for smoke tests)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fast_experts", action="store_true", help="loopmodel TRANSIENT path in training too (chunked compiled dequant + grouped GEMMs; 2026-11-30)")
ap.add_argument("--arith_every", type=int, default=0, help="E8: every N-th step is a no-CoT arithmetic batch (0 = never)")
ap.add_argument("--arith_bs", type=int, default=32)
ap.add_argument("--eval_arith", type=int, default=1, help="also evaluate no-CoT arithmetic exact match (ID + OOD) at each eval")
ap.add_argument("--arith_n_eval", type=int, default=100, help="eval problems per kind")
ap.add_argument("--hf_model_repo", default="", help="if set, upload checkpoints to this HF model repo, branch <run>")
# ---- v2 options (2026-11-29) ----
ap.add_argument("--data", choices=["wikitext", "mix"], default="wikitext", help="text batches: WikiText-103 or the make_mix.py mix")
ap.add_argument("--mix_path", default="data/mix_v1.pt")
ap.add_argument("--lora_rank", type=int, default=0, help="LoRA rank on loop-layer attention projections (0 = off)")
ap.add_argument("--adapter_dim", type=int, default=0, help="bottleneck MLP adapter parallel to each loop layer's MoE (0 = off)")
ap.add_argument("--lora_lr", type=float, default=2e-4, help="lr for LoRA / adapter params")
ap.add_argument("--freeze_control", action="store_true", help="do not train the loop-control params (message gates/queries)")
ap.add_argument("--tbptt", type=int, default=0, help="backprop only through the last N passes (0 = all passes)")
ap.add_argument("--p_dist", choices=["uniform", "loguniform"], default="uniform", help="distribution of P on [pmin, pmax]")
ap.add_argument("--step_every", type=int, default=0, help="every N-th step (offset 1) is a binding-chain batch (steps.py)")
ap.add_argument("--step_bs", type=int, default=12, help="binding-chain batch size (prompts up to ~260 tokens; logits are fp32 x 200k vocab)")
ap.add_argument("--step_nmin", type=int, default=1); ap.add_argument("--step_nmax", type=int, default=12)
ap.add_argument("--step_align", action="store_true", help="binding batches: P = n + U{0..step_extra}, supervise passes p >= n")
ap.add_argument("--step_extra", type=int, default=2)
ap.add_argument("--step_n_eval", type=int, default=30, help="eval problems per hop count n (0 = no binding-chain eval)")
# ---- v3 options (2026-11-29) ----
ap.add_argument("--step_hpp", type=int, default=1, help="hops per pass for binding-chain depth alignment")
ap.add_argument("--step_eval_ns", default="1,2,3,4,6,8,12,16", help="hop counts of the binding-chain eval set")
ap.add_argument("--nat_every", type=int, default=0, help="every N-th step (offset 2) is a natural.py reasoning batch (0 = never)")
ap.add_argument("--nat_bs", type=int, default=6)
# ---- v4 options (2026-11-30) ----
ap.add_argument("--trace_path", default="", help="gen_traces.py output(s), comma-separated: finished traces packed into seqlen rows")
ap.add_argument("--trace_frac", type=float, default=0.5, help="fraction of text steps that use a trace row (rest: --data rows)")
ap.add_argument("--trace_correct_only", action="store_true", help="pack only traces whose final answer was correct")
ap.add_argument("--readout_min", type=int, default=1, help="text steps: supervise only passes p >= this (v4: 3 = "
                "every pass from the released depth on must match the K=3 teacher; passes 1-2 stay free)")
ap.add_argument("--train_oproj", action="store_true", help="also train loop layers' attention output projections")
ap.add_argument("--train_router", action="store_true", help="also train loop layers' MoE router weights")
ap.add_argument("--contract", type=float, default=0.0, help="weight of the contraction penalty on text steps: "
                "mean_t ||h_P - h_{P-1}||^2 / ||h_P||^2 of the end-of-core state (needs P-1 inside the grad window)")
a = ap.parse_args()
if a.fast_experts:
    import loopmodel; loopmodel.TRANSIENT.update(on=True, train=True)

torch.manual_seed(a.seed); random.seed(a.seed)
out_dir, ck_dir = f"results/{a.run}", f"ckpt/{a.run}"
os.makedirs(out_dir, exist_ok=True); os.makedirs(ck_dir, exist_ok=True); os.makedirs("logs", exist_ok=True)
json.dump(vars(a), open(f"{out_dir}/config.json", "w"), indent=1)

model, cfg, path, missing = load(a.repo)
print("missing (non-expert) keys:", missing, flush=True)
tok = AutoTokenizer.from_pretrained(path)
R = LoopRunner(model)
LS, LE = cfg.loop_layer_index_start, cfg.loop_layer_index_end
loop_layers = model.model.layers[LS:LE]
adapter_names = add_adapters(model, a.lora_rank, a.adapter_dim) if (a.lora_rank or a.adapter_dim) else []

# ---------------- E7: pass / progress embedding ----------------
NF = 8  # sinusoid frequencies
def phi(t):
    f = torch.arange(NF, device="cuda", dtype=torch.float32)
    ang = math.pi * t * (2.0 ** f) / 4
    return torch.cat([torch.sin(ang), torch.cos(ang)])

class PassEmb(nn.Module):
    """Zero-initialised maps from phi(t) into (a) each message gate's rank-64 bottleneck and (b) the input of the
    first loop layer (the only place pass 1 can be told its depth, since pass 1 has no message/gates)."""
    def __init__(self):
        super().__init__()
        self.to_gate = nn.ModuleList([nn.Linear(2 * NF, cfg.loop_gate_rank, bias=False) for _ in range(4 * (LE - LS))])
        self.to_h = nn.Linear(2 * NF, cfg.hidden_size, bias=False)
        for m in list(self.to_gate) + [self.to_h]:
            nn.init.zeros_(m.weight)

PE = {"t": None}  # current depth coordinate; set by R.pass_hook inside every (re)computed loop-layer call
pe = None
if a.pass_emb != "none":
    pe = PassEmb().cuda()
    for gi, g in enumerate(m for l in loop_layers for m in (l.q_message_gate, l.k_message_gate, l.v_message_gate, l.mlp_message_gate)):
        g._pe_idx = gi
    def gate_fwd(self, hidden_states, message):  # = Inkling2LoopMessageGate.forward + depth term in the bottleneck
        gh = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
        gh = self.down_proj(gh.to(self.down_proj.weight.dtype)).float()
        if PE["t"] is not None:
            gh = gh + pe.to_gate[self._pe_idx](phi(PE["t"]))
        forget_gate = torch.tanh(self.forget_gate_proj(gh))
        message_gate = torch.tanh(self.message_gate_proj(gh))
        return (1 - forget_gate) * hidden_states + message_gate * message
    M.Inkling2LoopMessageGate.forward = gate_fwd
    def add_depth(mod, args, kwargs):
        if PE["t"] is None:
            return None
        h = args[0]
        return (h + pe.to_h(phi(PE["t"])).to(h.dtype),) + tuple(args[1:]), kwargs
    loop_layers[0].register_forward_pre_hook(add_depth, with_kwargs=True)
    def set_pass(p, K):
        PE["t"] = None if p is None else torch.tensor(p / K if a.pass_emb == "progress" else p / 3.0, device="cuda")
    R.pass_hook = set_pass

# ---------------- trainable parameters ----------------
def is_trainable(n):
    if "_message_gate." in n or n.endswith("message_input.query"):
        return True
    in_loop = any(n.startswith(f"model.layers.{i}.") for i in range(LS, LE))
    if a.train_queries and in_loop and (n.endswith("attention_input.query") or n.endswith("mlp_input.query")):
        return True
    if a.train_oproj and in_loop and ".self_attn.o_proj." in n and n.endswith("weight") and ".lora_" not in n:
        return True
    if a.train_router and in_loop and n.endswith(".mlp.gate.weight"):
        return True
    return False
params = dict(model.named_parameters())
train_names = [] if a.freeze_control else [n for n in params if is_trainable(n)]
orig = {n: params[n].detach().clone() for n in train_names}  # original values, in their original dtype
for n in train_names:  # fp32 master weights for trainable params (down_proj is bf16 in the checkpoint)
    params[n].data = params[n].data.float()
    params[n].requires_grad_(True)
for n in adapter_names:  # LoRA / adapters: fp32, zero-effect init (see loopmodel.add_adapters)
    params[n].requires_grad_(True)
opt_params = [params[n] for n in train_names] + (list(pe.parameters()) if pe is not None else []) + [params[n] for n in adapter_names]
n_ctrl = sum(params[n].numel() for n in train_names); n_ad = sum(params[n].numel() for n in adapter_names)
n_train = sum(p.numel() for p in opt_params)
print(f"trainable: {n_train / 1e6:.2f}M params in {len(opt_params)} tensors (loop control {n_ctrl / 1e6:.2f}M, "
      f"LoRA/adapters {n_ad / 1e6:.2f}M)", flush=True)
groups = [{"params": [params[n] for n in train_names] + (list(pe.parameters()) if pe is not None else []), "lr": a.lr},
          {"params": [params[n] for n in adapter_names], "lr": a.lora_lr}]
opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=0.0, betas=(0.9, 0.95))
warm = 20
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

class Teacher:
    """Context manager: original loop-control params, no pass embedding, LoRA/adapters off (= the released model)."""
    def __enter__(self):
        self.cur = {n: params[n].data for n in train_names}
        for n in train_names:
            params[n].data = orig[n].to(self.cur[n].dtype)
        self.hook, R.pass_hook = R.pass_hook, None
        PE["t"] = None
        ADAPT["on"] = False
    def __exit__(self, *exc):
        for n in train_names:
            params[n].data = self.cur[n]
        R.pass_hook = self.hook
        ADAPT["on"] = True

# ---------------- data ----------------
ds_te = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
mix_eval = {}
if a.data == "wikitext":
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    tr_text = "\n".join(t for t in ds_tr["text"][:200000] if t.strip())
    tr_ids = tok(tr_text, return_tensors="pt").input_ids[0]
    train_seqs = [tr_ids[i:i + a.seqlen] for i in range(0, len(tr_ids) - a.seqlen, a.seqlen)]
else:  # make_mix.py output: fixed rows (fineweb/code/math/chat), plus 4 held-out eval rows per source
    mix = torch.load(a.mix_path)
    assert mix["meta"]["seqlen"] == a.seqlen
    train_seqs = list(mix["train"])
    mix_eval = mix["eval"]
    print("mix:", mix["meta"]["n_train"], flush=True)
random.Random(a.seed).shuffle(train_seqs)
if a.trace_path:  # v4: pack self-generated traces (prompt + completion) into seqlen rows; mix with the text rows
    keep, buf = [], []
    for tp in a.trace_path.split(","):
        tr = torch.load(tp)
        print("traces:", tp, tr["meta"], flush=True)
        keep += [r for r in tr["rows"] if r["done"] and (r["correct"] or not a.trace_correct_only)]
    random.Random(a.seed + 1).shuffle(keep)  # interleave tasks / sources before packing
    for r in keep:
        buf += r["prompt"] + r["completion"]
    trows = [torch.tensor(buf[i:i + a.seqlen]) for i in range(0, len(buf) - a.seqlen + 1, a.seqlen)]
    random.Random(a.seed + 2).shuffle(trows)
    n_t = round(a.trace_frac * a.steps)
    assert len(trows) >= n_t, f"only {len(trows)} trace rows for {n_t} trace steps"
    train_seqs = trows[:n_t] + train_seqs[:a.steps - n_t]
    random.Random(a.seed + 3).shuffle(train_seqs)
    print(f"trace rows: {len(trows)} packed, {n_t} used; text rows {a.steps - n_t}", flush=True)
te_ids = tok("\n".join(t for t in ds_te["text"] if t.strip()), return_tensors="pt").input_ids[0]
test_seqs = [te_ids[i * 1024:(i + 1) * 1024] for i in range(a.n_eval)]  # identical to probe.py's eval set
print(f"train seqs: {len(train_seqs)} (need {a.steps}: text step s uses row s-1, as in v1)", flush=True)
sfmt = steps.StepFormatter(tok)
s_eval_ns = tuple(int(x) for x in a.step_eval_ns.split(","))
s_eval, s_banned = steps.make_eval(ns=s_eval_ns, n_per=a.step_n_eval) if a.step_n_eval else ({}, set())
s_rng = random.Random(a.seed + 999)
afmt = arith.ArithFormatter(tok)
a_id_eval, a_ood_eval, a_banned = arith.make_splits(n_eval=a.arith_n_eval)
a_rng = random.Random(a.seed + 777)
def arith_train_batch():
    items = []
    while len(items) < a.arith_bs:
        k = a_rng.choice(arith.ID_KINDS); q, ans = arith.gen_problem(a_rng, k)
        if q not in a_banned:  # never train on an eval problem
            items.append((k, q, ans))
    return items
assert len(train_seqs) >= a.steps, "not enough training text for one epoch without repeats"
nat = natural.NatTasks(seed=a.seed + 555) if a.nat_every else None
nfmt = natural.NatFormatter(tok)
if nat: print("natural task cells:", nat.sizes(), flush=True)

# ---------------- eval ----------------
@torch.no_grad()
def evaluate(step):
    Ks = list(range(1, a.eval_kmax + 1))
    nll = {K: [] for K in Ks}
    for x in test_seqs:
        x = x[None].cuda(); y = x[0, 1:]
        ce = lambda lg: F.cross_entropy(lg[0, :-1], y).item()
        if a.pass_emb == "progress":  # pass p's state depends on K through t = p/K: one forward per K
            for K in Ks:
                nll[K].append(R.forward(x, K, readout_fn=ce)[K])
        else:  # pass p's state does not depend on K: a single K=kmax forward with readout at every pass is exact
            out = R.forward(x, a.eval_kmax, readout=set(Ks), readout_fn=ce)
            for K in Ks:
                nll[K].append(out[K])
    res = {"step": step, "ppl": {K: math.exp(sum(v) / len(v)) for K, v in nll.items()},
           "nll": {K: sum(v) / len(v) for K, v in nll.items()}}
    if a.eval_arith:
        for name, probs in (("arith_id", a_id_eval), ("arith_ood", a_ood_eval)):
            r = arith.evaluate_arith(R, afmt, probs, kmax=a.eval_kmax, progress_emb=(a.pass_emb == "progress"))
            res[name], res[name + "_by_kind"] = r["acc"], r["by_kind"]
    if mix_eval:  # held-out ppl per mix source (4 x 1024 tokens each)
        assert a.pass_emb != "progress"
        res["ppl_src"] = {}
        for src, rows in mix_eval.items():
            nl = {K: [] for K in Ks}
            for x in rows:
                x = x[None].cuda(); y = x[0, 1:]
                out = R.forward(x, a.eval_kmax, readout=set(Ks), readout_fn=lambda lg: F.cross_entropy(lg[0, :-1], y).item())
                for K in Ks:
                    nl[K].append(out[K])
            res["ppl_src"][src] = {K: math.exp(sum(v) / len(v)) for K, v in nl.items()}
    if s_eval and a.pass_emb != "progress":  # binding chains: exact match per hop count n and K
        res["steps_acc"] = steps.evaluate_steps(R, sfmt, s_eval, a.eval_kmax)
    print("EVAL", json.dumps(res), flush=True)
    with open(f"{out_dir}/eval.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    return res

def save(step):
    sd = {n: params[n].detach().float().cpu().contiguous() for n in train_names + adapter_names}
    if pe is not None:
        sd.update({"pass_emb." + k: v.detach().cpu().contiguous() for k, v in pe.state_dict().items()})
    fn = f"{ck_dir}/step{step:05d}.safetensors"
    save_file(sd, fn, metadata={"run": a.run, "step": str(step), "config": json.dumps(vars(a))})
    if a.hf_model_repo:  # async upload so training is not blocked; log goes to logs/<run>_upload.log
        cmd = (f".venv/bin/hf repos branch create {a.hf_model_repo} {a.run} --exist-ok >/dev/null 2>&1; "
               f".venv/bin/hf upload {a.hf_model_repo} {fn} {a.run}/step{step:05d}.safetensors --revision {a.run} "
               f"--commit-message '{a.run} step {step}' && "
               f".venv/bin/hf upload {a.hf_model_repo} {out_dir} {a.run}/results --revision {a.run} --commit-message '{a.run} results step {step}'")
        subprocess.Popen(["bash", "-c", cmd + f" >> logs/{a.run}_upload.log 2>&1"])

# ---------------- train ----------------
evaluate(0)
t0 = time.time()
for step in range(1, a.steps + 1):
    if a.p_dist == "uniform":
        P = random.randint(a.pmin, a.pmax)  # (same RNG call sequence as v1 runs)
    else:  # log-uniform: short depths common, long depths still trained
        P = min(a.pmax, max(a.pmin, round(math.exp(random.uniform(math.log(a.pmin), math.log(a.pmax + 0.5))))))
    is_arith = a.arith_every > 0 and step % a.arith_every == 0
    is_step = a.step_every > 0 and not is_arith and (step - 1) % a.step_every == 0
    is_nat = a.nat_every > 0 and not is_arith and not is_step and (step - 2) % a.nat_every == 0
    n_hop = nat_task = contr_val = None
    if is_step:
        n_hop = s_rng.randint(a.step_nmin, a.step_nmax)
        if a.step_align:  # depth-aligned: n hops get m = ceil(n/hpp) (+0..extra) passes; supervised at every pass >= m
            m_min = -(-n_hop // a.step_hpp)
            P = m_min + s_rng.randint(0, a.step_extra)
    if is_nat:
        nat_items, nat_task, n_hop = nat.train_batch(a.nat_bs)
        m_min = n_hop; P = m_min + s_rng.randint(0, a.step_extra)
    if (is_step and a.step_align) or is_nat:
        readout = set(range(m_min, P + 1))
    else:
        readout = {P} if a.final_only else set(range(min(a.readout_min, P), P + 1))
    if a.tbptt:  # only passes that receive gradient can be supervised
        readout = {p for p in readout if p > P - a.tbptt}
    ws = {p: p ** -a.wdecay for p in readout}; Z = sum(ws.values())
    fwd = dict(grad_last=a.tbptt or None)
    if is_arith or is_step or is_nat:  # answer-token CE only (no teacher), same pass weights + hinge
        if is_nat:
            ids, amask, alabels = nfmt.batch(nat_items)
        else:
            items = steps.train_batch(s_rng, n_hop, a.step_bs, s_banned) if is_step else arith_train_batch()
            ids, amask, alabels = (sfmt if is_step else afmt).batch(items)
        def ce_only(logits):  # mean CE over the answer positions only (selecting them first avoids a full
            ce = F.cross_entropy(logits[:, :-1][amask], alabels[amask])  # (B, T, 200k) log-softmax: same value)
            return torch.stack([ce, torch.zeros((), device=ce.device)])
        out = R.forward(ids, P, readout=readout, readout_fn=ce_only, **fwd)
        loss = sum(ws[p] / Z * out[p][0] for p in readout)
    else:
        x = train_seqs[step - 1][None].cuda(); y = x[0, 1:]
        if a.alpha < 1:
            with torch.no_grad(), Teacher():
                tlp = F.log_softmax(R.forward(x, 3)[3][0, :-1], dim=-1)  # (T-1, V) fp32
        def ce_kl(logits):  # runs inside an activation checkpoint: only two scalars are kept per pass
            lp = F.log_softmax(logits[0, :-1], dim=-1)
            kl = (tlp.exp() * (tlp - lp)).sum(-1).mean() if a.alpha < 1 else torch.zeros((), device=lp.device)
            return torch.stack([F.nll_loss(lp, y), kl])
        R.keep_states = a.contract > 0
        out = R.forward(x, P, readout=readout, readout_fn=ce_kl, **fwd)
        R.keep_states = False
        loss = sum(ws[p] / Z * (a.alpha * out[p][0] + (1 - a.alpha) * out[p][1]) for p in readout)
        if a.contract > 0 and P >= 2:
            hP, hQ = R.states[P].float(), R.states[P - 1].float()
            contr = ((hP - hQ).pow(2).sum(-1) / hP.pow(2).sum(-1).clamp_min(1e-6)).mean()
            loss = loss + a.contract * contr; contr_val = contr.item()
        R.states = {}
    hinge = sum((F.relu(out[p + 1][0] - out[p][0]) for p in readout if p + 1 in readout), torch.zeros((), device="cuda"))
    loss = loss + a.lam * hinge
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
    opt.step(); sched.step()
    rec = {"step": step, "P": P, "arith": is_arith, "hop": n_hop, "nat": nat_task, "loss": round(loss.item(), 5), "hinge": round(hinge.item(), 5), "contract": contr_val, "grad_norm": round(gn.item(), 4),
           "lr": sched.get_last_lr()[0], "ce": {p: round(out[p][0].item(), 4) for p in sorted(readout)},
           "kl": {p: round(out[p][1].item(), 4) for p in sorted(readout)}, "sec": round(time.time() - t0, 1),
           "max_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
    with open(f"{out_dir}/train.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    if step % 10 == 0 or step <= 3:
        print(json.dumps(rec), flush=True)
    if step % a.eval_every == 0 or step == a.steps:
        evaluate(step); save(step)
open(f"{out_dir}/DONE", "w").write("ok\n")
