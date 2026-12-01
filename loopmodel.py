"""Text-only Inkling-2-Mini with packed (NVFP4 / MXFP8) experts dequantized on the fly, so the whole model fits on a
32 GB GPU, plus a multi-pass forward that can read out logits after every pass through the looped core."""
import contextlib, json, os, re, glob
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from huggingface_hub import snapshot_download
from transformers import AutoConfig
import transformers.models.inkling2_loop.modeling_inkling2_loop as M

E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
_byte = torch.arange(256)
BYTE2VAL = torch.stack((E2M1[_byte & 0xF], E2M1[_byte >> 4]), -1)  # (256, 2): low nibble first


GROUPED = {"on": True}  # use grouped GEMMs when experts are materialized (gen_eval --check_cache compares both paths)
TRANSIENT = {"on": False, "train": False, "chunk": 16, "compile": True}
# TRANSIENT: no bf16 cache needed. Experts are dequantized `chunk` at a time (vectorized, optionally torch.compile'd
# into one fused kernel) and run as grouped GEMMs per chunk, replacing the 128-iteration per-expert loop. Opt-in;
# speed_check.py checks parity/timing. "train" also allows it under autograd (frozen experts; grads flow to x and the
# router weights through torch._grouped_mm).


def _deq_chunk_eager(w, s, factor, lut, nvfp4: bool, dtype: torch.dtype):
    """w (n, rows, packed) uint8 / fp8, s (n, rows, groups) scales, factor (n,) or None -> (n, rows, in) dtype.
    Same per-element math as PackedExperts._deq (float32 product, then one cast)."""
    s = s.float()
    if nvfp4:
        v = lut[w.long()].view(*s.shape, 16) * s[..., None]
        v = v * factor.view(-1, *([1] * (v.dim() - 1)))
    else:
        v = w.float().view(*s.shape, 32) * torch.exp2(s - 127)[..., None]
    return v.reshape(w.shape[0], w.shape[1], -1).to(dtype)


_DEQ = {"fn": None}
ACTQ = {"on": False}
# ACTQ (2026-12-01): fake-quantize the inputs of both expert GEMMs as hf_quant_config.json requires, so the TRANSIENT
# path emulates W4A4 / W8A8 instead of W4A16. NVFP4 (layers 0-19): per-token amax global scale, block 16, e4m3 block
# scales, E2M1 nearest rounding, and per block the "fouroversix_mae" rule (map the block max to 6 or to 4, whichever
# gives the lower mean absolute error). MXFP8 (layers 20-23): block 32, power-of-two (ue8m0) scale, e4m3 nearest.
_FP4 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))


def _round_fp4(y):  # y already scaled into [-6, 6]
    g = _FP4.to(y.device); a = y.abs().clamp(max=6.0)
    mid = (g[1:] + g[:-1]) / 2
    return torch.sign(y) * g[torch.bucketize(a, mid)]


def fq_nvfp4(x):
    sh = x.shape; xf = x.float().reshape(-1, sh[-1] // 16, 16)
    gscale = (xf.abs().amax(dim=(-1, -2), keepdim=True) / (6.0 * 448.0)).clamp(min=1e-12)
    bmax = xf.abs().amax(-1, keepdim=True)
    best, berr = None, None
    for t in (6.0, 4.0):
        sd = (bmax / t / gscale).clamp(max=448.0).to(torch.float8_e4m3fn).float() * gscale
        q = _round_fp4(xf / sd.clamp(min=1e-30)) * sd
        err = (q - xf).abs().mean(-1, keepdim=True)
        if best is None: best, berr = q, err
        else: m = err < berr; best = torch.where(m, q, best); berr = torch.where(m, err, berr)
    return best.reshape(sh).to(x.dtype)


def fq_mxfp8(x):
    sh = x.shape; xf = x.float().reshape(-1, sh[-1] // 32, 32)
    bmax = xf.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    sc = torch.exp2(torch.ceil(torch.log2(bmax / 448.0)))
    q = (xf / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
    return q.reshape(sh).to(x.dtype)


def deq_chunk(*args):
    if not TRANSIENT["compile"]:
        return _deq_chunk_eager(*args)
    if _DEQ["fn"] is None:
        _DEQ["fn"] = torch.compile(_deq_chunk_eager, dynamic=False)
    return _DEQ["fn"](*args)


class PackedExperts(nn.Module):
    """Drop-in for Inkling2LoopExperts; weights stay packed, each hit expert is dequantized when used."""

    def __init__(self, act_fn, gu, dn):
        super().__init__()
        self.act_fn = act_fn
        for name, d in (("gu", gu), ("dn", dn)):
            for k, v in d.items():
                self.register_buffer(f"{name}_{k}", v, persistent=False)
        self.nvfp4 = "factor" in gu
        self.num_experts = gu["w"].shape[0]
        self.register_buffer("lut", BYTE2VAL.clone(), persistent=False)

    def _deq(self, name, e, dtype):
        w, s = getattr(self, f"{name}_w")[e], getattr(self, f"{name}_s")[e].float()
        if self.nvfp4:
            v = self.lut[w.long()].view(*s.shape, 16) * s[..., None]
            v = v * getattr(self, f"{name}_factor")[e]
        else:
            v = w.float().view(*s.shape, 32) * torch.exp2(s - 127)[..., None]
        return v.reshape(w.shape[0], -1).to(dtype)

    def materialize(self, dtype=torch.bfloat16):
        """Inference speed-up: dequantize every expert once and keep bf16 copies (bit-identical to the on-the-fly
        path, which also dequantizes to the activation dtype). Frees the packed buffers. ~2 GB per layer (all 24 layers
        ~49 GB: needs an 80 GB card). Decode is otherwise dominated by re-dequantizing ~all experts every step."""
        self.cache_gu = torch.stack([self._deq("gu", e, dtype) for e in range(self.num_experts)])
        self.cache_dn = torch.stack([self._deq("dn", e, dtype) for e in range(self.num_experts)])
        for name in ("gu", "dn"):
            for k in ("w", "s", "factor"):
                if hasattr(self, f"{name}_{k}"):
                    delattr(self, f"{name}_{k}")
        torch.cuda.empty_cache()

    def _w(self, name, e, dtype):
        c = getattr(self, f"cache_{name}", None)
        return c[e] if c is not None else self._deq(name, e, dtype)

    def _deq_range(self, name, a, b, dtype):
        f = getattr(self, f"{name}_factor")[a:b] if self.nvfp4 else None
        return deq_chunk(getattr(self, f"{name}_w")[a:b], getattr(self, f"{name}_s")[a:b], f, self.lut, self.nvfp4, dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        cached = getattr(self, "cache_gu", None) is not None
        if GROUPED["on"] and cached:
            return self._forward_grouped(hidden_states, top_k_index, top_k_weights)
        if TRANSIENT["on"] and (TRANSIENT["train"] or not torch.is_grad_enabled()):
            return self._forward_chunked(hidden_states, top_k_index, top_k_weights)
        return self._forward_loop(hidden_states, top_k_index, top_k_weights)

    def _forward_grouped(self, hidden_states, top_k_index, top_k_weights):
        """Same math as _forward_loop with all experts in two grouped GEMMs (cached bf16 weights only)."""
        T, k = top_k_index.shape
        e = top_k_index.reshape(-1); tok = torch.arange(T, device=e.device).repeat_interleave(k)
        w = top_k_weights.reshape(-1)
        keep = e < self.num_experts
        e, tok, w = e[keep], tok[keep], w[keep]
        order = torch.argsort(e, stable=True); e, tok, w = e[order], tok[order], w[order]
        offs = torch.cumsum(torch.bincount(e, minlength=self.num_experts), 0).to(torch.int32)
        x = hidden_states[tok]
        gate, up = torch._grouped_mm(x, self.cache_gu.transpose(1, 2), offs=offs).chunk(2, dim=-1)
        h = torch._grouped_mm(self.act_fn(gate, up), self.cache_dn.transpose(1, 2), offs=offs)
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        out.index_add_(0, tok, (h * w[:, None]).to(out.dtype))
        return out.to(hidden_states.dtype)

    def _forward_chunked(self, hidden_states, top_k_index, top_k_weights):
        """TRANSIENT path: tokens sorted by expert; for each block of `chunk` experts, dequantize the block (one fused
        kernel when compiled) and run its tokens through two grouped GEMMs. Peak extra memory ~ one block of bf16
        weights (16 experts ~ 0.25 GB) instead of 2 GB for all 128."""
        T, k = top_k_index.shape; E = self.num_experts; C = TRANSIENT["chunk"]
        e = top_k_index.reshape(-1); tok = torch.arange(T, device=e.device).repeat_interleave(k)
        w = top_k_weights.reshape(-1)
        keep = e < E
        e, tok, w = e[keep], tok[keep], w[keep]
        order = torch.argsort(e, stable=True); e, tok, w = e[order], tok[order], w[order]
        counts = torch.bincount(e, minlength=E)
        ends = torch.cumsum(counts, 0).tolist()  # one host sync per layer call
        x = hidden_states[tok]; hs = []
        for a in range(0, E, C):
            b = min(E, a + C); lo = ends[a - 1] if a else 0; hi = ends[b - 1]
            if hi == lo: continue
            offs = torch.cumsum(counts[a:b], 0).to(torch.int32)
            wgu = self._deq_range("gu", a, b, x.dtype)
            xin = x[lo:hi]
            if ACTQ["on"]: xin = (fq_nvfp4 if self.nvfp4 else fq_mxfp8)(xin)
            gate, up = torch._grouped_mm(xin, wgu.transpose(1, 2), offs=offs).chunk(2, dim=-1)
            wdn = self._deq_range("dn", a, b, x.dtype)
            hin = self.act_fn(gate, up)
            if ACTQ["on"]: hin = (fq_nvfp4 if self.nvfp4 else fq_mxfp8)(hin)
            hs.append(torch._grouped_mm(hin, wdn.transpose(1, 2), offs=offs))
        h = torch.cat(hs) if hs else x.new_zeros((0, hidden_states.shape[-1]))
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        out.index_add_(0, tok, (h * w[:, None]).to(out.dtype))
        return out.to(hidden_states.dtype)

    def _forward_loop(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = e[0]
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            gate, up = F.linear(x, self._w("gu", e, x.dtype)).chunk(2, dim=-1)
            h = F.linear(self.act_fn(gate, up), self._w("dn", e, x.dtype))
            out.index_add_(0, tok, (h * top_k_weights[tok, pos, None]).to(out.dtype))
        return out.to(hidden_states.dtype)


RENAMES = [
    (r"controllers\.attn\.", "q_message_gate."), (r"controllers\.k\.", "k_message_gate."),
    (r"controllers\.v\.", "v_message_gate."), (r"controllers\.mlp\.", "mlp_message_gate."),
    (r"_message_gate\.down_weight", "_message_gate.down_proj.weight"),
    (r"_message_gate\.gain_weight", "_message_gate.message_gate_proj.weight"),
    (r"_message_gate\.forget_weight", "_message_gate.forget_gate_proj.weight"),
    (r"model\.llm\.unembed\.", "lm_head."), (r"model\.llm\.", "model."),
    (r"embed\.weight", "embed_tokens.weight"), (r"embed_norm\.", "embed_tokens.embed_norm."),
    (r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias"),
    (r"\.attn\.", ".self_attn."),
    (r"self_attn\.wq_du", "self_attn.q_proj.linear"), (r"self_attn\.wk_dv", "self_attn.k_proj.linear"),
    (r"self_attn\.wv_dv", "self_attn.v_proj.linear"), (r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv."),
    (r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv."),
    (r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias."),
    (r"self_attn\.wr_du", "self_attn.relative_position_bias.linear"),
    (r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm."),
    (r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm."),
    (r"self_attn\.wo_ud", "self_attn.o_proj.linear"), (r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj"),
    (r"self_attn\.attn_sink_proj", "self_attn.sink_proj"),
    (r"attn_sconv\.", "post_attention_convolution."), (r"mlp_sconv\.", "post_mlp_convolution."),
    (r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight"), (r"(convolution|sconv)\.static_w", r"\1.static_weight"),
    (r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight"),
    (r"mlp_norm", "post_attention_layernorm"), (r"attn_norm", "input_layernorm"),
    (r"(q|k|v)_input_norm", r"\1_input_layernorm"),
    (r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query"), (r"attn_res\.output_query", "final_input.query"),
]


def rename(k):
    m = re.search(r"attn_res\.attn_queries\.(\d+)", k)
    if m:
        k = k.replace(m.group(0), f"layers.{int(m.group(1)) + 1}.attention_input.query")
    for a, b in RENAMES:
        k = re.sub(a, b, k)
    return k


def load(repo="thinkingmachines/Inkling-2-Mini", device="cuda"):
    path = snapshot_download(repo, allow_patterns=["*.json", "model*.safetensors", "tiktoken/*", "*.jinja"])
    cfg = AutoConfig.from_pretrained(path).text_config
    cfg._attn_implementation = "eager"  # stock default for this arch (SDPA unsupported)
    with torch.device("meta"):
        model = M.Inkling2LoopForCausalLM(cfg)
    files = sorted(glob.glob(os.path.join(path, "model*.safetensors")))
    handles = [safe_open(f, "pt", device="cpu") for f in files]
    keymap = {k: h for h in handles for k in h.keys() if k.startswith("model.llm.")}
    get = lambda k: keymap[k].get_tensor(k)
    sd = {}
    for k in keymap:
        if ".mlp.experts." in k or "middle_cycle_cross_pass" in k:
            continue
        sd[rename(k)] = get(k)
    # message queries: (2L,H)+(2L,H) -> (L,4,H) in order q,k,v,mlp
    q = get("model.llm.middle_cycle_cross_pass_queries").unflatten(0, (-1, 2))
    kv = get("model.llm.middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
    sd["model.message_input.query"] = torch.cat([q[:, :1], kv, q[:, 1:]], 1)
    sd["lm_head.weight"] = sd["lm_head.weight"][: cfg.unpadded_vocab_size]
    params = dict(model.named_parameters()); bufs = dict(model.named_buffers())
    expert_keys = {n for n in params if ".mlp.experts." in n}
    missing = [n for n in list(params) + list(bufs) if n not in sd and n not in expert_keys]
    unexpected = [k for k in sd if k not in params and k not in bufs]
    assert not unexpected, unexpected[:10]
    # buffers not in checkpoint (e.g. computed constants) are re-materialized below
    # dtype policy identical to from_pretrained(dtype=bfloat16): everything bf16 except names matching
    # _keep_in_fp32_modules_strict (regex search on the renamed key, as in core_model_loading), which stay fp32.
    keep32 = re.compile("|".join(map(re.escape, M.Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict)))
    def target_dtype(n, t):
        if not t.is_floating_point():
            return t.dtype
        return torch.float32 if keep32.search(n) else torch.bfloat16
    for n, t in sd.items():
        ref = params.get(n, bufs.get(n))
        sd[n] = t.to(device=device, dtype=target_dtype(n, t)).reshape(ref.shape)
    model.load_state_dict(sd, strict=False, assign=True)
    # replace experts
    for i, layer in enumerate(model.model.layers):
        pre = f"model.llm.layers.{i}.mlp.experts."
        R = cfg.hidden_size  # rows of w13 are 2*intermediate == hidden here; use stored shape instead
        w13 = get(pre + "w13_weight"); rows = w13.shape[1]
        perm = torch.cat([torch.arange(0, rows, 2), torch.arange(1, rows, 2)])  # Interleave(dim=1)
        gu = {"w": w13[:, perm].contiguous(), "s": get(pre + "w13_weight_scale")[:, perm].contiguous()}
        dn = {"w": get(pre + "w2_weight"), "s": get(pre + "w2_weight_scale")}
        if pre + "w13_weight_amax" in keymap:
            gu["factor"] = (get(pre + "w13_weight_amax").float() / get(pre + "w13_weight_outer_scale_denominator").float())
            dn["factor"] = (get(pre + "w2_weight_amax").float() / get(pre + "w2_weight_outer_scale_denominator").float())
        gu = {k: v.to(device) for k, v in gu.items()}; dn = {k: v.to(device) for k, v in dn.items()}
        old = layer.mlp.experts
        layer.mlp.experts = PackedExperts(old.act_fn, gu, dn).to(device)
    # anything still on meta (non-persistent buffers): re-init on device
    for mod in model.modules():
        for n, b in list(mod._buffers.items()):
            if b is not None and b.is_meta:
                raise RuntimeError(f"meta buffer left: {n} in {type(mod).__name__}")
    left = [n for n, p in model.named_parameters() if p.is_meta]
    assert not left, left[:10]
    model.eval().requires_grad_(False)
    return model, cfg, path, missing


def materialize_experts(model):
    """Dequantize all experts to bf16 once (see PackedExperts.materialize). Inference only."""
    for layer in model.model.layers:
        layer.mlp.experts.materialize()


class LoopRunner:
    """Re-implements Inkling2LoopTextModel.forward (no cache) with optional per-pass readout."""

    def __init__(self, model, ckpt=True):
        self.m, self.tm, self.cfg, self.ckpt = model, model.model, model.config, ckpt

    pass_hook = None  # optional callable(p, K) run right before each loop-layer call (also on checkpoint recompute)
    keep_states = False  # if True, forward() stores the end-of-core hidden state of every pass in self.states

    def _call(self, layer, *args, pre=None, **kw):
        def f(*a):
            if pre is not None:
                pre()
            return layer(*a, **kw)
        if self.ckpt and torch.is_grad_enabled():
            return checkpoint(f, *args, use_reentrant=False)
        return f(*args)

    def head(self, h, block_states, ctx, return_hidden=False):
        tm = self.tm
        for i, layer in enumerate(tm.layers[self.cfg.loop_layer_index_end:]):
            new = self._call(layer, h, block_states, **ctx(layer))
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, h.unsqueeze(-2)], -2)
            h = new
        h = tm.final_input(block_states, h)[0]
        h = tm.norm(h).to(torch.bfloat16)
        return self.m.logit_softcap(self.m.lm_head(h).float())

    def forward(self, input_ids, K, readout=None, damp=None, readout_fn=None, grad_last=None):
        """Returns {pass: logits} for passes in `readout` (default {K}).
        damp: optional float a; the message *source* state (block states + final hidden of the pass) handed to pass
              p+1 is a*source_{p-1} + (1-a)*source_p (inference-time experiment E1). Readout uses the undamped pass.
        readout_fn: optional callable(logits) -> any (e.g. loss scalars). When given, head+readout_fn run inside one
              activation checkpoint, so the (T x vocab) logits of each read-out pass are not kept for backward.
        grad_last: optional int n (truncated backprop through depth): passes p <= K - n run under no_grad, so
              gradients flow only through the last n passes (their message input from pass K-n is a constant)."""
        tm, cfg = self.tm, self.cfg
        readout = readout or {K}
        x = tm.embed_tokens(input_ids)
        pos = torch.arange(x.shape[1], device=x.device)[None]
        mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
        masks = {"full_attention": M.create_causal_mask(**mk), "sliding_attention": M.create_sliding_window_causal_mask(**mk),
                 "linear_attention": M.create_recurrent_attention_mask(**mk)}
        rel = {"full_attention": M.get_relative_distance(x, None, is_sliding=False),
               "sliding_attention": M.get_relative_distance(x, None, is_sliding=True)}
        ctx = lambda layer: dict(attention_mask=masks[layer.attention_type], relative_distance=rel[layer.attention_type],
                                 conv_mask=masks["linear_attention"], cache=None, position_ids=pos)
        LS, LE = cfg.loop_layer_index_start, cfg.loop_layer_index_end
        h = x; bs = x.new_zeros(*x.shape[:-1], 0, x.shape[-1])
        for layer in tm.layers[:LS]:
            new = self._call(layer, h, bs, **ctx(layer))
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], -2)
            h = new
        pre_h, pre_bs, npre = h, bs, bs.shape[-2]
        out = {}; prev = None; self.states = {}
        for p in range(1, K + 1):
            nograd = grad_last is not None and p <= K - grad_last
            with (torch.no_grad() if nograd else contextlib.nullcontext()):
                h, bs = pre_h, pre_bs
                if prev is not None:
                    prev_bs, prev_h = prev
                pre = (lambda p=p: self.pass_hook(p, K)) if self.pass_hook else None
                for j, layer in enumerate(tm.layers[LS:LE]):
                    if prev is None:
                        new = self._call(layer, h, bs, pre=pre, **ctx(layer))
                    else:
                        msgs = tm.message_input(prev_bs, prev_h, j)
                        new = self._call(layer, h, bs, msgs, pre=pre, **ctx(layer))
                    if layer.is_block_boundary:
                        bs = torch.cat([bs, h.unsqueeze(-2)], -2)
                    h = new
                cur = (bs[..., npre + 1:, :], h)
                if damp is not None and prev is not None:
                    cur = tuple(damp * a + (1 - damp) * b for a, b in zip(prev, cur))
                prev = cur
                if self.keep_states:  # end-of-core hidden state per pass (train.py --contract)
                    self.states[p] = h
                if p in readout:
                    if self.pass_hook:
                        self.pass_hook(None, K)
                    if readout_fn is None:
                        out[p] = self.head(h, bs, ctx)
                    elif self.ckpt and torch.is_grad_enabled():
                        out[p] = checkpoint(lambda h_, bs_: readout_fn(self.head(h_, bs_, ctx)), h, bs, use_reentrant=False)
                    else:
                        out[p] = readout_fn(self.head(h, bs, ctx))
        if self.pass_hook:
            self.pass_hook(None, K)
        return out


# ---------------- LoRA on the looped core + parallel MLP adapters (v2 experiments) ----------------
# The loop layers have no dense MLP (all FFN capacity is in the packed routed experts), so capacity is added in two
# places: LoRA on the attention projections, and a small zero-initialised bottleneck MLP ("adapter") added in parallel
# to each loop layer's MoE block (same input: the post-attention-norm hidden state). Both start as exact no-ops
# (LoRA B = 0, adapter up = 0). ADAPT["on"] = False disables both (used for the frozen teacher = original model).
ADAPT = {"on": True}
LORA_TARGETS = ("self_attn.q_proj.linear", "self_attn.k_proj.linear", "self_attn.v_proj.linear",
                "self_attn.o_proj.linear", "self_attn.o_proj.gate_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r, scale=1.0):
        super().__init__()
        self.base, self.scale = base, scale
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)  # same init as peft

    def forward(self, x):
        y = self.base(x)
        if not ADAPT["on"]:
            return y
        return y + (F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale).to(y.dtype)


class MLPAdapter(nn.Module):
    def __init__(self, hidden, dim, device):
        super().__init__()
        self.down = nn.Linear(hidden, dim, bias=False, device=device, dtype=torch.float32)
        self.up = nn.Linear(dim, hidden, bias=False, device=device, dtype=torch.float32)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(F.silu(self.down(x.float())))


def add_adapters(model, lora_rank=0, adapter_dim=0):
    """Adds LoRA / MLP adapters to loop layers [LS, LE). Returns the names of the new parameters (all fp32)."""
    cfg = model.config; LS, LE = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    for i in range(LS, LE):
        layer = model.model.layers[i]
        if lora_rank:
            for t in LORA_TARGETS:
                parent_name, attr = t.rsplit(".", 1)
                parent = layer.get_submodule(parent_name)
                setattr(parent, attr, LoRALinear(getattr(parent, attr), lora_rank))
        if adapter_dim:
            layer.loop_adapter = MLPAdapter(cfg.hidden_size, adapter_dim, next(layer.parameters()).device)
            def hook(mod, args, out, ad=layer.loop_adapter):
                return out + ad(args[0]).to(out.dtype) if ADAPT["on"] else out
            layer.mlp.register_forward_hook(hook)
    names = [n for n, _ in model.named_parameters() if ".lora_A" in n or ".lora_B" in n or ".loop_adapter." in n]
    for n, p in model.named_parameters():
        if n in names:
            p.requires_grad_(False)  # the trainer decides what to train
    return names


def ckpt_config(ckpt_path):
    """train.py config stored in a checkpoint's safetensors metadata ({} if none)."""
    from safetensors import safe_open
    with safe_open(ckpt_path, "pt", device="cpu") as f:
        return json.loads((f.metadata() or {}).get("config", "{}"))


def resolve_repo(repo_arg, ckpt_path, default="thinkingmachines/Inkling-2-Mini"):
    """Base repo for evaluating `ckpt_path`: the repo it was trained on (from its metadata). An explicit --repo must
    agree with it -- loading checkpoint params onto the wrong base model gives garbage (all-zero accuracy)."""
    trained = ckpt_config(ckpt_path).get("repo") if ckpt_path else None
    if repo_arg and trained and repo_arg != trained:
        raise SystemExit(f"--repo {repo_arg} but checkpoint was trained on {trained}")
    return repo_arg or trained or default


def load_trained(model, ckpt_path):
    """Load a train.py checkpoint (loop-control params and, for v2 runs, LoRA/adapter params) into `model`.
    Reads lora_rank/adapter_dim from the checkpoint's config metadata and adds the adapters first if needed."""
    from safetensors import safe_open
    with safe_open(ckpt_path, "pt", device="cpu") as f:
        meta = json.loads(f.metadata().get("config", "{}"))
        sd = {k: f.get_tensor(k) for k in f.keys()}
    assert not any(k.startswith("pass_emb.") for k in sd), "pass-embedding checkpoints: use train.py's evaluate()"
    if meta.get("lora_rank", 0) or meta.get("adapter_dim", 0):
        add_adapters(model, meta.get("lora_rank", 0), meta.get("adapter_dim", 0))
    params = dict(model.named_parameters())
    for n, t in sd.items():
        params[n].data = t.to(device=params[n].device, dtype=torch.float32)
    return meta
