"""No-CoT arithmetic data for E8: problem generators, chat formatting, right-padded batches, and a fast
teacher-forced exact-match evaluator.

Prompt format is identical to gen.py / eval_ckpt.py: chat template with reasoning_effort="none", then the model turn
is opened with "<|message_model|><|content_text|>" so the model must answer directly (no thinking channel).
Target = answer digits + "<|end_message|>".

Teacher-forced exact match: a problem counts as correct iff the argmax at every target position equals the target
token. For greedy decoding this is equivalent to "greedy output == answer followed by end-of-message", because
greedy decoding follows the teacher-forced path exactly as long as every argmax is correct. (gen.py's regex scorer is
slightly more lenient: it accepts e.g. "1,234" or trailing text; this one is strict.)

Splits (disjoint by problem string; eval sets are generated first and excluded from training):
  id   : the 3 kinds used in gen.py (2-digit a*b, (2d+2d)*1d, 3d+3d-3d)
  ood  : harder: 3-digit*2-digit, (3d+3d)*2d, 2d*2d+2d*2d  -- never trained on; tests whether more passes generalise
"""
import random
import torch

PROMPT = "Compute {q}. Reply with only the final number, no working."


def gen_problem(rng, kind):
    if kind == "mul22":
        x, y = rng.randint(12, 99), rng.randint(12, 99); return f"{x}*{y}", x * y
    if kind == "addmul":
        x, y, z = rng.randint(10, 99), rng.randint(10, 99), rng.randint(3, 9); return f"({x}+{y})*{z}", (x + y) * z
    if kind == "addsub3":
        x, y, z = rng.randint(100, 999), rng.randint(100, 999), rng.randint(100, 999); return f"{x}+{y}-{z}", x + y - z
    if kind == "mul32":
        x, y = rng.randint(100, 999), rng.randint(12, 99); return f"{x}*{y}", x * y
    if kind == "addmul32":
        x, y, z = rng.randint(100, 999), rng.randint(100, 999), rng.randint(12, 99); return f"({x}+{y})*{z}", (x + y) * z
    if kind == "mulmul":
        a, b, c, d = (rng.randint(12, 99) for _ in range(4)); return f"{a}*{b}+{c}*{d}", a * b + c * d
    raise ValueError(kind)


ID_KINDS = ["mul22", "addmul", "addsub3"]
OOD_KINDS = ["mul32", "addmul32", "mulmul"]


def make_splits(n_eval=150, seed=1234):
    """Returns (id_eval, ood_eval, banned) with n_eval problems per kind; banned = set of eval problem strings."""
    rng = random.Random(seed)
    def draw(kinds, n, banned):
        out = []
        for k in kinds:
            got = 0
            while got < n:
                q, a = gen_problem(rng, k)
                if q in banned:
                    continue
                banned.add(q); out.append((k, q, a)); got += 1
        return out
    banned = set()
    id_eval = draw(ID_KINDS, n_eval, banned)
    ood_eval = draw(OOD_KINDS, n_eval, banned)
    return id_eval, ood_eval, banned


class ArithFormatter:
    def __init__(self, tok):
        self.tok = tok
        self.end_id = tok.convert_tokens_to_ids("<|end_message|>")
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.end_id

    def encode(self, q, a):
        base = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=q)}], tokenize=False,
                                            add_generation_prompt=True, reasoning_effort="none")
        p = self.tok(base + "<|message_model|><|content_text|>", add_special_tokens=False).input_ids
        t = self.tok(str(a), add_special_tokens=False).input_ids + [self.end_id]
        return p, t

    def batch(self, items, device="cuda"):
        """items: list of (kind, q, a). Right-padded batch (right padding is safe: every op is causal, so pads only
        follow the target and never influence it). Returns input_ids (B,T), target mask (B,T-1) over next-token
        positions, labels (B,T-1)."""
        enc = [self.encode(q, a) for _, q, a in items]
        L = max(len(p) + len(t) for p, t in enc)
        ids = torch.full((len(enc), L), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(enc), L - 1), dtype=torch.bool)
        for i, (p, t) in enumerate(enc):
            seq = p + t
            ids[i, :len(seq)] = torch.tensor(seq)
            mask[i, len(p) - 1:len(p) - 1 + len(t)] = True  # logits at position j predict token j+1
        return ids.to(device), mask.to(device), ids[:, 1:].to(device)


def readout_stats(mask, labels):
    """readout_fn factory: per-example exact match (all target positions argmax-correct) and mean target CE."""
    def fn(logits):
        lg = logits[:, :-1]
        correct = (lg.argmax(-1) == labels) | ~mask
        em = correct.all(-1).float()
        ce = torch.nn.functional.cross_entropy(lg.transpose(1, 2), labels, reduction="none")
        ce = (ce * mask).sum() / mask.sum()
        return em.detach().cpu(), ce
    return fn


@torch.no_grad()
def evaluate_arith(runner, fmt, problems, kmax=10, bs=50, progress_emb=False):
    """Exact-match accuracy per K and per kind. One forward with readout at every pass (pass p does not depend on K)
    unless progress_emb (t=p/K) in which case one forward per K."""
    Ks = list(range(1, kmax + 1))
    em = {K: [] for K in Ks}; kinds = []
    for i in range(0, len(problems), bs):
        chunk = problems[i:i + bs]
        ids, mask, labels = fmt.batch(chunk)
        fn = readout_stats(mask, labels)
        if progress_emb:
            for K in Ks:
                em[K].append(runner.forward(ids, K, readout_fn=fn)[K][0])
        else:
            out = runner.forward(ids, kmax, readout=set(Ks), readout_fn=fn)
            for K in Ks:
                em[K].append(out[K][0])
        kinds += [k for k, _, _ in chunk]
    res = {"acc": {}, "by_kind": {}}
    for K in Ks:
        v = torch.cat(em[K])
        res["acc"][K] = v.mean().item()
        res["by_kind"][K] = {k: v[[j for j, kk in enumerate(kinds) if kk == k]].mean().item() for k in sorted(set(kinds))}
    return res
