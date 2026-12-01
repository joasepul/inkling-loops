"""Depth-controlled task: variable-binding chains ("pointer chasing") with a known number of serial steps n.

  Each line assigns a value to a variable.
  qe = 47
  zt = qe
  ab = 83          <- distractor chain
  ...
  What is the value of zt? Reply with only the number.      (answer 47, n = 2 hops)

A chain of length n is v1 = <literal>, v2 = v1, ..., vn = v(n-1); the query is vn, so the answer needs n lookups.
`n_distract` further chains of the same length (different literals) are mixed in, and all lines are shuffled, so
the model cannot shortcut by position. Literals are 10..99, which the Inkling tokenizer encodes as ONE token, so the
target is one answer token + <|end_message|> and the teacher-forced exact-match machinery of arith.py applies as is.
Variable names are random 2-letter lowercase strings, unique within a problem.

Used for: P0 (accuracy over a grid of n x K: do more passes help on problems that need more steps?) and as a training
task (train.py --step_every) with optional depth alignment (--step_align: run P = n + U{0..step_extra} passes and
supervise the answer at every pass p >= n, i.e. "the answer must be available after n passes and stay").
"""
import random, string
import arith

PROMPT = "Each line assigns a value to a variable.\n{lines}\nWhat is the value of {q}? Reply with only the number."


def gen_chain(rng, n, n_distract=3):
    names = set()
    while len(names) < n * (n_distract + 1):
        names.add("".join(rng.choice(string.ascii_lowercase) for _ in range(2)))
    names = list(names); rng.shuffle(names)
    vals = rng.sample(range(10, 100), n_distract + 1)
    lines, query, answer = [], None, None
    for c in range(n_distract + 1):
        vs = names[c * n:(c + 1) * n]
        lines.append(f"{vs[0]} = {vals[c]}")
        lines += [f"{vs[i]} = {vs[i - 1]}" for i in range(1, n)]
        if c == 0:
            query, answer = vs[-1], vals[c]
    rng.shuffle(lines)
    return PROMPT.format(lines="\n".join(lines), q=query), answer


class StepFormatter(arith.ArithFormatter):
    """Same batching / target masking as arithmetic; the 'question' is the full prompt text."""
    def encode(self, q, a):
        base = self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                            add_generation_prompt=True, reasoning_effort="none")
        p = self.tok(base + "<|message_model|><|content_text|>", add_special_tokens=False).input_ids
        t = self.tok(str(a), add_special_tokens=False).input_ids + [self.end_id]
        assert len(t) == 2, "answer literal must be a single token"
        return p, t


def make_eval(ns=(1, 2, 3, 4, 6, 8, 12, 16), n_per=50, seed=4321, n_distract=3):
    """{n: [(kind, prompt, answer), ...]} and the set of eval prompts (excluded from training)."""
    rng = random.Random(seed); out, banned = {}, set()
    for n in ns:
        out[n] = []
        while len(out[n]) < n_per:
            q, a = gen_chain(rng, n, n_distract)
            if q not in banned:
                banned.add(q); out[n].append((f"hop{n}", q, a))
    return out, banned


def train_batch(rng, n, bs, banned, n_distract=3):
    items = []
    while len(items) < bs:
        q, a = gen_chain(rng, n, n_distract)
        if q not in banned:
            items.append((f"hop{n}", q, a))
    return items


def evaluate_steps(runner, fmt, eval_sets, kmax, bs=10):
    """{n: {K: exact-match accuracy}} (one K=kmax forward per batch, readout at every pass). bs=10 keeps the fp32
    (B, T, 200k-vocab) readout logits of the longest prompts (n=16: T~330) near 2.6 GB."""
    return {n: arith.evaluate_arith(runner, fmt, probs, kmax=kmax, bs=max(2, min(bs, 160 // n)))["acc"]
            for n, probs in eval_sets.items()}  # smaller batches for long chains (n=32: T~700); results are bs-independent
