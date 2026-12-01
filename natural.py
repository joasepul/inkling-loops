"""Natural(-ish) multi-step reasoning TRAINING tasks for v3 (train.py --nat_every). Train splits only; bench.py
evaluates on the test splits with the identical prompt formats (bench.pw_prompt / bench.clutrr_prompt).

  proofwriter : tasksource/proofwriter train, config depth-3 (OWA), True/False questions with QDep 0..3 (bench tests
                depth-5 test split, QDep 0..5: depths 4-5 are never trained). Answer token "True"/"False".
  clutrr      : tasksource/clutrr train (hops 2,3,4; bench tests hops 2..10: 5-10 never trained). 18-way lettered MC,
                answer token = letter.
Depth used for pass alignment (train.py): n = QDep + 1 (proofwriter), n = hops - 1 (clutrr: number of compositions).
Each training batch is drawn from ONE (task, depth) cell so the whole batch shares a depth; task and depth uniform.
"""
import random
from collections import defaultdict
from datasets import load_dataset
import arith
from bench import pw_prompt, clutrr_prompt, LETTERS


class NatFormatter(arith.ArithFormatter):
    """Same batching / target masking as arithmetic; q = full prompt text, a = single-token answer string."""
    def encode(self, q, a):
        base = self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                            add_generation_prompt=True, reasoning_effort="none")
        p = self.tok(base + "<|message_model|><|content_text|>", add_special_tokens=False).input_ids
        t = self.tok(a, add_special_tokens=False).input_ids + [self.end_id]
        assert len(t) == 2, f"answer {a!r} must be a single token"
        return p, t


class NatTasks:
    def __init__(self, seed=0, pw_max_depth=3):
        self.rng = random.Random(seed)
        self.cells = defaultdict(list)  # (task, n) -> [(kind, prompt, answer)]
        pw = load_dataset("tasksource/proofwriter", split="train")
        pw = pw.filter(lambda r: r["config"] == "depth-3" and r["answer"] in ("True", "False")
                       and int(r["QDep"]) <= pw_max_depth)
        for r in pw:
            self.cells[("pw", int(r["QDep"]) + 1)].append(("pw", pw_prompt(r), r["answer"]))
        cl = load_dataset("tasksource/clutrr", split="train"); rels = cl.features["label"].names
        for r in cl:
            self.cells[("cl", int(r["hops"]) - 1)].append(("cl", clutrr_prompt(r, rels), LETTERS[int(r["label"])]))
        self.keys = {t: sorted(k for k in self.cells if k[0] == t) for t in ("pw", "cl")}

    def sizes(self):
        return {f"{t}{n}": len(v) for (t, n), v in sorted(self.cells.items())}

    def train_batch(self, bs):
        """Returns (items, task, n): bs items from one uniformly chosen task and depth cell."""
        task = self.rng.choice(("pw", "cl"))
        key = self.rng.choice(self.keys[task])
        return self.rng.sample(self.cells[key], bs), task, key[1]
