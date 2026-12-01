"""Offline adaptive-loop (halting) analysis from a bench.py --save_items result.

Per item we have, for every read-out pass K=1..kmax, the prediction, its correctness and a confidence
(choice tasks: max prob over the candidate letters; gsm8k: min over answer tokens of the top-1 prob;
multi-token choices: max softmax over the summed choice log-probs). A halting rule picks one K per item using only
information available at passes <= K (no peeking at later passes or at the label); we report accuracy and mean passes.

Rules
  fixed K       : always K passes (the baseline curve)
  stable m      : halt at the first K >= m+1 where the prediction equals the previous m passes' predictions
  conf tau      : halt at the first K where conf >= tau (else kmax)
  oracle        : correct if correct at ANY K (upper bound; not a real rule)
usage: python halting.py results/bench_main400_items.json [--kmin 2]
"""
import argparse, json


def halt_stable(pred, m, kmin, kmax):
    for K in range(max(kmin, m + 1), kmax + 1):
        if all(pred[K - j] == pred[K] for j in range(1, m + 1)):
            return K
    return kmax


def halt_conf(conf, tau, kmin, kmax):
    for K in range(kmin, kmax + 1):
        if conf[K] >= tau:
            return K
    return kmax


def analyse(per, kmax, kmin):
    Ks = range(1, kmax + 1)
    n = len(per["group"])
    C = [{K: per["correct"][str(K)][i] for K in Ks} for i in range(n)]
    P = [{K: per["pred"][str(K)][i] for K in Ks} for i in range(n)]
    F = [{K: per["conf"][str(K)][i] for K in Ks} for i in range(n)]
    rows = [(f"fixed {K}", K, sum(c[K] for c in C) / n) for K in Ks]
    for m in (1, 2, 3):
        ks = [halt_stable(P[i], m, kmin, kmax) for i in range(n)]
        rows.append((f"stable {m}", sum(ks) / n, sum(C[i][ks[i]] for i in range(n)) / n))
    for tau in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        ks = [halt_conf(F[i], tau, kmin, kmax) for i in range(n)]
        rows.append((f"conf {tau}", sum(ks) / n, sum(C[i][ks[i]] for i in range(n)) / n))
    rows.append(("oracle", float("nan"), sum(max(c.values()) for c in C) / n))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    r = json.load(open(a.path)); kmax = r["kmax"]; out = {}
    for t, per in r["items"].items():
        if t == "gsm8k":  # teacher-forced exact match: its pred/conf are computed on the gold answer -> not label-free
            print("== gsm8k skipped (pred/conf depend on the gold sequence; use gen_eval for real halting on gsm8k)")
            continue
        rows = analyse(per, kmax, a.kmin); out[t] = rows
        best_fixed = max((x for x in rows if x[0].startswith("fixed")), key=lambda x: x[2])
        print(f"== {t}  (best fixed: K={best_fixed[1]} acc {best_fixed[2]:.3f})")
        for name, k, acc in rows:
            if name.startswith("fixed") and k not in (1, 2, 3, 4, 6, 8, 12, 16): continue
            print(f"   {name:12s} meanK {k:5.2f}  acc {acc:.3f}")
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
