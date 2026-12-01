"""Per-item analysis of bench_hops --save_items runs (2026-12-01). Where do models differ, and does each item 'lock in'
at a pass count that grows with its depth (item-level "each loop is a hop")?
For each model and task:
  settle K   the smallest K from which the item stays correct through K=kmax (None if it never settles).
             Median settle K by depth group, and the fraction of items that settle at all.
  flips      mean number of prediction changes across K=3..kmax (stability after the trained depth).
  pairs      at each model's best K: items model A gets right and model B gets wrong, both directions.
usage: python3 analyze_items.py [models...]  (reads results/bhopsi_<m>.json; writes results/items_analysis.json)
"""
import json, os, sys, statistics as st
from collections import defaultdict

ms = sys.argv[1:] or ["orig", "inkblot", "var", "v4a", "v4b"]
D = {m: json.load(open(f"results/bhopsi_{m}.json")) for m in ms if os.path.exists(f"results/bhopsi_{m}.json")}
out = {}
for t in ("bbh_logic", "bbh_bool", "bbh_track", "musique"):
    print(f"\n== {t}")
    for m, d in D.items():
        x = d["items"][t]; Ks = sorted(map(int, x["correct"])); km = Ks[-1]; n = len(x["group"])
        C = {k: x["correct"][str(k)] for k in Ks}; P = {k: x["pred"][str(k)] for k in Ks}
        settle = []
        for i in range(n):
            s = None
            for k in reversed(Ks):
                if C[k][i] > .5: s = k
                else: break
            settle.append(s)
        flips = st.mean(sum(P[k][i] != P[k + 1][i] for k in range(3, km)) for i in range(n))
        by = defaultdict(list)
        for g, s in zip(x["group"], settle): by[g].append(s)
        row = {g: {"settled": sum(s is not None for s in v) / len(v),
                   "median_settle_K": st.median([s for s in v if s is not None]) if any(s is not None for s in v) else None}
               for g, v in sorted(by.items())}
        best = max(Ks, key=lambda k: sum(C[k]))
        out.setdefault(t, {})[m] = {"best_K": best, "acc_best": sum(C[best]) / n, "acc_kmax": sum(C[km]) / n,
                                    "flips_3_to_kmax": flips, "by_group": row}
        print(f"  {m:8s} bestK {best:2d} acc {sum(C[best])/n:.3f} | K{km} {sum(C[km])/n:.3f} | flips K3..{km} {flips:.2f} | "
              + "  ".join(f"{g}: settled {r['settled']:.2f} medK {r['median_settle_K']}" for g, r in row.items()))
    ml = list(D)
    for a in ml:
        for b in ml:
            if a >= b: continue
            xa, xb = D[a]["items"][t], D[b]["items"][t]
            ka, kb = out[t][a]["best_K"], out[t][b]["best_K"]
            ca, cb = xa["correct"][str(ka)], xb["correct"][str(kb)]
            ab = sum(p > .5 and q < .5 for p, q in zip(ca, cb)); ba = sum(q > .5 and p < .5 for p, q in zip(ca, cb))
            out[t].setdefault("pairs", {})[f"{a}>{b}"] = [ab, ba]
    print("  pairs (A right & B wrong / B right & A wrong, at each model's best K):",
          ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in out[t]["pairs"].items()))
json.dump(out, open("results/items_analysis.json", "w"), indent=1)
