"""Blog figures (run from ~/code/inkling-loops on the Mac: python3 blog/figs.py). Every figure reads result JSONs
from this repo (paths in SRC) and also writes its numbers to blog/figs/tables.md, so no value is color-only.
Palette: the validated categorical order used in make_figs.py; color is fixed per model, never by rank.
Missing inputs are skipped with a note, so the script can be rerun as results land."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "blog/figs"; os.makedirs(OUT, exist_ok=True)
M = {  # model -> (label, color, marker)
    "orig":    ("Inkling-2-Mini (original)", "#257de0", "o"),
    "v4a":     ("Fixed model, no CoT traces", "#5cc9b0", "^"),
    "v4b":     ("Fixed model (released)", "#008f72", "v"),
    "main":    ("First attempt (sibling base)",       "#6a4ce2", "s"),
    "inkblot": ("Inkblot-2-mini",            "#f47230", "D"),
    "var":     ("Variable-loop sibling",    "#f2a600", "P"),
}
SRC = {
    "hops": {"orig": "results/hops_orig.json", "v4a": "results/hops_v4a400.json", "main": "results/hops_main400.json",
             "inkblot": "results/hops_inkblot.json", "v4b": "results/hops_v4b400.json"},
    "bench": {"orig": "results/bench_orig.json", "v4a": "pods/podJ/results/bench_v4a_s0_400.json",
              "v4b": "pods/podK/results/bench_v4b_s0_400.json", "main": "results/bench_main400.json",
              "inkblot": "results/bench_inkblot.json"},
    "gen": {"orig": ["pods/podM/results/gen_orig.json"], "v4a": ["pods/podM/results/gen_v4a_s0_400.json"],
            "v4b": ["pods/podM/results/gen_v4b_s0_400.json"], "main": ["pods/podM/results/gen_main400.json"],
            "inkblot": ["pods/podM/results/gen_inkblot.json", "pods/podN/results/gen_inkblot_k8.json"],
            "var": ["pods/podM/results/gen_var.json", "pods/podM/results/gen_var_k8.json"]},
}
tables = []


def jl(p):
    if not os.path.exists(p): print("skip (missing)", p); return None
    return json.load(open(p))


def hops(p):  # -> {n: {K: acc}}
    d = jl(p)
    if d is None: return None
    sa = d["steps_acc"]; sa = json.loads(sa.replace("'", '"')) if isinstance(sa, str) else sa
    return {int(n): {int(k): v for k, v in row.items()} for n, row in sa.items()}


def LS(m, lw=1.8):  # released fixed model (v4b) solid and dominant; v4a dashed and lighter (audit 2026-12-01)
    if m == "v4b": return dict(ls="-", lw=lw + .4, zorder=5)
    if m == "v4a": return dict(ls="--", lw=lw - .4, alpha=.75)
    return dict(ls="-", lw=lw)


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.grid(alpha=.25, lw=.6); [ax.spines[s].set_visible(False) for s in ("top", "right")]


# Fig 1: released model, hop x K heat grid ("each pass buys one hop", then the K=4 collapse)
h = hops(SRC["hops"]["orig"])
if h:
    ns = sorted(h); Ks = sorted(next(iter(h.values())))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    im = ax.imshow([[h[n][k] for k in Ks] for n in ns], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, n in enumerate(ns):
        for j, k in enumerate(Ks):
            v = h[n][k]; ax.text(j, i, f"{v:.2f}".lstrip("0") if v < .995 else "1.0", ha="center", va="center",
                                 fontsize=8, color="white" if v > .6 else "#222")
    ax.set_xticks(range(len(Ks)), Ks); ax.set_yticks(range(len(ns)), ns)
    ax.set_xlabel("loops"); ax.set_ylabel("hops in chain")
    ax.set_title("Original Inkling-2-Mini: variable chains solved (200 per cell)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=.03); fig.tight_layout(); fig.savefig(f"{OUT}/fig1_orig_hops.png", dpi=160); plt.close(fig)
    tables.append("## fig1 released hops\n| hops | " + " | ".join(f"K={k}" for k in Ks) + " |\n|" + "---|" * (len(Ks) + 1) + "\n" +
                  "\n".join(f"| {n} | " + " | ".join(f"{h[n][k]:.2f}" for k in Ks) + " |" for n in ns))

# Fig 2: CoT GSM8K vs K, accuracy (left) and mean generated tokens (right)
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6)); rows = []
for m, paths in SRC["gen"].items():
    byK = {}
    for p in paths:
        d = jl(p)
        if d: byK.update({int(k): v for k, v in d["by_K"].items()})
    if not byK: continue
    Ks = sorted(byK); lab, c, mk = M[m]
    ax.plot(Ks, [byK[k]["acc"] for k in Ks], color=c, marker=mk, ms=7, label=lab, **LS(m, 2))
    ax2.plot(Ks, [byK[k]["mean_tokens"] for k in Ks], color=c, marker=mk, ms=7, label=lab, **LS(m, 2))
    rows.append(f"| {lab} | " + " | ".join(f"K={k}: {byK[k]['acc']:.3f} ({byK[k]['mean_tokens']:.0f} tok)" for k in Ks) + " |")
ax.set_ylim(0, 1.02); ax.set_xticks(range(3, 9)); style(ax, "loops", "GSM8K accuracy (128 problems)")
ax.set_title("GSM8K with CoT: accuracy", fontsize=10)
ax2.set_yscale("log"); ax2.set_xticks(range(3, 9)); style(ax2, "loops", "mean generated tokens (log)")
from matplotlib.ticker import FixedLocator as _FL, NullLocator as _NL
ax2.yaxis.set_major_locator(_FL([50, 100, 200, 500, 1000, 1500])); ax2.yaxis.set_minor_locator(_NL())
ax2.set_yticklabels(["50", "100", "200", "500", "1000", "1500"])
ax2.set_title("GSM8K with CoT: answer length", fontsize=10)
hd, lb = ax.get_legend_handles_labels(); fig.legend(hd, lb, loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(rect=(0, .13, 1, 1)); fig.savefig(f"{OUT}/fig2_cot_gsm8k.png", dpi=160); plt.close(fig)
tables.append("## fig2 CoT GSM8K\n| model | by K |\n|---|---|\n" + "\n".join(rows))

# Fig 3: hop curves vs K for long chains: released vs v4a vs Inkblot (small multiples by n)
NS = [3, 8, 16, 24]
fig, axs = plt.subplots(1, len(NS), figsize=(11, 3.0), sharey=True); rows = []
for m in ["orig", "inkblot", "main", "v4a", "v4b"]:
    hm = hops(SRC["hops"][m])
    if not hm: continue
    lab, c, mk = M[m]
    for ax, n in zip(axs, NS):
        if n not in hm: continue
        Ks = sorted(hm[n]); ax.plot(Ks, [hm[n][k] for k in Ks], color=c, marker=mk, ms=4, label=lab, **LS(m))
        rows.append(f"| {lab} | {n} | " + " ".join(f"{hm[n][k]:.2f}" for k in Ks) + " |")
for ax, n in zip(axs, NS):
    ax.set_title(f"{n} hops", fontsize=10); ax.axhline(.25, color="#999", lw=.8, ls=":"); style(ax, "loops", "")
axs[0].set_ylabel("accuracy"); axs[0].set_ylim(0, 1.02)
hd, lb = axs[0].get_legend_handles_labels()
fig.legend(hd, lb, loc="lower center", ncol=len(lb), fontsize=8, frameon=False)
fig.suptitle("More loops, longer chains (dotted line: random guessing)", fontsize=10)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{OUT}/fig3_hops_long.png", dpi=160); plt.close(fig)
tables.append("## fig3 hop curves (K=1..)\n| model | n | acc by K |\n|---|---|---|\n" + "\n".join(rows))

# Fig 4: natural tasks vs K, released vs ours (small multiples by task)
TASKS = ["mmlu", "arc", "hellaswag", "clutrr"]; TN = {"mmlu": "MMLU (general knowledge)", "arc": "ARC (science questions)", "hellaswag": "HellaSwag (commonsense)", "clutrr": "CLUTRR (family relations)"}
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0)); rows = []
for m in ["orig", "inkblot", "v4a", "v4b"]:
    d = jl(SRC["bench"][m])
    if not d: continue
    lab, c, mk = M[m]
    for ax, t in zip(axs, TASKS):
        v = d["acc"][t]; v = list(v.values()) if isinstance(v, dict) else v
        Ks = list(range(1, len(v) + 1))
        ax.plot(Ks, v, color=c, marker=mk, ms=4, label=lab, **LS(m))
        rows.append(f"| {lab} | {TN[t]} | " + " ".join(f"{x:.3f}" for x in v) + " |")
for ax, t in zip(axs, TASKS):
    ax.set_title(TN[t], fontsize=10); style(ax, "loops", ""); ax.set_xticks([1, 3, 6, 9, 12])
axs[0].set_ylabel("accuracy")
hd, lb = axs[0].get_legend_handles_labels()
fig.legend(hd, lb, loc="lower center", ncol=len(lb), fontsize=8, frameon=False)
fig.suptitle("Everyday benchmarks by number of loops (multiple choice)", fontsize=10)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{OUT}/fig4_natural.png", dpi=160); plt.close(fig)
tables.append("## fig4 natural tasks (K=1..)\n| model | task | acc by K |\n|---|---|---|\n" + "\n".join(rows))

# Fig 5: published multi-hop benchmarks vs K (bench_hops.py, no CoT)
BH = {"orig": "results/bhops_orig.json", "inkblot": "results/bhops_inkblot.json", "var": "results/bhops_var.json",
      "v4a": "results/bhops_v4a.json", "v4b": "results/bhops_v4b.json"}
CH = (1 / 3 + 1 / 5 + 1 / 7) / 3  # mean chance over 3/5/7 options = 0.225
HT = [("bbh_bool", "Boolean expressions", .5), ("bbh_logic", "Logical deduction", CH),
      ("bbh_track", "Object tracking", CH), ("musique", "MuSiQue (2-4 linked facts)", None)]
fig, axs = plt.subplots(1, 4, figsize=(11.5, 3.1)); rows = []
for m in ["orig", "inkblot", "var", "v4a", "v4b"]:
    d = jl(BH[m])
    if not d: continue
    lab, c, mk = M[m]
    for ax, (t, tn, ch) in zip(axs, HT):
        v = d["acc"][t]; Ks = sorted(int(k) for k in v); y = [v[str(k)] for k in Ks]
        ax.plot(Ks, y, color=c, marker=mk, ms=4, label=lab, **LS(m))
        rows.append(f"| {lab} | {tn} | " + " ".join(f"{x:.3f}" for x in y) + " |")
for ax, (t, tn, ch) in zip(axs, HT):
    ax.set_title(tn, fontsize=9); style(ax, "loops", ""); ax.set_xticks([1, 3, 6, 9, 12])
    if ch: ax.axhline(ch, color="#999", lw=.8, ls=":")
axs[0].set_ylabel("accuracy")
hd, lb = axs[0].get_legend_handles_labels()
fig.legend(hd, lb, loc="lower center", ncol=len(lb), fontsize=8, frameon=False)
fig.suptitle("Published multi-step benchmarks by number of loops (no CoT)", fontsize=10)
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(f"{OUT}/fig5_bench_hops.png", dpi=160); plt.close(fig)
tables.append("## fig5 published multi-hop (K=1..12)\n| model | task | acc by K |\n|---|---|---|\n" + "\n".join(rows))

# Fig 6: LoopRes-Qwen3-1.7B (arXiv 2611.31094; final-step-only loss at a fixed 3 steps) run at other step counts
ln = jl("results/loopres_nll.json")
gs = {s: jl(f"results/loopres_gsm4k_s{s}.json") for s in (3, 4, 5, 6)}
gs = {s: d["gsm8k"][f"clamp_{s}"] for s, d in gs.items() if d and d.get("gsm8k")}
if ln:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4)); rows = []
    for mode, c, mk, ls, lab in (("clamp", "#257de0", "o", "-", "extra loops reuse loop 3's settings"),
                                 ("cycle", "#f47230", "s", "--", "extra loops cycle through 1, 2, 3")):
        pts = sorted((int(k.split("_")[1]), v) for k, v in ln["nll"].items()
                     if k.startswith(mode) or (k.startswith("clamp") and int(k.split("_")[1]) <= 3))
        Ks = [k for k, _ in pts]; y = [v["reply_nll"] for _, v in pts]
        axs[0].plot(Ks, y, color=c, marker=mk, ls=ls, lw=2, ms=6, label=lab)
        rows += [f"| {mode} | {k} | {v['reply_nll']:.3f} | {v['wiki_ppl']:.2f} |" for k, v in pts]
    axs[0].set_yscale("log"); axs[0].axvline(3, color="#999", lw=.8, ls=":")
    from matplotlib.ticker import FixedLocator, NullLocator
    axs[0].yaxis.set_major_locator(FixedLocator([.3, .5, 1, 2, 4])); axs[0].yaxis.set_minor_locator(NullLocator())
    axs[0].set_yticklabels(["0.3", "0.5", "1", "2", "4"])
    axs[0].set_xticks([1, 2, 3, 4, 5, 6, 8], ["1", "2", "3\n(trained)", "4", "5", "6", "8"])
    axs[0].legend(frameon=False, fontsize=8); style(axs[0], "loops", "NLL on its own training replies (log)")
    axs[0].set_title("LoopRes: NLL by number of loops", fontsize=10)
    tables.append("## fig6 LoopRes off-depth (left)\n| rule | steps | reply NLL | WikiText ppl |\n|---|---|---|---|\n" + "\n".join(rows))
    if gs:
        Ks = sorted(gs); acs = [gs[k].get("acc_strict", gs[k]["acc"]) for k in Ks]
        axs[1].plot(Ks, acs, color="#257de0", marker="o", lw=2, ms=6, label="accuracy, finished answers only")
        axs[1].plot(Ks, [gs[k]["acc"] for k in Ks], color="#257de0", marker="o", lw=1, ms=3, ls="--", alpha=.5,
                    label="accuracy, incl. unfinished answers")
        axs[1].plot(Ks, [gs[k]["think_closed"] for k in Ks], color="#999", marker="o", lw=1.2, ms=4, ls=":",
                    label="answers that finished")
        for k, v in zip(Ks, acs): axs[1].annotate(f"{v:.2f}", (k, v), textcoords="offset points",
                                                  xytext=(8, 6), ha="left", fontsize=8)
        axs[1].set_ylim(-.04, 1.04); axs[1].set_xticks(Ks, [f"{k}\n(trained)" if k == 3 else str(k) for k in Ks])
        axs[1].axvline(3, color="#999", lw=.8, ls=":"); axs[1].set_xlim(2.8, 6.2)
        axs[1].legend(frameon=False, fontsize=8, loc="upper right"); style(axs[1], "loops", "GSM8K accuracy with CoT (50 problems)")
        axs[1].set_title("LoopRes: GSM8K by number of loops", fontsize=10)
        tables.append("## fig6 LoopRes GSM8K (right; n=50, greedy, max 4096 new tokens)\n| steps | acc strict | acc lenient | thinking finished |\n|---|---|---|---|\n"
                      + "\n".join(f"| {k} | {gs[k].get('acc_strict', float('nan')):.2f} | {gs[k]['acc']:.2f} | {gs[k]['think_closed']:.2f} |" for k in Ks))
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_loopres_depth.png", dpi=160); plt.close(fig)

# Fig 7: loop dynamics on WikiText: relative change of the loop state per pass, ||h_{p+1} - h_p|| / ||h_p||
fig, ax = plt.subplots(figsize=(6.4, 3.4)); rows = []
for m, f in (("orig", "dyn_orig"), ("var", "dyn_var"), ("inkblot", "dyn_inkblot"), ("v4a", "dyn_v4a400"), ("v4b", "dyn_v4b400")):
    d = jl(f"results/{f}.json")
    if not d: continue
    r = d["wikitext"]["reldelta"]; lab, c, mk = M[m]; xs = list(range(2, len(r) + 2))
    ax.plot(xs, r, color=c, marker=mk, ms=5, label=lab, **LS(m))
    rows.append(f"| {lab} | " + " ".join(f"{v:.3f}" for v in r) + " |")
ax.set_yscale("log"); ax.legend(frameon=False, fontsize=8)
style(ax, "loop", "change from previous loop (relative, log)")
ax.set_title("How much each loop changes the internal state", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_dynamics.png", dpi=160); plt.close(fig)
tables.append("## fig7 relative change per pass, p = 2, 3, ...\n| model | values |\n|---|---|\n" + "\n".join(rows))

# Fig 8: pass x pass cosine of the end-of-core state (WikiText), 4 models
import numpy as np
DM = (("orig", "dyn_orig"), ("var", "dyn_var"), ("inkblot", "dyn_inkblot"), ("v4b", "dyn_v4b400"))
ds = [(m, jl(f"results/{f}.json")) for m, f in DM]
ds = [(m, d) for m, d in ds if d]
if ds:
    fig, axs = plt.subplots(1, len(ds), figsize=(3.1 * len(ds) + 1, 3.3)); rows = []
    for ax, (m, d) in zip(np.atleast_1d(axs), ds):
        C = np.array(d["wikitext"]["cos_end"]); n = len(C)
        im = ax.imshow(C, cmap="viridis", vmin=0, vmax=1, origin="upper")
        ax.set_xticks(range(n), [str(i + 1) if (i + 1) % 3 == 0 or i == 0 else "" for i in range(n)])
        ax.set_yticks(range(n), [str(i + 1) if (i + 1) % 3 == 0 or i == 0 else "" for i in range(n)])
        ax.set_title(M[m][0], fontsize=9); ax.set_xlabel("loop")
        rows.append(f"| {M[m][0]} | " + " ".join(f"{C[i][i + 1]:.3f}" for i in range(n - 1)) + " |")
    np.atleast_1d(axs)[0].set_ylabel("loop")
    fig.colorbar(im, ax=list(np.atleast_1d(axs)), fraction=.015, pad=.02, label="cosine similarity")
    fig.suptitle("Similarity of the internal state between every pair of loops (WikiText)", fontsize=10)
    fig.savefig(f"{OUT}/fig8_cos_matrix.png", dpi=160, bbox_inches="tight"); plt.close(fig)
    tables.append("## fig8 cosine between consecutive loops (from cos_end)\n| model | cos(p, p+1), p = 1.. |\n|---|---|\n" + "\n".join(rows))

# Fig 9: hop x loop heatmaps, original vs released fixed model
ho, hb = hops(SRC["hops"]["orig"]), hops(SRC["hops"]["v4b"])
if ho and hb:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [len(next(iter(ho.values()))), len(next(iter(hb.values())))]})
    for ax, h, tt in ((axs[0], ho, "Original Inkling-2-Mini"), (axs[1], hb, "Fixed model (released)")):
        ns = sorted(h); Ks = sorted(next(iter(h.values())))
        A = np.array([[h[n].get(k, np.nan) for k in Ks] for n in ns])
        im = ax.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
        for i in range(len(ns)):
            for j in range(len(Ks)):
                v = A[i, j]
                if not np.isnan(v): ax.text(j, i, f"{v:.2f}".lstrip("0") if v < .995 else "1", ha="center", va="center",
                                            fontsize=6.5, color="white" if v > .6 else "#222")
        ax.set_xticks(range(len(Ks)), Ks); ax.set_yticks(range(len(ns)), ns)
        ax.set_xlabel("loops"); ax.set_title(tt, fontsize=10)
    axs[0].set_ylabel("hops in chain")
    fig.colorbar(im, ax=list(axs), fraction=.02, pad=.02, label="accuracy (chance ≈ .25)")
    fig.suptitle("Variable chains: hops solved by number of loops, before and after", fontsize=10)
    fig.savefig(f"{OUT}/fig9_hops_before_after.png", dpi=160, bbox_inches="tight"); plt.close(fig)

# Fig 10: item-level trajectories on BBH logical deduction (60 items, 20 per object count), original vs fixed
from matplotlib.colors import ListedColormap
bi = {m: jl(f"results/bhopsi_{m}.json") for m in ("orig", "v4b")}
if all(bi.values()):
    import random
    xo, xb = bi["orig"]["items"]["bbh_logic"], bi["v4b"]["items"]["bbh_logic"]
    Ks = sorted(map(int, xo["correct"])); grp = xo["group"]; rng = random.Random(0); pick = []
    for g in ("n3", "n5", "n7"):
        idx = [i for i, gg in enumerate(grp) if gg == g]; pick += sorted(rng.sample(idx, 20))
    def settle(x, i):
        for k in Ks:
            if all(x["correct"][str(q)][i] > .5 for q in Ks if q >= k): return k
        return 99
    def order(x):
        return sorted(pick, key=lambda i: (grp[i], settle(x, i)))
    fig, axs = plt.subplots(1, 2, figsize=(9, 6.2), sharey=False)
    cm = ListedColormap(["#f3b8b0", "#008f72"])
    for ax, x, tt in ((axs[0], xo, "Original"), (axs[1], xb, "Fixed model (released)")):
        o = order(x); A = np.array([[x["correct"][str(k)][i] for k in Ks] for i in o])
        ax.imshow(A, cmap=cm, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for y in (19.5, 39.5): ax.axhline(y, color="white", lw=2)
        ax.set_xticks(range(len(Ks)), Ks); ax.set_yticks([9.5, 29.5, 49.5], ["3 objects", "5 objects", "7 objects"])
        ax.set_xlabel("loops"); ax.set_title(tt, fontsize=10)
    fig.suptitle("Logical deduction, 60 questions × 12 loop counts (green = correct)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig10_bbh_barcode.png", dpi=160); plt.close(fig)

open(f"{OUT}/tables.md", "w").write("\n\n".join(tables) + "\n")
print("wrote", sorted(os.listdir(OUT)))
