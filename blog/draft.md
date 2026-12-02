---
layout: post
title: "Each loop is a hop: why Inkling-2-Mini breaks at four loops, and how we fixed it"
date: 2026-12-01
description: "Diagnosing the period-3 limit cycle in Inkling-2-Mini (and LoopRes-Qwen3-1.7B), and a 60M-parameter adapter that turns extra loop passes into depth-scalable multi-hop reasoning."
---

Inkling-2-Mini [1] is an open-weight looped MoE model (26.4B total / ~3.4B active parameters per token; 24 layers, 128 experts with top-8 routing). Layers 0–5 run once as a prelude, layers 6–17 run **three times** with learned cross-pass message gates carrying state between passes, and layers 18–23 decode the output. Like other recurrent-depth transformers [2, 3, 4], the architecture suggests an obvious inference-time lever: increase the loop count `K` at test time to buy more serial computation per token.

In practice, changing `K` from 3 to 4 breaks the model. Perplexity spikes, chain-of-thought math collapses into repetition, and multi-hop accuracy drops below chance. Below we show why this happens: fixed-depth training induces a **period-3 limit cycle** rather than a fixed point (a failure we also replicate on LoopRes-Qwen3-1.7B [10]). We also show why Thinking Machines' own variable-loop sibling [8] only solves half the problem: it stops the crash by collapsing into a lazy fixed point on a weaker base (−5 MMLU, −7.5 HellaSwag, stuck at 2-hop chains). We release a 240 MB adapter (60.1M trainable parameters, 0.23% of total weights, 400 steps on one A40) that retrofits depth scaling directly onto flagship `Inkling-2-Mini`: it removes the cycle, preserves `K=3` benchmarks and full-length CoT across `K=3..8`, and turns extra loops into ~3–4 hops of serial composition per pass.

![Inkling-2-Mini looped MoE architecture](figs/fig0_inkling_arch.svg)
*Inkling-2-Mini's looped MoE architecture (top) and unrolled per-token forward pass (bottom). Running layers 6–17 three times yields 48 effective layers from 24 physical layers; pushing K from 3 to 4 resets the internal state and collapses generation.*

*Setup note: greedy decoding throughout; single seed for the released adapter unless noted; expert weights are dequantized to bf16 with bf16 activations (activation-quantization parity is checked in Notes). Every number traces to a result file in the research log.*

## Three loops good, four loops broken

Evaluating the released checkpoint on WikiText-103 [5] (12 × 1024 test tokens) across `K = 1..10` produces a period-3 sawtooth rather than monotonic degradation:

| loops K | 1 | 2 | **3** | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| WikiText-103 ppl | 18.3 | 13.6 | **7.6** | 11.6 | 10.7 | 8.0 | 11.5 | 10.4 | 8.1 | 11.3 |

Perplexity jumps at `K=4`, recovers nearly to baseline at `K=6`, spikes again at `K=7`, and recovers again at `K=9`.

## What each loop computes: roughly one hop

To isolate serial reasoning depth from retrieval and phrasing, we use shuffled variable-binding chains:

```
qe = 47
zt = qe
ab = 83
...
What is the value of zt? Reply with only the number.
```

A chain of length `n` requires `n` sequential pointer lookups. Each prompt mixes one target chain with three length-matched distractor chains and shuffles all lines so position carries no signal. With no scratchpad tokens allowed, all `n` hops must happen inside the forward pass; guessing uniformly among the four literals in the prompt scores ~0.25.

On the unmodified model (200 problems per cell):

| hops n | K=1 | K=2 | K=3 |
|---|---|---|---|
| 1 | .28 | .97 | 1.00 |
| 2 | .11 | .70 | .97 |
| 3 | .03 | .34 | .82 |
| 4 | .04 | .28 | .61 |
| 5 | .02 | .25 | .38 |

At `K=1` the model barely clears chance on 1-hop chains. At `K=2` it solves 1–2 hops; at `K=3` it solves 3 hops reliably and reaches 61% on 4 hops. Up to the trained depth, each loop extends the solvable frontier by roughly one serial step, matching the algorithmic regime analyzed in looped-transformer theory [6, 7].

Because pass `p` does not condition on future passes, reading out through the coda after every pass inside a single `K=9` forward pass is exact (verified to `0.0000` max logit difference against separate runs). Each row in the table is one forward trajectory observed step by step.

## Past three loops: a period-3 limit cycle

Extending the same trajectory to `K = 4..9`:

| hops n | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 |
|---|---|---|---|---|---|---|---|
| 1 | 1.00 | .35 | .77 | 1.00 | .99 | 1.00 | 1.00 |
| 2 | .97 | .34 | .40 | .87 | .81 | .93 | .88 |
| 3 | .82 | .08 | .19 | .35 | .47 | .58 | .59 |
| 4 | .61 | .04 | .19 | .24 | .28 | .31 | .34 |

At `K=4`, 1-hop accuracy drops from `1.00` to `.35`: the model overwrites an answer it already had. Multiples of three (`K=6, 9`) partially recover, but beyond 2 hops they never match `K=3`.

The internal dynamics explain why. Measuring end-of-core hidden states on WikiText-103:

- **Orthogonal phase jump at pass 3, then reset at pass 4.** Cosine similarity between pass 1 and pass 3 is `0.06`, whereas pass 3 aligns tightly with passes 6 and 9 (`cos = 0.95`). Passes cluster cleanly into `{1, 2, 5, 8}`, `{4, 7, 10}` (`cos = 0.96–0.98`), and `{3, 6, 9}` (`cos = 0.95–0.98`).
- **Message gates close every third pass.** The cross-pass message-to-residual norm ratio `|msg|/|kept|` drops from `~1.0` on passes 2–3 to `0.58` on passes 4, 7, and 10.
- **No convergence.** Relative state change `‖h_{p+1} − h_p‖ / ‖h_p‖` stays above `1.1` on two of every three passes.

Instead of refining toward a fixed point, the loop learned a three-beat clock.

![Original Inkling-2-Mini on variable chains](figs/fig1_orig_hops.png)
*Original Inkling-2-Mini on variable-binding chains (200 problems/cell). Each pass adds ~1 hop up to K=3; K=4 collapses across all depths, with partial recovery at K=6 and K=9.*

## Why it happens (and a replication on LoopRes)

Inkling-2-Mini was trained exclusively at `K=3`. With no pass-index input and no loss at `K ≠ 3`, the message stream is free to encode phase ("which pass am I on?"). Feeding pass 3's state back into layer 6 triggers the pass-1 transition.

Thinking Machines also released a variable-loop research checkpoint (`TML-d24-varloop-research` [8]), trained with `K ∈ [1, 5]`. Its dynamics confirm the mechanism: consecutive-pass cosine similarity reaches `0.998` and WikiText-103 perplexity stays flat (`7.70–7.78`) out to `K=10`, the path-independent fixed-point regime Anil et al. [9] link to depth extrapolation. However, stability alone yields flat compute: on variable chains, the variable-loop sibling solves 1 hop from `K=2`, plateaus at `.56` on 2 hops, and stays near zero on `n ≥ 4` regardless of `K`.

This failure is not specific to Inkling. **LoopRes** [10] retrofits Qwen3-1.7B [11] into a looped transformer using per-step attention-residual keys, trained at a fixed 3 steps with cross-entropy on the final step only. Running the released `LoopRes-Qwen3-1.7B` checkpoint unmodified at `K ≠ 3` requires a rule for missing per-step keys beyond step 3; we tested both clamping to step 3's keys (`clamp`) and cycling through steps 1–3 (`cycle`). Under both rules, NLL on 48 of its own SFT training conversations is sharply lowest at `K=3` (`0.294`) and degrades on either side (`0.333` at `K=4`, `0.901` at `K=6`, `1.469` at `K=8` under `clamp`; `0.310 / 0.702 / 0.591 / 0.893` under `cycle`).

On GSM8K [12] with CoT [13] (`n=50`, greedy, 4096-token budget, `clamp`), strict accuracy (counting only generations that close `</think>`) drops from **72%** at `K=3` to **64%** at `K=4`, **8%** at `K=5`, and **0%** at `K=6` (lenient scoring that falls back to the last number inside truncated thinking gives `76% / 68% / 14% / 0%`). At `K=5`, only 8% of generations close `</think>` (vs. 72% at `K=3`); the rest enter fluent verification loops (`"So, the answer is 120,000. So, the answer is 120,000. ..."`), mirroring Inkling's `K=4` failure.

![LoopRes off its training depth](figs/fig6_loopres_depth.png)
*LoopRes-Qwen3-1.7B evaluated off its trained depth (K=3). Left: reply NLL on 48 SFT conversations under clamp vs. cycle key rules. Right: GSM8K CoT accuracy (n=50, 4096-token cap), showing strict accuracy (closed `</think>`), lenient fallback, and completion rate.*

The real target is therefore twofold: eliminate the cycle *and* ensure extra passes do useful work on deeper problems while remaining harmless on shallow ones.

## Unwinding the cycle is easy; making depth useful is harder

Our first experiment trained only the 28.4M cross-pass routing weights (the 48 message gates plus the cross-pass message query, about 0.11% of total weights / 0.8% of active weights) on WikiText-103 with a random loop count `P ~ U[4, 8]`, applying per-pass cross-entropy plus KL divergence [14, 15] to the frozen original model at `K=3`. The period-3 cycle vanished within **50 steps**, and by 300 steps perplexity was flat from `K=2` to `K=10` (`8.05 → 7.74 → 7.82`).

That quick fix exposed two evaluation traps:

1. **Perplexity hides shifted peaks.** Putting the loss on the *final* loop only achieved the best WikiText perplexity of any early run (`7.37` at `K=4`, beating the original's `7.64`). Yet on no-CoT arithmetic it scored `0.38` at `K=3`, **`0.92` at `K=4`**, and `0.31` at `K=5`. It had not learned a fixed point for arithmetic; it had simply shifted the single good pass from 3 to 4.
2. **Convergence without capacity produces flat compute.** Mixing arithmetic into routing-only per-pass training stabilized it completely (`0.99` in-distribution / `0.36` OOD across every `K = 3..10`, vs. `0.91 / 0.27` at `K=3` only for the original), but every loop count past 2 scored identically. Updating only message gates can route existing features; it cannot add per-pass computation.

## Teaching "more loops = more hops"

To make accuracy climb with `K`, we changed three pieces:

1. **Trainable capacity inside the loop.** Alongside the 28.4M full-weight cross-pass message gates and message query, we added rank-64 LoRA [16] to all five looped attention projections (query, key, value, output, and output-gate; 17.5M params). Because the looped layers have no dense MLP (all FFN weights sit inside packed NVFP4 routed experts), we also hooked a 256-dim bottleneck MLP (`Linear(d → 256) → SiLU → Linear(256 → d)`; 14.2M params) in parallel with each looped MoE block. Both additions are zero-initialized, so step 0 is bit-identical to the base model. Together with the message gates, this gives **60.1M trainable parameters** (0.23% of total weights, 240 MB in fp32).
2. **Depth-aligned chain supervision.** On variable-chain batches of length `n ∈ [1, 12]`, we run `P = n + U{0, 1, 2}` passes and supervise answer-token cross-entropy at every pass `p ≥ n`, teaching the core to reach the answer by pass `n` and hold it.
3. **Variable depth + truncated BPTT + general replay.** Text batches sample `P` up to 16 with truncated backpropagation through time (TBPTT) [17] over the last 6 passes, mixing FineWeb-Edu, Python, GSM8K, and UltraChat alongside chains and arithmetic.

![Where the 60.1M adapter slots inside one looped layer](figs/fig0_adapter_layer.svg)
*Inside one looped decoder layer (layers 6–17). Frozen base weights (99.77%, blue) stay untouched; the 60.1M trainable adapter (green) consists of full-weight cross-pass message gates, rank-64 attention LoRA, and a parallel 256-dim bottleneck MLP hooked alongside the sparse MoE FFN.*

Starting first from the variable-loop sibling (our sibling-based prototype, trained for 400 steps), accuracy rises with `K` and extrapolates well past the `n ≤ 12` training cap (100 problems/cell):

| hops n | K=1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| 8 | .36 | .82 | .98 | .99 | .99 | 1.00 | 1.00 | 1.00 | .99 |
| 16 | .21 | .20 | .58 | .84 | .93 | .93 | .90 | .89 | .89 |
| 24 | .14 | .22 | .21 | .54 | .91 | .92 | .84 | .80 | .74 |
| 32 | .18 | .22 | .27 | .29 | .61 | .78 | .80 | .77 | .69 |

The saturation pass scales cleanly with chain length at roughly **3–4 hops per pass** (up from ~1), reaching `.92–.93` on 24 hops and `.83` peak (K=9; `.80` at K=12) on 32 hops before decaying gently to `.69` by `K=20`, a much later, softer version of the overthinking decay noted in Ouro and STARS [4, 18].

Two matched controls isolate the role of variable-depth looping. With identical trainable parameters and data, a `K=1` student saturates at `n=6` (`.93`; dropping to `.60` at `n=8` and `.37` at `n=12`), while a fixed `K=3` control reaches `n=12` (`.77`) but collapses at `K=4` (`.57` on `n=8`, WikiText ppl `11.55`).

However, this sibling-based prototype inherited two regressions from its base and data mix: the variable-loop sibling already trailed Inkling-2-Mini by ~5–7 points on HellaSwag (`.667` vs. `.720`; prototype `.645`), and training on terse GSM8K human reference solutions (~70 tokens) truncated CoT outputs from ~200 to ~70 tokens (dropping GSM8K CoT accuracy to `77–82%`). A second random seed also shifted single-task scores by up to 6–7 points (e.g., CLUTRR K=3 `.243` vs. `.313`), setting our noise floor.

## Applying the recipe to Inkling-2-Mini

To get a drop-in upgrade for the released `Inkling-2-Mini`, we applied the same 60.1M-parameter adapter directly to the released checkpoint for 400 steps on one A40 (33.1 GB peak VRAM, ~5.0 hours).

### Loss function, training recipe, and why each choice was made

Each step runs `P` passes through the looped core, backpropagating only through the last 6 passes (TBPTT), and reads out logits through the frozen coda at a supervised pass set `R` (intersected with `{p > P - 6}` so every supervised pass receives gradients):

```
Text / CoT steps (234 of 400 steps; P ~ U[3, 8]; R = {3, ..., P}):
  L_text  = (1 / |R|) * sum_{p in R} [ 0.3 * CE_p + 0.7 * KL(p_base,K=3 || p_p) ] + L_hinge

Chain steps (every 4th step, 100 steps; n ~ U[1, 12]; P = n + U{0, 1, 2} <= 14; R = {n, ..., P}):
  L_chain = (1 / |R|) * sum_{p in R} CE_p(answer tokens) + L_hinge

Arithmetic steps (every 6th step, 66 steps; P ~ U[3, 8]; R = {3, ..., P}):
  L_arith = (1 / |R|) * sum_{p in R} CE_p(answer tokens) + L_hinge

Monotonicity hinge (weight 1.0, applied on all steps):
  L_hinge = sum_{p, p+1 in R} ReLU(CE_{p+1} - CE_p)
```

None of these knobs are arbitrary. Each choice comes directly from an earlier failure mode or an architectural constraint of Inkling-2-Mini:

- **Why these three trainable modules (and two learning rates)?** Our routing-only runs showed that the period-3 clock lives in the 28.4M cross-pass message gates, but updating routing weights alone produces flat accuracy across `K`. Rank-64 attention LoRA gives the loop trainable pointer-chasing attention capacity. Because layers 6–17 have no dense MLP (all FFN weights sit inside 128 packed NVFP4 experts), a parallel 256-dim bottleneck MLP restores dense per-pass FFN compute without touching the quantized experts. Message gates train at a conservative `1e-4` LR because they are pretrained weights carrying `K=3` behavior; the zero-initialized LoRA and MLP adapters train from scratch at `2e-4`.
- **Why supervise only from pass 3 onward (leaving passes 1 and 2 unconstrained)?** In the original model, passes 1 and 2 are intermediate working states (`cos(h_1, h_3) = 0.06`; WikiText ppl `18.3` and `13.6`). Supervising from pass 1 forces the model to compress answers into early passes, producing a flat pass-2 fixed point like the variable-loop sibling. Leaving passes 1 and 2 unconstrained preserves Inkling's native 3-pass ramp-up and only enforces stability from pass 3 onward.
- **Why `0.3 CE + 0.7 KL` instead of CE-only?** Our CE-only prototype drifted from the base distribution on HellaSwag and style. Making KL to the original `K=3` output dominant (`0.7`) on every pass `p >= 3` anchors `K=3..8` to what `Inkling-2-Mini` already knows, while `0.3 CE` still lets the model fit the replay mix and CoT traces. Computing the KL teacher needs no second model in memory: under `no_grad`, we simply disable the LoRA and MLP branches and temporarily swap in the original 28.4M gate weights.
- **Why `P ~ U[3, 8]` on text, `P = n + U{0, 1, 2}` on chains, and 6-pass TBPTT?** Combining the KL teacher forward pass with deeper unrolls (`P <= 16` and `n <= 32`) ran out of memory on a 44 GB A40 in an earlier deeper-unroll attempt. Capping text depth at `U[3, 8]` and truncating gradients to the last 6 passes keeps peak memory at 33.1 GB while covering the practical inference range (`K = 3..8`), and depth-aligned chains still exercise unrolls up to `P = 14`. Supervising chains from pass `n` through `n + {0, 1, 2}` gives an explicit timing signal ("solve `n` hops by pass `n`, then hold for extra passes") that plain variable-`K` training lacks.
- **Why uniform pass weights and the monotonicity hinge?** Weighting early passes more heavily (as in our first routing-only run) prioritizes shallow passes over late-pass stability. Uniform weights treat every pass in `R` equally, and `ReLU(CE_{p+1} - CE_p)` directly penalizes any pass whose loss rises above the previous pass without over-damping useful state updates (unlike the explicit state-contraction penalty discussed below).
- **Why mix chains (every 4th), arithmetic (every 6th), and 50% own `K=3` CoT traces for 400 steps?** Text-only fine-tuning degrades skills absent from the training mix (no-CoT arithmetic fell ~30 points in our first routing-only run even as perplexity improved). Mixing arithmetic every 6th step (batch size 32) keeps it flat across `K`; chains every 4th step (batch size 6, bounded by fp32 200k-vocab logit memory on A40) teach serial depth; and the remaining 234 text steps prevent forgetting. (Because multiples of 6 are always even and `step - 1` divisible by 4 is always odd, chain and arithmetic steps never collide.) Half of the text steps pack the base model's own correct `K=3` CoT solutions (1,500 GSM8K train + 500 MATH L1–3) specifically to counter the terse-reference CoT shortening seen in the sibling prototype (~70 tokens) and our no-CoT-trace ablation (153→100 tokens). We stop at 400 steps because the cycle unwinds in ~50 steps and chain extrapolation saturates between steps 200 and 400.

| Setting | Value (released adapter) |
|---|---|
| Trainable parameters | 60.08M fp32 (28.31M message gates + 0.11M query + 17.50M LoRA r=64 + 14.16M 256-d MLP) |
| Optimizer & schedule | AdamW (`betas=(0.9, 0.95)`, `weight_decay=0.0`), cosine decay, 20-step warmup, grad clip `1.0` |
| Learning rates | `1e-4` (message gates/query), `2e-4` (LoRA & bottleneck MLP) |
| Training budget | 400 steps on 1× A40 (44 GB), 33.1 GB peak VRAM, TBPTT = last 6 passes, uniform pass weights |
| Step cadence | 234 text/CoT steps (`1 × 1024` tok, 50% own CoT traces), 100 chain steps (batch size 6), 66 arithmetic steps (batch size 32) |

![Macro loop and dual training supervision](figs/fig0_arch.svg)
*Macro loop architecture and dual supervision schedule: text/CoT steps anchor passes `p ≥ 3` to the original `K=3` teacher with `0.3 CE + 0.7 KL`, while depth-aligned chain steps supervise answer tokens from pass `n` onward.*

### Variable chains

Where the original model peaks at 4 hops (`.61` at `K=3`, `.04` at `K=4`), the released adapter reaches **`.94` on 12 hops by `K=3`**, **`.96` on 16 hops by `K=5`**, **`.87` on 24 hops by `K=6–7`**, and **`.75` on 32 hops by `K=8`**.

![Variable chains before and after](figs/fig9_hops_before_after.png)
*Hop × loop accuracy grids for Original Inkling-2-Mini (left, 200/cell) vs. the released adapter (right, 100/cell). The period-3 collapse disappears and the solvable frontier shifts from ~1 hop/loop to ~3–4 hops/loop.*

![Long chains by number of loops](figs/fig3_hops_long.png)
*Accuracy across loops on 3–24 hop chains. The released adapter (solid dark green) and no-CoT-trace ablation (dashed) climb with K and hold up to the training length (12 hops), with gentle late decay on 16–24 hop OOD chains (e.g., 24 hops: .87 at K=6–7 → .61 at K=16). Inkblot-2-mini (orange) stabilizes K=4 then declines.*

### Standard benchmarks (no regression)

On MMLU [19] (`n=570`), ARC-Challenge [20] (`n=400`), and HellaSwag [21] (`n=400`), scored via candidate log-probabilities, the released adapter stays within 3.5 points of the original's `K=3` baseline across every loop count from `K=3` to `K=12`, whereas the original loses up to 28 points at `K=8`:

| benchmark | original, K=3 | original, K=8 | fixed, best (K) | fixed, K=12 |
|---|---|---|---|---|
| MMLU (570) | .800 | .553 | .798 (4) | .774 |
| ARC-C (400) | .935 | .830 | .955 (3–4) | .922 |
| HellaSwag (400) | .720 | .443 | .705 (7) | .700 |

![Everyday benchmarks by number of loops](figs/fig4_natural.png)
*Logprob multiple-choice accuracy across K=1..12 on MMLU, ARC-C, HellaSwag, and CLUTRR [30] (18-way kinship reasoning, n=518). On CLUTRR, the fixed model avoids the K=4 crash (.278 at K=3 → .241 at K=12) but does not improve past K=3.*

### Chain-of-thought GSM8K & comparison with Inkblot-2-mini

On 128 GSM8K test problems with greedy CoT decoding:

| model | K=3 | K=4 | K=6 | K=8 |
|---|---|---|---|---|
| original | 95% | **5%** | 94% | n/a |
| fixed model (released) | 96% | 96% | 96% | 95% |
| Inkblot-2-mini | 95% | 97% | 94% | 93% |

At `K=4`, the original model enters repetition loops on 91% of problems (mean length 1,410 tokens). The released adapter maintains `95–96%` accuracy and full ~185–207 token reasoning chains across `K = 3..8`, whereas omitting self-generated CoT traces causes reasoning to shorten (`153 → 100` tokens) and accuracy to dip slightly (`96% → 92%`).

![GSM8K CoT accuracy and answer length](figs/fig2_cot_gsm8k.png)
*GSM8K CoT (n=128, greedy). Left: accuracy vs. loops. Right: mean generated tokens (log scale), separating original's K=4 repetition blowup (1,410 tok), the sibling prototype's terse-data truncation (~70 tok), the no-trace ablation's shortening (153→100 tok), and the released adapter's stable ~200-token CoT.*

**Inkblot-2-mini** [22] is an independent community fix that applies a closed-form null-space Cholesky solve (FP-Solve) on 168 loop-control tensors to align pass 4 to pass 3, followed by GSPO [23] RL on math over 326 control tensors. On CoT GSM8K, Inkblot matches our model all the way to `K=8` (`95 / 97 / 93 / 94 / 93%` at `K = 3/4/5/6/8`, mean 182 tokens at `K=8`). The two methods diverge cleanly on non-CoT multi-step tasks and pointer chains: Inkblot stabilizes `K=4` (3-hop chains `.93 → .89`), then degrades from `K=5` onward (down to `.40` by `K=10`) and never solves chains beyond ~4 hops. Repairing the pass-3→4 handoff suffices for CoT stability; depth-aligned supervision with added loop capacity is what makes passes 5+ compute additional steps.

## Real multi-step benchmarks (no CoT)

To check transfer beyond synthetic chains, we evaluated four published multi-step benchmarks from BIG-Bench Hard [24] (`n=250` per sub-config) and MuSiQue [25] (`n=450` answerable 2–4 hop questions with gold paragraphs, strict exact match), all **without CoT**:

| best score (score at K=12) | original | Inkblot | variable-loop sibling | fixed model |
|---|---|---|---|---|
| BBH Boolean expressions (250) | .74 (.55) | .72 (.60) | .68 (.64) | **.81 (.81)** |
| BBH Logical deduction 3/5/7 (750) | .76 (.58) | .75 (.43) | .71 (.71) | **.82 (.78)** |
| BBH Object tracking 3/5/7 (750) | .25 (.23) | .24 (.22) | .22 (.22) | **.38 (.29)** |
| MuSiQue 2–4 hop EM (450) | .42 (.23) | .43 (.23) | .52 (.48) | .52 (.47) |

![Published multi-step benchmarks by number of loops](figs/fig5_bench_hops.png)
*No-CoT accuracy across K=1..12. Dotted lines mark random chance (0.50 on Boolean expressions; 0.225 average across 3/5/7 objects on Logical deduction and Object tracking).*

The behavioral signatures carry over from variable chains:

- **Monotonic depth scaling on Boolean expressions:** Nested `not`/`and`/`or` evaluation is pure serial depth, and the released adapter climbs steadily from **67%** (`K=1`) to **74%** (`K=3`) to **81%** (`K=12`).
- **Breaking above chance on Object tracking:** Original, Inkblot, and the variable-loop sibling all sit at the `0.225` chance floor across every `K`, while the released adapter rises to `.38` at `K=4` (`.29` at `K=12`).
- **Limits of transfer:** On Logical deduction and MuSiQue, gains arrive by `K=3–4` and plateau (the variable-loop sibling matches our `.52` on MuSiQue, and strict EM partly reflects formatting). Two other BBH tasks, Web of Lies (~.50) and Multi-Step Arithmetic (~.00–.02), remain unsolvable without CoT for all models.

Inspecting greedy short generations on 28 items (logic, boolean, MuSiQue) at `K = 3, 4, 12` highlights how each model fails off-depth (count of clean, in-format short replies):

| model | K=3 | K=4 | K=12 |
|---|---|---|---|
| original | 28 / 28 | 11 / 28 | 18 / 28 |
| Inkblot | 28 | 26 | 17 |
| variable-loop sibling | 21 | 22 | 19 |
| fixed model | 28 | 28 | 28 |

At `K=4`, the original model either loops (`"The Boston Globe Boston Globe Boston Globe ..."`) or outputs mangled intermediate hops: on a 4-hop MuSiQue question whose answer is `1989`, it writes `"The country that hosted the tournament is Myanmar"`, conflating the step-1 tournament host (Thailand) with the intermediate bridge entity (Myanmar, bordering Thailand and Laos). Inkblot starts ignoring the no-CoT instruction by `K=12`, and the variable-loop sibling drops formatting on harder puzzles at every `K`.

Per-item trajectory tracking on BBH Logical deduction (750 items) makes the stability gap concrete. Between `K=3` and `K=12`, the original model flips its answer **4.46 times per question** on average, compared to **0.55 flips** for the released adapter.

![Per-item trajectories on BBH logical deduction](figs/fig10_bbh_barcode.png)
*Item-level correctness across K=1..12 on 60 sampled BBH Logical deduction questions (20 each of 3, 5, and 7 objects), sorted within each group by settle-K. Original exhibits vertical period-3 stripes (4.46 flips/item); the fixed model locks in by K=2–3 (0.55 flips/item).*

The adapter is not a strict dominance upgrade on every item: at each model's best `K` on Logical deduction, the released adapter solves 82 items the original misses and misses 43 the original solves. Meanwhile, our two nearly identical variants (with and without CoT traces) disagree on 83 of 750 items at equal overall accuracy, reinforcing that 1–2 point deltas on single benchmarks are noise.

## Inside the loop

Plotting the full pass × pass cosine similarity matrix of end-of-core hidden states on WikiText-103 reveals the exact dynamical shift across all four models:

![Pairwise cosine similarity between loop states](figs/fig8_cos_matrix.png)
*Pairwise cosine similarity `cos(h_p, h_q)` of end-of-core states on WikiText-103. Original forms a period-3 plaid; the variable-loop sibling collapses immediately into a near-constant state from pass 2; Inkblot breaks the cycle at pass 3–4; the released adapter preserves the native pass-2→3 jump and converges smoothly from pass 4 onward.*

![Relative state change per loop](figs/fig7_dynamics.png)
*Relative step size `‖h_{p+1} − h_p‖ / ‖h_p‖` on WikiText-103 (log scale).*

Because passes 1 and 2 were left unconstrained during training, the released adapter retains the original's pass-2→3 feature jump (relative change `1.16`), continues making substantive updates through passes 4–8 (`0.41 → 0.06`, matching where long-chain accuracy rises), and then settles (`cos(h_p, h_{p+1}) = 0.998` by pass 10). By contrast, Inkblot settles partway and keeps drifting (relative change `~0.11–0.14` at `K=8..12`), matching its slow non-CoT decay.

## Putting it together: why not just use the variable-loop sibling or Inkblot?

Viewed side by side, each of the four checkpoints lands in a distinct dynamical and capability regime:

| | Inkling-2-Mini (original) | Variable-loop sibling | Inkblot-2-mini | **Fixed model (released)** |
|---|---|---|---|---|
| **Loop dynamics** | Period-3 limit cycle | Lazy fixed point (flat from K=2) | Breaks K=4, drifts K≥5 | Refines K=3–8, then converges |
| **MMLU / ARC / HellaSwag** (best) | **.800 / .935 / .720** | .753 / .932 / .667 *(weaker base)* | .791 / .938 / .645 *(decays K≥5)* | **.798 / .955 / .705** *(holds to K=12)* |
| **CoT GSM8K** (K=3 / 4 / 6 / 8) | 95 / **5** / 94 / n/a | 95 / 95 / 95 / 97% | 95 / 97 / 94 / 93% | **96 / 96 / 96 / 95%** |
| **Variable chains** (max depth) | 4 hops (.61 at K=3), then crashes | 2 hops (.56); ≤.03 at ≥4 hops | 4 hops (.68), decays K≥5 | **16 hops (.96), 32 hops (.75)** |
| **BBH Bool / Logic / Track** (best) | .74 / .76 / .25 *(cycles)* | .68 / .71 / .22 *(flat; chance track)* | .72 / .75 / .24 *(decays)* | **.81 (monotone) / .82 / .38** |
| **Clean short format** (K=3 / 4 / 12) | 28 / 11 / 18 | 21 / 22 / 19 | 28 / 26 / 17 | **28 / 28 / 28** |

This is the practical "so what" beyond Inkling-2-Mini itself. Stability and test-time compute scaling are separate problems: pretraining with random `K` on ordinary text (as in the variable-loop sibling) avoids the crash only by converging to a static pass-2 representation on a weaker base, while pass-alignment + RL (Inkblot) stabilizes CoT math without teaching passes 5+ to compute deeper steps. Retrofitting a 0.23% KL-anchored adapter with depth-aligned supervision onto a strong fixed-`K` checkpoint shows you don't need to retrain from scratch to turn a phase clock into a convergent iterative solver, and you don't have to sacrifice the flagship model's base capabilities to do it.

## Ablation: how much of the recipe is actually needed?

Because our released adapter accumulated pieces across earlier experiments (the custom parallel bottleneck MLP, the monotonicity hinge, and the separate no-CoT arithmetic stream), we ran two follow-up checks on the same A40 setup to separate what is load-bearing from what is optional:

1. **Inference knockout on the released adapter.** Keeping the 28.4M message gates intact, we zeroed out either the 14.2M parallel MLP ("without MLP") or the 17.5M attention LoRA ("without LoRA") at test time.
2. **A minimal training run (45.9M params, 24% smaller).** We trained from scratch for 400 steps while dropping all three extra pieces at once (no bottleneck MLP, no monotonicity hinge, and no separate arithmetic stream), leaving only message gates + standard rank-64 attention LoRA, plain `0.3 CE + 0.7 KL`, and two data streams (text/CoT replay + depth-aligned chains).

| benchmark (best acc across K) | Released adapter (60.1M) | Without MLP (knockout) | Without LoRA (knockout) | Minimal recipe (45.9M, trained) |
|---|---|---|---|---|
| 16-hop chains (A40) | .93 | .95 | .78 | .90 |
| 24-hop chains (A40) | .88 | .78 | **.47** | .76 |
| 32-hop chains (A40) | .63 | .60 | **.32** | .64 |
| BBH Boolean expressions | .81 (K=12) | .78 (K=10) | .79 (K=8) | .78 (K=8; .74 at K=12) |
| BBH Logical deduction | .82 | .81 | .79 | .79 |
| BBH Object tracking | .37 | .37 | .35 | .35 |
| MuSiQue (strict EM) | .52 | n/a | n/a | .52 |
| MMLU / ARC / HellaSwag (fast path) | .80 / .95 / .72 | n/a | n/a | .81 / .95 / .72 |
| CoT GSM8K (`K=3 / 4 / 6 / 8`) | 96 / 96 / 96 / 95% | n/a | n/a | **95 / 96 / 96 / 96%** |

![Ablation: inference knockout on released adapter vs. minimal recipe](figs/fig11_ablation.svg)
*Component ablation on identical A40 evaluation runs. Zeroing attention LoRA (red) breaks deep 24–32 hop chains, whereas zeroing the parallel bottleneck MLP (light green) or training the minimal recipe without the MLP, hinge, or arithmetic stream (blue) preserves nearly the entire capability profile.*

Two conclusions fall out cleanly:

- **Attention LoRA is the primary engine of deep multi-hop chasing.** Knocking out LoRA at inference time drops the released adapter from `.88` to `.47` on 24-hop chains and from `.63` to `.32` (near chance) on 32-hop chains, whereas knocking out the parallel bottleneck MLP leaves 16-hop (`.95`) and 32-hop (`.60`) accuracy intact and costs only 10 points on 24 hops.
- **Most of the recipe simplifies away cleanly.** Dropping the custom bottleneck MLP hook, the monotonicity hinge, and the arithmetic stream all at once matches the full released adapter on MMLU/ARC/HellaSwag (`.81 / .95 / .72`), MuSiQue (`.52`), CoT GSM8K (`96%` flat through `K=8` at 187–210 tokens), 32-hop chains (`.64`), and internal convergence dynamics (`cos(h_p, h_{p-1}) = 0.998` by pass 11). The extra pieces are not useless, as they buy a small margin on 24-hop OOD chains (`.88` vs. `.76`) and keep BBH Boolean expressions rising monotonically to `K=12` (`.81` vs. peaking at `.78` at `K=8`), but the core mechanism is just **message gates + attention LoRA + variable-depth KL anchoring + depth-aligned chains + own-CoT replay**.

## What didn't work

- **Label-free adaptive halting.** Because different items peak at different `K`, we tested zero-shot stopping rules (prediction unchanged for 2 passes [28]; max-probability confidence thresholds [26, 27]) and majority voting across passes. Stability-2 saves ~1 pass at roughly matched accuracy, and majority vote lands within ±3 points of the best fixed `K`, but no heuristic beat picking a fixed `K`. An oracle per-item depth selector gains 5–11 points, confirming that useful per-item variance exists, though extracting it requires a learned halting head rather than output-confidence proxies.
- **Explicit state-contraction regularization.** Adding a finite-difference contraction term `0.1 · ‖h_P − h_{P-1}‖² / ‖h_P‖²` (in the spirit of Jacobian/spectral-radius regularization [18]) slowed hops-per-pass on chains (`n=16` at `K=5`: `.48` vs. `.88` without it) while slightly hurting natural benchmarks (HellaSwag −2, CLUTRR −3). Variable-depth KL supervision already converged without explicit contraction pressure.
- **Extra loops on knowledge-heavy tasks.** Depth-aligned chain training stabilized MMLU, ARC, and HellaSwag across `K=3..12`, but extra passes added at most ~1 point past `K=3`. Consistent with Ouro [4], recurrence primarily helps multi-step manipulation rather than single-step fact retrieval.

## Inference cost vs. loop count

Because only layers 6–17 loop, effective depth scales as `12 + 12K` (48 layers at `K=3`, 84 at `K=6`, 108 at `K=8`) rather than linearly in `K`. Measured on an RTX 5090 with greedy decoding (200 new tokens, 115-token prompt, using our research chunked-expert path rather than production NVFP4 kernels):

| loops K | effective layers | batch 1 (ms/tok) | batch 1 (tok/s) | batch 16 (tok/s) | cost vs. K=3 (batch 1) | peak VRAM (batch 1 / 16) |
|---|---|---|---|---|---|---|
| 1 | 24 | 148 | 6.8 | 83.7 | 0.46× | 18.3 / 18.8 GB |
| **3** | **48** | **320** | **3.1** | **41.3** | **1.00×** | **18.3 / 19.3 GB** |
| 4 | 60 | 404 | 2.5 | 32.8 | 1.26× | 18.3 / 19.5 GB |
| 6 | 84 | 580 | 1.7 | 22.6 | 1.81× | 18.3 / 20.0 GB |
| 8 | 108 | 750 | 1.3 | 17.3 | 2.34× | 18.4 / 20.5 GB |

Doubling loops from `K=3` to `K=6` costs ~1.8× wall-clock time and adds ~0.7 GB of KV-cache VRAM at batch size 16.

## Takeaways

1. **Fixed-`K` training learns a phase clock, not a fixed point.** Both Inkling-2-Mini and LoopRes-Qwen3-1.7B collapse immediately off their trained depth. Sampling `K` during post-training unwinds the cycle in ~50–300 steps.
2. **Stability and depth scaling are separate objectives.** Updating routing weights alone fixes the cycle (and FP-Solve + RL fixes CoT math), but making extra passes solve harder serial problems required trainable attention LoRA inside the core paired with depth-aligned supervision (our minimal-recipe ablation confirms the parallel MLP, monotonicity hinge, and arithmetic stream are secondary).
3. **Anchor to the base model and replay its own CoT.** Moving from the variable-loop sibling to `Inkling-2-Mini` with `0.7·KL` anchoring from pass 3 recovered HellaSwag, and mixing 50% self-generated `K=3` CoT traces prevented the terse-solution length collapse seen in the sibling prototype and the no-trace ablation.
4. **Watch the noise floor.** Across random seeds on our sibling prototype, benchmark scores shifted up to 6–7 points, and even changing batch size on the fast expert path flips 2–4% of individual MC answers. What robustly survives is qualitative: no period-3 collapse, intact CoT to `K=8`, ~3–4 hops/pass scaling on chains, and monotonic gains on BBH Boolean expressions.

## Notes

**Activation quantization.** Inkling-2-Mini ships NVFP4 expert weights in layers 0–19 and MXFP8 [29] in layers 20–23, and its quantization config specifies matching activation quantization (`W4A4` / `W8A8`). Our training and main evals dequantize weights and keep activations in bf16 (`W4A16`). Emulating the specified per-token NVFP4 (block 16, e4m3, `fouroversix_mae`) and MXFP8 (block 32, ue8m0) activation rounding moved every score of the released adapter across `K=1..8` by ≤2.0 points and every original `K=3` score by ≤3.0 points (off-depth original cells shifted up to 5.25 points, e.g. HellaSwag at `K=4`, while the `K=4` collapse persisted and the fixed model remained flat).

**Weights & code.** The 240 MB adapter (`adapter.safetensors`) and a standalone inference script are on Hugging Face at [joseveda/Inkling-2-Mini-Loops](https://huggingface.co/joseveda/Inkling-2-Mini-Loops).

## References

1. Thinking Machines. *Inkling-2-Mini* (model card). https://huggingface.co/thinkingmachines/Inkling-2-Mini
2. M. Dehghani, S. Gouws, O. Vinyals, J. Uszkoreit, Ł. Kaiser. Universal Transformers. ICLR 2019. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819)
3. J. Geiping et al. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn). 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)
4. R.-J. Zhu et al. Scaling Latent Reasoning via Looped Language Models (Ouro). 2025. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)
5. S. Merity, C. Xiong, J. Bradbury, R. Socher. Pointer Sentinel Mixture Models (WikiText-103). ICLR 2017. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
6. A. Giannou et al. Looped Transformers as Programmable Computers. ICML 2023. [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)
7. N. Saunshi et al. Reasoning with Latent Thoughts: On the Power of Looped Transformers. ICLR 2025. [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)
8. Thinking Machines. *TML-d24-varloop-research* (variable-loop research checkpoint). https://huggingface.co/thinkingmachines/TML-d24-varloop-research
9. C. Anil et al. Path Independent Equilibrium Models Can Better Exploit Test-Time Computation. NeurIPS 2022. [arXiv:2211.09961](https://arxiv.org/abs/2211.09961)
10. X. Zhao et al. Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals (LoopRes). 2026. [arXiv:2611.31094](https://arxiv.org/abs/2611.31094); checkpoint https://huggingface.co/oahzxl/LoopRes-Qwen3-1.7B
11. Qwen Team. Qwen3 Technical Report. 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
12. K. Cobbe et al. Training Verifiers to Solve Math Word Problems (GSM8K). 2021. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
13. J. Wei et al. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
14. S. Kullback, R. A. Leibler. On Information and Sufficiency. *Annals of Mathematical Statistics* 22(1), 1951.
15. G. Hinton, O. Vinyals, J. Dean. Distilling the Knowledge in a Neural Network. 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
16. E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
17. R. J. Williams, J. Peng. An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories. *Neural Computation* 2(4), 1990.
18. X.-W. Yang et al. Stabilizing Recurrent Dynamics for Test-Time Scalable Latent Reasoning in Looped Language Models (STARS). ICML 2026. [arXiv:2605.26733](https://arxiv.org/abs/2605.26733)
19. D. Hendrycks et al. Measuring Massive Multitask Language Understanding (MMLU). ICLR 2021. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
20. P. Clark et al. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. 2018. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457)
21. R. Zellers et al. HellaSwag: Can a Machine Really Finish Your Sentence? ACL 2019. [arXiv:1905.07830](https://arxiv.org/abs/1905.07830)
22. eelbaz. *Recursive-Self-Improving-Loopers* (Inkblot-2-mini). https://github.com/eelbaz/Recursive-Self-Improving-Loopers; model https://huggingface.co/Ex0bit/Inkblot-2-mini
23. C. Zheng et al. Group Sequence Policy Optimization (GSPO). 2025. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
24. M. Suzgun et al. Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them (BIG-Bench Hard). Findings of ACL 2023. [arXiv:2210.09261](https://arxiv.org/abs/2210.09261)
25. H. Trivedi, N. Balasubramanian, T. Khot, A. Sabharwal. MuSiQue: Multihop Questions via Single-hop Question Composition. TACL 2022. [arXiv:2108.00573](https://arxiv.org/abs/2108.00573)
26. A. Graves. Adaptive Computation Time for Recurrent Neural Networks. 2016. [arXiv:1603.08983](https://arxiv.org/abs/1603.08983)
27. A. Banino, J. Balaguer, C. Blundell. PonderNet: Learning to Ponder. 2021. [arXiv:2107.05407](https://arxiv.org/abs/2107.05407)
28. W. Zhou et al. BERT Loses Patience: Fast and Robust Inference with Early Exit (PABEE). NeurIPS 2020. [arXiv:2006.04152](https://arxiv.org/abs/2006.04152)
29. B. D. Rouhani et al. Microscaling Data Formats for Deep Learning. 2023. [arXiv:2310.10537](https://arxiv.org/abs/2310.10537)
30. K. Sinha et al. CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text. EMNLP 2019. [arXiv:1908.06177](https://arxiv.org/abs/1908.06177)
