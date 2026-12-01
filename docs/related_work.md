# Related work: looped and recurrent-depth transformers, and what it means for Inkling-2-Mini

Compiled 2026-11-29. Each paper listed here was checked by web search or by reading its arXiv/venue page in this session. For the 2026 preprints I read only the abstract or a summary page, so **[abstract-only]** means the numbers come from the abstract and the full paper was not read. **[not verified]** marks claims I could not confirm. Six canonical older papers were cited from memory without a search in this session: Universal Transformer, ACT, DEQ, the Schwarzschild et al. 2021 paper, Coconut and LayerSkip. They are marked †.

## Our setup in one paragraph

Inkling-2-Mini loops layers 6-17 three times, and cross-pass message gates carry the previous pass's states forward. The model was trained only at K=3. When we run it at K>3 it falls into a **period-3 limit cycle**: pass 4 behaves like a restart. A sibling model trained with 1-5 passes converges to a fixed point instead. We post-train with LoRA plus an adapter, per-pass deep supervision, random K, truncated BPTT and synthetic binding-chain tasks. This makes accuracy rise with K and then plateau. Transfer to ProofWriter and CLUTRR is weak, and HellaSwag regresses.

---

## 1. Looped, recurrent-depth and universal transformers

**Universal Transformer** (Dehghani et al., ICLR 2019, [arXiv:1807.03819](https://arxiv.org/abs/1807.03819))† ties weights across depth and adds per-position ACT halting. It established weight-tied depth recurrence for transformers. Its halting was ACT-style and it reported no depth extrapolation.

**ACT** (Graves 2016, [arXiv:1603.08983](https://arxiv.org/abs/1603.08983))† learns a halting unit with a ponder-cost penalty. It is known to be sensitive to the ponder-cost hyperparameter, which is the main motivation for PonderNet.

**PonderNet** (Banino, Balaguer, Blundell; ICML 2021 AutoML workshop, [arXiv:2107.05407](https://arxiv.org/abs/2107.05407)) makes halting probabilistic. The loss is the halting-probability-weighted sum of per-step losses plus β·KL(p_halt ‖ Geometric(λ_p)). It reports extrapolation on parity where ACT fails. **This is the closest prior art to our per-pass deep supervision.** Our loss is PonderNet's loss with a fixed rather than learned weighting.

**Huginn / recurrent depth** (Geiping et al. 2025, [arXiv:2502.05171](https://arxiv.org/abs/2502.05171)). The model is 3.5B parameters, trained on 800B tokens, with a prelude, a recurrent block and a coda. Facts I checked in the HTML:
- **Random iteration count per sequence:** log-normal-Poisson with mean r̄=32. Most samples fall below the mean and a heavy tail of long samples remains.
- **Truncated BPTT:** gradient through the last k=8 iterations only.
- **Random initial state:** s₀ is drawn from a truncated normal.
- **Input injection:** concat(e, s) passed through an adapter. Concatenation beat addition at scale.
- Evaluation at r=64 (2× the training mean) still improves validation perplexity. **HellaSwag saturates at about 8 iterations**, while GSM8K keeps benefiting.
- Trajectories from different s₀ end at the same fixed points or orbits. The authors call this path independence and cite Anil et al. They **observe orbits (periodic trajectories) and "sliders"** on hard tokens. Limit cycles are therefore not unique to Inkling, but in Huginn they are path-independent rather than a "restart".
- Zero-shot per-token exit uses KL(step t ‖ t−1) < 5e-4. MT-Bench is 5.56 with exit versus 5.63 without. KV-cache slots can be shared across iterations without retraining.

**Ouro / looped LMs** (Zhu et al. 2025, [arXiv:2510.25741](https://arxiv.org/abs/2510.25741)) pretrains 1.4B and 2.6B looped models on 7.7T tokens. From the HTML:
- Training started at 8 recurrent steps. Loss spikes forced a cut to **4**.
- **It does not extrapolate.** The 1.4B base model's ARC-C drops from 60.9 at T=4 to 58.2 at T=8. The Thinking model's AIME24 drops from 65.0 at T=4 to 38.7 at T=8.
- Exit gate: an entropy-regularized expected loss, equivalent to a KL to a uniform prior over exit steps. In stage II the LM is frozen and the gate is trained with BCE on whether the loss still improves by more than 0.005.
- On MMLU, the stage-II gate reaches about 66% at an average of 2.5 steps, versus 67.35% at a static 4 steps. A simple hidden-state-difference threshold comes within 1-2 points of it.
- **Knowledge capacity is about 2 bits per parameter whether or not the model loops.** Looping helps knowledge *manipulation* (multi-hop composition), not storage.

Ouro is the cleanest evidence that "train at a fixed small K" models peak at the trained K and degrade past it. This is the same failure class as Inkling, though milder.

**Looped-transformer theory and small-scale studies:**
- *Giannou et al.* (ICML 2023, [arXiv:2301.13196](https://arxiv.org/abs/2301.13196)): a constant-depth looped transformer can emulate a programmable computer. This is an expressivity result.
- *Yang, Lee, Nowak, Papailiopoulos* (ICLR 2024, [arXiv:2311.12424](https://arxiv.org/abs/2311.12424)): looped transformers learn in-context-learning algorithms with under 10% of the parameters.
- *Saunshi et al.* (ICLR 2025, [arXiv:2502.17416](https://arxiv.org/abs/2502.17416)): a k-layer block looped L times nearly matches a kL-layer model on p-hop induction, addition and math. Looped LMs have worse perplexity but iso-FLOP-competitive reasoning. T loops can simulate T CoT steps. **Our "hop n needs pass n" alignment is motivated by this paper.**
- *Fan et al.* (ICLR 2025, [arXiv:2409.15647](https://arxiv.org/abs/2409.15647)): looped transformers with an *adaptive, input-dependent* step count length-generalize on RASP-L tasks without intermediate supervision.
- *McLeish et al.* (NeurIPS 2024, [arXiv:2405.17399](https://arxiv.org/abs/2405.17399)): looping plus input injection (skip connections from the input to each layer) cut OOD arithmetic error. Input injection alone reduced error by about 50%.

**Recursive parameter sharing:**
- *Relaxed Recursive Transformers* (Bae et al., ICLR 2025, [arXiv:2410.20672](https://arxiv.org/abs/2410.20672)) converts pretrained LLMs to looped ones and adds **depth-specific LoRA** to relax the weight tying.
- *Mixture-of-Recursions* (Bae et al., NeurIPS 2025, [arXiv:2507.10524](https://arxiv.org/abs/2507.10524)) adds per-token routers that pick recursion depth, plus per-depth KV caching. It does not address extrapolation.

Relevance to us: per-pass LoRA, which is what our adapter amounts to, is an established and effective relaxation. However, per-pass parameters **cannot extrapolate to unseen K by construction**. Any per-pass-specific component must be shared or extrapolable for K > K_train.

**Retrofitting recurrence into pretrained models.** This is the most directly relevant line of work.
- *McLeish et al.* (NeurIPS 2025, [arXiv:2511.07384](https://arxiv.org/abs/2511.07384)) converts TinyLlama, OLMo-2-1B and Llama-3.2-1B into prelude, recurrent block and coda. The recipe is (i) a "healing" phase on general data with minimal distribution shift, then (ii) a **curriculum that gradually raises the mean recurrence**. At equal compute it beats plain post-training on GSM8K and MATH.
- *ETD: Encode-Think-Decode* (Koishekenov, Lipani, Cancedda; ICLR 2026, [arXiv:2510.07358](https://arxiv.org/abs/2510.07358)) loops an interpretability-selected band of middle layers of OLMo. It reports that looping that band beats looping all layers or arbitrary middle layers at equal FLOPs, and that knowledge-heavy tasks barely improve. [summary-level]
- *Shapiro, "Retrofitting Recurrent Depth into a Pretrained LM"* (2026, [arXiv:2608.11233](https://arxiv.org/abs/2608.11233)) [abstract-only]:
  - The installed recurrence extrapolates to about **1.5× its supervised depth** (70% accuracy through depth 18).
  - A 6M-parameter adapter matches full-block training overall but trails beyond depth 11.
  - **Zero-shot transfer from the symbolic task to verbal renderings was minimal.** Training on verbal renderings starting from the installed mechanism beat fresh training by 18.6 points.
  - Learning new rules caused catastrophic interference with general capability.
  - This is almost exactly our symptom pattern.

**2026 work on making loops extrapolate in depth:**
- *Loop, Think & Generalize* (Kohli, Parthasarathy, Sun, Yao; [arXiv:2604.07822](https://arxiv.org/abs/2604.07822)) [abstract-only]: recurrent-depth transformers trained on up to 5-hop composition extrapolate to 10 hops when given more inference iterations. A vanilla transformer does not. They also show "overthinking" at very deep compositions. The search snippet says extrapolation needed more than 4 training iterations; **I did not confirm this in the paper.**
- *Learning to Extrapolate in Depth with Looped Transformers* (Yang, Huang, Wang, Mirzasoleiman; [arXiv:2610.14456](https://arxiv.org/abs/2610.14456)) [abstract-only]: proves, for graph connectivity, a **finite extrapolation window**. Too few loops under-propagate and too many create spurious connections. The gain grows when training depth exceeds training hardness, so you should train with more loops than the hops need.
- *STARS* (Yang et al., ICML 2026, [arXiv:2605.26733](https://arxiv.org/abs/2605.26733)) [abstract-only]: LoopLM performance "often peaks at a certain iteration depth and then collapses". The fix is **Jacobian spectral-radius regularization with random loop sampling**, which pushes states toward asymptotically stable fixed points. The abstract claims reliable test-time scaling on arithmetic and reduced degradation on math. It gives no numbers.

**Recursive reasoning nets** (HRM, [arXiv:2506.21734](https://arxiv.org/abs/2506.21734); TRM, Jolicoeur-Martineau 2025, [arXiv:2510.04871](https://arxiv.org/abs/2510.04871)) use **deep supervision** (repeated improvement steps with detached state) and a one-step gradient. An independent ARC analysis cited in secondary sources attributes most of HRM's gain to deep supervision (about 19%→39%) rather than to the recursion itself. **[secondary source; not checked against the original analysis]**

## 2. Fixed-point and equilibrium models: what makes iterations converge and extrapolate

- **DEQ** (Bai, Kolter, Koltun; NeurIPS 2019, [arXiv:1909.01377](https://arxiv.org/abs/1909.01377))†: solve for z* = f(z*, x) with a root finder and backprop with the implicit function theorem. Memory is constant.
- **Jacobian regularization** (Bai, Koltun, Kolter; ICML 2021, [arXiv:2106.14342](https://arxiv.org/abs/2106.14342)): penalize ‖J_f(z*)‖_F² with a Hutchinson estimator. It cheaply stabilizes forward and backward convergence and scaled to WikiText-103. A contractive map (spectral radius < 1) cannot sustain a period-3 orbit, so this regularizer directly targets our failure mode.
- **Path independence** (Anil et al., NeurIPS 2022, [arXiv:2211.09961](https://arxiv.org/abs/2211.09961)): OOD generalization with more iterations tracks *path independence*, meaning that the same equilibrium is reached from any initialization.
  - Interventions that promote path independence improve hard-instance accuracy, and those that penalize it hurt.
  - Path-dependent models get *worse* past the training iteration count.
  - Their promoting interventions are random initialization of the state and training with varied/longer iteration counts plus input injection (I recall this from the paper and did not re-read the details).
  - Inkling's "pass 4 = restart" is the textbook path-dependent case. Pass 4's output depends on the pass-3 → pass-4 handoff rather than converging.
- **Logical extrapolation without overthinking** (Bansal et al., NeurIPS 2022, [arXiv:2202.05826](https://arxiv.org/abs/2202.05826)), building on Schwarzschild et al. 2021 ([arXiv:2106.04537](https://arxiv.org/abs/2106.04537))†. Two key tricks:
  - **Recall**, which is input injection.
  - **Progressive loss**: run a random number n of iterations *without gradient*, then k more with gradient from that state, and supervise the output. This is truncated BPTT with random start and end points, and it stops the network from keying its behavior to the iteration index.
  - Together these avoid "overthinking" over thousands of iterations.
- **Two-scale latent dynamics** (Pappone, Crisostomi, Rodolà; NeurIPS 2025, [arXiv:2509.23314](https://arxiv.org/abs/2509.23314)): loop updates shrink and become increasingly orthogonal over training. Step-size halting can mis-fire on spiral dynamics, so they propose a second-order "acceleration" exit.

**Synthesis.** Iterations extrapolate when:
1. The map is contractive near the solution (Jacobian or spectral regularization).
2. The model cannot infer the iteration index: random K, random start states, progressive loss, and no per-pass-specific parameters used beyond K_train.
3. The input is re-injected each pass, so the state is a refinement rather than a memory that drifts.
4. Training depth exceeds the depth the task needs (extrapolation window).

Inkling was trained against conditions 2 and 4. K is always 3, so the gates can encode "this is pass 1".

## 3. Adaptive computation, early exit and halting criteria

| Criterion | Source | Reported tradeoff |
|---|---|---|
| KL(p_t ‖ p_{t−1}) < 5e-4, per token, zero-shot | Huginn ([2502.05171](https://arxiv.org/abs/2502.05171)) | MT-Bench 5.56 vs 5.63 (full). Exit depth varies by MMLU category (math exits early). |
| Argmax stability, entropy diff, latent diff | Huginn HF model card (`criterion=` options) | Card recommends argmax-stability for conservative exits. No numbers. |
| Patience: prediction unchanged for t consecutive layers | PABEE, Zhou et al. NeurIPS 2020 ([2006.04152](https://arxiv.org/abs/2006.04152)) | Beats confidence-threshold exits on GLUE. Also improves robustness. |
| Calibrated confidence with risk control | CALM, Schuster et al. NeurIPS 2022 ([2207.07061](https://arxiv.org/abs/2207.07061)) | Up to ~3× speedup with provable quality bounds. |
| Learned gate, entropy prior; stage-II "loss still improving" BCE | Ouro ([2510.25741](https://arxiv.org/abs/2510.25741)) | MMLU ~66% at 2.5 average steps vs 67.35% at 4. Hidden-diff threshold within 1-2 pts. |
| Second-order "acceleration" with two-hit check | Pappone et al. ([2509.23314](https://arxiv.org/abs/2509.23314)) | Claimed better than KL exit on a GPT-2-scale model. **[numbers not verified]** |
| Learned per-token router | MoR ([2507.10524](https://arxiv.org/abs/2507.10524)) | Better perplexity per FLOP at 135M-1.7B. |

Caveat for us: every halting rule assumes the trajectory *converges*. On a period-3 cycle, KL between consecutive passes never falls, while KL between passes t and t−3 does. Halting only becomes meaningful after the cycle is fixed. "KL(p_t ‖ p_{t−3})" is a cheap cycle detector.

## 4. Does synthetic algorithmic training transfer to natural reasoning?

The evidence is mixed and mostly weak for *latent* (no-CoT) transfer:
- **Weak or none:**
  - Shapiro 2026 (above): minimal zero-shot transfer from a symbolic recurrent rule to verbal renderings. Starting from the installed mechanism helps once you also train on verbal data.
  - Wang et al., *Grokked Transformers are Implicit Reasoners* (NeurIPS 2024, [arXiv:2405.15071](https://arxiv.org/abs/2405.15071)): implicit *composition* needs grokking and fails OOD systematically. Comparison succeeds. They suggest cross-layer sharing, i.e. looping, as a fix.
  - Balesni, Korbak, Evans ([arXiv:2411.16353](https://arxiv.org/abs/2411.16353), v4 retitled *Lessons from Studying Two-Hop Latent Reasoning*): models fail to compose two *synthetic* facts latently but succeed when one fact is natural. Synthetic-only chains are a poor proxy for natural knowledge composition.
- **Positive but different regime:**
  - *Logic-RL* (Xie et al. 2025, [arXiv:2502.14768](https://arxiv.org/abs/2502.14768)): RL on 5k Knights-and-Knaves puzzles transfers to AIME and AMC (+125% and +38% relative), but **with CoT and RL**. SFT on the same data memorizes.
  - *Procedural pretraining* (Shinnick et al., [arXiv:2505.22308](https://arxiv.org/abs/2505.22308); [arXiv:2601.21725](https://arxiv.org/abs/2601.21725)): small amounts of procedural data help *pretraining* from scratch, measured mostly by perplexity and diagnostic tasks rather than reasoning benchmarks.
  - Ouro: looping helps fact *manipulation*, not storage.
- **Depth-extrapolation tasks used in the literature:**
  - p-hop induction (Saunshi)
  - k-hop composition, 5→10 hops (Kohli et al.)
  - all-pairs graph connectivity (Yang et al. 2026)
  - mazes, prefix sums and chess puzzles (Schwarzschild, Bansal)
  - parity (PonderNet)
  - multi-digit addition and multiplication (McLeish 2024)
  - RASP-L counting and sorting (Fan)
  - GSM8K and MATH as natural proxies (Huginn, Ouro, McLeish 2025)
  - CLUTRR and ProofWriter have explicit hop or depth labels and are the standard natural benchmarks. I did not find a looped-LM paper reporting them. **[absence not exhaustively checked]**

**Reading for us:** weak ProofWriter and CLUTRR transfer is the *expected* outcome of symbolic-only latent training. The literature suggests (a) adding verbalized renderings, (b) evaluating with CoT or RL, where transfer is reported, and (c) checking that the gain is in composition rather than retrieval. HellaSwag saturates at shallow depth in Huginn, so a HellaSwag regression indicates **distribution drift / forgetting**, not a lack of depth. The remedies are McLeish's "healing" phase and general-data replay.

**Public prior art on Inkling itself.** [eelbaz/Recursive-Self-Improving-Loopers](https://github.com/eelbaz/Recursive-Self-Improving-Loopers) (model `Ex0bit/Inkblot-2-mini`) works in two steps:
- **FP-Solve:** a gradient-free, closed-form null-space Cholesky solve on 168 loop-control tensors in L6-17 (memory gates, routers, short convs, o_proj), using 48 unlabeled prompts. Pass 3 is the "healthy" target and pass 4 the "unstable" one. The exact objective is not written out in the README.
- **GSPO RL:** 4 generations of RL on 326 control tensors across 3-pass, 4-pass and damped modes.
  Checked in `rse_looper/gspo.py` (2026-11-30, via the GitHub API): gradient-based. It uses AdamW (lr 2e-5, betas .9/.95,
  wd .01), `loss_rl.backward()`, grad-clip 1.0 and DDP all-reduce. Only the 326 control/routing tensors have
  requires_grad. Each "generation" is sample → grade → a few AdamW steps → keep the update only on a strict gain over
  64 hidden problems × 3 loop modes. The README states a +0.35 reward bonus when a deeper mode solves what 3-pass missed,
  so their RL does reward depth, through outcome reward on math and not per-pass supervision.

Their reported results:
- GSM8K at K=4: 3.1% → 95.3% after FP-Solve.
- DeepScaleR at K=3/4/5: 50.0/3.1/18.8% for the base model, 68.8/70.3/65.6% after RL.
- HellaSwag is flat (61.7% → 61.0% at K=3).

Caveats: n=32-300 per benchmark, generative CoT evaluation, and the author says the results are not independently reproduced. Note: **their K=5 is still below their K=4**, so they fixed the cycle but did not show monotone scaling.

---

## 5. Ideas worth testing next (each roughly 400 LoRA steps, under $5 of A40 time)

All of these reuse `train.py` and `bench.py`. Evaluate at K ∈ {1..8} on binding chains (in- and out-of-depth), CLUTRR by hop count, and HellaSwag.

1. **Progressive loss with a random no-grad prefix** (Bansal 2022; Huginn's truncated BPTT).
   - *Method:* sample n ~ U{0..K_max}, run n passes under `no_grad`, then k ∈ {1,2} passes with gradient, and supervise the output.
   - *Why:* the model cannot tell which pass it is on.
   - *Expected signal:* accuracy at K=6-8 no longer declines, i.e. the extrapolation window widens, and binding-chain accuracy past the trained hop count rises.
2. **Path-independence diagnostic, then training with random initial cross-pass messages** (Anil 2022; Huginn's random s₀).
   - *Diagnostic (zero training cost):* start the loop from (a) zeros, (b) noise and (c) the pass-3 state of another prompt. Measure the cosine and KL between final states at K=8. Rank existing checkpoints by this score and test whether it predicts their K>5 accuracy, as Anil found.
   - *Training:* re-initialize the message-gate inputs with noise for pass 1.
3. **Contraction regularizer** (Jacobian reg, Bai 2021; STARS 2026).
   - *Method:* add λ‖h_{K+1} − h_K‖² at the final pass. This is a cheap finite-difference proxy for the spectral radius and needs one extra forward pass. Alternatively, use a Hutchinson ‖J v‖² on one random pass.
   - *Expected signal:* the period-3 component disappears in the state cosine matrix (cos(h_t, h_{t−1}) → 1), and the plateau holds out to K=12.
   - *Risk:* over-contraction collapses useful depth. Sweep λ.
4. **Heavier-tailed K distribution with training depth above task depth** (Huginn's log-normal Poisson; Learning-to-Extrapolate window; Kohli et al.).
   - *Method:* compare K~U{1..5} with K~1+Poisson(lognormal), mean 4 and tail to 8, keeping BPTT through the last 2 passes. Hold the binding-chain maximum hop at 4 so that training depth exceeds hop depth.
   - *Expected signal:* both the start and the end of the extrapolation window shift right.
5. **Halting evaluation, free on existing checkpoints** (Huginn KL exit; PABEE patience; Pappone acceleration; Ouro stage-II gate).
   - *Method:* compute accuracy versus mean K for (a) KL(t‖t−1) < τ, (b) argmax unchanged for 2 passes, and (c) KL(t‖t−3) as a cycle detector on the base model. Then train a linear exit gate on the frozen model with Ouro's "loss improved by more than ε" BCE target, which takes a few minutes.
   - *Expected signal:* the Pareto curve for the blog post. Easy items exit at K≤2 and hard chains use K≥4.
6. **Healing / replay to stop HellaSwag regression** (McLeish 2025 healing phase; Shapiro's retention result).
   - *Method:* mix 30-50% general web text with KL-to-base at K=3, or with CE only, into every batch. Optionally ramp mean K with a curriculum.
   - *Expected signal:* HellaSwag returns to within noise of the base model at K=3 while the binding-chain K-scaling is preserved. If it does not, the adapter is overwriting shared features and should be narrower, e.g. only message gates and routers, as in eelbaz.
7. **Verbalized binding chains** (Shapiro 2026: verbal training starting from the installed mechanism gave +18.6 pts; Balesni: synthetic-only composition fails).
   - *Method:* render the same chains as kinship and entailment sentences in CLUTRR and ProofWriter style, with disjoint names and templates for evaluation, and mix them 50/50 with symbolic chains.
   - *Expected signal:* CLUTRR accuracy at hop ≥3 rises *with K*. If it rises equally at every K, the gain is format learning rather than depth use.
8. **Combine with FP-Solve as initialization** (eelbaz).
   - *Method:* start our per-pass recipe from `Ex0bit/Inkblot-2-mini` (after checking its license and weights) or from our own reimplementation of a least-squares pass-4→pass-3 control-weight edit.
   - *Expected signal:* fewer steps to kill the cycle, and a test of whether the closed-form fix plus deep supervision gives *monotone* K=3→5 behavior, which their RL did not.
   - *Cheap control:* evaluate Inkblot as is with our teacher-forced `bench.py` at K=1..8 for a direct comparison.

**Cross-cutting rigor notes.**
- Report K-curves with confidence intervals. Most deltas reported in this literature are at n ≤ 300.
- Always include a K=3 non-regression check.
- Distinguish "accuracy rises with K" from "the model learned the format". Use the per-hop × per-K matrix, where the diagonal (hop n solved at pass n) is the mechanistic signature.

---

### Added 2026-11-30: LoopRes (arXiv 2611.31094, Zhao et al., 23 Nov 2026)
"Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals." Fine-tunes pretrained Qwen3 / Qwen3.5 / Llama-3.2
into prelude/core/coda looped models. Adds Attention-Residual-style cross-loop attention with a learned loop-aware key and
a residual window of the most recent loop(s). Loss: CE on the final loop's coda output only. Train loop count = test loop
count. Math/code benchmarks only (AIME, AMC, OlympiadBench, MATH500, HumanEval+, MBPP+). Qwen3-1.7B, 2× compute, avg of 7:
SFT 43.2 → Huginn 49.0 → LoopRes 55.8. They note "the iterates of the same block are far more similar to each other than to
other blocks" and that deeper loops add little effective depth. Loop sweep peaks near L=7, then dips slightly (from the
fetch tool's summary of the unverified second half of the page).
Relevance to us:
(1) Their similar-iterates / little-added-depth finding matches our natural-task plateau by K≈3–4.
(2) Inkling-2-Mini already ships attention residuals (attn_res.attn_queries / mlp_queries) plus cross-pass message
queries. That is a LoopRes-like mechanism, and it still forms a period-3 cycle under fixed-K training, so the
architecture alone does not make extra loops safe.
(3) Their final-loop-only, fixed-L recipe is the configuration where our E3 moved the "good" pass instead of making the
loop stable. They never evaluate L ≠ train L, so off-depth fragility was untested.
**Tested by us 2026-11-30** (`loopres_depth.py`, their released LoopRes-Qwen3-1.7B, steps=3):
- Reply NLL on their own SFT data, steps 1–8: 3.94 / 1.02 / **.294** / .333 / .545 / .901 / 1.469.
- CoT GSM8K (n=50, max 4096 tokens), steps 3–6: .76 / .68 / .14 / .00. Step 5+ outputs are endless re-checking
  repetition.
- So off-depth fragility is confirmed, with the same failure as Inkling at K=4.
No period-cycle analysis, per-pass supervision, depth extrapolation, halting, or multi-hop benchmarks.
