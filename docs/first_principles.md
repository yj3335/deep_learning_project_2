# First-principles analysis of the remaining errors (written 2026-12-05, before the error-anatomy results)

## 1. What the model physically does
- Qwen2.5 tokenises every digit as its own token (checked on the HPC tokenizer: "3005" is 4 tokens, " 4218" is 5).
  Numbers are therefore written most-significant digit first, one forward pass (24 layers) per digit.
- To write the leading digit of a result, the model must already know every carry or borrow that reaches it. Nothing
  lower has been written yet, so that whole chain is computed inside one forward pass. Example: 3005 - 67 = 2938 needs a
  three-step borrow chain resolved before the "2" is emitted.
- A completion is right only if the plan is right, every line is right, every operand is copied right and FINAL matches the
  last line. Accuracy = product of these, so the weakest primitive dominates.

## 2. What we measured so far
- Every D1 error is in N * N - N. Training-set errors (D1 seed 42): 6 of 7 at the final subtraction, 1 at a tens
  multiplication. Validation: two tens multiplications (57 * 70, 78 * 90) wrong in every model tested, plus one unstable question.
- Per-question sampled pass on N * N - N is bimodal: most questions 16/16, a few at 0-7/16. Errors are tied to particular
  questions (particular digit patterns), not spread randomly. More sampling cannot fix a pattern the model gets wrong.
- GRPO on D1's prompt: 89.3% -> 99.0% greedy; sampled pass 71.0% -> 98.9%. The prompt (the written procedure) gave the larger gain
  (46.3% -> 89.3%). Representation has been the strongest lever we have measured.

## 3. Hypotheses (stated before the anatomy data)
- H1 (lookahead): wrong lines concentrate where a leading digit depends on a carry/borrow chain. Predictions: subtraction errors
  rise with the borrow run length; the wrong digit is the highest place the chain reaches (hundreds/thousands, e.g. 3005 -> "2005"
  type slips); tens-multiplication errors rise with the number of carries in a * d.
- H2 (systematic): failures repeat across samples of the same question at the same line and place.
- H3 (plan/copy): with D1, plan and copy errors are rare (< 20% of failures); they dominated the untrained model.
- If H1 fails (errors not tied to carries/borrows), the representation levers below lose their rationale.

## 4. Levers the rules allow, from the mechanics
- L1 Representation (prompt working; allowed: prompt design). Write the working so no emitted digit depends on an unresolved
  chain. For X - c with c two-digit: work on the last two digits only and make the borrow decision a written step
  (e.g. 6992 - 36: 92 - 36 = 56, so 6956; 3005 - 67: 05 < 67, so 105 - 67 = 38 and 30 -> 29, so 2938). For a * (tens): a * d then
  append 0, applied only to tens. Risk (measured): changed working broke the untrained model's plan (atomic prompts) and the
  adapter is prompt-specific, so each format needs a full GRPO run. Token budget: D1 uses <= 63 of 128.
- L2 Reward (allowed: "reward design (including partial credit...)"). GRPO's gradient is zero when a group's rewards are equal.
  The questions we need are exactly those where all samples fail (all get 0.1, no signal). Plan-independent partial credit
  (e.g. the true product a * b appears as a line result in N * N - N) makes failing samples distinguishable and points the
  gradient at the failing step. Hack-resistant because only the exact true intermediate value earns credit; capped well below 1.
  Python computes that reference value inside the training reward only (inference stays model-only).
- L3 Sample allocation (allowed: data filtering/reweighting). A question with pass rate p gives a non-zero-signal group of G
  samples with probability 1 - p^G - (1-p)^G: at G = 16, p = 0.95 -> 56%, p = 0.99 -> 15%, p = 1 -> 0. Late in D1's training ~97% of
  groups carried no signal. Allocating rollouts to questions with 0 < p < 1 (dynamic sampling, DAPO's largest single gain)
  multiplies the useful signal per step. A cheap version: a second GRPO stage from D1 on the training questions D1 does not
  fully solve (measured by the anatomy sampling), mixed with the rest so no shape is forgotten.
- L4 Capacity (rank/placement). No evidence yet that capacity binds; lowest priority.

## 5. Decisive measurements (running 2026-12-05, queue anatomy_v1)
- D1, 297 training N * N - N questions x 32 samples: failure class shares; line error rate by kind and borrow/carry pattern;
  wrong-digit place. Same for the untrained prompt (16 samples) to see what GRPO fixed.
- D1 and untrained, greedy on all 1,784 training questions; D1 on validation x 16.
- Decision: if subtraction/tens lines with long chains dominate (H1), L1 for those primitives and L2/L3 are the candidates; if plan
  or copy errors dominate, prompt structure, not arithmetic, is the target.

## 6. Results (2026-12-05 morning, probe + anatomy of probe completions)
- Probe (100 per group), D1 s42 / D1 s43 / ff5 r2 / ff5 r5 / untrained fewshot3: contest-like N*N-N 91/89/92/91/66; 1-digit x 2-digit
  reordered 98/97/72/87/65; 2x2-digit + N 86/88/85/73/43; 2x2-digit alone 76/73/56/79/64; the other 16 groups 95-100 for all trained
  models. D1 generalises; r2 ties D1 on validation (298 vs 297) yet is clearly worse off-distribution: validation alone would mislead.
- Anatomy of D1's probe completions:
  - 2x2-digit alone: 78 of 100 answers multiply in one line (20 of 59 such lines wrong); when it splits into tens and units the
    multiplication lines are all right (0/63). A plan choice, not missing arithmetic: the prompt shows the split only inside N*N-N.
  - Contest-like N*N-N: 8 of 9 failures are the final subtraction (8% of those lines wrong); multiplication lines 0/179 wrong.
    The wrong digit is the hundreds (6 of 8 off by +-100): spurious borrows (4370 - 64 -> 4206) and missed ones (3082 - 84 -> 3098).
    By borrows: none 1/18, one 3/40, two 2/27, into the thousands 2/2. 3-digit - 3-digit alone is 99% right. H1 confirmed in a
    precise form: the failure is the hundreds decision, made before the lower digits are written.
- 120 of 297 training N*N-N questions borrow into the hundreds at the final subtraction; none of D1's three N*N-N examples does.
- Candidates built from this (configs/experiments/fp, queue fp_v1): cover3 (one example replaced by a hundreds-borrow case,
  same format) and psub3 (same examples, subtraction on the last two digits with the hundreds written as a separate step).
- Limitation of the partial-credit reward (rewards.partial): when every sample fails at the same last step, all earn the same credit,
  so it adds no signal for D1's dominant failure; it helps only where samples fail at different steps.

## 7. Large-sample anatomy (D1, 297 training N*N-N x 32 samples, T = 1.0; 2026-12-05 ~09:50 EST)
- 9,504 completions, 94.3% right. First failures: subtraction 361, tens multiplication 61, addition 59, digit multiplication 30,
  plan 9, copy 8, format 4, final copy 1.
- 4-digit - 2-digit lines by borrows: none 6.3%, one 3.2%, two 4.5%, into the thousands 2.9%. H1's "longer borrow chain = harder"
  prediction FAILED. Wrong place: hundreds 179, tens 106, thousands 88 (of 373).
- What predicts the error is the gap between the last two digits r of X and the subtrahend c: |r - c| <= 4: 24.4% (no borrow
  needed, n = 377) and 13.6% (borrow, n = 162); 5-19: 4.8% / 3.2%; 20+: 1.7% / 3.4%. Near-equal errors: answers ending 00-04 get a
  spurious borrow (-100 or -10 with the hundreds wrong, 91 of 92), answers ending 96-99 miss it (+10/+20, 21 of 22).
- Revised mechanism: deciding the hundreds digit requires comparing r with c before anything lower is written; near-equal
  comparisons fail. psub3 keeps this comparison (writing 92 vs 192 first). New candidate sdiff3 removes it: subtract on the last two
  digits with sign first (D1 handles negative 2-digit results 100/100 on the probe), then read the sign.

## 8. sdiff3 result (2026-12-05 evening, both seeds): REJECTED by the pre-stated rule
- Validation greedy 288 / 284 (D1 297 / 297); N*N-N greedy 38 / 34 of 50; N*N-N sampled pass 68.6 / 66.1% (D1 93.8 / 92.5); paired
  N*N-N sampled pass vs D1 -25.1 / -26.4 points (28 questions worse, 3 better, both seeds); 7 / 2 batch-size flips; other shapes 98-100.
- Why: the untrained model could not execute the sdiff3 procedure (1.6% right on 4,752 training N*N-N samples; failures mostly copy 2,817,
  plan 897, format 389). GRPO then moved away from it within 50 steps: the trained models multiply the two 2-digit numbers in one line
  (7,741 such lines, 40% wrong), the weakest primitive measured; max 36 tokens instead of ~75. The subtraction mechanism was never
  exercised, so H-sdiff (near-equal error <= 5%) is untested, not refuted.
- Principle (consistent with DeepSeekMath 5.2.2 and Yue et al.: RL sharpens what is already sampled): a working format helps only if
  the untrained model already executes it at a useful rate. GATE for any new format: untrained sampled success on training N*N-N at
  least that of fewshot3 on the same rows (a 3-minute job), BEFORE any GRPO run. My error: the short-session queue put that 3-minute
  check after the two training runs; run first, it would have stopped them.

## 9. Night of 2026-12-05/06 (session b-19-71; every job exit 0; queue ended 06:35 EST, ~1 h before the session)
**A. Adaptive sampling (p(1-p), floor 0.04): no gain.** Validation greedy / paired N*N-N sampled pass vs D1 (same seed):
stage 2 from D1: 296, -1.4 (s42); 297, -0.1 (s43). From scratch: 296, -1.4 (s42); 297, +0.4 (s43). Batch-size flips 0, 5, 2, 2
(D1: 0). stage-2 s42 again broke 11 + 88. Training N*N-N sampled success rose slightly (D1 94.3% -> 95.6 / 95.1 / 94.9 / 95.1,
in-sample). Mechanism: close-call final subtractions (borrow-needed / no-borrow error): D1 13.6% / 24.4%; stage2 s42 21% / 8%;
stage2 s43 3% / 21%; scratch s42 1% / 31%; scratch s43 7% / 20%. Total close-call error barely moves (D1 21%; runs 12-22%):
training shifts the model's DEFAULT GUESS between borrowing and not borrowing; it does not learn the comparison. Reading: the
close call is beyond what more RL on this data fixes at this capacity; signal starvation was not the bottleneck.
Sampler diagnostics: from scratch, the share of tracked questions with 0 < p < 1 fell 40% -> 16%; in stage 2 it was 4-5%.
**B. Untrained prompt gates: none passed** (N*N-N sampled success vs fewshot3 39.5%; greedy all training vs 82.9%):
ne3 37.8 / 84.1; more5 53.8 / 76.8; sysc 44.5 / 80.9; cover3 38.2 / 84.4; psub3 1.5 / 69.7. more5 (two more N*N-N examples) is
the only large positive signal (+14.3 on N*N-N) but loses 6.1 points greedy on other shapes untrained and its close-call error
is not better (89/255 vs 78/257), so it failed the pre-stated gate.
**ff5 complete (r1 296/300, r8 282/300).** Response N*N-N sampled pass r1..r8: 90.6, 93.8, 87.8, 86.6, 92.6, 35.4, 93.1, 66.8.
Effects: A (lr 2e-4) -20.4, B (group 32x4) +5.5, C (temp 1.2) -17.7, D (dr_grpo) +6.7, E (LoRA+ 8) -21.4; noise (BC, ABC) 9.7.
Pre-stated rule: ACTIVE = A and E (|effect| > 19.4, shapes fine), both better at the low (D1) level; predicted best = D1's settings.
Aliasing (resolution III): A = BD = CE, E = AC = BD... the two collapses (r6, r8) share A+, C+, E+ - high effective learning rate.
**Conclusion:** three independent lines (settings screen, sampling, prompt formats) converge on D1's recipe.

## 10. More examples, and teaching the procedure (2026-12-06 evening, session b-19-80)
**Many-shot prompts (examples = training questions written in a fixed procedure, checked against provided answers, removed from
training).** Untrained gates (train N*N-N sampled success / greedy all training / close-call error; fewshot3 39.5 / 82.9 / 30.4%):
many16 39.2 / 80.1 / 37.6%; many32 51.1 / 83.3 / 31.4%; manysd16 1.3 / 67.3; manysd32 1.0 / 72.7. Reading: more examples in D1's
procedure fix plan errors (+11.6 at 32) but not the close call; no number of examples (up to 32) makes the explicit close-call
procedure (sdiff) executable from the prompt. Untrained probe: many32 1503/2000 vs fewshot3 1616 (order 202 vs 258, size 311 vs
410, sign 188 vs 142): examples drawn from the contest distribution made the untrained model less general off it. many32 GRPO runs
as EXPLORATORY (gate failed on the close-call criterion only, user decision).
**SFT warm start (arith_rl/sft.py; RESEARCH ONLY until the TA confirms worked steps for training questions are allowed).** Target of
each training question = its working in a fixed procedure, FINAL = provided answer; plain prompt (no examples). sft_sd (sdiff
procedure, 224 steps, 59 s): SFT-only validation greedy 293/300 (N*N-N 43/50, every other shape 50/50). This is what prompting could
not do: the procedure GRPO could not reach from the prompt (sdiff, ~1% untrained) is executed after one minute of SFT.
Full SFT-only eval (sft_sd vs D1, validation): greedy 293 vs 297 (McNemar p 0.29); sampled pass 95.7% vs 98.9% (untrained fewshot3
71.0%); N*N-N sampled -18 points (95% CI -27 to -10); batch flips 2 (batch 1) vs 0; one truncated sample (max 128 tokens).
Validation N*N-N anatomy (50 questions x 16 samples): D1 755/800, failures tens-multiplication 32, addition 10, subtraction 3; D1's
close calls are a fixed guess: borrow-needed 15/15 WRONG, no-borrow 0/33 wrong (it always answers "no borrow"). sft_sd 601/800, ZERO
subtraction-line errors; close calls right 10/16 (borrow) and 21/32 (no borrow): the comparison is made, not defaulted. Its errors
moved to the new bookkeeping: hundreds base X - r (- 100) written wrong in 107 samples (e.g. 6120 -> 5000), X wrong in 40, other 52.
Reading: SFT teaches the comparison; GRPO (next) has to clean the bookkeeping, which is the kind of slip it fixed before.
sft_d1 (same SFT, D1's own procedure, 55 s): validation greedy 295/300, sampled 97.9% (D1 98.9%), N*N-N sampled -3.1 points vs D1
(95% CI -7.5 to +0.9), batch flips 2 (batch 1). Validation N*N-N anatomy 726/800; close calls wrong 7/16 (borrow) and 4/31 (no
borrow): 23% vs D1 31%, and not one-sided. **Cost of SFT: narrowing.** Probe totals (2000): D1 1938, sft_d1 1752, sft_sd 1710;
3-digit x 1-digit 96 -> 49 / 28, 2x2 multiplication 76 -> 33 / 34, parenthesis on the right 100 -> 9 / 64. SFT on the six contest
templates taught those templates and lost part of the base model's flexibility off them.
**CORRECTION (2026-12-06 ~9:40 PM EST).** Validation has only THREE close-call N*N-N questions (|r - c| <= 4): 78*97-68 (borrow),
36*82-50 and 47*70-90 (no borrow). "D1 borrow 15/15 wrong" above is ONE question wrong in all 16 samples, not a measured bias. The
evidence for D1's close-call guessing is the training-set anatomy (section 7/9: 9,504 samples, ~21% error, bias shifts between runs).
Per-question samples right on 78*97-68: D1 0/16, sft_d1 6/16, many32 9/16, grpo_sft_sd 14/16 (one question: suggestive only).
**After GRPO (one seed each, validation, vs D1 297 / sampled 98.9%):** grpo_sft_sd 297 (N*N-N 48, N+N 49), sampled 98.7%, paired
N*N-N sampled -0.1 (CI -5.9..5.0), flips 1 (b=32), N*N-N anatomy 755/800 = D1, zero subtraction errors (copy 21, tens-mul 12, plan 9);
probe 1797 (SFT-only 1710, D1 1938: GRPO recovered part of the narrowing; 3x1 50, 2x2 49, paren-right 41). many32 (EXPLORATORY) 297,
sampled 98.6%, N*N-N -1.0 (CI -4.6..2.0), flips 3 (b=1) + 1 (b=32), N*N-N anatomy 748/800, probe 1886 (2x2 43 vs 76). None meets
the pre-stated adoption rule (+2 points N*N-N sampled); all three are statistically indistinguishable from D1 on validation.
grpo_sft_d1 (GRPO from sft_d1, one seed, research only): validation 297/300 (wrong 57*79-22, 78*97-68, 48*64-67; D1 wrong
57*79-22, 21*62-88, 78*97-68), sampled 98.8% vs D1 98.9% (paired difference -0.1, CI -0.7 to 0.5), N*N-N sampled -0.1 (CI -3.9 to
3.5), batch flips 1 (b=1) + 2 (b=32). N*N-N anatomy 751/800: tens-multiplication 11 (D1 32), addition 9, subtraction 28 (D1 3). The
D1-procedure SFT moved the errors from the multiplication step into the subtraction step instead of removing them. Probe 1799/2000
(order 237 vs D1 298, size 383 vs 467). **64-shot gates:** many64 N*N-N 60.8 vs 39.5, greedy all 91.1 vs 82.9 (question sets differ
by the removed examples), close-call error 33.9% vs 30.4%: FAIL on the close-call criterion only; manysd64 0.4 / 78.0 FAIL.
**Summary of section 10:** four training routes reach 297/300 on validation and none can be told apart from D1 there; every one of
them is less general than D1 on the probe. D1 remains the selected model. Validation can no longer rank these models: the next step
is a held-out fold of training questions as a second selection set.

