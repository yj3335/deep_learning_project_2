# Review 2 protocol: scoping review of methods not covered by review 1

Started 2026-12-07. Review 1 = the 29 papers in `../notes/` (summary `../synthesis_review1.md`). This review widens the search to
categories review 1 did not cover, then reads in full the papers that survive screening, and ends in a decision table of runs.

## Question
Which methods, compatible with the contest rules, could make the trained model (a) more accurate on the six contest shapes,
(b) solve by correct steps rather than guesses, and (c) keep the base model's generality (probe), relative to D1?

Fixed setup (not under review): Qwen2.5-0.5B-Instruct frozen; LoRA-type adapter <= 1,000,000 trainable params; GRPO must be
used; only the 1,800 provided training Q&A; optional SFT warm start on provided Q&A; one greedy completion <= 128 new tokens with
a fixed prompt and parser at inference; no calculators, sampling, reranking or ensembling at inference.

## Categories (gaps after review 1)
- A. Adapter design at low rank: DoRA-like decompositions, VeRA, LoRA-FA, LoRA-XS/tiny adapters, per-layer rank allocation,
  module choice, initialisation, adapters for RL specifically.
- B. RL objectives beyond GRPO settings: entropy regularisation / entropy collapse, pass@k objectives, negative-sample
  reinforcement, token-level credit (high-entropy tokens), partial/process credit derivable from provided answers, KL or base
  anchoring, saturation (zero-variance groups).
- C. Forgetting and narrowing: why RL vs SFT forget differently, SFT generalisation fixes, weight-space interpolation (would need
  TA approval: may count as ensembling), regularisation toward the base.
- D. Arithmetic in small LMs: mechanisms (which layers/heads/neurons), digit tokenisation and formats, scratchpad formats,
  multiplication specifically, error types.
- E. Evaluation and model selection with small test sets: variance, error bars, seeds, checkpoint selection, held-out folds.
- F. Small-data / small-model RLVR: data efficiency, curriculum, reuse of few questions, LoRA in RL.

## Eligibility
Include: method or analysis papers (arXiv or peer-reviewed, any year; technical reports and well-documented blog reports allowed,
marked as such) whose method could be applied under the fixed setup above, or whose analysis bears on our error types,
narrowing or selection. Language models or transformers trained on arithmetic/math reasoning, or PEFT/RL methods tested on LMs.
Exclude: methods needing extra labelled data, a stronger teacher model, tools at inference, sampling/ensembling at inference,
> 1M adapter params with no low-budget variant, multimodal/vision-only, papers already in review 1 (counted, not re-read).

## Stages and records
1. Search: `search_arxiv.py` runs the queries against the arXiv API; `searches.tsv` logs query, date and hits (raw Atom XML and the record list are not included).
2. Title/abstract screen: `screening.tsv` (id, title, year, category, decision include/exclude/maybe, reason).
3. Full-text read: notes in `../notes/<id>.md` using `../notes/TEMPLATE.md` (full text, all pages, line ranges stated).
4. Synthesis: `../synthesis_review2.md` by category, then a decision table: candidate run, mechanism, evidence (paper + page),
   rule status, pre-stated pass rule, cost.

Single reviewer for screening; stated as a limitation. Counts kept for a PRISMA-style flow.
