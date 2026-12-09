# Review 2 — synthesis and decision table (2026-12-07)

Scope: 633 arXiv records + 2 web searches → 239 abstracts → 50 papers read in full (notes in `notes/<id>.md`, section 8 of each
gives the decision input). Screening record: `search/screening.md`, `search/screening.tsv`. Combined with review 1 (29 papers), 79 papers are now
read in full.

## 1. What the reading says about OUR situation (by question, not by paper)

### 1.1 Why D1 is stuck: the training signal, not the adapter
- **Information budget.** Policy gradient carries ≤ 1 bit per episode (LoRA Without Regret); D1 sees 57,600 episodes in 450 steps
  and ~97% of late groups have zero reward variance, i.e. carry nothing. Our 964,608-parameter adapter is orders of magnitude more
  than the information it receives (TinyLoRA 2602.04118: 13-200 parameters suffice for GSM8K at 3-8B). Capacity is not the
  bottleneck; informative episodes are.
- **Entropy collapse** (2505.22617): performance is traded for entropy and saturates at a predictable ceiling. Fixed entropy
  bonuses are fragile (0.001 "minor", 0.01 explodes; 2505.22617, 2508.10751, 2510.10959). Our ent_h300 (0.001): +2.4 points
  N*N-N sampled, CI −0.7..+5.6 — consistent with "small effect".
- **Zero-variance groups can be used inside GRPO** (RL-ZVP, 2509.21880): all-correct groups get +α·H_t per token, all-wrong groups
  −α·(max H − H_t). It is the only method in either review that creates gradient in p = 0 / p = 1 groups while staying exactly
  GRPO elsewhere. Our close calls that D1 never solves (78*97-68: 0/16) are p = 0 groups. **Running now as zvp_h300.**
- Methods that only re-weight or re-select questions (DAPO dynamic sampling, prompt replay 2603.21177, DEPO 2509.01321, difficulty
  filtering 2604.06298, our adaptive p(1−p) sampler) cannot create signal in zero-variance groups; one note also observes that with
  TRL's std-scaled advantages the p(1−p) argument behind our adaptive sampler does not hold — a plausible reason it did nothing.

### 1.2 What the remaining errors are, mechanistically
- **Close-call subtraction = a lookahead failure** (2502.19981): models emit digits left to right with a one-digit lookahead; when the
  borrow into the hundreds digit is decided two digits away (tens digits equal), they guess. This predicts our close-call errors
  and explains why the explicit "compare the last two digits first" procedure (sdiff) produced zero subtraction errors after SFT:
  it writes the lookahead down. Testable on our stored samples (diagnostic D1 below).
- **Tens multiplication**: per-digit circuits in mid-late MLPs (2508.02513), carries handled outside them; cascaded carries are the
  failure mode in from-scratch transformers (2407.15360); in small Qwen models, low-order wrong digits keep parity and high-order
  ones are off by one (2610.38634). Whether our 76×90-type slips are carry failures (fixable by a carry-explicit format) or
  representation noise is checkable on stored samples (diagnostic D2).
- **Where the computation lives** (2409.14144, 2507.12379, 2508.02513): answer digits become decodable only after ~half depth; MLPs in
  the second half write digits. This motivated late_h300 (MLP rank moved to layers 12-23): +2.3 points N*N-N, CI −0.6..+5.8.

### 1.3 Why everything beyond D1 lost generality (probe), and how to avoid it
- **Forgetting tracks forward KL to the base on the training prompts** (RL's Razor 2509.04259, R² 0.71 for LLMs); on-policy RL is
  biased to KL-minimal solutions; SFT on fixed targets moves far (2510.18874: even self-generated SFT forgets; 2509.12235: RL heals
  SFT forgetting only partly; 2605.28860 weak). This matches our data exactly: D1 improved the probe; every SFT warm start lost it.
- **Positive reinforcement sharpens; negative reinforcement preserves the prior** (2506.01347): down-weighting positive advantages
  (λ = 0.1) keeps Pass@1 and diversity. A GRPO-compatible version (scale positive advantages) targets our narrowing directly.
- **Smaller updates may narrow less** (hypothesis from 2602.04118 + blog + 2405.09673 "LoRA forgets less"); untested for 0.5B.
- Weight-space interpolation toward the base (WiSE-FT 2109.01903 = scaling our adapter by α) is the classic cure for lost robustness;
  it needs TA confirmation (rules forbid ensembling; a single scaled adapter is plausibly one model).

### 1.4 How to choose between tied models (the measurement problem)
- Paired per-question comparisons with resampling are right (2411.00640, 2406.10229, 2508.13144, 2504.07086); we already do this.
- **Our pre-stated rule is underpowered**: paired SE on the 100 N*N-N val+holdout questions ≈ 1.6 points → minimum detectable effect
  at 80% power ≈ 4.5 points. A real +2 effect is confirmed only ~20-25% of the time from one seed. Fix: second seeds with a pooled
  paired difference, pre-registered.
- Cheap noise estimates: save the last few checkpoints and average (2508.13144); 2-3 seeds of the reference (2406.10229).
- Tie-breakers that do not touch validation/test: probe score (already), forward KL to base on training prompts (2509.04259).

## 2. Measured today (one seed each; vs d1_h300 = D1 recipe without the 300 held-out training questions)
| Arm | val | holdout | N*N-N sampled vs ref (95% CI) | probe | status |
|---|---|---|---|---|---|
| d1_h300 (ref) | 294 | 297 | — (90.9%) | 1920 | reference |
| ent_h300 (entropy 0.001) | 296 | 296 | +2.4 (−0.7, +5.6) | 1925 | needs 2nd seed |
| late_h300 (late MLP rank) | 297 | 298 | +2.3 (−0.6, +5.8) | 1926 | needs 2nd seed |
| dora_h300 (DoRA r1) | running | | | | |
| zvp_h300 (RL-ZVP α 0.1) | queued next | | | | |
| rand_h300 (random reward) | queued last | | | | control |

## 3. Decision table (proposed; nothing below is queued without the user's go-ahead)

### 3.1 Diagnostics (no training; allowed; minutes each, mostly CPU on stored samples)
| ID | What | From | Pre-stated reading |
|---|---|---|---|
| D1 | Classify close-call subtraction lines in stored anatomy texts by lookahead depth needed (1 vs 2 digits); error rate per class | 2502.19981 | ≥ 3× error rate for 2-digit lookahead → mechanism confirmed; prioritise explicit-borrow procedures |
| D2 | Wrong digits in multiplication lines: parity kept? ±1? cascaded carry? | 2610.38634, 2407.15360 | ≥ 60% of wrong leading digits ±1 with a units carry → test a carry-explicit format; else drop format changes |
| D3 | Forward KL(base‖model) on ~300 training prompts for all trained models vs probe totals | 2509.04259 | Spearman ρ ≥ 0.7 over ≥ 6 models → add "lowest KL among tied models" to selection |
| D4 | Log-prob rank of the correct digit at the first wrong digit (D1 failures) | 2402.14903, 2506.01939 | correct digit ranked 2nd in most → near-miss, sharpening-type methods can help; flat → guessing |
| D5 | Power/MDE for every pre-stated metric from existing pairs | 2411.00640 | write MDE into each decision text |

### 3.2 Training runs (GRPO; allowed unless marked)
| Priority | Run | Hypothesis | From | Rule |
|---|---|---|---|---|
| 1 | Second seed (s43) of d1_h300, ent_h300, late_h300 (+ zvp/dora if ≥ +2) | resolve the +2 leans with a pooled paired test | 2411.00640 | allowed |
| 2 | wgrpo_h300: positive advantages × 0.1 | same accuracy, less narrowing (probe ↑) | 2506.01347, 2509.04259 | allowed (GRPO advantage reweighting) |
| 3 | small_h300: much smaller adapter (e.g. attention r1 + MLP r1 late layers), higher lr | same accuracy, probe ↑ | 2602.04118, blog, 2609.39321 | allowed |
| 4 | Combination of winners (e.g. zvp + late) only after 1 | additive? | — | allowed |
| 5 | Carry-explicit / units-first worked examples, gated untrained first | fixes tens-multiplication carries | 2407.15360; contingent on D2 | allowed (prompt) |
| 6 | Explicit-borrow procedure learned on-policy: SFT on the model's OWN correct sdiff-style samples, few steps, then GRPO | fixes close calls without narrowing | 2502.19981, 2509.04259, 2611.14912 | **needs TA** |
| — | Adapter scaling α sweep (eval only) on D1/over-trained models | recovers probe at equal accuracy | 2109.01903 | **needs TA** to use for submission |
| — | Gated adaptive entropy (AER) | only if logs show ≥ 1% of groups ≤ 3/16 late | 2510.10959 | allowed, low |

### 3.3 Rejected (with reason)
Pass@k training (kills signal in near-solved groups; 2508.10751) · KL-Cov (zero gradient at num_iterations 1) and Clip-Cov (≈1 token
per step at our scale; 2505.22617) · VeRA, LoRA-XS, TinyLoRA (capacity is not the bottleneck; no 0.5B evidence; 2310.11454,
2405.17604, 2602.04118) · PiSSA/MiLoRA/SVD inits (collapse under RL; 2512.23165, 2511.08567; PiSSA also edits base weights) ·
VeriGate (external PRM, not allowed; 2605.30451) · dense Monte-Carlo rewards (lose at matched compute; 2611.13560) · difficulty
filtering, prompt replay, DEPO (re-weighting only; 2604.06298, 2603.21177, 2509.01321) · T-SPMO (not GRPO; 2504.20834) · rewarding
the unlikely, 80/20 token masking (Pass@N objectives / no forks in 63-token outputs; 2506.02355, 2506.01939) · DFT, CoKL, DPH-RL
(SFT-side or need TA; low expected value; 2508.05629, 2608.01743, 2509.07430) · LAARA, rank-256 plasticity (no RL evidence /
over the cap; 2607.19391, 2601.06677).

## 4. Disagreements between papers worth knowing
- **Rank 1 under RL**: works (blog; TinyLoRA) vs collapses (2512.23165). Likely long-CoT vs short-answer; our D1 at r1/r2 works.
- **Learning on solved questions**: RL-ZVP reinforces all-correct groups; Pass@k training says over-learning easy questions causes
  local optima. zvp_h300 vs d1_h300 + probe will show which holds here.
- **Which tokens to push in wrong groups**: NSR damps updates on confident wrong tokens; RL-ZVP penalises confident tokens MOST.
- **Entropy**: helps (1-shot RLVR) vs fragile/no gain (2505.22617, 2508.10751). Our one seed: small positive lean.
