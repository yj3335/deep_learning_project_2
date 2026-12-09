# What the 29 papers mean for this project

Each paper's full-text notes are in `notes/<arxiv id>.md`: all 29 read in full (each note states the pages and line ranges read).
This page is the cross-paper reading, tied to our own measurements.

## Where we are (measured)
- D1 (8-example prompt, GRPO, LoRA 964,608 params): validation 297/300 on 2 seeds (same 3 errors). Sampled pass on
  N*N-N about 93-94%; all other shapes about 99-100%.
- Remaining errors: rare arithmetic slips in N*N-N (tens multiplication, final subtraction, one addition).
- About 97% of GRPO groups have zero reward variance late in training.

## Settled by the reading (no runs needed)
| Question | Answer | Source |
|---|---|---|
| Clip ranges, clip-higher, GSPO? | Irrelevant: with one update per rollout batch the ratio is 1, so clipping does nothing | DeepSeekMath A.1.5, DAPO, GSPO notes |
| rsLoRA? | At r <= 2 it is only a scale change, covered by the learning-rate factor | rsLoRA, LoRA Sec. 4.1 |
| Token-level loss, overlong shaping? | Built for long chains of thought (thousands of tokens); ours are <= 63 | DAPO |
| PiSSA? | Modifies base weights during training; converted adapter is 2x the trained size (over cap) | PiSSA App. C |
| Self-distillation / STaR / Prompt Baking / LUFFY? | Train on model-generated working; outside the "provided Q&A only" rule | notes |
| Finer step splitting? | Hurts: small models lose the plan; algorithmic prompting avoids extra copying steps | Zhou et al., our atomic test |
| Can GRPO fix questions the model never gets right? | No; RL sharpens what is sampled (Maj@K up, Pass@K not) | DeepSeekMath 5.2.2, Yue et al. |

## Open questions the reading supports testing (in order)
1. **Training settings (running: ff5 factorial):** learning rate (LoRA Learns Less, rsLoRA B.4), group size (DeepSeekMath used 64,
   SimpleRL-Zoo 32 > 8), temperature (ProRL, SimpleRL-Zoo), normalisation (Dr. GRPO; our analysis predicts std removal may hurt in
   the saturated regime), LoRA+ ratio (LoRA+ Init[1] guidance 4-8).
2. **DoRA at r=1 on all modules (854,016 params):** the strongest evidence for gains specifically at low rank (DoRA Table 15),
   though LoRA's low-rank numbers there look like unstable runs. Next screen candidate.
3. **Signal at saturation:** entropy bonus (1-shot RLVR: gains continue after training accuracy saturates, only with entropy loss);
   dynamic sampling of not-yet-solved questions (DAPO's biggest single gain, +8 AIME; ProRL; difficulty filtering). Theory
   (difficulty filtering Prop. 3.1) says nearly-solved questions give little signal, so both target the right problem; both need
   custom trainer code and tests.
4. **Late-layer MLP rank:** mechanism papers place arithmetic magnitude computation in mid-late MLPs and link off-by-10s errors to
   them (our errors are off by 100/200/100). Needs per-layer rank patterns in lora.py.

## Controls the reading says we owe
- Random-reward control (Spurious Rewards): with our 8-example prompt a format-only reward gives no signal, so use random
  reward to show GRPO's gain is real learning.
- Several seeds per arm; report variance (few papers here do; we should).
