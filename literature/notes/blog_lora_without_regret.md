# blog — LoRA Without Regret (John Schulman and Thinking Machines Lab, 29 Sep 2025; https://thinkingmachines.ai/blog/lora/)

Read: full web page (≈42.6k characters, no truncation reported), 2026-12-07. Non-arXiv technical blog: no peer review;
several figures carry the evidence and their values are not in the text. Numbers below are as stated in the prose.

## 1. Claims
- With LoRA on all weight matrices (especially MLP/MoE) and enough capacity for the data, LoRA matches full fine-tuning (FullFT) in
  sample efficiency and final performance ("low-regret regime").
- For RL, LoRA matches FullFT "even with ranks as low as 1".
- Attention-only LoRA "significantly underperforms" MLP-only, even at matched parameter count; adding attention to MLP adds nothing.
- Optimal LoRA learning rate ≈ 10× the FullFT learning rate, for SL and RL; ~15× for short runs (< ~100 steps; anecdotal).
- LoRA is less tolerant than FullFT of large batch sizes (SL experiments), independent of rank.

## 2. RL experiments
Llama-3.1-8B base on MATH and GSM8K (Qwen avoided because of math pretraining contamination); Qwen3-8B-Base on DeepMath-103K with
completions capped at 8,192 tokens, evaluated on AIME 2024/2025. Policy gradient with importance-sampling correction and
group-mean baselines. LR sweeps per setting; LoRA shows a wider range of good learning rates and the same peak reward as FullFT
"within the precision limits afforded by the noisiness of RL". RL batch sizes, absolute learning rates and run lengths are not given.

## 3. Capacity argument
- Policy gradient gets O(1) bits per episode (bounded by the entropy of the advantage, ≤ log B for B advantage bins); SL gets
  O(tokens). MATH: ~10,000 problems × 32 samples ≈ 320,000 bits vs ≈ 3M parameters for rank-1 LoRA on Llama-3.1-8B.
- Caveat stated: an upper bound; if the initial policy gets zero reward, the advantage entropy is zero and nothing is learned.

## 4. Hyperparameters
W' = W + (α/r)BA, α = 32; standard PEFT init (A uniform 1/sqrt(d_in), B = 0), same LR for A and B; authors "were unable to improve
on these hyperparameters". Optimal LR nearly rank-independent (< 2× change from rank 4 to 512; rank 1 somewhat lower). LoRA+ is a
reparametrisation of the same space.

## 5. Limitations (stated)
LR-ratio theory incomplete; 15× short-run multiplier anecdotal; the 1-bit-per-episode claim is an upper bound for policy gradient;
RL curves noisy; DeepMath runs truncated.

## 7. Relevance to our project
- **Our information budget is tiny.** D1 trains 450 steps × 8 prompts × 16 samples = 57,600 episodes, so ≤ 57,600 bits — and with
  ~97% zero-variance groups late in training, far less (zero-variance groups carry zero bits by this argument). Our adapter has
  964,608 parameters: we are deep in the low-regret regime; capacity is not the bottleneck (agrees with 2602.04118). Adapter
  variants (DoRA, layer allocation, smaller/larger rank) should not be expected to change accuracy much; what limits us is the
  number of informative episodes. This is the theoretical case for RL-ZVP-style signal from zero-variance groups, or for more
  steps on the near-solved questions.
- **MLP over attention:** our D1 config already puts rank 2 on MLP and rank 1 on attention; the blog supports that MLP carries the
  adaptation. late_h300 keeps attention r = 1 everywhere — consistent.
- **Learning rate:** our 8e-5 for a 0.5B model with LoRA is plausible against the "~10× FullFT" rule (FullFT RL LRs for 0.5-1.5B
  models are typically 1e-6..1e-5); our ff5 screen already varied lr.
- **Batch size:** our 128 completions per step is moderate; the large-batch penalty was shown for SL, not RL.
- Transfer confidence: medium (Llama/Qwen 8B, long CoT; but the capacity argument is general).

## 8. Decision input
- No run. Use the information argument in the synthesis: rank the remaining options by how many informative episodes they add
  (RL-ZVP, longer training on near-solved items, more samples per group) rather than by adapter capacity.
