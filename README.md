# GRPO + LoRA for integer arithmetic (Qwen2.5-0.5B-Instruct)

NYU Deep Learning, Fall 2026, Project 2. A frozen Qwen2.5-0.5B-Instruct is adapted with LoRA (at most 1,000,000
trainable parameters) and trained with GRPO so that a single greedy completion (at most 128 new tokens) answers integer
arithmetic questions of six shapes: `a + b`, `a - b`, `a * b`, `a + b * c`, `(a - b) * c`, `a * b - c`.

## Contest rules enforced in code
- Only Qwen2.5-0.5B-Instruct; trainable parameters are counted from the built PEFT model and the run stops above 1,000,000.
- Training uses only the 1,800 provided training questions; validation and test are never trained on, and test answers come
  only from the adapted model. Prompt examples are training questions and are removed from the training set.
- Inference: one greedy completion, at most 128 new tokens, a fixed prompt that depends only on the expression, and a fixed
  parser (`FINAL: <integer>`). No sampling, reranking, ensembling or external tools.

## The system (D1)
- **Prompt `fewshot3`:** a short system instruction plus 8 worked examples (all training questions), three of them
  `a * b - c` questions worked by splitting the multiplier into tens and ones:
  `76 * 90 = 6840 / 76 * 2 = 152 / 6840 + 152 = 6992 / 6992 - 36 = 6956 / FINAL: 6956`.
- **Adapter:** LoRA on the MLP (rank 2) and attention (rank 1) projections of all 24 layers, alpha/r = 2: 964,608 parameters.
- **GRPO (TRL 0.18.1):** 16 completions per question, 8 questions per step, 450 steps, learning rate 8e-5, beta 0,
  temperature 1.0, reward 1 for a correct `FINAL` answer, 0.1 for a well-formed wrong answer, 0 otherwise.

## Results (validation, 300 questions, greedy)
| System | Validation | Sampled pass (16 samples / question, T=1) |
|---|---|---|
| Base model, starter prompt | 139/300 (46.3%) | — |
| Base model, `fewshot3` prompt (no training) | 268/300 (89.3%) | 71.0% |
| **D1** (`fewshot3` + GRPO), seed 42 | **297/300 (99.0%)** | 98.9% |
| D1, seed 43 | 297/300 (99.0%) | — |

- GRPO's contribution on the same 300 questions: 29 questions fixed, 0 broken (exact McNemar p ~ 4e-9). It also makes
  answers stable: 8 batch-size flips untrained, 0 after GRPO.
- D1's errors are all in `a * b - c`. A 2,000-question off-distribution probe (`data/probe/`, 20 categories, one change
  each from the contest shapes) is used to check that training does not narrow the model: D1 1938/2000.

## What else was tried (all measured against D1; none replaced it)
| Idea | Result |
|---|---|
| Two-level factorial screen (lr, group size, temperature, Dr.GRPO, LoRA+), 6 of 8 runs | 259-298/300; the one 298 gained a single answer that flips with batch size; one setting collapsed (259) |
| Reweighting `a * b - c` 5x | 297/300, same 3 errors |
| Fading the examples during training (plain prompt at inference) | 158/300: the model dropped its working |
| SFT warm start on worked procedures, then GRPO | 297/300; probe 1797-1799 (lost generality) |
| 32-shot prompt + GRPO | 297/300; probe 1886 |
| Entropy bonus, late-layer rank, DoRA r=1, RL-ZVP (two seeds each, held-out fold) | +0.8 to +2.0 points sampled on `a * b - c`, no greedy change; none meets the pre-stated rule |

## What limits D1 (diagnostics)
- **Lookahead.** Digits whose carry or borrow is decided two or more columns below are wrong far more often than digits
  decided one column below (subtraction, same place: 10.4% vs 0.5%) — the model writes digits left to right.
- **One-line tens products.** D1 gets every `a * d` product right (570/570) but 7 of 720 `a * d0` products wrong, each a
  missed carry into the thousands (e.g. `58 * 70 = 3960`). A prompt variant (`helper3`) adds the single-digit product
  as a helper line before each tens product.
- **Measurement power.** With 100 `a * b - c` questions the minimum detectable effect (80% power) is 3.4-4.6 points for one
  seed, so seed replicates and paired, per-question comparisons are used throughout.

## Repository layout
```
arith_rl/      package: config, data, prompts, rewards, lora, generation, train, evaluate, predict, metrics,
               probe, anatomy (error analysis), diagnose, facts, sft, registry, CLI
configs/       base.json (the D1 recipe) + experiments/*.json (one file per run) + queues/*.json (job lists)
tests/         unittest suites (CPU; GPU tests skip without torch)
scripts/       release build/install, queue runner with time guard, Slurm template
data/          train / validation / test CSVs and the generalisation probe
docs/          first_principles.md (analysis of what GRPO can and cannot change here)
literature/    literature review: protocol, screening record, 79 full-text notes, two syntheses
src/           legacy scripts that produced the first runs (kept for provenance)
DESIGN.md      system design: run identity, evaluation protocol, releases
```

## Usage
```
python -m arith_rl check   --config configs/experiments/d1_repro.json   # validate config, count parameters, print run id
python -m arith_rl train   --config configs/experiments/d1_repro.json
python -m arith_rl eval    --run results/<run_id> --out results/eval/<name>.json
python -m arith_rl compare results/eval/a.json results/eval/b.json --shape "N * N - N"
python -m arith_rl predict --run results/<run_id> --data data/test.csv --out submission.csv
python -m unittest discover -s tests -t .
```
Every run is identified by `<name>-<config hash>-s<seed>`; its directory holds `manifest.json` (config, commit, package
versions, data checksums) and `stats.json` (completion marker). On the cluster, code runs from immutable releases built
from a commit (`scripts/make_release.sh`, `scripts/install_release.sh`), and jobs run through `scripts/run_queue.py`.
