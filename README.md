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
- SFT warm starts use only the training questions and their provided answers. Submission B's targets are worked solutions
  written by a script; Submission A's are the model's own sampled answers, kept only when they reach the provided answer.
- Generated questions (the benchmark sets below) are used only to evaluate and choose between models, never for training
  or prompts.
- The course staff confirmed over Slack that worked examples in the prompt, SFT on script-written steps, and evaluation on
  generated questions are allowed. Submission A's self-distillation step was not among these confirmations; we consider
  it within the rules because nothing beyond the provided training questions and answers is used.

## Final submissions
The team (Ae DL hai Mushkil) made two final submissions; the report is `report/Project2_Report_AeDLhaiMushkil.pdf`
(source `report/main.tex`).

| | Submission A | Submission B |
|---|---|---|
| Kaggle public / private | 0.98333 / 1.00000 | 1.00000 / 0.99761 |
| Validation (300) | 299/300 | 297/300 |
| Trainable parameters | 955,392 | 964,608 |
| Method | 11-example prompt; SFT on the model's own procedure-following answers; GRPO | 8-example prompt; SFT on script-written worked solutions; GRPO |
| Adapter and submission | `submissions/A/adapter/`, `submissions/A/submission.csv` | `submissions/B/adapter/`, `submissions/B/submission.csv` |
| Code | `notebooks/submissionA_final.ipynb` (training and inference) | the `arith_rl` package (this README) |

Details and reproduction commands for both: `submissions/README.md`. Dependencies: `requirements.txt`.

### Submission B: `gsft_safe`, seed 42
The safe-procedure SFT warm start followed by GRPO (details below).
- Validation 297/300 (easy 100/100, medium 99/100, hard 98/100); 964,608 trainable parameters; trained on one
  A100-40GB (SFT 3 min; GRPO 130 min while the GPU was shared with an evaluation job).
- `submissions/B/adapter/`: the LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`; base model
  `Qwen/Qwen2.5-0.5B-Instruct`). `submissions/B/submission.csv`: the submitted predictions. `submissions/B/test_completions.jsonl`: the
  model's full completion for each test question.
- Exact inference script: `arith_rl/predict.py` (prompt `safe3`, one greedy completion, at most 128 new tokens, batch 128):
  `python -m arith_rl predict --run submissions/B --prompt safe3 --data data/test.csv --out submission.csv --batch 128`
  (loads `submissions/B/adapter`).
- `notebooks/submissionB_results.ipynb` (executed): trainable-parameter count from the adapter file, validation accuracy overall
  and by difficulty for the base model, D1, SFT only and the final model, GRPO's contribution, the training reward, and
  successes and failures.

## Report
`report/Project2_Report_AeDLhaiMushkil.pdf` (7 pages; source `report/main.tex`, figures drawn by `report/make_figures.py`)
covers both submissions: problem and protocol, Submission A (prompt, self-distillation SFT, GRPO, checkpoint choice),
Submission B (D1, error analysis, the safe procedure, selection), a design-choices table, results by difficulty and by
shape, training curves, successes and failures, both experiment logs, and lessons and limitations.

**Main findings.**
1. The prompt decides what GRPO can learn. With the starter prompt the model almost never samples a correct `a * b - c`
   answer, so groups carry no gradient; with worked examples, GRPO fixed 29 validation questions and broke none.
2. Validation stops separating models near 297/300, so both submissions used larger held-out evaluations: A a 200-question
   holdout cut from training, B the generated benchmark sets below.
3. The changes that helped altered what the model is shown or trained on, not a GRPO hyperparameter: in both
   submissions an SFT warm start on a worked procedure, followed by GRPO, gave the best adapter.

**Validation by shape** (correct out of 50):

| System | `a + b` | `a - b` | `a * b` | `a + b * c` | `(a - b) * c` | `a * b - c` |
|---|---|---|---|---|---|---|
| Base model, `fewshot3` prompt | 35 | 44 | 50 | 49 | 50 | 40 |
| D1, seed 42 | 50 | 50 | 50 | 50 | 50 | 47 |
| A, SFT only (S3) | 50 | 50 | 50 | 50 | 50 | 45 |
| **A, submitted (S4 checkpoint-300)** | 50 | 50 | 50 | 50 | 50 | **49** |
| B, SFT only | 50 | 50 | 50 | 50 | 50 | 44 |
| **B, submitted (seed 42)** | 50 | 50 | 49 | 50 | 50 | **48** |

**Design choices (report Table 2).** LoRA placement did not matter at this budget (starter-style `q`, `v` rank 8 scored
287 against 286 for all seven projections). Neither a partial-credit reward nor an entropy bonus beat the starter reward,
and one entropy run collapsed. Group size 16 (starter: 4) keeps more groups informative; group 32 cost twice as much
without a clear gain. A's GRPO needed a low learning rate (1e-5; 5e-5 drifted). The worked procedure and the SFT warm
start were the choices that mattered: A's borrow line cut wrong final subtractions from 12 to 2 among failures, and B's
safe procedure gave +2.08 points on the `main` benchmark.

## The GRPO baseline system (D1)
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
| Supplied GRPO baseline (starter notebook, 150 steps) | 142/300 (47.3%) | — |
| Base model, `fewshot3` prompt (no training) | 268/300 (89.3%) | 71.0% |
| **D1** (`fewshot3` + GRPO), seed 42 | **297/300 (99.0%)** | 98.9% |
| D1, seed 43 | 297/300 (99.0%) | — |

- GRPO's contribution on the same 300 questions: 29 questions fixed, 0 broken (exact McNemar p ~ 4e-9). It also makes
  answers stable: 8 batch-size flips untrained, 0 after GRPO.
- D1's errors are all in `a * b - c`. A 2,000-question off-distribution probe (`data/probe/`, 20 categories, one change
  each from the contest shapes) is used to check that training does not narrow the model: D1 1938/2000.

## Benchmark sets and selection
Validation cannot separate the stronger models: D1 already scores 297/300, and validation has only 50 `a * b - c`
questions. Models are therefore compared on large generated sets (`arith_rl/bench.py`), used for evaluation only:
- `main` and `confirm`: 10,000 `a * b - c` questions each, disjoint, drawn like the contest data (factors a <= b from
  10..99, c from 10..99; all 450 contest questions of this shape have a <= b). `shapes`: 8,270 questions over the other
  five shapes.
- Every train, validation and test expression is excluded, so no test answer is ever computed. Each question list is fixed
  by a seed and an md5 checksum; comparisons are paired per question (95% CI and exact McNemar test).

**Selection rule (fixed before the scores):** the candidate with the best `main` score among those that beat D1 seed 42
there (paired 95% CI above 0) and pass the guards (validation >= 295/300, no validation shape more than one question below
D1, probe not more than 40 below D1); it must then also beat D1 on `confirm`. Picking the best of many models on one set
overstates the winner, so `confirm` only passes or fails the finalist and never ranks models.

## Benchmark results (`a * b - c`, 10,000 questions per set)
| System | `main` | vs D1 (95% CI) | `confirm` | Validation | Probe |
|---|---|---|---|---|---|
| Base model, `fewshot3` (no training) | 6730 | | | 268 | |
| **D1**, seed 42 | **9119** | reference | **9082** | 297 | 1938 |
| D1, seed 43 | 9120 | +0.01 (-0.38, +0.40) | | 297 | |
| D2 (D1 with `a * b - c` reweighted 5x) | 9206 | +0.87 (+0.44, +1.30) | 9188: +1.06 (+0.62, +1.50) | 297 | 1952 |
| ff5_r5 (factorial screen, run 5) | 9198 | +0.79 (+0.41, +1.17) | 9172: +0.90 (+0.52, +1.28) | 297 | 1912 |
| Safe procedure, SFT only | 8937 | | | 294 | |
| **Safe procedure, SFT + GRPO, seed 42** | **9327** | **+2.08 (+1.43, +2.73)** | **9244: +1.62 (+0.94, +2.30)** | 297 | 1754 |
| Column procedure, SFT + GRPO | 9180 | +0.61 (+0.04, +1.18) | | 295 | 1660 |
| D1 recipe after SFT on D1's own procedure | 9178 | +0.59 (+0.14, +1.04) | | 296 | 1890 |
| Hard-question GRPO (group 32, adaptive sampling) from the column SFT | 9172 | +0.53 (-0.02, +1.08) | | 296 | 1623 |

- D1's two seeds score within one question of each other (9119 vs 9120). More than 30 other trained variants were scored
  on `main` (entropy bonus, late-layer rank, DoRA, RL-ZVP, adaptive sampling, the other factorial runs, many-shot prompts);
  none beats D1 with a CI above 0, and one collapsed run scores 6608.
- D1's remaining `a * b - c` errors (contest-like questions): 60% in the final subtraction (a borrow off by 10 or 100), 28% in
  adding the two partial products, 12% in a multiplication.

## The safe procedure (SFT warm start, then GRPO)
The procedure targets D1's two most common errors. A single-digit product comes before each tens product, so the tens
product only appends a zero, and the final subtraction works on the last two digits first, so no step needs a borrow from
further left:
```
23 * 1 = 23 / 23 * 10 = 230 / 23 * 4 = 92 / 230 + 92 = 322 / 22 - 37 = -15 / 100 - 15 = 85 / 200 + 85 = 285 / FINAL: 285
```
Stage 1 is SFT (2 epochs) on every training question (prompt examples excluded) written this way by a script, ending with the provided answer, with
prompt `safe3`. Stage 2 is the D1 GRPO recipe from that adapter. GRPO's contribution: validation 294 -> 297, `main` 8937 -> 9327.

| Seed | Validation (`a * b - c` /50) | `main` | vs D1 (95% CI) | Probe |
|---|---|---|---|---|
| 42 | 297 (48) | 9327 | +2.08 (+1.43, +2.73) | 1754 |
| 43 | 295 (46) | 9213 | +0.94 (+0.27, +1.61) | 1715 |
| 44 | 294 (45) | 9125 | +0.06 (-0.63, +0.75) | 1754 |
| 46 | 293 (44) | 9207 | +0.88 (+0.21, +1.55) | 1719 |

- The method is seed-sensitive: on new seeds it averages about +0.6 points over D1, and seed 42 is the best draw. The seed-42
  adapter's own gain was measured on two independent sets (`main` +2.08, `confirm` +1.62).
- Its probe score is lower than D1's. The loss is in probe families outside the contest shapes (e.g. the `ord_mul_swap`
  family, 29/100 vs D1 98/100); on the contest-like probe questions it scores 597/600 vs D1 590/600.
- Its answers are longer (up to 128 tokens): 1 to 3 per 10,000 `main` questions hit the 128-token limit.

## Earlier experiments (validation and probe)
| Idea | Result |
|---|---|
| Two-level factorial screen (lr, group size, temperature, Dr.GRPO, LoRA+), 6 of 8 runs | 259-298/300; the one 298 gained a single answer that flips with batch size; one setting collapsed (259) |
| Reweighting `a * b - c` 5x | 297/300, same 3 errors |
| Fading the examples during training (plain prompt at inference) | 158/300: the model dropped its working |
| First SFT warm starts (D1 and digit-split procedures), then GRPO | 297/300; probe 1797-1799 (lost generality) |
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
               bench (generated evaluation sets), probe, anatomy (error analysis), diagnose, facts, sft, manyshot,
               registry, CLI
configs/       base.json (the D1 recipe) + experiments/*.json (one file per run) + queues/*.json (job lists)
tests/         unittest suites (CPU; GPU tests skip without torch)
notebooks/     submissionA_final.ipynb and submissionA_playground.ipynb (Submission A); submissionB_results.ipynb
               (Submission B, executed)
submissions/   A/ and B/: the submitted adapters and submission CSVs (see submissions/README.md)
report/        the project report: PDF, LaTeX source, figures and the script that draws them
results/       saved evaluation and training records read by the notebook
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
python -m arith_rl sft     --config configs/experiments/full/sftp_safe_s42.json   # SFT stage of a warm-started run
python -m arith_rl predict --run results/<run_id> --data data/test.csv --out submission.csv [--memory-fraction 0.2]
python -m arith_rl.bench   --run results/<run_id> --set main|confirm|shapes --out results/bench2/<name>.json
python -m arith_rl.bench   compare results/bench2/a.json results/bench2/b.json
python -m unittest discover -s tests -t .
```
Every run is identified by `<name>-<config hash>-s<seed>`; its directory holds `manifest.json` (config, commit, package
versions, data checksums) and `stats.json` (completion marker). On the cluster, code runs from immutable releases built
from a commit (`scripts/make_release.sh`, `scripts/install_release.sh`), and jobs run through `scripts/run_queue.py`.
