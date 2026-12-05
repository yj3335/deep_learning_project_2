# System design

## Goals
1. Every result is reproducible from (git commit, config file, seed, data checksums).
2. Experiments differ only in config files; code paths are shared and tested.
3. One evaluation harness scores every model the same way, with paired, per-question metrics
   that stay informative near the ceiling.
4. Runs survive the interactive session (Slurm batch jobs where possible) and never silently overlap.
5. Contest rules are enforced in code (parameter cap, inference limits, data use), not by convention.

## Layout
```
arith_rl/            the package (stdlib + torch/transformers/peft/trl on the GPU side)
  config.py          JSON configs with `base` inheritance, schema validation, stable hash
  data.py            splits, checksums, shapes, leakage checks, prompt-example exclusion, reweighting
  prompts.py         named prompt templates (functions of the expression only)
  rewards.py         reward registry: starter (unchanged), format_only, ...
  lora.py            adapter construction from config, trainable-parameter cap enforcement
  generation.py      deterministic greedy / sampled generation, model loading (no bundled sampling defaults)
  metrics.py         scoring by shape and difficulty, paired tests (exact McNemar, sign test, bootstrap)
  evaluate.py        the harness: greedy val, per-question sampled pass, determinism, token headroom
  probe.py           generalisation probe (evaluation only): 20 categories, one change each from the contest shapes
  factorial.py       analysis of two-level factorial screens per the pre-stated rule
  train.py           GRPO training from a config; writes a run directory and manifest
  predict.py         exact inference script used for submissions
  registry.py        run IDs, manifests, results/registry.jsonl
  __main__.py        CLI: train | eval | predict | compare | check
configs/             base.json + experiments/*.json
tests/               unittest suites (CPU-only; GPU tests skip without torch)
scripts/             deploy (git archive -> immutable release on HPC), Slurm templates, queue runner
src/                 legacy code that produced Run 1, A, B, D1, D2, E1 (kept for provenance)
```

## Run identity and artefacts
- `run_id = <config name>-<config hash[:8]>-s<seed>`; directory `results/<run_id>/`.
- `manifest.json` (written first): resolved config, config hash, git commit, release path, package versions,
  data checksums, GPU, start time. `stats.json` (written last) is the completion marker.
- Code on HPC runs from `releases/<commit>/` (immutable). Never edit code in place on HPC.

## Evaluation protocol
- Primary: greedy accuracy on all 300 validation questions, by shape and difficulty (fixed batch 128).
- Sensitive secondary: per-question sampled pass rate (16 samples, T=1.0) on validation; compared paired by
  question between models.
- Decision rules are written in the experiment config (`decision` field) before the run starts.
- Determinism: answers must not change with batch size (checked at 1, 32, 128).
- Training-set accuracy is diagnostic only (in-sample).
- Generalisation probe (data/probe/probe_v1.csv): a diagnostic and tie-breaker, never a training or tuning set.

## Rule enforcement
- Trainable parameters asserted <= 1,000,000 at build time and recorded.
- Inference: one greedy completion, max 128 new tokens, repetition_penalty 1.0, fixed prompt by name.
- Prompts are functions of the expression only (no id/difficulty); prompt example questions are removed from training.
- Training data: train.csv only (config validation refuses any other file); validation used for evaluation/selection; test never scored.
- Methods that change base weights (e.g. PiSSA residual initialisation) are rejected by `lora.py`.
