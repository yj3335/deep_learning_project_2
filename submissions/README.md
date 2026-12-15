# Final submissions

Both adapters are LoRA adapters for `Qwen/Qwen2.5-0.5B-Instruct` (base weights frozen). Each folder holds the submitted
predictions (`submission.csv`, columns `id,answer`, 600 rows in `data/test.csv` order) and the adapter that produced them.
Inference for both: one greedy completion per question, at most 128 new tokens, fixed prompt, answer parsed from the
`FINAL: <integer>` line. The project report is `report/Project2_Report_AeDLhaiMushkil.pdf`.

| | A | B |
|---|---|---|
| Kaggle public / private | 0.98333 / 1.00000 | 1.00000 / 0.99761 |
| Validation (300) | 299/300 | 297/300 |
| Trainable parameters | 955,392 | 964,608 |
| LoRA | rank 4 attention, rank 1 MLP, alpha 32, all 24 layers | rank 1 attention, rank 2 MLP, alpha/r = 2, all 24 layers |
| Training | SFT on the model's own procedure-following answers (S3), then GRPO 300 steps (S4, checkpoint-300) | SFT on script-written worked solutions, then GRPO 450 steps (`gsft_safe`, seed 42) |
| Prompt | `fewshot11_sub` (11 worked examples) | `safe3` (8 worked examples) |

## A
- `A/adapter/`: the adapter (`adapter_model.safetensors`, `adapter_config.json`) and the tokenizer files saved with it.
- `A/checkpoint_state/`: optimizer, scheduler, RNG state and trainer log of the same checkpoint; needed only to resume
  training, not for inference.
- `A/submission.csv`: the submitted predictions.
- Training and inference code: `notebooks/submissionA_final.ipynb`. Its section 11 rebuilds the submission from
  `submissions/A/adapter` with no training (prompt `fewshot11_sub`, greedy, batches of 64, bf16) and compares the result
  with `A/submission.csv`; run sections 0 to 6 first. Versions: Python 3.9, torch 2.8.0, transformers 4.57.6,
  TRL 0.24.0, PEFT 0.17.1.

## B
- `B/adapter/`: the adapter. `B/submission.csv`: the submitted predictions. `B/test_completions.jsonl`: the model's full
  completion for each test question.
- Reproduce the submission from the repository root (versions in `requirements.txt`):
  `python -m arith_rl predict --run submissions/B --prompt safe3 --data data/test.csv --out submission.csv --batch 128`
- Executed results notebook: `notebooks/submissionB_results.ipynb`.
