"""Exact inference used for submissions: one greedy completion per question, <= 128 new tokens, fixed prompt,
provided parser, fixed batch. Output = parsed integer (or the parser's invalid sentinel) per row."""
import csv
import json
from pathlib import Path

from .data import ROOT, read_rows
from .starter_reward import parse_answer


def main(run_dir, data_path, output, prompt=None, batch=128, memory_fraction=None):
    from . import evaluate as E
    if memory_fraction:  # cap when sharing a GPU with training; outputs do not depend on it
        import torch
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    run_dir = Path(run_dir) if run_dir else None
    if run_dir and prompt is None:
        prompt = json.loads((run_dir / 'manifest.json').read_text())['config']['prompt']
    if prompt is None:
        raise ValueError('prompt name required for the base model')
    model, tok = E.load_model(run_dir)
    n_lora = sum(p.numel() for name, p in model.named_parameters() if 'lora_' in name)
    assert n_lora <= 1_000_000, n_lora
    rows = read_rows(Path(data_path) if Path(data_path).is_absolute() else ROOT / data_path)
    from . import generation as G
    g = G.generate(model, tok, [r['expression'] for r in rows], prompt, 128, batch=batch)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader()
        for r, x in zip(rows, g):
            w.writerow({'id': r['id'], 'answer': parse_answer(x['text'])})
    output.with_suffix('.jsonl').write_text(
        ''.join(json.dumps({'id': r['id'], 'completion': x['text']}) + '\n' for r, x in zip(rows, g)))
    print(f'{len(rows)} predictions -> {output} (prompt {prompt}, LoRA params {n_lora:,}, batch {batch})')
    return output
