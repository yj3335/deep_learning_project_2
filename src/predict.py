"""Exact inference used for validation and the submission: one greedy completion, <=128 new tokens,
fixed prompt, provided parser. Output contains only what the model generated (parsed integer or sentinel).

python predict.py --run results/run1 --data data/test.csv --output results/run1/submission.csv
"""
import argparse, csv, json, sys
from pathlib import Path
import torch
from peft import PeftModel
from common import *

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default='', help='run dir with adapter/ and meta.json; empty = frozen base')
    p.add_argument('--prompt', default=None)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch', type=int, default=128)
    a = p.parse_args()
    model, tok = load_base()
    prompt = a.prompt
    if a.run:
        meta = json.load(open(Path(a.run) / 'meta.json'))
        prompt = prompt or meta['prompt']
        model = PeftModel.from_pretrained(model, str(Path(a.run) / 'adapter'))
    prompt = prompt or 'starter'
    n = sum(x.numel() for nm, x in model.named_parameters() if 'lora_' in nm)
    print('LoRA parameters:', n, 'prompt:', prompt); assert n <= CAP
    rows = read_rows(a.data)
    if a.limit: rows = rows[:a.limit]
    recs = generate(model, tok, [r['expression'] for r in rows], prompt, 128, batch=a.batch)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader()
        for r, x in zip(rows, recs): w.writerow({'id': r['id'], 'answer': parse_answer(x['text'])})
    a.output.with_suffix('.jsonl').write_text(''.join(json.dumps({'id': r['id'], 'completion': x['text']}) + '\n' for r, x in zip(rows, recs)))
    if 'answer' in rows[0]:
        res = score(rows, recs); show(res, f'{a.data.name} {a.run or "base"}')
        json.dump(res['by'], open(a.output.with_suffix('.metrics.json'), 'w'), indent=1)
    print('saved', len(rows), 'predictions to', a.output)
