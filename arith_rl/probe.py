"""Generalisation probe: does the model do arithmetic, or only the six contest shapes?

EVALUATION ONLY. The probe file is never used for training, prompt examples or tuning by trial and error: the contest
forbids training on generated labelled problems, and `config.validate` refuses any training file but data/train.csv.
The labels are computed here from the operands (exact integers), which is allowed for scoring outside the contest's test
set; test answers still come only from the model.

Design: 100 questions per category. `id_*` controls are fresh questions drawn like the contest shapes (operand ranges as
in train/validation/test: 2-digit = 10-99, 1-digit = 2-9, no negative answers); every other category changes ONE thing
relative to a control, so a drop can be attributed:
  order  - same operations, different order          (e.g. N * N + N with the product first)
  combo  - known operators in a new structure          (e.g. (N + N) * N, N + N - N)
  size   - operand sizes outside the contest ranges    (3-digit, 2-digit x 2-digit alone, 1-digit only)
  sign   - negative results
Scored greedily with the fixed inference settings (batch 128, <= 128 new tokens); reported per category with Wilson 95%.
"""
import csv
import json
import random
import time
from pathlib import Path

from .data import ROOT, read_rows
from . import metrics as M
from .starter_reward import INVALID, parse_answer

PROBE_FILE = 'data/probe/probe_v1.csv'
PROBE_MD5 = 'de4ca4210b8426cdb863aea3feacffd8'  # the committed file every model is scored on
SEED = 20261204
PER_CATEGORY = 100

D2 = (10, 99)    # 2-digit
D1 = (2, 9)      # 1-digit as used in the contest's multiplications
D3 = (100, 999)  # 3-digit
S1 = (1, 9)      # single digits for the small-number category


def _r(rng, lo_hi):
    return rng.randint(*lo_hi)


# category -> (family, generator returning (expression, answer) or None to redraw)
def _id_add(g): a, b = _r(g, D2), _r(g, D2); return f'{a} + {b}', a + b
def _id_sub(g): a, b = _r(g, D2), _r(g, D2); return (f'{a} - {b}', a - b) if a > b else None
def _id_mul(g): a, b = _r(g, D2), _r(g, D1); return f'{a} * {b}', a * b
def _id_add_mul(g): a, b, c = _r(g, D2), _r(g, D1), _r(g, D1); return f'{a} + {b} * {c}', a + b * c
def _id_paren(g):
    a, b, c = _r(g, D2), _r(g, D2), _r(g, D1)
    return (f'({a} - {b}) * {c}', (a - b) * c) if a > b else None
def _id_mul_sub(g): a, b, c = _r(g, D2), _r(g, D2), _r(g, D2); return f'{a} * {b} - {c}', a * b - c

def _ord_mul_add(g): a, b, c = _r(g, D1), _r(g, D1), _r(g, D2); return f'{a} * {b} + {c}', a * b + c
def _ord_mul_swap(g): a, b = _r(g, D1), _r(g, D2); return f'{a} * {b}', a * b
def _ord_paren_right(g):
    a, b, c = _r(g, D1), _r(g, D2), _r(g, D2)
    return (f'{a} * ({b} - {c})', a * (b - c)) if b > c else None
def _combo_mul_add(g): a, b, c = _r(g, D2), _r(g, D2), _r(g, D2); return f'{a} * {b} + {c}', a * b + c
def _combo_paren_add(g): a, b, c = _r(g, D2), _r(g, D2), _r(g, D1); return f'({a} + {b}) * {c}', (a + b) * c
def _combo_add_sub(g):
    a, b, c = _r(g, D2), _r(g, D2), _r(g, D2)
    return (f'{a} + {b} - {c}', a + b - c) if a + b >= c else None
def _combo_sub_mul(g):
    a, b, c = _r(g, D2), _r(g, D1), _r(g, D1)
    return (f'{a} - {b} * {c}', a - b * c) if a >= b * c else None

def _size_mul_2x2(g): a, b = _r(g, D2), _r(g, D2); return f'{a} * {b}', a * b
def _size_add_3d(g): a, b = _r(g, D3), _r(g, D3); return f'{a} + {b}', a + b
def _size_sub_3d(g): a, b = _r(g, D3), _r(g, D3); return (f'{a} - {b}', a - b) if a > b else None
def _size_mul_3x1(g): a, b = _r(g, D3), _r(g, D1); return f'{a} * {b}', a * b
def _size_small(g):
    a, b, op = _r(g, S1), _r(g, S1), g.choice('+-*')
    if op == '-' and a < b:
        return None
    return f'{a} {op} {b}', {'+': a + b, '-': a - b, '*': a * b}[op]

def _sign_sub(g): a, b = _r(g, D2), _r(g, D2); return (f'{a} - {b}', a - b) if a < b else None
def _sign_paren(g):
    a, b, c = _r(g, D2), _r(g, D2), _r(g, D1)
    return (f'({a} - {b}) * {c}', (a - b) * c) if a < b else None


CATEGORIES = {
    'id_add': ('control', _id_add), 'id_sub': ('control', _id_sub), 'id_mul': ('control', _id_mul),
    'id_add_mul': ('control', _id_add_mul), 'id_paren': ('control', _id_paren), 'id_mul_sub': ('control', _id_mul_sub),
    'ord_mul_add': ('order', _ord_mul_add), 'ord_mul_swap': ('order', _ord_mul_swap),
    'ord_paren_right': ('order', _ord_paren_right),
    'combo_mul_add': ('combo', _combo_mul_add), 'combo_paren_add': ('combo', _combo_paren_add),
    'combo_add_sub': ('combo', _combo_add_sub), 'combo_sub_mul': ('combo', _combo_sub_mul),
    'size_mul_2x2': ('size', _size_mul_2x2), 'size_add_3d': ('size', _size_add_3d), 'size_sub_3d': ('size', _size_sub_3d),
    'size_mul_3x1': ('size', _size_mul_3x1), 'size_small': ('size', _size_small),
    'sign_sub': ('sign', _sign_sub), 'sign_paren': ('sign', _sign_paren),
}


def build(out_path=ROOT / PROBE_FILE, seed=SEED, per_category=PER_CATEGORY):
    """Generate the probe once; the committed file (and its md5 in tests) is what every model is scored on."""
    rng = random.Random(seed)
    taken = {r['expression'] for s in ('train', 'validation', 'test') for r in read_rows(ROOT / f'data/{s}.csv')}
    rows = []
    for cat, (family, gen) in CATEGORIES.items():
        got = 0
        while got < per_category:
            x = gen(rng)
            if x is None or x[0] in taken:
                continue
            taken.add(x[0])
            rows.append({'id': f'probe_{cat}_{got:03d}', 'category': cat, 'family': family,
                         'expression': x[0], 'answer': x[1]})
            got += 1
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'category', 'family', 'expression', 'answer'])
        w.writeheader()
        w.writerows(rows)
    return out_path


def summarise(rows, texts, n_tokens, eos):
    by = {}
    for r, t, n, e in zip(rows, texts, n_tokens, eos):
        pred = parse_answer(t)
        for key in ('all', 'family:' + r['family'], 'category:' + r['category']):
            d = by.setdefault(key, {'n': 0, 'correct': 0, 'invalid': 0, 'truncated': 0, 'max_tokens': 0})
            d['n'] += 1
            d['correct'] += int(pred == int(r['answer']))
            d['invalid'] += int(pred == INVALID)
            d['truncated'] += int(not e)
            d['max_tokens'] = max(d['max_tokens'], n)
    for d in by.values():
        d['acc'] = d['correct'] / d['n']
        d['ci95'] = M.wilson(d['correct'], d['n'])
    return by


def run(run_dir, prompt, out_path, batch=128, memory_fraction=None):
    import torch
    from . import evaluate as E, generation as G
    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    t0 = time.time()
    model, tok = E.load_model(run_dir)
    rows = read_rows(ROOT / PROBE_FILE)
    g = G.generate(model, tok, [r['expression'] for r in rows], prompt, 128, batch=batch)
    out = {'run_dir': str(run_dir) if run_dir else None, 'prompt': prompt, 'probe_file': PROBE_FILE,
           'by': summarise(rows, [x['text'] for x in g], [x['n_tokens'] for x in g], [x['eos'] for x in g]),
           'answers': {r['id']: parse_answer(x['text']) for r, x in zip(rows, g)},
           'texts': {r['id']: x['text'] for r, x in zip(rows, g)},
           'seconds': time.time() - t0}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out
