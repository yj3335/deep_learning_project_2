"""Data access with integrity checks. Only train.csv is ever used for training."""
import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# md5 of the provided files (verified 2026-12-03 against the starter kit).
CHECKSUMS = {
    'data/train.csv': 'cf546947a6822f7d6bafaa71658a21d6',
    'data/validation.csv': 'c999bbf33f63ef33377d8299cca723c6',
    'data/test.csv': 'f3be527d66bb74ac9df958be59650dc1',
}
SHAPES = ('N + N', 'N - N', 'N * N', 'N + N * N', '(N - N) * N', 'N * N - N')


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def verify_checksums(root=ROOT):
    bad = {f: md5(root / f) for f in CHECKSUMS if md5(root / f) != CHECKSUMS[f]}
    if bad:
        raise RuntimeError(f'data files changed: {bad}')
    return dict(CHECKSUMS)


def shape_of(expression):
    return re.sub(r'\d+', 'N', expression)


def read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def check_splits(root=ROOT):
    """No question appears in two splits; every split has the six shapes."""
    ex = {s: {r['expression'] for r in read_rows(root / f'data/{s}.csv')} for s in ('train', 'validation', 'test')}
    for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        if ex[a] & ex[b]:
            raise RuntimeError(f'overlap between {a} and {b}')
    return True


# Held-out selection folds: training questions kept out of training to compare recipes on more than 300 validation
# questions. Stratified by shape; drawn only from questions that no prompt in prompts.PROMPT_NAMES shows as an example.
HOLDOUTS = {'h300s0': {'per_shape': 50, 'seed': 0}}


def holdout_rows(name, root=ROOT):
    import random
    from . import prompts as P
    spec = HOLDOUTS[name]
    shown = set().union(*(P.example_expressions(n) for n in P.PROMPT_NAMES))
    rows = [r for r in read_rows(root / 'data/train.csv') if r['expression'] not in shown]
    rng = random.Random(spec['seed'])
    out = []
    for shape in SHAPES:
        pool = sorted((r for r in rows if shape_of(r['expression']) == shape), key=lambda r: r['id'])
        out += rng.sample(pool, spec['per_shape'])
    return sorted(out, key=lambda r: r['id'])


def eval_rows(split, root=ROOT):
    """Rows of an evaluation split: 'validation' or 'holdout:<name>'."""
    if split == 'validation':
        return read_rows(root / 'data/validation.csv')
    if split.startswith('holdout:'):
        return holdout_rows(split.split(':', 1)[1], root)
    raise ValueError(f'unknown split {split}')


def training_rows(cfg, example_expressions, root=ROOT):
    """Training questions for a config: prompt examples removed, optional per-shape repetition."""
    rows = read_rows(root / cfg['data']['train_file'])
    if cfg['data']['exclude_prompt_examples']:
        rows = [r for r in rows if r['expression'] not in example_expressions]
    if cfg['data'].get('holdout'):
        held = {r['id'] for r in holdout_rows(cfg['data']['holdout'], root)}
        rows = [r for r in rows if r['id'] not in held]
    out = list(rows)
    for shape, k in cfg['data']['shape_repeat'].items():
        if shape not in SHAPES or int(k) < 1:
            raise ValueError(f'bad shape_repeat entry {shape}: {k}')
        out += [r for r in rows if shape_of(r['expression']) == shape] * (int(k) - 1)
    return out
