"""N*N-N benchmark (evaluation only): 10,000 synthetic `a * b - c` questions, a, b, c = 10..99 as in the contest data.

Selection rule (user, 2026-12-11): best 'main' score among candidates passing the guards, then the finalist must also beat D1
on 'confirm' (paired 95% CI above 0) before it is submitted: picking the best of ~40 models on one set overstates the winner.

Why: validation has 50 N*N-N questions and D1 already gets 297/300, so validation cannot show a better model (a perfect one
gains 3 questions, inside the noise). Nearly every remaining error is in this shape, so this set is the primary measure for
choosing a submission (user decision, 2026-12-09); validation and the probe are guards against harm elsewhere.

Never used for training, prompt examples or tuning by trial and error (the contest forbids training on generated labelled
problems). Labels are exact integers computed from the operands, for scoring only; any expression that is a train, validation
or test question is excluded, so no test answer is ever computed. The question list is a pure function of the set and N; its md5
is stored with every result and `compare` refuses results from different lists.

Usage:
  python -m arith_rl.bench --run DIR --out results/bench2/<name>.json [--set main|confirm] [--memory-fraction 0.3]
  python -m arith_rl.bench compare results/bench/a.json results/bench/b.json
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from .starter_reward import parse_answer

N = 10000
# set -> (seed, contest-like). 'main' is the selection measure, 'confirm' (disjoint from 'main') only re-tests a finalist.
# Contest-like: in every N * N - N question of train/validation/test (450 of 450) the first factor is <= the second, i.e. the
# two factors are a sorted pair of uniform 10..99 draws; c is uniform 10..99. 'v1' (2026-12-09) drew both factors uniformly,
# so about half its questions have a > b, a form the contest never asks: kept only to read old results.
SETS = {'v1': (20261209, False), 'main': (20261211, True), 'confirm': (20261212, True), 'shapes': (20261213, None)}
# 'shapes' (2026-12-12): guard set for the five other contest shapes, up to SHAPE_N each, drawn like the contest data
# (train+validation, 2,100 questions): N + N sorted a <= b, N - N sorted a >= b, (N - N) * N with a >= b, factors 10..99,
# single digits 2..9. N * N has only 720 possible questions and most are contest questions, so it keeps what remains.
# Selection is by a hash of (seed, expression), independent of the Python version. Professor allowed evaluation and
# selection on generated questions never used for training (Slack, 2026-12-12).
SHAPES = ('N + N', 'N - N', 'N * N', 'N + N * N', '(N - N) * N')
SHAPE_N = 2000
SEED = SETS['main'][0]


def _held():
    from .data import ROOT, read_rows
    return {r['expression'] for s in ('train', 'validation', 'test') for r in read_rows(ROOT / f'data/{s}.csv')}


def _shape_space(shape):
    R, D = range(10, 100), range(2, 10)
    if shape == 'N + N':
        return [(f'{a} + {b}', a + b) for a in R for b in R if a <= b]
    if shape == 'N - N':
        return [(f'{a} - {b}', a - b) for a in R for b in R if a >= b]
    if shape == 'N * N':
        return [(f'{a} * {d}', a * d) for a in R for d in D]
    if shape == 'N + N * N':
        return [(f'{a} + {d} * {u}', a + d * u) for a in R for d in D for u in D]
    if shape == '(N - N) * N':
        return [(f'({a} - {b}) * {d}', (a - b) * d) for a in R for b in R if a >= b for d in D]
    raise ValueError(shape)


def shape_questions(n=SHAPE_N):
    seed, held, out = SETS['shapes'][0], _held(), []
    for shape in SHAPES:
        pool = [q for q in _shape_space(shape) if q[0] not in held]
        pool.sort(key=lambda q: hashlib.md5(f'{seed} {q[0]}'.encode()).hexdigest())
        out += pool[:n]
    return out


def shape_spans(qs):
    """Shape -> [start, end) in a 'shapes' question list (questions are grouped by shape, in SHAPES order)."""
    import re
    spans = {}
    for i, (e, _) in enumerate(qs):
        k = re.sub(r'\d+', 'N', e)
        spans.setdefault(k, [i, i])[1] = i + 1
    return spans


def questions(n=N, which='main'):
    if which == 'shapes':
        return shape_questions()
    seed, sorted_pair = SETS[which]
    held = _held()
    if which == 'confirm':
        held |= {e for e, _ in questions(N, 'main')}
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < n:
        a, b, c = rng.randint(10, 99), rng.randint(10, 99), rng.randint(10, 99)
        if sorted_pair:
            a, b = min(a, b), max(a, b)
        e = f'{a} * {b} - {c}'
        if e in held or e in seen:
            continue
        seen.add(e)
        out.append((e, a * b - c))
    return out


def digest(qs):
    return hashlib.md5('\n'.join(e for e, _ in qs).encode()).hexdigest()


def summarise(qs, texts, n_tokens, eos):
    preds = [parse_answer(t) for t in texts]
    ok = [p == v for p, v in zip(preds, (v for _, v in qs))]
    wrong = [{'q': e, 'answer': v, 'pred': p, 'text': t[:300]} for (e, v), p, t, k in zip(qs, preds, texts, ok) if not k]
    return {'n': len(qs), 'correct': sum(ok), 'acc': sum(ok) / len(qs), 'truncated': sum(not x for x in eos),
            'max_tokens': max(n_tokens), 'ok': ''.join('1' if k else '0' for k in ok), 'wrong': wrong}


def run(run_dir, prompt, out_path, memory_fraction=None, n=N, which='main'):
    import torch
    from . import evaluate as E, generation as G
    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    t0 = time.time()
    qs = questions(n, which)
    model, tok = E.load_model(run_dir)
    g = G.generate(model, tok, [e for e, _ in qs], prompt, 128, batch=128)  # the fixed inference batch
    res = summarise(qs, [x['text'] for x in g], [x['n_tokens'] for x in g], [x['eos'] for x in g])
    res.update({'run_dir': str(run_dir) if run_dir else None, 'prompt': prompt, 'md5': digest(qs), 'set': which, 'seed': SETS[which][0],
                'seconds': time.time() - t0})
    if which == 'shapes':
        res['spans'] = shape_spans(qs)
        res['by_shape'] = {k: {'n': j - i, 'correct': res['ok'][i:j].count('1')} for k, (i, j) in res['spans'].items()}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


def compare(a, b):
    """Paired comparison b - a on the same questions: discordant counts, difference in points with a 95% CI (normal
    approximation for paired proportions) and the exact two-sided McNemar p-value."""
    import math
    if a['md5'] != b['md5']:
        raise ValueError('results are from different question lists')
    n = len(a['ok'])
    only_a = sum(x == '1' and y == '0' for x, y in zip(a['ok'], b['ok']))
    only_b = sum(x == '0' and y == '1' for x, y in zip(a['ok'], b['ok']))
    d = (only_b - only_a) / n
    se = math.sqrt(max(only_a + only_b - (only_b - only_a) ** 2 / n, 0)) / n
    k, m = min(only_a, only_b), only_a + only_b
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return {'n': n, 'acc_a': a['correct'] / n, 'acc_b': b['correct'] / n, 'only_a': only_a, 'only_b': only_b,
            'diff_points': 100 * d, 'ci95_points': [100 * (d - 1.96 * se), 100 * (d + 1.96 * se)], 'mcnemar_p': p}


def compare_shapes(a, b):
    """compare() on each shape of a 'shapes' result, plus the whole set."""
    out = {'all': compare(a, b)}
    for k, (i, j) in a.get('spans', {}).items():
        sub = lambda r: {'md5': r['md5'], 'ok': r['ok'][i:j], 'correct': r['ok'][i:j].count('1')}
        out[k] = compare(sub(a), sub(b))
    return out


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == 'compare':
        a, b = (json.loads(Path(x).read_text()) for x in argv[1:3])
        print(json.dumps(compare_shapes(a, b) if a.get('spans') else compare(a, b), indent=1))
        return
    from .__main__ import run_prompt
    ap = argparse.ArgumentParser()
    ap.add_argument('--run')
    ap.add_argument('--prompt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--memory-fraction', type=float)
    ap.add_argument('--n', type=int, default=N)
    ap.add_argument('--set', default='main', choices=sorted(SETS))
    x = ap.parse_args(argv)
    r = run(x.run, x.prompt or run_prompt(x.run), x.out, x.memory_fraction, x.n, x.set)
    print(json.dumps({k: r[k] for k in ('set', 'n', 'correct', 'acc', 'truncated', 'max_tokens', 'md5')}))


if __name__ == '__main__':
    main()
