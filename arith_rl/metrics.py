"""Scoring and paired comparison (stdlib only)."""
import math
import random

from .data import shape_of
from .starter_reward import INVALID, parse_answer


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return (c - h, c + h)


def score(rows, texts, n_tokens=None, eos=None):
    """Greedy accuracy overall, by shape and by difficulty, with Wilson intervals."""
    by = {}
    for i, (r, t) in enumerate(zip(rows, texts)):
        pred = parse_answer(t)
        for key in ('all', 'shape:' + shape_of(r['expression']), 'difficulty:' + r.get('difficulty', '?')):
            d = by.setdefault(key, {'n': 0, 'correct': 0, 'invalid': 0, 'truncated': 0, 'tokens': 0})
            d['n'] += 1
            d['correct'] += int(pred == int(r['answer']))
            d['invalid'] += int(pred == INVALID)
            if eos is not None:
                d['truncated'] += int(not eos[i])
            if n_tokens is not None:
                d['tokens'] = max(d['tokens'], n_tokens[i])
    for d in by.values():
        d['acc'] = d['correct'] / d['n']
        d['ci95'] = wilson(d['correct'], d['n'])
    return by


def mcnemar_exact(a_right, b_right):
    """Two-sided exact McNemar on paired booleans. Returns (a_only, b_only, p)."""
    x = sum(a and not b for a, b in zip(a_right, b_right))
    y = sum(b and not a for a, b in zip(a_right, b_right))
    n = x + y
    if n == 0:
        return x, y, 1.0
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return x, y, p


def paired_bootstrap(a, b, iters=10000, seed=0):
    """Mean of per-question differences (a - b) with a 95% bootstrap interval over questions."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(diffs) / n, (means[int(0.025 * iters)], means[int(0.975 * iters) - 1])
