"""Many-shot prompts: k worked examples drawn from TRAINING questions (removed from training data), in a fixed procedure.

Why (docs/first_principles.md): GRPO only sharpens procedures the untrained model already executes, and worked examples are what
make it execute one (no examples 46% -> 8 examples 89%; two more N*N-N examples +14 points on N*N-N untrained). Prompt length is
not limited by the contest (only the 128-token answer is). Many examples may also make an explicit procedure for the close-call
subtraction executable (sdiff failed with 3 examples: 1.6% untrained).

Working lines are written out from the question with the same procedure as D1's hand-written examples; the FINAL line must equal
the provided answer (asserted). Names: many{k} = D1 procedure; manysd{k} = D1 procedure, final subtraction of N*N-N done on the
last two digits with sign first (sdiff).
"""
import functools
import random
import re

from .data import ROOT, read_rows, shape_of

SHAPE_SHARE_NNN = 0.4  # N*N-N is where every remaining error is; the other five shapes share the rest equally
SEED = 0


def _nums(e):
    return [int(x) for x in re.findall(r'\d+', e)]


def _mul_split(a, d):
    """a (two-digit) x d (one-digit), split as in D1's example 47 * 4."""
    t, u = a - a % 10, a % 10
    if u == 0:
        return [f'{a} * {d} = {a * d}']
    return [f'{t} * {d} = {t * d}', f'{u} * {d} = {u * d}', f'{t * d} + {u * d} = {a * d}']


def _final_sub(x, c, style):
    if style == 'd1':
        return [f'{x} - {c} = {x - c}']
    r = x % 100
    if r >= c:
        return [f'{r} - {c} = {r - c}', f'{x - r} + {r - c} = {x - c}']
    k = c - r
    return [f'{r} - {c} = {r - c}', f'100 - {k} = {100 - k}', f'{x - r - 100} + {100 - k} = {x - c}']


def _col_sub(x, c):
    """x - c worked right to left, one column per line, the incoming borrow added to the subtracted digit; a column that
    needs a borrow is written with ten added ("11 - 5 = 6"). Columns continue while c has digits or a borrow is pending; the
    last line puts the unchanged leading digits of x in front of the column results. No step needs a digit further right."""
    xs, cs = str(x)[::-1], str(c)[::-1]
    lines, digits, borrow, p = [], [], 0, 0
    while p < len(cs) or borrow:
        if p >= len(xs):
            raise ValueError(f'{x} - {c}: negative result')
        d, s = int(xs[p]), (int(cs[p]) if p < len(cs) else 0) + borrow
        borrow = int(d < s)
        lines.append(f'{d + 10 * borrow} - {s} = {d + 10 * borrow - s}')
        digits.append(d + 10 * borrow - s)
        p += 1
    result = int(xs[p:][::-1] + ''.join(str(v) for v in reversed(digits)))
    return lines + [f'{x} - {c} = {result}']


def working(expression, style='d1'):
    s, n = shape_of(expression), _nums(expression)
    if s == 'N + N':
        lines = [f'{n[0]} + {n[1]} = {n[0] + n[1]}']
    elif s == 'N - N':
        lines = [f'{n[0]} - {n[1]} = {n[0] - n[1]}']
    elif s == 'N * N':
        lines = _mul_split(n[0], n[1])
    elif s == 'N + N * N':
        p = n[1] * n[2]
        lines = [f'{n[1]} * {n[2]} = {p}', f'{n[0]} + {p} = {n[0] + p}']
    elif s == '(N - N) * N':
        d = n[0] - n[1]
        lines = [f'{n[0]} - {n[1]} = {d}', f'{d} * {n[2]} = {d * n[2]}']
    elif s == 'N * N - N':
        a, b, c = n
        t, u = b - b % 10, b % 10
        x = a * b
        if style in ('safe', 'col'):  # helper single-digit product before the tens product (avoids the thousands-carry slip)
            lines = [f'{a} * {t // 10} = {a * (t // 10)}', f'{a} * {t} = {a * t}']
            lines += [] if u == 0 else [f'{a} * {u} = {a * u}', f'{a * t} + {a * u} = {x}']
        else:
            lines = [f'{a} * {b} = {x}'] if u == 0 else [f'{a} * {t} = {a * t}', f'{a} * {u} = {a * u}', f'{a * t} + {a * u} = {x}']
        lines += _col_sub(x, c) if style == 'col' else _final_sub(x, c, style)
    else:
        raise ValueError(f'unknown shape {s}')
    return lines


def close_call(expression):
    a, b, c = _nums(expression)
    return abs((a * b) % 100 - c) <= 4


def select(k, seed=SEED):
    """k training rows, stratified: 40% N*N-N (half of them close calls), the rest spread over the other shapes."""
    rows = read_rows(ROOT / 'data' / 'train.csv')
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(shape_of(r['expression']), []).append(r)
    for v in by.values():
        rng.shuffle(v)
    n_nnn = round(SHAPE_SHARE_NNN * k)
    others = ['N + N', 'N - N', 'N * N', 'N + N * N', '(N - N) * N']
    per = [(k - n_nnn) // 5 + (1 if i < (k - n_nnn) % 5 else 0) for i in range(5)]
    picked = []
    for s, m in zip(others, per):
        picked += by[s][:m]
    nnn = by['N * N - N']
    close = [r for r in nnn if close_call(r['expression'])]
    far = [r for r in nnn if not close_call(r['expression'])]
    n_close = n_nnn // 2
    picked += close[:n_close] + far[:n_nnn - n_close]
    rng.shuffle(picked)
    return picked


@functools.lru_cache(maxsize=None)
def shots(k, style='d1'):
    out = []
    for r in select(k):
        lines = working(r['expression'], style)
        final = int(lines[-1].rsplit('= ', 1)[1])
        if final != int(r['answer']):
            raise AssertionError(f"{r['id']}: working gives {final}, provided answer {r['answer']}")
        out.append((r['expression'], '\n'.join(lines + [f'FINAL: {final}'])))
    return tuple(out)


def parse(name):
    m = re.fullmatch(r'many(sd)?(\d+)', name)
    return (int(m.group(2)), 'sdiff' if m.group(1) else 'd1') if m else None
