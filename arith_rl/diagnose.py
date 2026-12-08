"""Review-2 diagnostics on stored outputs (analysis only; nothing here is used at inference or for training).

D1  lookahead: for each add/sub working line, walk the result digits from the most significant place down (the order the
    model writes them) up to the first wrong digit, and record for each digit the lookahead depth it needs: how many lower
    columns must be read to know the carry/borrow coming into it (sub: first lower column with a_j != b_j; add: first lower
    column with a_j + b_j != 9). Hazard = P(digit wrong | depth). Pre-stated: hazard at depth >= 2 is >= 3x hazard at depth 1
    -> lookahead mechanism confirmed (2502.19981).
D2  multiplication digit errors (mul_d, mul_t lines): share of wrong lines whose error is +-1 in a single place, and whether
    that place receives a carry. Pre-stated: >= 60% of wrong lines +-1 at a carried place -> test a carry-explicit format.
D5  minimum detectable effect (80% power, two-sided 5%) of the paired sampled-pass metrics, from the s42 arm-vs-reference pairs.

Usage: python -m arith_rl.diagnose --out results/diag/review2.json  (run from the project home; reads results/)
"""
import argparse
import glob
import gzip
import json
import math
from pathlib import Path

from .anatomy import LINE, apply
from .data import eval_rows, shape_of


def digits(n, width):
    """Decimal digits of n >= 0, least significant first, zero-padded to width."""
    out = []
    for _ in range(width):
        out.append(n % 10)
        n //= 10
    return out


def depths(a, op, b):
    """Lookahead depth for each result place (index = place, 0 = units). Needs a, b >= 0 and, for '-', a >= b."""
    w = max(len(str(a)), len(str(b))) + 1
    da, db = digits(a, w), digits(b, w)
    out = []
    for i in range(w):
        d = i  # no deciding column below: the incoming carry/borrow is fixed by the units edge (0)
        for j in range(i - 1, -1, -1):
            if (op == '-' and da[j] != db[j]) or (op == '+' and da[j] + db[j] != 9):
                d = i - j
                break
        out.append(d)
    return out


def hazard_records(a, op, b, c):
    """(depth, wrong) for the result digits from the top place down to the first wrong digit inclusive. None if not checkable."""
    if a < 0 or b < 0 or c < 0 or op not in '+-' or (op == '-' and a < b):
        return None
    r = apply(a, op, b)
    dep = depths(a, op, b)
    w = max(len(str(r)), len(str(c)), len(dep))
    dep = dep + [dep[-1]] * (w - len(dep))
    dr, dc = digits(r, w), digits(c, w)
    top = max(len(str(r)), len(str(c))) - 1
    recs = []
    for p in range(top, -1, -1):
        wrong = dr[p] != dc[p]
        recs.append((dep[p], wrong))
        if wrong:
            break
    return recs


def mul_error(a, b, c):
    """For a wrong product line: (single place +-1?, place, carried?) ; None if not a one-nonzero-digit factor product."""
    x, y = (a, b) if abs(a) >= abs(b) else (b, a)
    if x < 0 or y <= 0 or c < 0:
        return None
    s = str(y).rstrip('0')
    if len(s) != 1:
        x, y = y, x
        s = str(y).rstrip('0') if y > 0 else ''
        if len(s) != 1:
            return None
    d, m = int(s), len(str(y)) - 1
    r = x * y
    w = max(len(str(r)), len(str(c)))
    diff_places = [p for p, (u, v) in enumerate(zip(digits(r, w), digits(c, w))) if u != v]
    if len(diff_places) != 1 or abs(c - r) != 10 ** diff_places[0]:
        return (False, diff_places[-1] if diff_places else None, None)
    k = diff_places[0]
    carried = k > m and ((x % 10 ** (k - m)) * d) // 10 ** (k - m) > 0
    return (True, k, carried)


def scan_texts(paths, max_lines=2_000_000):
    """Hazard tables per kind (add, sub, close-call sub) and multiplication error classes over stored completion texts."""
    haz = {}
    mul = {'wrong': 0, 'pm1_single': 0, 'pm1_carried': 0, 'pm1_leading': 0, 'unclassified': 0}
    seen = 0
    for path in paths:
        with gzip.open(path, 'rt') as f:
            for row in f:
                text = json.loads(row)['text']
                for raw in text.splitlines():
                    seen += 1
                    if seen > max_lines:
                        return haz, mul, seen
                    m = LINE.match(raw)
                    if not m:
                        continue
                    a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
                    if op in '+-':
                        recs = hazard_records(a, op, b, c)
                        if recs is None:
                            continue
                        kinds = ['add' if op == '+' else 'sub']
                        if op == '-' and 1000 <= a <= 9999 and 10 <= b <= 99 and abs(a % 100 - b) <= 4:
                            kinds.append('sub_close')
                        for k in kinds:
                            t = haz.setdefault(k, {})
                            for dep, wrong in recs:
                                key = str(min(dep, 3))
                                cell = t.setdefault(key, [0, 0])
                                cell[0] += int(wrong); cell[1] += 1
                    elif c != a * b:
                        e = mul_error(a, b, c)
                        mul['wrong'] += 1
                        if e is None:
                            mul['unclassified'] += 1
                        elif e[0]:
                            mul['pm1_single'] += 1
                            mul['pm1_carried'] += int(bool(e[2]))
                            mul['pm1_leading'] += int(e[1] == len(str(a * b)) - 1)
    return haz, mul, seen


def hazard_summary(t):
    out = {}
    for k, (w, n) in sorted(t.items()):
        out['depth' + ('>=3' if k == '3' else k)] = {'wrong': w, 'digits': n, 'rate': w / n if n else None}
    w1, n1 = t.get('1', [0, 0])
    w2 = sum(t.get(k, [0, 0])[0] for k in ('2', '3'))
    n2 = sum(t.get(k, [0, 0])[1] for k in ('2', '3'))
    r1, r2 = (w1 / n1 if n1 else None), (w2 / n2 if n2 else None)
    out['ratio_ge2_vs_1'] = r2 / r1 if r1 and r2 is not None else None
    return out


def mde(diffs, z=1.96 + 0.8416):
    n = len(diffs)
    mu = sum(diffs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in diffs) / (n - 1))
    return {'n': n, 'sd_pts': 100 * sd, 'mde_pts_1seed': 100 * z * sd / math.sqrt(n), 'mde_pts_2seeds': 100 * z * sd / math.sqrt(2 * n)}


def power_table(ref='d1_h300', arms=('ent_h300', 'late_h300', 'zvp_h300', 'dora_h300'), seed=42):
    shape = {}
    for split in ('validation', 'holdout:h300s0'):
        shape.update({r['id']: shape_of(r['expression']) for r in eval_rows(split)})
    out = {}
    for arm in arms:
        d_nnn, d_all = [], []
        for suffix in ('', '_h300s0'):
            pa, pr = (Path(f'results/eval/{x}_s{seed}{suffix}.json') for x in (arm, ref))
            if not (pa.exists() and pr.exists()):
                break
            A, R = json.loads(pa.read_text())['sampled_pass'], json.loads(pr.read_text())['sampled_pass']
            for i in A:
                d_all.append(A[i] - R[i])
                if shape[i] == 'N * N - N':
                    d_nnn.append(A[i] - R[i])
        else:
            out[arm] = {'nnn': mde(d_nnn), 'all': mde(d_all)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--texts', default='results/anatomy/*.texts.jsonl.gz')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    paths = sorted(glob.glob(a.texts))
    haz, mul, seen = scan_texts(paths)
    w = mul['wrong'] or 1
    res = {'files': len(paths), 'lines_seen': seen,
           'D1_hazard': {k: hazard_summary(v) for k, v in haz.items()},
           'D2_mul': dict(mul, share_pm1_single=mul['pm1_single'] / w, share_pm1_carried=mul['pm1_carried'] / w,
                          share_pm1_leading=mul['pm1_leading'] / w),
           'D5_mde': power_table()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
