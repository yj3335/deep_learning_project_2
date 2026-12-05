"""Analysis of a two-level fractional factorial screen from eval files (stdlib only).

Applies the decision rule written in the ff5 configs before the runs started:
  response  = per-question N*N-N sampled pass on validation, averaged over those questions (points, 0-100)
  effect    = mean(response | factor high) - mean(response | factor low)
  noise     = root mean square of the effects of the unused contrast columns (BC and ABC for 2^(5-2), D=AB, E=AC)
  ACTIVE    = |effect| > 2 x noise and no shape's mean sampled pass drops by more than 1 point in the better direction
Effects are only computed when every run of the design has an eval file; otherwise per-run responses are listed.
"""
import json
import math
from pathlib import Path

from .data import ROOT, SHAPES, read_rows, shape_of

TARGET = 'N * N - N'


def _contrast(design, word):
    """Column for an interaction word such as 'BC' from the base factors' signs."""
    return {run: math.prod(levels[f] for f in word) for run, levels in design.items()}


def columns(design, noise_words=('BC', 'ABC')):
    factors = sorted(next(iter(design.values())))
    cols = {f: {run: lv[f] for run, lv in design.items()} for f in factors}
    for w in noise_words:
        cols[w] = _contrast(design, w)
    return cols, list(noise_words)


def effect(col, resp):
    hi = [resp[r] for r, s in col.items() if s > 0]
    lo = [resp[r] for r, s in col.items() if s < 0]
    return sum(hi) / len(hi) - sum(lo) / len(lo)


def check_orthogonal(cols):
    """Every pair of columns must be balanced and orthogonal, or the effects are not separable."""
    names = list(cols)
    runs = list(cols[names[0]])
    for a in names:
        if sum(cols[a][r] for r in runs) != 0:
            raise ValueError(f'column {a} is not balanced')
        for b in names:
            if a < b and sum(cols[a][r] * cols[b][r] for r in runs) != 0:
                raise ValueError(f'columns {a} and {b} are not orthogonal')


def responses(ev, val):
    """Per-run summaries in points: target sampled pass, sampled pass by shape, greedy by shape."""
    by_shape = {s: [r['id'] for r in val if shape_of(r['expression']) == s] for s in SHAPES}
    sp = ev['sampled_pass']
    out = {'sampled': {s: 100 * sum(sp[i] for i in ids) / len(ids) for s, ids in by_shape.items()},
           'greedy': {s: 100 * ev['greedy']['shape:' + s]['acc'] for s in SHAPES},
           'greedy_correct': ev['greedy']['all']['correct'], 'greedy_n': ev['greedy']['all']['n'],
           'batch_flips': sum(len(v) for v in (ev.get('batch_flips') or {}).values())}
    out['target'] = out['sampled'][TARGET]
    out['sampled_all'] = 100 * sum(sp.values()) / len(sp)
    return out


def analyse(design, evals, val=None, shape_tolerance=1.0, threshold=2.0, noise_words=('BC', 'ABC')):
    """design: {run: {factor: +1/-1}}; evals: {run: eval dict}. Returns a JSON-able report."""
    val = val if val is not None else read_rows(ROOT / 'data' / 'validation.csv')
    per_run = {r: responses(evals[r], val) for r in design if r in evals}
    report = {'runs': per_run, 'missing': [r for r in design if r not in evals]}
    if report['missing']:
        return report
    cols, noise = columns(design, noise_words)
    check_orthogonal(cols)
    target = {r: per_run[r]['target'] for r in design}
    eff = {c: effect(col, target) for c, col in cols.items()}
    scale = math.sqrt(sum(eff[w] ** 2 for w in noise) / len(noise))
    factors = [c for c in cols if c not in noise]
    decisions = {}
    for f in factors:
        sign = 1 if eff[f] >= 0 else -1
        shape_eff = {s: effect(cols[f], {r: per_run[r]['sampled'][s] for r in design}) for s in SHAPES}
        worst = min(sign * v for v in shape_eff.values())
        decisions[f] = {'effect': eff[f], 'ratio_to_noise': abs(eff[f]) / scale if scale else math.inf,
                        'better_level': sign, 'shape_effects': shape_eff, 'worst_shape_change': worst,
                        'greedy_all_effect': effect(cols[f], {r: 100 * per_run[r]['greedy_correct'] / per_run[r]['greedy_n']
                                                             for r in design}),
                        'active': abs(eff[f]) > threshold * scale and worst >= -shape_tolerance}
    report.update({'noise_effects': {w: eff[w] for w in noise}, 'noise_scale': scale, 'factors': decisions,
                   'predicted_best': {f: (d['better_level'] if d['active'] else -1) for f, d in decisions.items()}})
    return report


def load(queue_path, eval_dir, prefix):
    q = json.loads(Path(queue_path).read_text())
    design = q['design']
    evals = {}
    for run in design:
        p = Path(eval_dir) / f'{prefix}{run}.json'
        if p.exists():
            evals[run] = json.loads(p.read_text())
    return design, evals
