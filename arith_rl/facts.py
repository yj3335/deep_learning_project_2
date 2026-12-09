"""Fact probe (diagnostic only): how reliably does a model produce the elementary products its working relies on?

Questions are synthetic products `a * d` and `a * d0` (a = 10..99, d = 2..9), asked with the model's own prompt and greedy
decoding. They are never used for training or selection of test answers: this measures where the format asks the model to
recall a fact it does not know (e.g. D1's single-line "57 * 70 = 4090"). For each question we record whether the FINAL answer
is right and, for one-line answers, whether the first working line states the product directly.

Usage: python -m arith_rl.facts --run DIR --out results/facts/<name>.json [--memory-fraction 0.3]
"""
import argparse
import json
import time
from pathlib import Path

from .anatomy import LINE
from .starter_reward import parse_answer


def questions():
    """Synthetic products, minus any expression that is a validation or test question (their answers are never computed)."""
    from .data import ROOT, read_rows
    held = {r['expression'] for s in ('validation', 'test') for r in read_rows(ROOT / f'data/{s}.csv')}
    out = []
    for a in range(10, 100):
        for d in range(2, 10):
            for e, v, k in ((f'{a} * {d}', a * d, 'x1'), (f'{a} * {d * 10}', a * d * 10, 'x10s')):
                if e not in held:
                    out.append((e, v, k))
    return out


def summarise(qs, texts):
    by = {}
    wrong = []
    for (e, ans, kind), t in zip(qs, texts):
        ok = parse_answer(t) == ans
        lines = [m for m in (LINE.match(r) for r in t.splitlines()) if m]
        direct = len(lines) >= 1 and lines[0].group(1) + ' * ' + lines[0].group(3) == e
        k = by.setdefault(kind, {'n': 0, 'correct': 0, 'direct_lines': 0})
        k['n'] += 1; k['correct'] += int(ok); k['direct_lines'] += int(direct)
        if not ok:
            wrong.append({'q': e, 'answer': ans, 'pred': parse_answer(t), 'text': t[:200]})
    for k in by.values():
        k['acc'] = k['correct'] / k['n']
    return {'by_kind': by, 'wrong': wrong}


def run(run_dir, prompt, out_path, memory_fraction=None):
    import torch
    from . import evaluate as E, generation as G
    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    t0 = time.time()
    qs = questions()
    model, tok = E.load_model(run_dir)
    g = G.generate(model, tok, [q[0] for q in qs], prompt, 128, batch=64)
    res = summarise(qs, [x['text'] for x in g])
    res.update({'run_dir': str(run_dir) if run_dir else None, 'prompt': prompt, 'seconds': time.time() - t0})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    from .__main__ import run_prompt
    ap = argparse.ArgumentParser()
    ap.add_argument('--run')
    ap.add_argument('--prompt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--memory-fraction', type=float)
    a = ap.parse_args(argv)
    prompt = a.prompt or run_prompt(a.run)
    r = run(a.run, prompt, a.out, a.memory_fraction)
    print(json.dumps(r['by_kind']), len(r['wrong']))


if __name__ == '__main__':
    main()
