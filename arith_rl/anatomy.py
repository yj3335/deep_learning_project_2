"""Error anatomy: which elementary step fails, and under what digit conditions (diagnostic only).

Each completion's working lines `a op b = c` are parsed and checked (Python arithmetic here is analysis of model output,
never used at inference). A wrong completion is attributed to its FIRST failure:
  arith:<kind>  a line whose stated result is wrong         (kinds: add, sub, mul_d (x one digit), mul_t (x tens), mul_other)
  copy          a line uses an operand that is neither in the question, a tens/units part of a question number,
                nor an earlier result (a transcription or plan slip)
  final_copy    FINAL differs from the last line's result
  plan          every line right and every operand traceable, yet FINAL is wrong (wrong composition, e.g. a dropped term)
  format        no parsable FINAL line
Line statistics are kept per kind and per digit condition (carries for +, borrows for -, carries of the digit product for *),
with the decimal place of the highest wrong digit, so a failure such as "thousands digit after a borrow chain" is visible.
"""
import gzip
import json
import re
import time
from pathlib import Path

from .data import ROOT, read_rows, shape_of
from .starter_reward import INVALID, parse_answer

LINE = re.compile(r'^\s*(-?\d+)\s*([+\-*])\s*(-?\d+)\s*=\s*(-?\d+)\s*$')


def apply(a, op, b):
    return a + b if op == '+' else a - b if op == '-' else a * b


def carries_add(a, b):
    a, b = abs(a), abs(b)
    c = n = 0
    while a or b:
        c = 1 if (a % 10 + b % 10 + c) >= 10 else 0
        n += c
        a //= 10; b //= 10
    return n


def borrows_sub(a, b):
    """Borrows in column subtraction a - b (a >= b >= 0) and the longest run of consecutive borrows."""
    if a < 0 or b < 0 or a < b:
        raise ValueError(f'borrows_sub needs a >= b >= 0, got {a}, {b}')  # floor division of negatives never reaches 0
    br = n = run = longest = 0
    while a or b:
        d = a % 10 - b % 10 - br
        br = 1 if d < 0 else 0
        n += br
        run = run + 1 if br else 0
        longest = max(longest, run)
        a //= 10; b //= 10
    return n, longest


def carries_mul_digit(a, d):
    a, d = abs(a), abs(d)
    c = n = 0
    while a:
        v = (a % 10) * d + c
        c = v // 10
        n += int(c > 0)
        a //= 10
    return n


def wrong_place(stated, true):
    """Decimal place (0 = units) of the highest digit where stated and true differ (sign errors -> -1)."""
    if (stated < 0) != (true < 0):
        return -1
    s, t = str(abs(stated)), str(abs(true))
    w = max(len(s), len(t))
    s, t = s.zfill(w), t.zfill(w)
    for i, (x, y) in enumerate(zip(s, t)):
        if x != y:
            return w - 1 - i
    return None


def classify_line(a, op, b):
    """(kind, condition) for a line a op b."""
    if op == '+':
        return 'add', f'd{len(str(abs(a)))}+d{len(str(abs(b)))} c{carries_add(abs(a), abs(b))}'
    if op == '-':
        if a < 0 or b < 0:
            return 'sub', 'signed operand'
        if a < b:
            return 'sub', 'negative'
        n, longest = borrows_sub(a, b)
        return 'sub', f'd{len(str(a))}-d{len(str(b))} b{n} run{longest}'
    x, y = (a, b) if abs(a) >= abs(b) else (b, a)
    if 0 < abs(y) < 10:
        return 'mul_d', f'd{len(str(abs(x)))}x1 c{carries_mul_digit(abs(x), abs(y))}'
    if abs(y) < 100 and y % 10 == 0 and (abs(x) >= 10 or x % 10):
        return 'mul_t', f'd{len(str(abs(x)))}x10s c{carries_mul_digit(abs(x), abs(y) // 10)}'
    if abs(x) < 100 and x % 10 == 0 and 0 < abs(y) < 100:
        return 'mul_t', f'd{len(str(abs(y)))}x10s c{carries_mul_digit(abs(y), abs(x) // 10)}'
    return 'mul_other', f'd{len(str(abs(x)))}x{len(str(abs(y)))}'


def question_operands(expression):
    nums = [int(x) for x in re.findall(r'\d+', expression)]
    ok = set(nums) | {10}
    for n in nums:
        ok |= {n - n % 10, n % 10}
    return ok


def analyse_completion(expression, answer, text):
    """Returns (failure or None, [line records])."""
    pred = parse_answer(text)
    ok = question_operands(expression)
    results, lines, first = [], [], None
    for raw in text.splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        true = apply(a, op, b)
        kind, cond = classify_line(a, op, b)
        right = c == true
        near = None  # close-call final subtraction X - c (4-digit minus 2-digit, last two digits within 4 of c)
        if op == '-' and 1000 <= a <= 9999 and 10 <= b <= 99 and abs(a % 100 - b) <= 4:
            near = 'borrow' if a % 100 < b else 'no_borrow'
        lines.append({'kind': kind, 'cond': cond, 'right': right, 'place': None if right else wrong_place(c, true), 'near': near})
        if first is None:
            if a not in ok and a not in results or b not in ok and b not in results:
                first = 'copy'
            elif not right:
                first = 'arith:' + kind
        results.append(c)
        # place-split subtraction (psub3) works on parts of an earlier result X: X % 100, 100 + X % 100, and its hundreds
        ok |= {c % 100, 100 + c % 100, c - c % 100, c - c % 100 - 100} if c >= 100 else set()
        ok |= {100, -c} if c < 0 else set()  # sdiff3: "17 - 54 = -37" then "100 - 37 = 63"
    if pred == int(answer):
        return None, lines
    if pred == INVALID:
        return 'format', lines
    if first:
        return first, lines
    if results and pred != results[-1]:
        return 'final_copy', lines
    return 'plan', lines


def summarise(records):
    """records: (question id, expression, answer, text) for every completion."""
    out = {'completions': 0, 'correct': 0, 'failures': {}, 'lines': {}, 'per_question': {},
           'near_equal': {'borrow': [0, 0], 'no_borrow': [0, 0]}}
    for qid, expression, answer, text in records:
        fail, lines = analyse_completion(expression, answer, text)
        out['completions'] += 1
        out['correct'] += int(fail is None)
        pq = out['per_question'].setdefault(qid, [0, 0])
        pq[0] += int(fail is None); pq[1] += 1
        if fail:
            out['failures'][fail] = out['failures'].get(fail, 0) + 1
        for ln in lines:
            if ln.get('near'):
                ne = out['near_equal'][ln['near']]; ne[0] += int(not ln['right']); ne[1] += 1
            k = out['lines'].setdefault(ln['kind'], {'n': 0, 'wrong': 0, 'by_cond': {}, 'wrong_place': {}})
            k['n'] += 1; k['wrong'] += int(not ln['right'])
            bc = k['by_cond'].setdefault(ln['cond'], [0, 0])
            bc[0] += int(not ln['right']); bc[1] += 1
            if not ln['right']:
                k['wrong_place'][str(ln['place'])] = k['wrong_place'].get(str(ln['place']), 0) + 1
    return out


def run(run_dir, prompt, data, shape, n, out_path, temperature=1.0, greedy=False, memory_fraction=None):
    import torch
    from . import evaluate as E, generation as G
    from .prompts import example_expressions
    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    t0 = time.time()
    rows = [r for r in read_rows(ROOT / data) if (shape is None or shape_of(r['expression']) == shape)
            and r['expression'] not in example_expressions(prompt)]
    model, tok = E.load_model(run_dir)
    exprs = [r['expression'] for r in rows]
    if greedy:
        g = G.generate(model, tok, exprs, prompt, 128, batch=128)
    else:
        g = G.generate(model, tok, exprs, prompt, 128, batch=max(1, 128 // n), sample=True, temperature=temperature, n=n)
    recs = [(rows[x['src']]['id'], rows[x['src']]['expression'], rows[x['src']]['answer'], x['text']) for x in g]
    summary = summarise(recs)
    summary.update({'run_dir': str(run_dir) if run_dir else None, 'prompt': prompt, 'data': data, 'shape': shape,
                    'n': 1 if greedy else n, 'temperature': None if greedy else temperature,
                    'max_tokens': max(x['n_tokens'] for x in g), 'truncated': sum(not x['eos'] for x in g),
                    'seconds': time.time() - t0})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1))
    with gzip.open(out_path.with_suffix('.texts.jsonl.gz'), 'wt') as f:
        for (qid, e, a, t), x in zip(recs, g):
            f.write(json.dumps({'id': qid, 'expression': e, 'answer': a, 'text': t, 'n_tokens': x['n_tokens']}) + '\n')
    return summary


def gate(cand_nnn, cand_greedy, base_nnn, base_greedy, min_gain=2.0, max_greedy_loss=1.0, min_near=30):
    """Pre-stated gate for a new prompt (untrained model, training questions only): sampled success on N*N-N must beat the
    baseline prompt by >= min_gain points, greedy accuracy on all training questions must not fall by > max_greedy_loss points,
    and the close-call subtraction error must not be higher than the baseline's (when both have >= min_near such lines)."""
    pct = lambda s: 100 * s['correct'] / s['completions']
    ne = lambda s: [sum(v[0] for v in s['near_equal'].values()), sum(v[1] for v in s['near_equal'].values())]
    gain = pct(cand_nnn) - pct(base_nnn)
    gloss = pct(base_greedy) - pct(cand_greedy)
    cn, bn = ne(cand_nnn), ne(base_nnn)
    near_ok = True
    if cn[1] >= min_near and bn[1] >= min_near:
        near_ok = cn[0] / cn[1] <= bn[0] / bn[1]
    return {'nnn_success': [pct(cand_nnn), pct(base_nnn)], 'gain': gain, 'greedy_all': [pct(cand_greedy), pct(base_greedy)],
            'near_equal_error': [cn, bn], 'pass': gain >= min_gain and gloss <= max_greedy_loss and near_ok}


def load_summary(path):
    """A saved summary; summaries written before the close-call statistic existed are recomputed from their saved texts."""
    path = Path(path)
    s = json.loads(path.read_text())
    if 'near_equal' not in s:
        recs = []
        with gzip.open(path.with_suffix('.texts.jsonl.gz'), 'rt') as f:
            for line in f:
                d = json.loads(line)
                recs.append((d['id'], d['expression'], d['answer'], d['text']))
        fresh = summarise(recs)
        if (fresh['completions'], fresh['correct']) != (s['completions'], s['correct']):
            raise RuntimeError(f'recomputed summary of {path} disagrees with the saved one')
        s['near_equal'] = fresh['near_equal']
    return s
