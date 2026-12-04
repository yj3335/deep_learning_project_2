"""Robustness checks (generation only; no training). Arithmetic here is used only to grade
train/validation outputs for analysis, never on test questions.
  margin   : 16 samples (T=1.0) per validation question -> per-question pass rate
  errors   : greedy on all training questions -> first wrong step, by step type
  slices   : greedy accuracy on N * N - N by product size and by large units digits (train + validation)
  headroom : generated-token lengths (validation, train, and the run's saved test completions)
python robust.py <run_dir> <prompt> <tag>"""
import json, re, sys, time
import torch
from peft import PeftModel
from common import *
import prompts

OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b}


def first_bad(text):
    lines = [l for l in text.strip().splitlines() if l.strip() and not l.startswith('FINAL')]
    for l in lines:
        q = re.fullmatch(r'\s*(-?\d+) ([+*-]) (-?\d+) = (-?\d+)\s*', l)
        if not q: return 'unparsed line'
        x, op, y, z = int(q.group(1)), q.group(2), int(q.group(3)), int(q.group(4))
        if OPS[op](x, y) != z:
            if op == '*': return 'multiply by tens' if (x % 10 == 0 or y % 10 == 0) else 'multiply'
            return {'+': 'add', '-': 'subtract'}[op]
    return 'steps right, wrong final'


def main(run, prompt, tag):
    torch.cuda.set_per_process_memory_fraction(0.22)
    torch.manual_seed(0); t0 = time.time()
    model, tok = load_base()
    model = PeftModel.from_pretrained(model, str(ROOT / run / 'adapter')); model.eval()
    drop = {e for e, _ in prompts.FEWSHOT + prompts.FEWSHOT3_EXTRA}
    train = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['expression'] not in drop]
    val = read_rows(ROOT / 'data' / 'validation.csv')
    out = {'run': run, 'prompt': prompt}
    # margin
    s = generate(model, tok, [r['expression'] for r in val], prompt, 128, batch=8, do_sample=True, temperature=1.0, n=16)
    per = {}
    for x in s: per.setdefault(x['src'], []).append(parse_answer(x['text']) == int(val[x['src']]['answer']))
    g = generate(model, tok, [r['expression'] for r in val], prompt, 128, batch=64)
    m = {}
    for i, r in enumerate(val):
        p = sum(per[i]) / 16; ok = parse_answer(g[i]['text']) == int(r['answer'])
        d = m.setdefault(shape_of(r['expression']), {'n': 0, 'greedy_right': 0, 'mean_pass': 0.0, 'pass<0.75': 0, 'greedy_right_but_pass<0.75': 0, 'pass_hist': {}})
        d['n'] += 1; d['greedy_right'] += ok; d['mean_pass'] += p / 50; d['pass<0.75'] += p < 0.75; d['greedy_right_but_pass<0.75'] += ok and p < 0.75
        b = f'{int(p * 16)}/16'; d['pass_hist'][b] = d['pass_hist'].get(b, 0) + 1
    out['val_pass_per_question'] = {val[i]['id']: sum(per[i]) / 16 for i in range(len(val))}
    out['margin'] = m; out['sampled_max_tokens'] = max(x['n'] for x in s); out['sampled_truncated'] = sum(not x['eos'] for x in s)
    # errors and slices
    tg = generate(model, tok, [r['expression'] for r in train], prompt, 128, batch=64)
    errs, sl = {}, {}
    for rows, gens, split in ((train, tg, 'train'), (val, g, 'val')):
        for r, x in zip(rows, gens):
            sh = shape_of(r['expression']); ok = parse_answer(x['text']) == int(r['answer'])
            if split == 'train' and not ok:
                k = f'{sh} | {first_bad(x["text"])}'; errs[k] = errs.get(k, 0) + 1
            if sh == 'N * N - N':
                a, b_, c = map(int, re.findall(r'\d+', r['expression']))
                prod = a * b_
                for key in (f'product {"<1000" if prod < 1000 else "1000-2999" if prod < 3000 else "3000-5999" if prod < 6000 else ">=6000"}',
                            f'units digits both >=6: {a % 10 >= 6 and b_ % 10 >= 6}'):
                    d = sl.setdefault(key, [0, 0]); d[0] += 1; d[1] += ok
    out['train_greedy'] = score(train, tg)['by']['all:all']; out['train_errors_by_step'] = errs; out['nnn_slices_train_val'] = sl
    # headroom
    out['greedy_max_tokens'] = max(x['n'] for x in g + tg)
    out['greedy_over_100_tokens'] = sum(x['n'] > 100 for x in g + tg)
    tf = ROOT / run / 'submission.jsonl'
    if tf.exists():
        L = [len(tok(json.loads(l)['completion'], add_special_tokens=False)['input_ids']) for l in open(tf)]
        out['test_completion_tokens'] = {'max': max(L), 'over_100': sum(x > 100 for x in L), 'n': len(L)}
    out['seconds'] = time.time() - t0
    json.dump(out, open(ROOT / 'results' / f'robust_{tag}.json', 'w'), indent=1)
    print('done', tag, round(out['seconds']))


if __name__ == '__main__':
    main(*sys.argv[1:4])
