"""Stage 0c (generation only): which route does the model take on N * N - N, and how accurate is each?
Models: untrained base and the Run 1 adapter. Prompts: fewshot, fewshot3. Train rows only for choices;
validation is scored only for the untrained few-shot prompt (needed by the report)."""
import json, re, sys, time
import torch
from peft import PeftModel
from common import *
import prompts

OPS = {'+': lambda a, b: a + b, '-': lambda a, b: a - b, '*': lambda a, b: a * b}


def analyse(recs, rows):
    """Offline grading of working lines for analysis only (never used at inference or in the reward)."""
    out = {}
    for x in recs:
        r = rows[x['src']]
        ok = parse_answer(x['text']) == int(r['answer'])
        lines = [l for l in x['text'].strip().splitlines() if l.strip() and not l.startswith('FINAL')]
        route = 'direct' if len(lines) <= 2 else 'decomposed' if len(lines) == 4 else 'other'
        first = 'none'
        for i, l in enumerate(lines):
            q = re.fullmatch(r'\s*(-?\d+) ([+*-]) (-?\d+) = (-?\d+)\s*', l)
            if not q: first = f'line{i+1} unparsed'; break
            if OPS[q.group(2)](int(q.group(1)), int(q.group(3))) != int(q.group(4)): first = f'line{i+1} {q.group(2)}'; break
        d = out.setdefault(route, {'n': 0, 'correct': 0, 'first_bad': {}})
        d['n'] += 1; d['correct'] += int(ok)
        if not ok: d['first_bad'][first] = d['first_bad'].get(first, 0) + 1
    return out


def main():
    torch.manual_seed(0)
    ex = {e for e, _ in prompts.FEWSHOT + prompts.FEWSHOT3_EXTRA}
    train = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['expression'] not in ex]
    nnn = [r for r in train if shape_of(r['expression']) == 'N * N - N'][:200]
    by = {}
    for r in train: by.setdefault(shape_of(r['expression']), []).append(r)
    mix = [r for sh in SHAPES for r in by[sh][:60]]
    val = read_rows(ROOT / 'data' / 'validation.csv')
    rep = {}
    model, tok = load_base()

    def run(tag, name):
        t0 = time.time(); e = [r['expression'] for r in nnn]
        g = generate(model, tok, e, name, 128, batch=100)
        s = generate(model, tok, e, name, 128, batch=12, do_sample=True, temperature=1.0, n=16)
        per = {}
        for x in s: per.setdefault(x['src'], []).append(parse_answer(x['text']) == int(nnn[x['src']]['answer']))
        pr = [sum(v) / 16 for v in per.values()]
        rep[f'{tag}/{name}'] = {'greedy_acc': sum(parse_answer(x['text']) == int(r['answer']) for x, r in zip(g, nnn)) / len(nnn),
                                'greedy_routes': analyse(g, nnn), 'sampled_routes': analyse(s, nnn),
                                'sampled_pass': sum(pr) / len(pr), 'informative': sum(0 < p < 1 for p in pr) / len(pr), 'sec': time.time() - t0}
        m = generate(model, tok, [r['expression'] for r in mix], name, 128, batch=120)
        rep[f'{tag}/{name}']['mix_greedy'] = score(mix, m)['by']
        json.dump(rep, open(ROOT / 'results' / 'diag3.json', 'w'), indent=1)
        print('done', tag, name, flush=True)

    for name in ('fewshot', 'fewshot3'): run('base', name)
    g = generate(model, tok, [r['expression'] for r in val], 'fewshot', 128, batch=128)
    res = score(val, g); rep['base/fewshot/validation'] = res['by']
    with open(ROOT / 'results' / 'base_val_fewshot.jsonl', 'w') as f:
        for r, x in zip(val, g): f.write(json.dumps({'id': r['id'], 'completion': x['text']}) + '\n')
    json.dump(rep, open(ROOT / 'results' / 'diag3.json', 'w'), indent=1)
    model = PeftModel.from_pretrained(model, str(ROOT / 'results' / 'run1' / 'adapter')); model.eval()
    for name in ('fewshot', 'fewshot3'): run('run1', name)
    (ROOT / 'results' / 'diag3.done').touch(); print('ALL DONE')


if __name__ == '__main__':
    main()
