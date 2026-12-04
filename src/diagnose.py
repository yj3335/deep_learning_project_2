"""Stage 0: base model only, no training. Uses TRAIN labels for every choice; validation is only reported.

Writes results/diag.json and results/prompt_choice.txt, and exits 3 if the pre-registered gate fails.
"""
import json, math, random, sys, time
from pathlib import Path
import torch
from common import *
from prompts import EXAMPLE_ID

R = ROOT / 'results'; R.mkdir(exist_ok=True)


def mcnemar_p(a, b):  # a, b: lists of bool on the same questions; exact two-sided binomial
    x = sum(p and not q for p, q in zip(a, b)); y = sum(q and not p for p, q in zip(a, b))
    n = x + y
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def main():
    random.seed(0); torch.manual_seed(0)
    model, tok = load_base()
    D = ROOT / 'data'
    train = [r for r in read_rows(D / 'train.csv') if r['id'] != EXAMPLE_ID]
    val = read_rows(D / 'validation.csv')
    report = {'versions': versions(), 'time': time.time(), 'prompt_tokens': {}}
    ex = [r['expression'] for r in train]
    for name in ('starter', 'instruct', 'example'):
        n = max(len(tok.apply_chat_template(build(name, e), tokenize=True, add_generation_prompt=True)) for e in ex[:300])
        report['prompt_tokens'][name] = n; print('prompt tokens', name, n)
        assert n < 256

    # 1) greedy accuracy on the training split, by prompt, 64 vs 128 tokens (greedy 64 = prefix of 128)
    correct = {}
    for name in ('starter', 'instruct', 'example'):
        t0 = time.time()
        g = generate(model, tok, ex, name, 128, batch=256)
        r128 = score(train, g); r64 = score(train, g, 64, tok)
        report[f'train_greedy_{name}'] = {'128': r128['by'], '64': r64['by'], 'sec': time.time() - t0}
        show(r128, f'train greedy prompt={name} max=128 ({time.time()-t0:.0f}s)')
        show(r64, f'train greedy prompt={name} max=64 prefix')
        correct[name] = [parse_answer(x['text']) == int(r['answer']) for x, r in zip(g, train)]
    # 2) does the bundled repetition penalty matter? (starter prompt, first 600 train rows)
    sub = train[:600]
    for rep in (1.0, 1.1):
        g = generate(model, tok, [r['expression'] for r in sub], 'starter', 128, batch=256, rep=rep)
        res = score(sub, g); report[f'rep_{rep}'] = res['by']; show(res, f'starter prompt, 600 train rows, rep_penalty={rep}')

    # 3) prompt choice: needs an exact-McNemar win over the starter prompt, else keep the starter prompt
    choice, best = 'starter', None
    for name in ('instruct', 'example'):
        p = mcnemar_p(correct[name], correct['starter'])
        gain = (sum(correct[name]) - sum(correct['starter'])) / len(train)
        report[f'mcnemar_{name}_vs_starter'] = {'p': p, 'gain': gain}
        print(f'{name} vs starter on train greedy: gain={gain:+.3f} p={p:.2e}')
        if gain > 0 and p < 0.01 and (best is None or sum(correct[name]) > best):
            choice, best = name, sum(correct[name])
    print('PROMPT CHOICE:', choice)
    (R / 'prompt_choice.txt').write_text(choice)
    report['prompt_choice'] = choice

    # 4) validation greedy for the report (not used for choosing)
    for name in ('starter', choice):
        g = generate(model, tok, [r['expression'] for r in val], name, 128, batch=256)
        res = score(val, g); report[f'val_greedy_{name}'] = res['by']; show(res, f'VALIDATION greedy base prompt={name} max=128')
        with open(R / f'base_val_{name}.jsonl', 'w') as f:
            for r, x in zip(val, g): f.write(json.dumps({'id': r['id'], 'answer': r['answer'], 'text': x['text']}) + '\n')

    # 5) sampled pass rate (G=16, T=1) on a stratified train subset: is there any learning signal?
    by = {}
    for r in train: by.setdefault(shape_of(r['expression']), []).append(r)
    sub = [r for sh in SHAPES for r in by[sh][:100]]
    t0 = time.time()
    g = generate(model, tok, [r['expression'] for r in sub], choice, 128, batch=16, do_sample=True, temperature=1.0, n=16)
    cnt = {}
    for x in g: cnt.setdefault(x['src'], []).append(parse_answer(x['text']) == int(sub[x['src']]['answer']))
    per = {}
    for i, r in enumerate(sub):
        d = per.setdefault(shape_of(r['expression']), [])
        d.append(sum(cnt[i]) / len(cnt[i]))
    report['sampling'] = {}
    for sh, v in per.items():
        info = sum(0 < p < 1 for p in v) / len(v)
        report['sampling'][sh] = {'mean_pass': sum(v) / len(v), 'informative_groups': info, 'n': len(v)}
        print(f'sampled {sh:14s} mean pass={sum(v)/len(v):.3f} informative groups(0<p<1)={info:.2f}')
    print(f'sampling took {time.time()-t0:.0f}s')
    json.dump(report, open(R / 'diag.json', 'w'), indent=1)

    hard = report['sampling']['N * N - N']['mean_pass']
    print('GATE: sampled pass rate on N * N - N =', round(hard, 3))
    if hard < 0.02:
        print('GATE FAIL: no learning signal on the bottleneck shape; stopping before training.')
        sys.exit(3)
    print('GATE PASS')


if __name__ == '__main__':
    main()
