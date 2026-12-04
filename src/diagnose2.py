"""Stage 0b: sampled pass rate by prompt (base model, train rows only, no training). Example rows excluded."""
import json, sys, time
import torch
from common import *
import prompts

def main(names):
    torch.manual_seed(0)
    model, tok = load_base()
    ex_exprs = {e for e, _ in prompts.FEWSHOT} | {'76 * 92 - 36'}
    train = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['expression'] not in ex_exprs]
    by = {}
    for r in train: by.setdefault(shape_of(r['expression']), []).append(r)
    sub = [r for sh in SHAPES for r in by[sh][:100]]
    out = {}
    for name in names:
        t0 = time.time()
        g = generate(model, tok, [r['expression'] for r in sub], name, 128, batch=128)
        res = score(sub, g); show(res, f'greedy {name} (600 train rows)')
        s = generate(model, tok, [r['expression'] for r in sub], name, 128, batch=24, do_sample=True, temperature=1.0, n=16)
        cnt = {}
        for x in s: cnt.setdefault(x['src'], []).append(parse_answer(x['text']) == int(sub[x['src']]['answer']))
        per = {}
        for i, r in enumerate(sub): per.setdefault(shape_of(r['expression']), []).append(sum(cnt[i]) / 16)
        out[name] = {'greedy': res['by'], 'sampled': {sh: {'mean_pass': sum(v) / len(v), 'informative': sum(0 < p < 1 for p in v) / len(v)} for sh, v in per.items()}}
        tr = sum(x['n'] > 128 - 1 or not x['eos'] for x in s) / len(s)
        print(f'-- sampled T=1.0 G=16 prompt={name} ({time.time()-t0:.0f}s) truncated={tr:.3f}')
        for sh, d in out[name]['sampled'].items(): print(f"   {sh:14s} mean pass={d['mean_pass']:.3f} informative={d['informative']:.2f}", flush=True)
        tl = [x['text'] for x in s if sub[x['src']]['expression'].startswith('76') ] [:0]
        print('   sample:', [x['text'].replace('\n', ' | ') for x in s[:3]])
    json.dump(out, open(ROOT / 'results' / 'diag2.json', 'w'), indent=1)

if __name__ == '__main__':
    main(sys.argv[1:] or ['starter', 'example', 'fewshot'])
