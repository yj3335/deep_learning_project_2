"""Untrained-model comparison of atomic-step prompt variants against fewshot3 (generation only; train rows only).
For each prompt: greedy on every training question (the 8 example questions excluded) -> accuracy by shape,
N*N-N first-wrong-step types, token lengths; and 16 samples (T=1.0) on 150 N*N-N training questions."""
import json, os, sys, time
import torch
from peft import PeftModel
from common import *
import prompts
from robust import first_bad

def main(names):
    torch.manual_seed(0)
    drop = {e for e, _ in prompts.FEWSHOT + prompts.FEWSHOT3_EXTRA}
    train = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['expression'] not in drop]
    nnn = [r for r in train if shape_of(r['expression']) == 'N * N - N'][:150]
    model, tok = load_base(); rep = {}
    adapter = os.environ.get('ADAPTER', '')  # optional trained run dir, e.g. results/d1_fewshot3
    if adapter:
        model = PeftModel.from_pretrained(model, str(ROOT / adapter / 'adapter')); model.eval()
    out_name = os.environ.get('OUT', 'diag5.json')
    for name in names:
        t0 = time.time()
        ptok = len(tok.apply_chat_template(build(name, '76 * 92 - 36'), tokenize=True, add_generation_prompt=True))
        g = generate(model, tok, [r['expression'] for r in train], name, 128, batch=128)
        errs = {}
        for r, x in zip(train, g):
            if shape_of(r['expression']) == 'N * N - N' and parse_answer(x['text']) != int(r['answer']):
                k = first_bad(x['text']); errs[k] = errs.get(k, 0) + 1
        s = generate(model, tok, [r['expression'] for r in nnn], name, 128, batch=16, do_sample=True, temperature=1.0, n=16)
        per = {}
        for x in s: per.setdefault(x['src'], []).append(parse_answer(x['text']) == int(nnn[x['src']]['answer']))
        pr = [sum(v) / 16 for v in per.values()]
        rep[name] = {'prompt_tokens': ptok, 'greedy': score(train, g)['by'], 'nnn_first_wrong_step': errs,
                     'nnn_sampled_pass': sum(pr) / len(pr), 'nnn_informative': sum(0 < p < 1 for p in pr) / len(pr),
                     'max_tokens_greedy': max(x['n'] for x in g), 'max_tokens_sampled': max(x['n'] for x in s),
                     'truncated_sampled': sum(not x['eos'] for x in s), 'seconds': time.time() - t0}
        json.dump(rep, open(ROOT / 'results' / out_name, 'w'), indent=1)
        print('done', name, round(time.time() - t0), flush=True)

if __name__ == '__main__':
    main(sys.argv[1:] or ['fewshot3', 'atomic_mul', 'atomic_sub', 'atomic_both'])
