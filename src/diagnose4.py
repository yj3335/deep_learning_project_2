"""Stage 0d (generation only, untrained base, train rows): example order vs accuracy on every shape."""
import json, sys
import torch
from common import *
import prompts
from diagnose3 import analyse

def main(names):
    torch.cuda.set_per_process_memory_fraction(0.22)  # shares the GPU with a training job: fail here, not there
    torch.manual_seed(0)
    ex = {e for e, _ in prompts.FEWSHOT + prompts.FEWSHOT3_EXTRA}
    train = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['expression'] not in ex]
    by = {}
    for r in train: by.setdefault(shape_of(r['expression']), []).append(r)
    mix = [r for sh in SHAPES for r in by[sh][:100]]
    nnn = by['N * N - N'][:100]
    model, tok = load_base(); rep = {}
    for name in names:
        n = len(tok.apply_chat_template(build(name, '76 * 92 - 36'), tokenize=True, add_generation_prompt=True))
        g = generate(model, tok, [r['expression'] for r in mix], name, 128, batch=50)
        s = generate(model, tok, [r['expression'] for r in nnn], name, 128, batch=6, do_sample=True, temperature=1.0, n=16)
        per = {}
        for x in s: per.setdefault(x['src'], []).append(parse_answer(x['text']) == int(nnn[x['src']]['answer']))
        pr = [sum(v) / 16 for v in per.values()]
        rep[name] = {'prompt_tokens': n, 'mix': score(mix, g)['by'], 'routes': analyse(s, nnn),
                     'sampled_pass': sum(pr) / len(pr), 'informative': sum(0 < p < 1 for p in pr) / len(pr)}
        json.dump(rep, open(ROOT / 'results' / 'diag4.json', 'w'), indent=1)
        print('done', name, flush=True)

if __name__ == '__main__':
    main(sys.argv[1:] or ['fewshot3r', 'fewshot3'])
