"""The evaluation harness: every model is scored the same way.

  greedy      : 300 validation questions, fixed batch, by shape/difficulty (the primary metric)
  sampled     : per-question pass rate over `sampled_n` samples at T (sensitive, paired between models)
  determinism : greedy answers at batch sizes 1, 32 and the fixed batch must agree
  headroom    : generated-token lengths vs the 128 limit
Validation only; the test set is never scored.
"""
import json
import time
from pathlib import Path

from . import generation as G
from . import metrics as M
from .data import ROOT, eval_rows, read_rows
from .starter_reward import parse_answer


def load_model(run_dir=None):
    model, tok = G.load_base()
    if run_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(Path(run_dir) / 'adapter'))
    model.eval()
    return model, tok


def greedy(model, tok, rows, prompt, batch):
    g = G.generate(model, tok, [r['expression'] for r in rows], prompt, 128, batch=batch)
    texts = [x['text'] for x in g]
    return g, M.score(rows, texts, [x['n_tokens'] for x in g], [x['eos'] for x in g])


def sampled(model, tok, rows, prompt, n, temperature, batch=8):
    s = G.generate(model, tok, [r['expression'] for r in rows], prompt, 128, batch=batch, sample=True,
                   temperature=temperature, n=n)
    right = {}
    for x in s:
        right.setdefault(x['src'], []).append(parse_answer(x['text']) == int(rows[x['src']]['answer']))
    per_q = {rows[i]['id']: sum(v) / len(v) for i, v in right.items()}
    return per_q, max(x['n_tokens'] for x in s), sum(not x['eos'] for x in s)


def run(run_dir, prompt, cfg_eval, out_path, determinism=True, memory_fraction=None, split='validation'):
    import torch
    if memory_fraction:
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
    t0 = time.time()
    model, tok = load_model(run_dir)
    val = eval_rows(split)
    g, by = greedy(model, tok, val, prompt, cfg_eval['batch'])
    out = {'run_dir': str(run_dir) if run_dir else None, 'prompt': prompt, 'split': split, 'greedy': by,
           'greedy_answers': {r['id']: parse_answer(x['text']) for r, x in zip(val, g)},
           'max_tokens_greedy': max(x['n_tokens'] for x in g)}
    if determinism:
        flips = {}
        for b in (1, 32):
            g2, _ = greedy(model, tok, val, prompt, b)
            flips[b] = [r['id'] for r, x, y in zip(val, g, g2) if parse_answer(x['text']) != parse_answer(y['text'])]
        out['batch_flips'] = flips
    per_q, mx, trunc = sampled(model, tok, val, prompt, cfg_eval['sampled_n'], cfg_eval['sampled_temperature'])
    out.update({'sampled_pass': per_q, 'max_tokens_sampled': mx, 'sampled_truncated': trunc,
                'seconds': time.time() - t0})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


def compare(a, b, shape=None):
    """Paired comparison of two eval files (a minus b): greedy McNemar and per-question sampled-pass difference."""
    A, B = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    split = A.get('split', 'validation')
    if B.get('split', 'validation') != split:
        raise ValueError(f"eval files are on different splits: {split} vs {B.get('split', 'validation')}")
    val = {r['id']: r for r in eval_rows(split)}
    ids = [i for i in val if shape is None or _shape(val[i]) == shape]
    ra = [A['greedy_answers'][i] == int(val[i]['answer']) for i in ids]
    rb = [B['greedy_answers'][i] == int(val[i]['answer']) for i in ids]
    a_only, b_only, p = M.mcnemar_exact(ra, rb)
    mean, ci = M.paired_bootstrap([A['sampled_pass'][i] for i in ids], [B['sampled_pass'][i] for i in ids])
    return {'n': len(ids), 'greedy_a': sum(ra), 'greedy_b': sum(rb), 'a_only': a_only, 'b_only': b_only,
            'mcnemar_p': p, 'sampled_mean_diff': mean, 'sampled_diff_ci95': ci}


def _shape(row):
    from .data import shape_of
    return shape_of(row['expression'])
