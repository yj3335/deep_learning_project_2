"""Optional SFT warm start on the provided training questions and answers (contest: "an optional SFT warm start using the
provided training questions and answers only"; GRPO must still follow and its contribution be reported separately).

Target of each training question = its working written out with a fixed procedure (manyshot.working, the procedure of the
prompt examples) ending in FINAL: <provided answer>. The working is a deterministic function of the question; every target
is checked against the provided answer and a mismatch is an error. No new questions are created; validation/test are never
used for training.

TA ruling (Slack, 2026-12-09): an SFT warm start on worked steps written out by a script for the provided training questions,
with the provided final answers, is allowed.

One SFT run = results/<run_id>/ with manifest.json, sft_log.jsonl, adapter/, val_curve.jsonl (SFT-only validation score,
which the report must give) and stats.json (written last: the completion marker). GRPO then starts from it via
lora.init_adapter = results/<run_id>/adapter.
"""
import json
import math
import random
import time

from . import config as C
from . import lora as L
from . import metrics as M
from . import prompts as P
from . import registry as R
from .data import ROOT, read_rows, training_rows
from .manyshot import working

MAX_TARGET_TOKENS = 128  # targets longer than the inference limit would teach answers the model cannot finish


def target_text(expression, answer, style):
    lines = working(expression, style)
    final = int(lines[-1].rsplit('= ', 1)[1])
    if final != int(answer):
        raise AssertionError(f'{expression}: working gives {final}, provided answer {answer}')
    return '\n'.join(lines + [f'FINAL: {final}'])


def build_examples(tok, rows, prompt, style):
    """(input_ids, labels) per row; labels are -100 on the prompt so only the answer is learned."""
    from .generation import prompt_texts
    texts = prompt_texts(tok, prompt, [r['expression'] for r in rows])
    out, longest = [], 0
    for r, t in zip(rows, texts):
        p_ids = tok(t, add_special_tokens=False)['input_ids']
        a_ids = tok(target_text(r['expression'], r['answer'], style) + tok.eos_token, add_special_tokens=False)['input_ids']
        if len(a_ids) > MAX_TARGET_TOKENS:
            raise ValueError(f"{r['expression']}: target has {len(a_ids)} tokens > {MAX_TARGET_TOKENS}")
        longest = max(longest, len(a_ids))
        out.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
    return out, longest


def batches(examples, batch, pad_id, rng):
    import torch
    order = list(range(len(examples)))
    rng.shuffle(order)
    for i in range(0, len(order), batch):
        chunk = [examples[j] for j in order[i:i + batch]]
        n = max(len(x) for x, _ in chunk)
        ids = torch.full((len(chunk), n), pad_id, dtype=torch.long)
        lab = torch.full((len(chunk), n), -100, dtype=torch.long)
        att = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (x, y) in enumerate(chunk):  # right padding for training
            ids[k, :len(x)] = torch.tensor(x); lab[k, :len(y)] = torch.tensor(y); att[k, :len(x)] = 1
        yield ids, lab, att


def accumulate(model, ids, lab, att, micro):
    """Forward/backward one batch in chunks of `micro` rows; returns the batch loss (mean over answer tokens, as one pass).

    Each chunk's mean loss is weighted by its share of the batch's answer tokens, so the gradient equals the whole-batch
    gradient. Chunks are trimmed to their own longest row (the logits of a long prompt dominate memory)."""
    import torch
    total = int((lab[:, 1:] != -100).sum())
    out = 0.0
    for i in range(0, len(ids), micro):
        a = att[i:i + micro]
        n = int(a.sum(1).max())
        x, y, a = ids[i:i + micro, :n].to(model.device), lab[i:i + micro, :n].to(model.device), a[:, :n].to(model.device)
        w = int((y[:, 1:] != -100).sum()) / total
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(input_ids=x, attention_mask=a, labels=y).loss * w
        loss.backward()
        out += float(loss)
    return torch.tensor(out)


def main(config_path, overrides=None):
    import torch
    from transformers import get_linear_schedule_with_warmup, set_seed
    from . import generation as G

    cfg = C.load(config_path, overrides)
    s = cfg['sft']
    if not s['style']:
        raise ValueError('sft.style must be set for an SFT run')
    out = R.run_dir(cfg)
    if (out / 'stats.json').exists():
        print('already complete:', out); return out
    set_seed(cfg['seed'])
    prompt = cfg['prompt']
    model, tok = G.load_base()
    model, n_params = L.build(model, cfg['lora'])
    tok.padding_side = 'right'
    rows = training_rows(cfg, P.example_expressions(prompt))
    examples, longest = build_examples(tok, rows, prompt, s['style'])
    R.write_manifest(cfg, {'stage': 'sft', 'trainable_parameters': n_params, 'train_rows': len(rows),
                           'longest_target_tokens': longest, 'gpu': torch.cuda.get_device_name()})
    print(f'sft {C.run_id(cfg)}: {n_params:,} trainable parameters, {len(rows)} rows, style {s["style"]}', flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s['lr'], weight_decay=cfg['grpo']['weight_decay'])
    steps = s['epochs'] * math.ceil(len(examples) / s['batch'])
    sched = get_linear_schedule_with_warmup(opt, s['warmup_steps'], steps)
    rng = random.Random(cfg['seed'])
    model.train()
    t0, step = time.time(), 0
    torch.cuda.reset_peak_memory_stats()
    with open(out / 'sft_log.jsonl', 'w') as log:
        for epoch in range(s['epochs']):
            for ids, lab, att in batches(examples, s['batch'], tok.pad_token_id, rng):
                loss = accumulate(model, ids, lab, att, s['micro_batch'] or len(ids))
                if not torch.isfinite(loss):
                    raise RuntimeError(f'non-finite loss at step {step}')
                torch.nn.utils.clip_grad_norm_(params, cfg['grpo']['max_grad_norm'])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == steps:
                    log.write(json.dumps({'step': step, 'epoch': epoch, 'loss': float(loss), 'lr': sched.get_last_lr()[0]}) + '\n')
                    log.flush()
    tok.padding_side = 'left'
    model.save_pretrained(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    val = read_rows(ROOT / cfg['data']['val_file'])
    g = G.generate(model, tok, [r['expression'] for r in val], prompt, 128, batch=cfg['eval']['batch'])
    by = M.score(val, [x['text'] for x in g], [x['n_tokens'] for x in g], [x['eos'] for x in g])
    with open(out / 'val_curve.jsonl', 'a') as f:
        f.write(json.dumps({'step': 0, 'stage': 'sft', 'by': by}) + '\n')
    stats = {'run_id': C.run_id(cfg), 'stage': 'sft', 'seconds': time.time() - t0, 'steps': steps,
             'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30, 'trainable_parameters': n_params,
             'val_greedy': [by['all']['correct'], by['all']['n']]}
    (out / 'stats.json').write_text(json.dumps(stats, indent=1))
    R.append_registry({'event': 'sft', **stats, 'config_hash': C.config_hash(cfg), 'commit': R.git_commit()})
    print(f"DONE sft {C.run_id(cfg)}: validation {by['all']['correct']}/{by['all']['n']}", flush=True)
    return out
