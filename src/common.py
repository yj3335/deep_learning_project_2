"""Shared loading, LoRA construction and deterministic evaluation helpers."""
import csv, hashlib, json, re, time
from pathlib import Path
import torch
from reward import parse_answer, INVALID
from prompts import build

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
CAP = 1_000_000
ROOT = Path(__file__).resolve().parent.parent
SHAPES = ('N + N', 'N - N', 'N * N', 'N + N * N', '(N - N) * N', 'N * N - N')


def shape_of(expr):
    return re.sub(r'\d+', 'N', expr)


def read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_base(device='cuda'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required.')
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(device)
    g = model.generation_config  # drop bundled sampling defaults; greedy must not inherit a repetition penalty
    g.repetition_penalty, g.temperature, g.top_p, g.top_k = 1.0, None, None, None
    return model, tok


def build_lora(model, mode):
    """Returns a PEFT model and its trainable parameter count (asserted <= CAP)."""
    from peft import LoraConfig, get_peft_model
    if mode == 'starter':  # q,v r=8 alpha=16: 540,672 parameters
        cfg = LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'],
                         lora_dropout=0.0, bias='none')
    elif mode == 'mlp2attn1':  # MLP r=2, attention r=1, alpha/r = 2 everywhere: 964,608 parameters
        cfg = LoraConfig(task_type='CAUSAL_LM', r=2, lora_alpha=4, lora_dropout=0.0, bias='none',
                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj'],
                         rank_pattern={m: 1 for m in ('q_proj', 'k_proj', 'v_proj', 'o_proj')},
                         alpha_pattern={m: 2 for m in ('q_proj', 'k_proj', 'v_proj', 'o_proj')})
    else:
        raise ValueError(mode)
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < n <= CAP, n
    return model, n


def ci95(p, n):
    return 1.96 * (p * (1 - p) / max(n, 1)) ** 0.5


@torch.inference_mode()
def generate(model, tok, exprs, prompt_name, max_new_tokens=128, batch=128, do_sample=False, temperature=1.0, n=1, rep=1.0):
    """Returns per-prompt lists of (text, n_new_tokens, hit_eos)."""
    was_training = model.training
    model.eval()
    prompts = [tok.apply_chat_template(build(prompt_name, e), tokenize=False, add_generation_prompt=True) for e in exprs]
    stop = {tok.eos_token_id, tok.pad_token_id}  # <|im_end|>, <|endoftext|>
    k = n if do_sample else 1
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, use_cache=True,
                  repetition_penalty=rep)
        if do_sample:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=n)
        else:
            kw.update(do_sample=False, num_return_sequences=1)
        ids = model.generate(**enc, **kw)[:, enc['input_ids'].shape[1]:]
        for j in range(ids.shape[0]):
            row = ids[j].tolist()
            end = next((t for t, x in enumerate(row) if x in stop), -1)
            toks = row[:end] if end >= 0 else row
            out.append({'ids': row, 'n': (end + 1) if end >= 0 else len(row), 'eos': end >= 0,
                        'text': tok.decode(toks, skip_special_tokens=True), 'src': i + j // k})
    if was_training:
        model.train()
    return out


def score(rows, recs, max_tokens=None, tok=None):
    """Accuracy by shape and difficulty; if max_tokens is set, scores the greedy prefix of that length."""
    res = {'by': {}}
    for r, g in zip(rows, recs):
        text = g['text']
        trunc = g['n'] > max_tokens if max_tokens else not g['eos']
        if max_tokens and (g['n'] > max_tokens):
            text = tok.decode(g['ids'][:max_tokens], skip_special_tokens=True)
        pred = parse_answer(text)
        for key in (('all', 'all'), ('shape', shape_of(r['expression'])), ('difficulty', r['difficulty'])):
            d = res['by'].setdefault(f'{key[0]}:{key[1]}', dict(n=0, correct=0, invalid=0, truncated=0, tokens=0))
            d['n'] += 1
            d['correct'] += int(pred == int(r['answer']))
            d['invalid'] += int(pred == INVALID)
            d['truncated'] += int(trunc)
            d['tokens'] += g['n']
    for d in res['by'].values():
        d['acc'] = d['correct'] / d['n']
        d['ci95'] = ci95(d['acc'], d['n'])
        d['invalid_rate'] = d['invalid'] / d['n']
        d['truncated_rate'] = d['truncated'] / d['n']
        d['mean_tokens'] = d['tokens'] / d['n']
    return res


def show(res, title):
    print(f'== {title}')
    for k, d in res['by'].items():
        print(f"  {k:22s} n={d['n']:4d} acc={d['acc']:.3f} ±{d['ci95']:.3f} invalid={d['invalid_rate']:.3f} "
              f"trunc={d['truncated_rate']:.3f} tok={d['mean_tokens']:.1f}", flush=True)


def versions():
    import transformers, trl, peft, accelerate, datasets
    return {'torch': torch.__version__, 'transformers': transformers.__version__, 'trl': trl.__version__,
            'peft': peft.__version__, 'accelerate': accelerate.__version__, 'datasets': datasets.__version__,
            'gpu': torch.cuda.get_device_name()}
