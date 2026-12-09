"""Experiment configuration: JSON with `base` inheritance, strict schema, stable hash.

A config file may contain {"base": "relative/path.json", ...overrides}. Unknown keys are errors, so a typo
cannot silently fall back to a default.
"""
import copy
import hashlib
import json
from pathlib import Path

# Every allowed key with its default. Sections are fixed; None means "must be set" or "not used".
SCHEMA = {
    'name': None,                      # experiment name (used in run_id)
    'notes': '',                       # free text: hypothesis
    'decision': '',                    # decision rule written before the run
    'seed': 42,
    'prompt': 'fewshot3',
    'data': {
        'train_file': 'data/train.csv',
        'val_file': 'data/validation.csv',
        'exclude_prompt_examples': True,
        'shape_repeat': {},            # e.g. {"N * N - N": 5}
        'sampling': 'uniform',         # 'uniform' (TRL default) | 'adaptive' (questions drawn by p(1-p), see sampling.py)
        'adaptive_floor': 0.04,        # adaptive: minimum weight, so solved questions are still revisited
        'holdout': None,               # None | name in data.HOLDOUTS: those training questions are kept out of training
    },
    'lora': {
        'targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj'],
        'rank': 2,
        'rank_pattern': {'q_proj': 1, 'k_proj': 1, 'v_proj': 1, 'o_proj': 1},
        'alpha_over_rank': 2.0,        # alpha = alpha_over_rank * rank, per module
        'layers': None,                # None = all layers, else list of layer indices
        'dropout': 0.0,
        'use_rslora': False,
        'use_dora': False,
        'init': 'default',             # 'default' | 'gaussian' (PiSSA/OLoRA rejected: they modify base weights)
        'lr_b_ratio': 1.0,             # LoRA+: learning-rate multiplier for B matrices (1.0 = plain LoRA)
        'init_adapter': None,          # start from a trained adapter of the same shape (path to its adapter/ dir)
        'layer_rank': [],              # per-layer overrides: [{"layers": [first, last], "rank": {"up_proj": 3, ...}}, ...]
    },
    'grpo': {
        'steps': 450,
        'group': 16,
        'prompts_per_step': 8,
        'micro': 16,
        'lr': 8e-05,
        'lr_scheduler': 'linear',
        'warmup_steps': 10,
        'weight_decay': 0.0,
        'max_grad_norm': 1.0,
        'beta': 0.0,
        'temperature': 1.0,
        'top_p': 1.0,
        'max_new': 128,
        'max_prompt_len': 768,
        'loss_type': 'grpo',           # 'grpo' | 'bnpo' | 'dr_grpo'
        'scale_rewards': True,
        'num_iterations': 1,
        'epsilon': 0.2,
        'epsilon_high': None,          # DAPO clip-higher when set
        'mask_truncated_completions': False,
        'entropy_coef': 0.0,           # > 0: loss -= coef * mean token entropy of the policy (entropy bonus)
        'zvp_alpha': 0.0,              # > 0: RL-ZVP advantages for zero-variance groups (Le et al. 2026, Eq. 5)
    },
    'reward': {'name': 'starter'},
    'sft': {                           # optional SFT warm start (python -m arith_rl sft); unused by GRPO runs
        'style': None,                 # None = no SFT; 'd1' | 'sdiff' | 'safe': procedure of the target working (manyshot.working)
        'epochs': 2,
        'lr': 2e-04,
        'batch': 16,
        'warmup_steps': 10,
        'micro_batch': None,           # None = whole batch per forward pass; k = gradient accumulation over chunks of k rows
    },
    'eval': {
        'every': 50,                   # in-training greedy validation every N steps (0 = off)
        'batch': 128,                  # fixed inference batch for reported numbers
        'sampled_n': 16,
        'sampled_temperature': 1.0,
    },
}

REQUIRED = ('name',)


def _merge(base, over, path=''):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise KeyError(f'unknown config key: {path}{k}')
        if isinstance(base[k], dict) and isinstance(v, dict) and k not in ('rank_pattern', 'shape_repeat'):
            out[k] = _merge(base[k], v, f'{path}{k}.')
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_chain(path):
    path = Path(path)
    raw = json.loads(path.read_text())
    if 'base' in raw:
        parent = _read_chain(path.parent / raw.pop('base'))
        return _deep_update(parent, raw)
    return raw


def _deep_update(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ('rank_pattern', 'shape_repeat'):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve(raw):
    cfg = _merge(SCHEMA, raw)
    for k in REQUIRED:
        if cfg[k] in (None, ''):
            raise ValueError(f'config key {k} is required')
    validate(cfg)
    return cfg


def load(path, overrides=None):
    raw = _read_chain(path)
    if overrides:
        raw = _deep_update(raw, overrides)
    return resolve(raw)


def validate(cfg):
    g, l = cfg['grpo'], cfg['lora']
    total = g['group'] * g['prompts_per_step']
    if total % g['micro']:
        raise ValueError('group * prompts_per_step must be divisible by micro')
    if g['max_new'] > 128:
        raise ValueError('inference rule: at most 128 new tokens')
    if g['loss_type'] not in ('grpo', 'bnpo', 'dr_grpo'):
        raise ValueError(f"unsupported loss_type {g['loss_type']}")
    if l['init'] not in ('default', 'gaussian'):
        raise ValueError('only LoRA inits that keep base weights unchanged are allowed (default, gaussian)')
    if l['use_rslora'] and l['alpha_over_rank'] <= 0:
        raise ValueError('alpha_over_rank must be positive')
    if cfg['data']['sampling'] not in ('uniform', 'adaptive'):
        raise ValueError(f"unknown sampling {cfg['data']['sampling']}")
    if not 0 < cfg['data']['adaptive_floor'] <= 0.25:
        raise ValueError('adaptive_floor must be in (0, 0.25]')
    if cfg['data']['train_file'] != 'data/train.csv':
        raise ValueError('contest rule: train only on the provided data/train.csv')
    mb = cfg['sft']['micro_batch']
    if mb is not None and (not isinstance(mb, int) or mb < 1 or cfg['sft']['batch'] % mb):
        raise ValueError('sft.micro_batch must be a positive divisor of sft.batch')
    if cfg['sft']['style'] not in (None, 'd1', 'sdiff', 'safe', 'col'):
        raise ValueError(f"unknown sft style {cfg['sft']['style']}")
    if not 0 <= g['zvp_alpha'] <= 1:
        raise ValueError('zvp_alpha must be in [0, 1]')
    if g['zvp_alpha'] > 0 and (g['beta'] != 0 or g['loss_type'] != 'grpo' or g['num_iterations'] != 1 or g['entropy_coef'] > 0):
        raise ValueError('zvp_alpha needs beta 0, loss_type grpo, num_iterations 1 and no entropy bonus')
    if g['entropy_coef'] < 0 or g['entropy_coef'] > 0.05:
        raise ValueError('entropy_coef must be in [0, 0.05]')
    if cfg['data']['holdout'] is not None:
        from .data import HOLDOUTS
        if cfg['data']['holdout'] not in HOLDOUTS:
            raise ValueError(f"unknown holdout {cfg['data']['holdout']}")
    for item in l['layer_rank']:
        a, b = item['layers']
        if not (0 <= a <= b <= 23) or set(item) != {'layers', 'rank'}:
            raise ValueError(f'bad layer_rank entry {item}')
        for m, r in item['rank'].items():
            if m not in l['targets'] or int(r) < 1:
                raise ValueError(f'bad layer_rank module/rank {m}: {r}')
    if cfg['reward']['name'] not in ('starter', 'partial', 'format_only', 'random'):
        raise ValueError(f"unknown reward {cfg['reward']['name']}")


# Keys added after runs already existed: left out of the hash while at their default, so every earlier run id is unchanged.
LATE_DEFAULTS = {('data', 'sampling'): 'uniform', ('data', 'adaptive_floor'): 0.04, ('lora', 'init_adapter'): None,
                 ('data', 'holdout'): None, ('lora', 'layer_rank'): [], ('grpo', 'entropy_coef'): 0.0,
                 ('grpo', 'zvp_alpha'): 0.0, ('sft', 'micro_batch'): None}
LATE_SECTIONS = ('sft',)  # whole sections added later: left out of the hash while equal to their defaults


def config_hash(cfg):
    """Hash of everything that affects training (name, notes and decision excluded)."""
    keep = {k: copy.deepcopy(v) for k, v in cfg.items() if k not in ('name', 'notes', 'decision')}
    for (sec, key), default in LATE_DEFAULTS.items():
        if keep.get(sec, {}).get(key, default) == default:
            keep.get(sec, {}).pop(key, None)
    for sec in LATE_SECTIONS:
        schema = {k: v for k, v in SCHEMA[sec].items() if (sec, k) not in LATE_DEFAULTS}
        if keep.get(sec) == schema:
            keep.pop(sec)
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()


def run_id(cfg):
    return f"{cfg['name']}-{config_hash(cfg)[:8]}-s{cfg['seed']}"
