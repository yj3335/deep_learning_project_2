"""LoRA adapters from config, with the contest's trainable-parameter cap enforced.

Qwen2.5-0.5B dimensions are used to predict the parameter count before any model is loaded, so a config can be
rejected on a laptop.
"""
CAP = 1_000_000
QWEN05 = {'layers': 24, 'hidden': 896, 'kv': 128, 'inter': 4864}
SHAPE = {'q_proj': ('hidden', 'hidden'), 'k_proj': ('hidden', 'kv'), 'v_proj': ('hidden', 'kv'),
         'o_proj': ('hidden', 'hidden'), 'gate_proj': ('hidden', 'inter'), 'up_proj': ('hidden', 'inter'),
         'down_proj': ('inter', 'hidden')}


def rank_of(cfg_lora, module):
    return int(cfg_lora['rank_pattern'].get(module, cfg_lora['rank']))


def predicted_params(cfg_lora, dims=QWEN05):
    """Trainable parameters: r*(d_in+d_out) per adapted matrix (+ d_out magnitudes for DoRA)."""
    layers = cfg_lora['layers'] if cfg_lora['layers'] is not None else list(range(dims['layers']))
    total = 0
    for m in cfg_lora['targets']:
        din, dout = (dims[x] for x in SHAPE[m])
        r = rank_of(cfg_lora, m)
        per = r * (din + dout) + (dout if cfg_lora['use_dora'] else 0)
        total += per * len(layers)
    return total


def check_budget(cfg_lora):
    n = predicted_params(cfg_lora)
    if not 0 < n <= CAP:
        raise ValueError(f'LoRA config has {n:,} trainable parameters (cap {CAP:,})')
    return n


def build(model, cfg_lora):
    """Wrap a base model with a PEFT LoRA adapter; returns (model, trainable_count)."""
    from peft import LoraConfig, get_peft_model
    check_budget(cfg_lora)
    ranks = {m: rank_of(cfg_lora, m) for m in cfg_lora['targets']}
    alphas = {m: cfg_lora['alpha_over_rank'] * r for m, r in ranks.items()}
    base_r = int(cfg_lora['rank'])
    kw = dict(task_type='CAUSAL_LM', r=base_r, lora_alpha=cfg_lora['alpha_over_rank'] * base_r,
              target_modules=list(cfg_lora['targets']), lora_dropout=cfg_lora['dropout'], bias='none',
              rank_pattern={m: r for m, r in ranks.items() if r != base_r},
              alpha_pattern={m: a for m, a in alphas.items() if ranks[m] != base_r},
              use_rslora=cfg_lora['use_rslora'], use_dora=cfg_lora['use_dora'],
              init_lora_weights=True if cfg_lora['init'] == 'default' else 'gaussian')
    if cfg_lora['layers'] is not None:
        kw['layers_to_transform'] = list(cfg_lora['layers'])
    model = get_peft_model(model, LoraConfig(**kw))
    for p in model.parameters():  # fp32 adapters under bf16 autocast
        if p.requires_grad:
            p.data = p.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n != predicted_params(cfg_lora):
        raise RuntimeError(f'trainable parameters {n:,} differ from prediction {predicted_params(cfg_lora):,}')
    if n > CAP:
        raise RuntimeError(f'{n:,} trainable parameters exceed the cap')
    return model, n


def optimizer(model, cfg_grpo, cfg_lora):
    """AdamW; with LoRA+ (lr_b_ratio != 1) the B matrices get lr * lr_b_ratio (Hayou et al. 2024)."""
    import torch
    if cfg_lora['lr_b_ratio'] == 1.0:
        return None  # let the Trainer build its default optimizer
    a, b, other = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (b if 'lora_B' in name else a if 'lora_A' in name else other).append(p)
    lr = cfg_grpo['lr']
    groups = [{'params': a, 'lr': lr}, {'params': b, 'lr': lr * cfg_lora['lr_b_ratio']}]
    if other:
        groups.append({'params': other, 'lr': lr})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=cfg_grpo['weight_decay'])
