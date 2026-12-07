"""GRPO training from a config file. One run = one directory results/<run_id>/.

Artefacts: manifest.json (first), shape_acc.jsonl, val_curve.jsonl, ckpt/stepN/, adapter/, history.json,
stats.json (last; the completion marker). Ported from src/train_grpo.py (the code that produced D1); with the D1
config it builds the same GRPOConfig.
"""
import json
import time
from pathlib import Path

from . import config as C
from . import lora as L
from . import metrics as M
from . import prompts as P
from . import registry as R
from . import rewards
from . import sampling as S
from .data import ROOT, read_rows, shape_of, training_rows

TRL_EXTRA = ('loss_type', 'scale_rewards', 'epsilon', 'epsilon_high', 'mask_truncated_completions')


def grpo_args(cfg, out_dir):
    from trl import GRPOConfig
    g = cfg['grpo']
    total = g['group'] * g['prompts_per_step']
    kw = dict(output_dir=str(out_dir), max_steps=g['steps'], per_device_train_batch_size=g['micro'],
              gradient_accumulation_steps=total // g['micro'], num_generations=g['group'],
              max_prompt_length=g['max_prompt_len'], max_completion_length=g['max_new'], learning_rate=g['lr'],
              warmup_steps=g['warmup_steps'], lr_scheduler_type=g['lr_scheduler'], weight_decay=g['weight_decay'],
              max_grad_norm=g['max_grad_norm'], temperature=g['temperature'], top_p=g['top_p'], top_k=None,
              beta=g['beta'], num_iterations=g['num_iterations'], bf16=True, gradient_checkpointing=False,
              use_vllm=False, logging_steps=5, save_strategy='no', report_to='none', remove_unused_columns=False,
              seed=cfg['seed'])
    for k in TRL_EXTRA:
        if g[k] is not None:
            kw[k] = g[k]
    return GRPOConfig(**kw)


def entropy_trainer(base_cls, coef):
    """GRPOTrainer with an entropy bonus: loss -= coef * (per-sequence mean token entropy, averaged over sequences).

    TRL 0.18.1 computes the policy's per-token log-probs in _get_per_token_logps; this override is that function plus
    the entropy of the same temperature-scaled logits (only when gradients are on, i.e. for the policy in the loss).
    Entropy is aggregated like loss_type 'grpo' (masked mean per sequence, then mean), as in 1-shot RLVR (Eq. 7-8).
    """
    import torch
    from trl.trainer.utils import selective_log_softmax

    class EntropyGRPOTrainer(base_cls):
        def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
            batch_size = batch_size or input_ids.size(0)
            all_logps, all_ent = [], []
            for i in range(0, input_ids.size(0), batch_size):
                ids, am = input_ids[i:i + batch_size], attention_mask[i:i + batch_size]
                logits = model(input_ids=ids, attention_mask=am, logits_to_keep=logits_to_keep + 1).logits
                logits = logits[:, :-1, :][:, -logits_to_keep:] / self.temperature
                ids = ids[:, -logits_to_keep:]
                all_logps.append(selective_log_softmax(logits, ids))
                if torch.is_grad_enabled():
                    lsm = torch.log_softmax(logits.float(), dim=-1)
                    all_ent.append(-(lsm.exp() * lsm).sum(-1))
            self._policy_entropy = torch.cat(all_ent) if all_ent else None
            return torch.cat(all_logps, dim=0)

        def _compute_loss(self, model, inputs):
            loss = super()._compute_loss(model, inputs)
            ent, mask = self._policy_entropy, inputs['completion_mask']
            if ent is None or ent.shape != mask.shape:
                raise RuntimeError('policy entropy missing or misaligned with the completion mask')
            seq_ent = ((ent * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
            self._metrics['train']['policy_entropy'].append(float(seq_ent.detach()))
            self._policy_entropy = None
            return loss - coef * seq_ent

    return EntropyGRPOTrainer


def zvp_advantages(adv, sign, ent, mask, alpha):
    """RL-ZVP token advantages (Le et al. 2026, Eq. 5). adv (B,), sign (B,) in {+1, -1, 0}, ent/mask (B, T).

    sign +1: zero-variance group, all correct -> alpha * H_t. sign -1: zero-variance group, not correct -> -alpha * (max_t H - H_t).
    sign 0: ordinary group -> the GRPO advantage on every token. H is detached.
    """
    import torch
    h = (ent.detach() * mask).float()
    hmax = h.max(dim=-1, keepdim=True).values
    base = adv.unsqueeze(1).expand_as(h)
    s = sign.unsqueeze(1).expand_as(h)
    return torch.where(s > 0, alpha * h, torch.where(s < 0, -alpha * (hmax - h), base))


def zvp_trainer(base_cls, alpha, last_rewards, group):
    """GRPOTrainer with RL-ZVP. `last_rewards` is a list the reward function refills with the rewards of the latest batch."""
    import torch
    ent_cls = entropy_trainer(base_cls, 0.0)  # reuse its _get_per_token_logps (log-probs + entropy)

    class ZVPGRPOTrainer(ent_cls):
        def _generate_and_score_completions(self, inputs):
            out = super()._generate_and_score_completions(inputs)
            r = torch.tensor(last_rewards[-1], dtype=torch.float32)
            if r.numel() != out['advantages'].numel() or r.numel() % group:
                raise RuntimeError(f'reward/advantage size mismatch: {r.numel()} vs {out["advantages"].numel()}')
            g = r.view(-1, group)
            zero = torch.isclose(g.std(dim=1), torch.zeros(g.size(0))).repeat_interleave(group)
            sign = torch.where(zero, torch.where(r == 1.0, 1.0, -1.0), 0.0)
            self._metrics['train']['zvp_pos_share'].append(float((sign > 0).float().mean()))
            self._metrics['train']['zvp_neg_share'].append(float((sign < 0).float().mean()))
            out['zvp_sign'] = sign.to(out['advantages'].device)
            return out

        def _compute_loss(self, model, inputs):
            prompt_ids, prompt_mask = inputs['prompt_ids'], inputs['prompt_mask']
            completion_ids, completion_mask = inputs['completion_ids'], inputs['completion_mask']
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            logps = self._get_per_token_logps(model, input_ids, attention_mask, completion_ids.size(1))
            adv = zvp_advantages(inputs['advantages'], inputs['zvp_sign'], self._policy_entropy, completion_mask, alpha)
            self._policy_entropy = None
            coef_1 = torch.exp(logps - logps.detach())  # num_iterations 1: old log-probs = current, ratio 1
            coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
            per_token = -torch.min(coef_1 * adv, coef_2 * adv)
            return ((per_token * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()

    return ZVPGRPOTrainer


def main(config_path, overrides=None):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import GRPOTrainer
    from . import generation as G

    cfg = C.load(config_path, overrides)
    out = R.run_dir(cfg)
    if (out / 'stats.json').exists():
        print('already complete:', out); return out
    set_seed(cfg['seed']); rewards.seed_random_reward(cfg['seed'])
    prompt = cfg['prompt']
    model, tok = G.load_base()
    model, n_params = L.build(model, cfg['lora'])
    init_note = None
    if cfg['lora']['init_adapter']:  # continue from a trained adapter of the same shape (e.g. stage 2 from D1)
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(Path(cfg['lora']['init_adapter']) / 'adapter_model.safetensors'))
        res = set_peft_model_state_dict(model, sd)
        unexpected = list(getattr(res, 'unexpected_keys', []) or [])
        if unexpected:
            raise RuntimeError(f'adapter keys not in the model: {unexpected[:5]}')
        b_norm = sum(float(p.detach().abs().sum()) for n, p in model.named_parameters() if 'lora_B' in n)
        if not b_norm > 0:
            raise RuntimeError('init_adapter loaded no LoRA B weights')
        init_note = {'init_adapter': cfg['lora']['init_adapter'], 'tensors': len(sd), 'lora_B_abs_sum': b_norm}
        print('initialised from', cfg['lora']['init_adapter'], init_note, flush=True)
    rows = training_rows(cfg, P.example_expressions(prompt))
    val = read_rows(ROOT / cfg['data']['val_file'])
    ds = Dataset.from_list([{'prompt': P.build(prompt, r['expression']), 'answer': int(r['answer']),
                             'shape': shape_of(r['expression']), 'qid': r['id'], 'expression': r['expression']} for r in rows])
    longest = max(len(t) for t in tok(G.prompt_texts(tok, prompt, [r['expression'] for r in rows]),
                                        add_special_tokens=False)['input_ids'])
    if longest > cfg['grpo']['max_prompt_len']:  # TRL would silently truncate the prompt from the left
        raise ValueError(f"prompt has {longest} tokens > max_prompt_len {cfg['grpo']['max_prompt_len']}")
    import transformers, trl, peft, datasets, accelerate
    R.write_manifest(cfg, {'trainable_parameters': n_params, 'train_rows': len(rows), 'holdout': cfg['data']['holdout'], 'max_prompt_tokens': longest, 'init': init_note, 'gpu': torch.cuda.get_device_name(),
                           'versions': {m.__name__: m.__version__ for m in (torch, transformers, trl, peft, datasets, accelerate)}})
    print(f'run {C.run_id(cfg)}: {n_params:,} trainable parameters, {len(rows)} training rows', flush=True)

    base_reward = rewards.get(cfg['reward']['name'])
    shape_stats = {}

    tracker = S.PassTracker()

    last_rewards = []

    def reward(completions, answer, shape, expression, qid, **kw):
        r = base_reward(completions, answer, expression=expression)
        last_rewards[:] = [list(r)]
        true = rewards.arithmetic_reward(completions, answer)  # always log real accuracy, whatever the reward
        tracker.update_groups(qid, [x == 1.0 for x in true])
        for x, s in zip(true, shape):
            d = shape_stats.setdefault(s, [0, 0]); d[0] += 1; d[1] += int(x == 1.0)
        return r

    def evaluate(step):
        g = G.generate(trainer.model, tok, [r['expression'] for r in val], prompt, 128, batch=cfg['eval']['batch'])
        by = M.score(val, [x['text'] for x in g], [x['n_tokens'] for x in g], [x['eos'] for x in g])
        with open(out / 'val_curve.jsonl', 'a') as f:
            f.write(json.dumps({'step': step, 'by': by}) + '\n')
        print(f"val @ {step}: {by['all']['correct']}/{by['all']['n']}", flush=True)

    class Callback(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step % 50 == 0 and tracker.p:
                ps = list(tracker.p.values())
                with open(out / 'adaptive.jsonl', 'a') as f:
                    f.write(json.dumps({'step': state.global_step, 'tracked': len(ps), 'mean_p': sum(ps) / len(ps),
                                        'solved_ge_0.95': sum(x >= 0.95 for x in ps), 'below_0.5': sum(x < 0.5 for x in ps),
                                        'mixed_signal_share': sum(0 < x < 1 for x in ps) / len(ps)}) + '\n')
            if state.global_step % 10 == 0:
                with open(out / 'shape_acc.jsonl', 'a') as f:
                    f.write(json.dumps({'step': state.global_step,
                                        'acc': {k: v[1] / v[0] for k, v in shape_stats.items()}}) + '\n')
                shape_stats.clear()
            every = cfg['eval']['every']
            if every and state.global_step % every == 0 and state.global_step < state.max_steps:
                evaluate(state.global_step)
                trainer.save_model(str(out / 'ckpt' / f'step{state.global_step}'))

    opt = L.optimizer(model, cfg['grpo'], cfg['lora'])
    qids = [r['id'] for r in rows]
    trainer_cls = GRPOTrainer
    if cfg['grpo']['entropy_coef'] > 0:
        trainer_cls = entropy_trainer(GRPOTrainer, cfg['grpo']['entropy_coef'])
    if cfg['grpo']['zvp_alpha'] > 0:
        trainer_cls = zvp_trainer(GRPOTrainer, cfg['grpo']['zvp_alpha'], last_rewards, cfg['grpo']['group'])
    if cfg['data']['sampling'] == 'adaptive':
        base_cls = trainer_cls

        class AdaptiveGRPOTrainer(base_cls):
            def _get_train_sampler(self, *a, **k):
                return S.AdaptiveRepeatSampler(super()._get_train_sampler(*a, **k), qids, tracker,
                                               cfg['data']['adaptive_floor'], seed=cfg['seed'])
        trainer_cls = AdaptiveGRPOTrainer
    trainer = trainer_cls(model=model, args=grpo_args(cfg, out), processing_class=tok, reward_funcs=reward,
                          train_dataset=ds, callbacks=[Callback()], optimizers=(opt, None))
    if cfg['data']['sampling'] == 'adaptive':
        try:
            smp = trainer._get_train_sampler()
        except TypeError:
            smp = trainer._get_train_sampler(trainer.train_dataset)
        if not isinstance(smp, S.AdaptiveRepeatSampler):
            raise RuntimeError('adaptive sampler not installed')
        print('adaptive sampler:', smp.batch, 'questions per chunk,', smp.repeat, 'repeats,', smp.mini, 'samples each', flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    trainer.save_model(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    evaluate(cfg['grpo']['steps'])
    (out / 'history.json').write_text(json.dumps(trainer.state.log_history, indent=1))
    stats = {'run_id': C.run_id(cfg), 'seconds': time.time() - t0, 'steps': cfg['grpo']['steps'],
             'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30, 'trainable_parameters': n_params}
    (out / 'stats.json').write_text(json.dumps(stats, indent=1))  # written last: completion marker
    R.append_registry({'event': 'trained', **stats, 'config_hash': C.config_hash(cfg), 'commit': R.git_commit()})
    print('DONE', C.run_id(cfg), flush=True)
    return out
