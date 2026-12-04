"""GRPO + LoRA for arithmetic. One run = one results/<name>/ directory."""
import argparse, json, os, random, time
from pathlib import Path
import torch
from common import *
from prompts import EXAMPLE_ID, FEWSHOT_IDS, FEWSHOT3_EXTRA_IDS

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--prompt', default=None, help='starter|instruct|example; default = results/prompt_choice.txt')
p.add_argument('--lora', default='mlp2attn1')
p.add_argument('--steps', type=int, default=450)
p.add_argument('--group', type=int, default=16)
p.add_argument('--prompts_per_step', type=int, default=8)
p.add_argument('--micro', type=int, default=16)
p.add_argument('--lr', type=float, default=8e-5)
p.add_argument('--beta', type=float, default=0.0)
p.add_argument('--temperature', type=float, default=1.0)
p.add_argument('--max_new', type=int, default=128)
p.add_argument('--seed', type=int, default=42)
p.add_argument('--eval_every', type=int, default=50)
p.add_argument('--fade_steps', type=int, default=0, help='E1: fade examples 8 -> 2 -> 0 over this many steps; prompt becomes plain')
p.add_argument('--nnn_repeat', type=int, default=1, help='repeat each N * N - N training question this many times')
a = p.parse_args()

from datasets import Dataset
from transformers import set_seed, TrainerCallback
from trl import GRPOConfig, GRPOTrainer
from reward import arithmetic_reward

OUT = ROOT / 'results' / a.name
OUT.mkdir(parents=True, exist_ok=True)
set_seed(a.seed)
prompt = 'plain' if a.fade_steps else (a.prompt or (ROOT / 'results' / 'prompt_choice.txt').read_text().strip())
model, tok = load_base()
model, n_params = build_lora(model, a.lora)
print(f'Trainable parameters: {n_params:,}', flush=True)
drop = {'example': {EXAMPLE_ID}, 'fewshot': set(FEWSHOT_IDS), 'fewshot3': set(FEWSHOT_IDS) | set(FEWSHOT3_EXTRA_IDS), 'fewshot3r': set(FEWSHOT_IDS) | set(FEWSHOT3_EXTRA_IDS), 'plain': set(FEWSHOT_IDS) | set(FEWSHOT3_EXTRA_IDS)}.get(prompt, set() if not prompt.startswith('atomic_') else set(FEWSHOT_IDS) | set(FEWSHOT3_EXTRA_IDS))  # prompt examples are not also training rows
rows = [r for r in read_rows(ROOT / 'data' / 'train.csv') if r['id'] not in drop]
rows = rows + [r for r in rows if shape_of(r['expression']) == 'N * N - N'] * (a.nnn_repeat - 1)
val = read_rows(ROOT / 'data' / 'validation.csv')
ds = Dataset.from_list([{'prompt': build(prompt, r['expression']), 'answer': int(r['answer']), 'shape': shape_of(r['expression']),
                         'expr': r['expression'], 'qid': r['id']} for r in rows])
total = a.group * a.prompts_per_step
assert total % a.micro == 0
ACC = total // a.micro
stats_by_shape = {}


def reward(completions, answer, shape, **kw):
    r = arithmetic_reward(completions, answer)
    for x, s in zip(r, shape):
        d = stats_by_shape.setdefault(s, [0, 0]); d[0] += 1; d[1] += int(x == 1.0)
    return r


class Cb(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 10 == 0:
            with open(OUT / 'shape_acc.jsonl', 'a') as f:
                f.write(json.dumps({'step': state.global_step, 'acc': {k: v[1] / v[0] for k, v in stats_by_shape.items()}}) + '\n')
            stats_by_shape.clear()
        if state.global_step % a.eval_every == 0 and state.global_step < state.max_steps:
            self.evaluate(state.global_step)
            trainer.save_model(str(OUT / 'ckpt' / f'step{state.global_step}'))

    def evaluate(self, step):
        res = score(val, generate(trainer.model, tok, [r['expression'] for r in val], prompt, 128, batch=150))
        with open(OUT / 'val_curve.jsonl', 'a') as f:
            f.write(json.dumps({'step': step, 'by': res['by']}) + '\n')
        show(res, f'val @ step {step}')


cfg = GRPOConfig(
    output_dir=str(OUT), max_steps=a.steps, per_device_train_batch_size=a.micro, gradient_accumulation_steps=ACC,
    num_generations=a.group, max_prompt_length=768, max_completion_length=a.max_new, learning_rate=a.lr,
    warmup_steps=min(10, a.steps // 10), lr_scheduler_type='linear', temperature=a.temperature, top_p=1.0, top_k=None,
    beta=a.beta, loss_type='grpo', num_iterations=1, bf16=True, gradient_checkpointing=False, use_vllm=False,
    logging_steps=5, save_strategy='no', report_to='none', remove_unused_columns=False, seed=a.seed)
fade_log = {'calls': 0, 'k': {}}


def shots_for(step, qid):
    """E1 schedule. f rises 0 -> 1 over fade_steps; P(8) = max(0, 1-2f), P(2) = 1-|2f-1|, P(0) = max(0, 2f-1).
    Deterministic per (step, question), so all completions in one group share the same prompt."""
    f = min(1.0, step / a.fade_steps)
    u = random.Random(f'{a.seed}-{step}-{qid}').random()
    p8, p2 = max(0.0, 1 - 2 * f), 1 - abs(2 * f - 1)
    return 8 if u < p8 else 2 if u < p8 + p2 else 0


class FadeTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        if a.fade_steps:
            from prompts import build_shots
            step = self.state.global_step
            for x in inputs:
                k = shots_for(step, x['qid'])
                x['prompt'] = build_shots(k, x['expr'])
                fade_log['k'][k] = fade_log['k'].get(k, 0) + 1
            fade_log['calls'] += 1
            if step % 10 == 0:
                with open(OUT / 'fade_k.jsonl', 'a') as f:
                    f.write(json.dumps({'step': step, 'k_counts': fade_log['k']}) + '\n')
                fade_log['k'] = {}
        return super()._generate_and_score_completions(inputs)


trainer = FadeTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=reward, train_dataset=ds, callbacks=[Cb()])
meta = dict(vars(a), prompt=prompt, trainable_parameters=n_params, group=a.group, total_completions_per_step=total,
            grad_accum=ACC, train_rows=len(rows), versions=versions(),
            md5=dict({f: md5(Path(__file__).resolve().parent / f) for f in ('train_grpo.py', 'common.py', 'prompts.py', 'reward.py')},
                     **{f: md5(ROOT / f) for f in ('data/train.csv', 'data/validation.csv')}))
json.dump(meta, open(OUT / 'meta.json', 'w'), indent=1)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
trainer.train()
assert not a.fade_steps or fade_log['calls'] > 0, 'fade hook never ran'
trainer.save_model(str(OUT / 'adapter')); tok.save_pretrained(str(OUT / 'adapter'))
Cb().evaluate(a.steps)
json.dump(trainer.state.log_history, open(OUT / 'history.json', 'w'), indent=1)
json.dump(dict(meta, seconds=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, steps=a.steps),
          open(OUT / 'stats.json', 'w'), indent=1)  # written last: the finished marker
print('DONE', a.name, flush=True)
