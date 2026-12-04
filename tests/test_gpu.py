"""GPU-side tests (skipped without torch/CUDA). Verify assumptions about the installed TRL/PEFT, the parameter
counts PEFT actually creates, and generation determinism."""
import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    HAVE_GPU = torch.cuda.is_available()
except ImportError:
    HAVE_GPU = False

from arith_rl import config as C  # noqa: E402


@unittest.skipUnless(HAVE_GPU, 'needs CUDA')
class TestStack(unittest.TestCase):
    def test_trl_config_fields(self):
        from trl import GRPOConfig, GRPOTrainer
        fields = set(inspect.signature(GRPOConfig).parameters)
        for k in ('loss_type', 'scale_rewards', 'epsilon', 'epsilon_high', 'mask_truncated_completions',
                  'num_iterations', 'beta', 'num_generations', 'top_k', 'max_prompt_length'):
            self.assertIn(k, fields, k)
        self.assertIn('optimizers', inspect.signature(GRPOTrainer.__init__).parameters)
        self.assertTrue(hasattr(GRPOTrainer, '_generate_and_score_completions'))
        self.assertTrue(hasattr(GRPOTrainer, '_compute_loss'))

    def test_grpo_args_build(self):
        from arith_rl.train import grpo_args
        cfg = C.load(ROOT / 'configs/experiments/d1_repro.json')
        a = grpo_args(cfg, '/tmp/x')
        self.assertEqual((a.num_generations, a.gradient_accumulation_steps, a.learning_rate, a.beta, a.loss_type),
                         (16, 8, 8e-05, 0.0, 'grpo'))

    def test_peft_counts_match_prediction(self):
        from arith_rl import generation as G, lora as L
        base = C.resolve({'name': 'x'})['lora']
        variants = [base, dict(base, targets=['q_proj', 'v_proj'], rank=8, rank_pattern={}),
                    dict(base, use_rslora=True), dict(base, use_dora=True, rank_pattern={}, rank=1),
                    dict(base, layers=list(range(12, 24)), rank=4)]
        for v in variants:
            model, _ = G.load_base()
            _, n = L.build(model, v)   # raises if PEFT's count differs from the prediction or exceeds the cap
            self.assertEqual(n, L.predicted_params(v))
            del model; torch.cuda.empty_cache()

    def test_greedy_is_deterministic_across_batch_sizes(self):
        from arith_rl import generation as G
        from arith_rl.data import read_rows
        model, tok = G.load_base()
        ex = [r['expression'] for r in read_rows(ROOT / 'data/validation.csv')[:24]]
        a = [x['text'] for x in G.generate(model, tok, ex, 'fewshot3', 64, batch=24)]
        b = [x['text'] for x in G.generate(model, tok, ex, 'fewshot3', 64, batch=1)]
        diff = sum(x != y for x, y in zip(a, b))
        print(f'\nbatch 24 vs 1: {diff}/24 completions differ (reported, not asserted)')


if __name__ == '__main__':
    unittest.main()
