"""Reward functions for GRPO. `starter` is the provided reward, unchanged; the others are controls."""
import random

from .starter_reward import INVALID, arithmetic_reward, parse_answer


def _texts(completions):
    return [c[0]['content'] if isinstance(c, list) else c for c in completions]


def format_only(completions, answer, **kw):
    """Control: 1.0 for any parseable FINAL line, 0.0 otherwise; correctness is ignored."""
    return [1.0 if parse_answer(t) != INVALID else 0.0 for t in _texts(completions)]


_rng = random.Random(0)


def seed_random_reward(seed):
    _rng.seed(seed)


def random_bernoulli(completions, answer, **kw):
    """Control (Shao et al. 2025): reward 1 with probability 0.5, independent of the output."""
    return [1.0 if _rng.random() < 0.5 else 0.0 for _ in completions]


REWARDS = {'starter': arithmetic_reward, 'format_only': format_only, 'random': random_bernoulli}


def get(name):
    return REWARDS[name]
