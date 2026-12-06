"""Adaptive question sampling for GRPO (data reweighting; allowed by the contest).

Why: GRPO learns only from groups whose rewards differ. A question answered right with probability p yields such a group with
probability 1 - p^G - (1-p)^G, and the expected size of its advantage signal grows with the reward spread sqrt(p(1-p)). Late in
D1's training ~97% of groups were all-right. Drawing questions in proportion to p(1-p) (with a floor so solved questions are still
revisited) spends rollouts where the gradient is. DAPO's dynamic sampling and online difficulty filtering are the same idea.

PassTracker keeps a per-question estimate of p from the rewards GRPO already computes (no extra generation). AdaptiveRepeatSampler
reproduces TRL's RepeatSampler layout exactly (chunks of `batch_size` distinct questions; each chunk repeated `repeat_count` times;
each question repeated `mini_repeat_count` times in a row) but picks each chunk by weighted sampling without replacement.
"""
import math
import random


class PassTracker:
    """Exponential moving average of each question's correct rate; unseen questions start at `prior`."""

    def __init__(self, alpha=0.5, prior=0.5):
        self.alpha, self.prior, self.p, self.visits = alpha, prior, {}, {}

    def update(self, qid, rate):
        old = self.p.get(qid, self.prior)
        self.p[qid] = old + self.alpha * (rate - old) if qid in self.p else rate
        self.visits[qid] = self.visits.get(qid, 0) + 1

    def update_groups(self, qids, correct):
        """qids and correct (bools) are per completion; completions of one question are averaged."""
        acc = {}
        for q, c in zip(qids, correct):
            a = acc.setdefault(q, [0, 0]); a[0] += int(c); a[1] += 1
        for q, (k, n) in acc.items():
            self.update(q, k / n)

    def weight(self, qid, floor):
        p = self.p.get(qid, self.prior)
        return max(p * (1 - p), floor)


def weighted_sample_without_replacement(weights, k, rng):
    """Efraimidis-Spirakis: keep the k largest u^(1/w)."""
    keys = [(math.log(rng.random()) / w if w > 0 else -math.inf, i) for i, w in enumerate(weights)]
    keys.sort(reverse=True)
    return [i for _, i in keys[:k]]


class AdaptiveRepeatSampler:
    """Drop-in for TRL's RepeatSampler with weighted chunk selection. Weights are read lazily, chunk by chunk."""

    def __init__(self, base, qids, tracker, floor, seed=0):
        for a in ('mini_repeat_count', 'batch_size', 'repeat_count'):
            if not hasattr(base, a):
                raise TypeError(f'expected TRL RepeatSampler with {a}; got {type(base).__name__}')
        self.mini, self.batch, self.repeat = base.mini_repeat_count, base.batch_size, base.repeat_count
        self.length = len(base)
        self.qids, self.tracker, self.floor = list(qids), tracker, floor
        self.rng = random.Random(seed)
        if self.batch > len(self.qids):
            raise ValueError('batch larger than the dataset')

    def __len__(self):
        return self.length

    def __iter__(self):
        per_chunk = self.batch * self.repeat * self.mini
        for _ in range(self.length // per_chunk):
            w = [self.tracker.weight(q, self.floor) for q in self.qids]
            chunk = weighted_sample_without_replacement(w, self.batch, self.rng)
            for _ in range(self.repeat):
                for i in chunk:
                    for _ in range(self.mini):
                        yield i
