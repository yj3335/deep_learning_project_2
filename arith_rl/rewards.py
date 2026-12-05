"""Reward functions for GRPO. `starter` is the provided reward, unchanged; `partial` adds step credit; the others are controls."""
import ast
import random
import re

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


PARTIAL_WEIGHT = 0.4  # wrong final answers earn 0.1 + up to 0.4; a correct answer always earns 1.0
_LINE = re.compile(r'^\s*(-?\d+)\s*([+\-*])\s*(-?\d+)\s*=\s*(-?\d+)\s*$')


def _value(node):
    if isinstance(node, ast.Constant):
        return node.value
    a, b = _value(node.left), _value(node.right)
    return a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b


def reference_plans(expression):
    """Plan-independent checkpoints of a training question, as alternative plans (sets of values).

    Every proper sub-expression's true value is a checkpoint. A product x * y of two 2-digit numbers can be worked by
    splitting either factor into tens and units, so it contributes one of two plans: {x*tens(y), x*units(y), x*y} or
    {y*tens(x), y*units(x), x*y}. Single-operation questions have no checkpoints (no partial credit).
    Computed only inside the training reward from the question itself; never used at inference.
    """
    root = ast.parse(expression, mode='eval').body
    plans = [set()]
    def walk(node, is_root):
        if not isinstance(node, ast.BinOp):
            return
        walk(node.left, False); walk(node.right, False)
        x, y = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Mult) and x >= 10 and y >= 10:
            alts = [{x * (y - y % 10), x * (y % 10)}, {y * (x - x % 10), y * (x % 10)}]
            if not is_root:
                alts = [a | {x * y} for a in alts]
            plans[:] = [p | a for p in plans for a in alts]
        elif not is_root:
            for p in plans:
                p.add(_value(node))
    walk(root, True)
    return [p for p in plans if p]


def step_credit(expression, text):
    """Largest fraction of one plan's checkpoints that appear as results of arithmetically correct lines."""
    plans = reference_plans(expression)
    if not plans:
        return 0.0
    got = set()
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            if c == (a + b if op == '+' else a - b if op == '-' else a * b):
                got.add(c)
    return max(len(p & got) / len(p) for p in plans)


def partial(completions, answer, expression=None, **kw):
    """Starter reward plus step credit for wrong answers: 1.0 right; 0.1 + 0.4 * step credit valid but wrong; 0.0 invalid.

    Gives GRPO a gradient in groups where every sample is wrong (the starter reward gives them all 0.1, so no signal),
    pointing it at the step that fails. Only exact true checkpoint values on correct lines earn credit.
    """
    out = []
    for t, a, e in zip(_texts(completions), answer, expression):
        p = parse_answer(t)
        if p == int(a):
            out.append(1.0)
        elif p == INVALID:
            out.append(0.0)
        else:
            out.append(0.1 + PARTIAL_WEIGHT * step_credit(e, t))
    return out


REWARDS = {'starter': arithmetic_reward, 'partial': partial, 'format_only': format_only, 'random': random_bernoulli}


def get(name):
    return REWARDS[name]
