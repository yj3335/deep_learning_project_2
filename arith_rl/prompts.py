"""Fixed prompt templates (functions of the expression only: never of row id, difficulty or split).

All worked examples are training questions; `example_expressions(name)` lists them so data.py can drop
them from training. Copied from the legacy src/prompts.py; prompt names keep their meaning.
"""
from .starter_reward import messages as starter_messages

EXAMPLE_ID = 'train_0005'  # 76 * 92 - 36 = 6956

INSTRUCT = (
    'Calculate {e}. Use standard order of operations. Work step by step, one step per line. '
    'To multiply two two-digit numbers, split one of them into tens and ones. '
    'Keep it short. End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42')

EXAMPLE = (
    'Calculate {e}. Use standard order of operations. Show short working, one step per line, '
    'and split a two-digit multiplier into tens and ones. '
    'End with a separate line FINAL: followed by the integer answer.\n'
    'Example: 76 * 92 - 36\n'
    '76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956')


FEWSHOT_IDS = ('train_0003', 'train_0002', 'train_0007', 'train_0001', 'train_0018', 'train_0005')
FEWSHOT = [  # (expression, working) -- all are training questions; rows are excluded from training data
    ('69 + 92', '69 + 92 = 161\nFINAL: 161'),
    ('66 - 41', '66 - 41 = 25\nFINAL: 25'),
    ('47 * 4', '40 * 4 = 160\n7 * 4 = 28\n160 + 28 = 188\nFINAL: 188'),
    ('54 + 5 * 9', '5 * 9 = 45\n54 + 45 = 99\nFINAL: 99'),
    ('(86 - 79) * 3', '86 - 79 = 7\n7 * 3 = 21\nFINAL: 21'),
    ('76 * 92 - 36', '76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'),
]
# two extra decomposed N * N - N examples (training questions train_0033, train_0055)
FEWSHOT3_EXTRA_IDS = ('train_0033', 'train_0055')
FEWSHOT3_EXTRA = [
    ('43 * 73 - 39', '43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100'),
    ('26 * 86 - 32', '26 * 80 = 2080\n26 * 6 = 156\n2080 + 156 = 2236\n2236 - 32 = 2204\nFINAL: 2204'),
]
# Atomic-step variants of the three N * N - N examples (same questions; only the working changes).
# mul: a * (tens) written as a * digit, then * 10.  sub: final subtraction split by place value.  both: both.
ATOMIC_NNN = {
    'mul': [
        ('76 * 92 - 36', '76 * 9 = 684\n684 * 10 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'),
        ('43 * 73 - 39', '43 * 7 = 301\n301 * 10 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100'),
        ('26 * 86 - 32', '26 * 8 = 208\n208 * 10 = 2080\n26 * 6 = 156\n2080 + 156 = 2236\n2236 - 32 = 2204\nFINAL: 2204')],
    'sub': [
        ('76 * 92 - 36', '76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 30 = 6962\n6962 - 6 = 6956\nFINAL: 6956'),
        ('43 * 73 - 39', '43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 30 = 3109\n3109 - 9 = 3100\nFINAL: 3100'),
        ('26 * 86 - 32', '26 * 80 = 2080\n26 * 6 = 156\n2080 + 156 = 2236\n2236 - 30 = 2206\n2206 - 2 = 2204\nFINAL: 2204')],
    'both': [
        ('76 * 92 - 36', '76 * 9 = 684\n684 * 10 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 30 = 6962\n6962 - 6 = 6956\nFINAL: 6956'),
        ('43 * 73 - 39', '43 * 7 = 301\n301 * 10 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 30 = 3109\n3109 - 9 = 3100\nFINAL: 3100'),
        ('26 * 86 - 32', '26 * 8 = 208\n208 * 10 = 2080\n26 * 6 = 156\n2080 + 156 = 2236\n2236 - 30 = 2206\n2206 - 2 = 2204\nFINAL: 2204')],
}


def atomic_shots(style):
    nnn = dict(ATOMIC_NNN[style])
    return [(e, nnn.get(e, w)) for e, w in FEWSHOT + FEWSHOT3_EXTRA]


FEWSHOT_SYSTEM = ('Compute integer arithmetic with short working, one step per line, following the standard order of operations. '
                  'End with a separate line FINAL: followed by the integer answer.')


def build_shots(k, expression):
    """System prompt + the last k of the eight `fewshot3` examples (k=8 equals fewshot3; k=0 is the plain prompt)."""
    shots = (FEWSHOT + FEWSHOT3_EXTRA)[-k:] if k else []
    m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
    for e, w in shots:
        m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
    return m + [{'role': 'user', 'content': f'Calculate {expression}'}]


def build(name, expression):
    if name.startswith('atomic_'):  # same eight examples and order as fewshot3, atomic working for N * N - N
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in atomic_shots(name.split('_', 1)[1]):
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name == 'plain':  # fixed inference prompt for E1: instructions only, no worked examples
        return build_shots(0, expression)
    if name in ('fewshot', 'fewshot3', 'fewshot3r'):
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        shots = {'fewshot': FEWSHOT, 'fewshot3': FEWSHOT + FEWSHOT3_EXTRA,
                 'fewshot3r': FEWSHOT3_EXTRA + FEWSHOT[::-1]}[name]  # r: long examples first, short ones last
        for e, w in shots:
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name == 'starter':
        return starter_messages(expression)
    text = {'instruct': INSTRUCT, 'example': EXAMPLE}[name].format(e=expression)
    return [{'role': 'user', 'content': text}]


PROMPT_NAMES = ('starter', 'instruct', 'example', 'fewshot', 'fewshot3', 'fewshot3r', 'plain',
                'atomic_mul', 'atomic_sub', 'atomic_both')


def example_expressions(name):
    """Expressions shown as worked examples by a prompt (to be excluded from training data)."""
    if name in ('starter', 'instruct'):
        return set()
    if name == 'example':
        return {'76 * 92 - 36'}
    if name == 'fewshot':
        return {e for e, _ in FEWSHOT}
    return {e for e, _ in FEWSHOT + FEWSHOT3_EXTRA}  # fewshot3, fewshot3r, plain (faded from these), atomic_*
