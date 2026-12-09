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

# helper3 (2026-12-09, from the fact probe): D1 gets every a * d right (570/570) but 1% of the one-line a * d0 products wrong,
# always a missed carry into the thousands (58 * 70 = 3960). helper3 = fewshot3 with one helper line "a * d = p" before each
# tens product of the three N * N - N examples; the tens line itself is kept, so no new operation type is introduced.
HELPER_NNN = {
    '76 * 92 - 36': '76 * 9 = 684\n76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956',
    '43 * 73 - 39': '43 * 7 = 301\n43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100',
    '26 * 86 - 32': '26 * 8 = 208\n26 * 80 = 2080\n26 * 6 = 156\n2080 + 156 = 2236\n2236 - 32 = 2204\nFINAL: 2204',
}

SAFE_NNN = ('76 * 92 - 36', '43 * 73 - 39', '59 * 63 - 54')  # the N * N - N examples of safe3 (cover3's questions)

# Hundreds-borrow coverage and place-split subtraction (2026-12-05, from the error anatomy: D1's final-subtraction errors
# are hundreds-digit borrow decisions, and none of its N * N - N examples borrows into the hundreds).
# cover3: fewshot3 with 26 * 86 - 32 replaced by train_0142 59 * 63 - 54 (3717 - 54 borrows into the hundreds); same format.
# psub3:  cover3's examples with the final subtraction X - c written on the last two digits, the hundreds decided explicitly:
#         "92 - 36 = 56 / 6900 + 56 = 6956" and, with a borrow, "117 - 54 = 63 / 3600 + 63 = 3663".
COVER_EXTRA = [
    ('43 * 73 - 39', '43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n3139 - 39 = 3100\nFINAL: 3100'),
    ('59 * 63 - 54', '59 * 60 = 3540\n59 * 3 = 177\n3540 + 177 = 3717\n3717 - 54 = 3663\nFINAL: 3663'),
]
PSUB_NNN = {
    '76 * 92 - 36': '76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n92 - 36 = 56\n6900 + 56 = 6956\nFINAL: 6956',
    '43 * 73 - 39': '43 * 70 = 3010\n43 * 3 = 129\n3010 + 129 = 3139\n39 - 39 = 0\n3100 + 0 = 3100\nFINAL: 3100',
    '59 * 63 - 54': '59 * 60 = 3540\n59 * 3 = 177\n3540 + 177 = 3717\n117 - 54 = 63\n3600 + 63 = 3663\nFINAL: 3663',
}

# sdiff3 (from the 9,504-sample anatomy: errors come from comparing two nearly equal 2-digit numbers before the hundreds digit is
# written). Always subtract on the last two digits first, keeping the sign; the hundreds then follow from a sign already written.
# Identical to psub3 except the borrow case: "17 - 54 = -37 / 100 - 37 = 63 / 3600 + 63 = 3663".
SDIFF_NNN = dict(PSUB_NNN)
SDIFF_NNN['59 * 63 - 54'] = ('59 * 60 = 3540\n59 * 3 = 177\n3540 + 177 = 3717\n17 - 54 = -37\n100 - 37 = 63\n3600 + 63 = 3663\n'
                             'FINAL: 3663')

def cover_shots(style=None):
    """cover3 examples; style 'psub' or 'sdiff' rewrites the three N * N - N workings (True means 'psub')."""
    shots = FEWSHOT + COVER_EXTRA
    table = {True: PSUB_NNN, 'psub': PSUB_NNN, 'sdiff': SDIFF_NNN}.get(style)
    return [(e, table.get(e, w)) for e, w in shots] if table else shots


def atomic_shots(style):
    nnn = dict(ATOMIC_NNN[style])
    return [(e, nnn.get(e, w)) for e, w in FEWSHOT + FEWSHOT3_EXTRA]


FEWSHOT_SYSTEM = ('Compute integer arithmetic with short working, one step per line, following the standard order of operations. '
                  'End with a separate line FINAL: followed by the integer answer.')

# Untrained prompt search, D1 format only (2026-12-05 night). A close-call borrow example: train_1311 68 * 73 - 66 = 4898
# (4964 - 66: last two digits 64 just below 66). fewshot3 already has a close-call no-borrow case (3139 - 39 = 3100).
NEAR_BORROW = ('68 * 73 - 66', '68 * 70 = 4760\n68 * 3 = 204\n4760 + 204 = 4964\n4964 - 66 = 4898\nFINAL: 4898')
SYSTEM_SUB = (FEWSHOT_SYSTEM + ' When subtracting a two-digit number, compare it with the last two digits first: if it is larger, '
              'the hundreds digit goes down by one.')
SEARCH = {  # name -> (shots, system)
    'ne3': (FEWSHOT + [FEWSHOT3_EXTRA[0], NEAR_BORROW], FEWSHOT_SYSTEM),          # 26*86-32 -> close-call borrow
    'more5': (FEWSHOT + FEWSHOT3_EXTRA + [COVER_EXTRA[1], NEAR_BORROW], FEWSHOT_SYSTEM),  # + hundreds borrow + close call
    'sysc': (FEWSHOT + FEWSHOT3_EXTRA, SYSTEM_SUB),                                # fewshot3 + the comparison rule stated
}



def build_shots(k, expression):
    """System prompt + the last k of the eight `fewshot3` examples (k=8 equals fewshot3; k=0 is the plain prompt)."""
    shots = (FEWSHOT + FEWSHOT3_EXTRA)[-k:] if k else []
    m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
    for e, w in shots:
        m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
    return m + [{'role': 'user', 'content': f'Calculate {expression}'}]


def build(name, expression):
    from . import manyshot
    ms = manyshot.parse(name)
    if ms:
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in manyshot.shots(*ms):
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name.startswith('atomic_'):  # same eight examples and order as fewshot3, atomic working for N * N - N
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in atomic_shots(name.split('_', 1)[1]):
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name in SEARCH:
        shots, system = SEARCH[name]
        m = [{'role': 'system', 'content': system}]
        for e, w in shots:
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name in ('cover3', 'psub3', 'sdiff3'):
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in cover_shots({'cover3': None, 'psub3': 'psub', 'sdiff3': 'sdiff'}[name]):
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name in ('safe3', 'col3'):  # cover3 questions, N * N - N worked with the 'safe' or 'col' procedure (manyshot.working)
        from .manyshot import working
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in FEWSHOT + COVER_EXTRA:
            if e in SAFE_NNN:
                lines = working(e, name[:-1])
                w = '\n'.join(lines + ['FINAL: ' + lines[-1].rsplit('= ', 1)[1]])
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': w}]
        return m + [{'role': 'user', 'content': f'Calculate {expression}'}]
    if name == 'helper3':
        m = [{'role': 'system', 'content': FEWSHOT_SYSTEM}]
        for e, w in FEWSHOT + FEWSHOT3_EXTRA:
            m += [{'role': 'user', 'content': f'Calculate {e}'}, {'role': 'assistant', 'content': HELPER_NNN.get(e, w)}]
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
                'atomic_mul', 'atomic_sub', 'atomic_both', 'cover3', 'psub3', 'sdiff3', 'ne3', 'more5', 'sysc',
                'many16', 'many32', 'many64', 'manysd16', 'manysd32', 'manysd64', 'helper3', 'safe3', 'col3')


def example_expressions(name):
    """Expressions shown as worked examples by a prompt (to be excluded from training data)."""
    if name in ('starter', 'instruct'):
        return set()
    from . import manyshot
    if manyshot.parse(name):
        return {e for e, _ in manyshot.shots(*manyshot.parse(name))}
    if name == 'example':
        return {'76 * 92 - 36'}
    if name == 'fewshot':
        return {e for e, _ in FEWSHOT}
    if name in ('cover3', 'psub3', 'sdiff3', 'safe3', 'col3'):
        return {e for e, _ in FEWSHOT + COVER_EXTRA}
    if name in SEARCH:
        return {e for e, _ in SEARCH[name][0]}
    return {e for e, _ in FEWSHOT + FEWSHOT3_EXTRA}  # fewshot3, fewshot3r, plain (faded from these), atomic_*, helper3
