"""CPU-only tests (stdlib unittest). Run: python3 -m unittest discover -s tests -v"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from arith_rl import config as C, data as D, lora as L, metrics as M, prompts as P, rewards  # noqa: E402
from arith_rl.starter_reward import INVALID, parse_answer  # noqa: E402


class TestParserAndRewards(unittest.TestCase):
    def test_parser_matches_starter_cases(self):
        self.assertEqual(parse_answer('Working: 5 + 2 = 7\nFINAL: 7'), 7)
        self.assertEqual(parse_answer('FINAL: -12'), -12)
        for t in ('7', 'FINAL: 7\nFINAL: 8', 'FINAL: 7.0', 'FINAL: 7\nextra', ''):
            self.assertEqual(parse_answer(t), INVALID)

    def test_starter_reward_unchanged(self):
        self.assertEqual(rewards.get('starter')(['FINAL: 7', 'FINAL: 8', '7'], [7, 7, 7]), [1.0, 0.1, 0.0])
        import hashlib
        md5 = hashlib.md5((ROOT / 'arith_rl' / 'starter_reward.py').read_bytes()).hexdigest()
        self.assertEqual(md5, '83f1005cce8edb976579cb107a5eeffd', 'vendored reward must stay identical to the provided file')

    def test_controls(self):
        self.assertEqual(rewards.get('format_only')(['FINAL: 8', 'x'], [7, 7]), [1.0, 0.0])
        rewards.seed_random_reward(0)
        r = rewards.get('random')(['a'] * 1000, [0] * 1000)
        self.assertTrue(400 < sum(r) < 600)


class TestPrompts(unittest.TestCase):
    def test_prompt_depends_only_on_expression(self):
        for name in P.PROMPT_NAMES:
            a, b = P.build(name, '12 * 34 - 5'), P.build(name, '12 * 34 - 5')
            self.assertEqual(a, b)
            self.assertIn('12 * 34 - 5', json.dumps(a))

    def test_no_eval_question_in_prompts(self):
        val = {r['expression'] for r in D.read_rows(ROOT / 'data/validation.csv')}
        test = {r['expression'] for r in D.read_rows(ROOT / 'data/test.csv')}
        train = {r['expression'] for r in D.read_rows(ROOT / 'data/train.csv')}
        for name in P.PROMPT_NAMES:
            ex = P.example_expressions(name)
            self.assertFalse(ex & (val | test), name)
            self.assertTrue(ex <= train, name)

    def test_example_working_is_correct(self):
        import re
        shots = P.FEWSHOT + P.FEWSHOT3_EXTRA + [x for v in P.ATOMIC_NNN.values() for x in v] + P.cover_shots() + P.cover_shots(True) + P.cover_shots('sdiff')
        for e, w in shots:
            self.assertEqual(parse_answer(w), eval(e, {'__builtins__': {}}), e)  # train examples only
            for line in w.splitlines()[:-1]:  # every working line is true arithmetic
                a, op, b, c = re.fullmatch(r'(\d+) ([-+*]) (\d+) = (-?\d+)', line).groups()
                self.assertEqual(eval(f'{a}{op}{b}'), int(c), line)

    def test_cover_prompts_differ_only_as_intended(self):
        f3, cov, ps = (P.build(n, '12 * 34 - 5') for n in ('fewshot3', 'cover3', 'psub3'))
        self.assertEqual(len(f3), len(cov)); self.assertEqual(len(cov), len(ps))
        diff_fc = [i for i, (x, y) in enumerate(zip(f3, cov)) if x != y]
        self.assertEqual(len(diff_fc), 2)  # one example swapped: its question and its working
        diff_cp = [i for i, (x, y) in enumerate(zip(cov, ps)) if x != y]
        self.assertEqual(len(diff_cp), 3)  # only the three N * N - N workings change
        sd = P.build('sdiff3', '12 * 34 - 5')
        self.assertEqual(len([i for i, (x, y) in enumerate(zip(ps, sd)) if x != y]), 1)  # only the borrow example differs
        rows = {r['expression']: r for r in D.read_rows(ROOT / 'data/train.csv')}
        self.assertEqual(int(rows['59 * 63 - 54']['answer']), 3663)


class TestData(unittest.TestCase):
    def test_checksums_and_splits(self):
        D.verify_checksums()
        self.assertTrue(D.check_splits())

    def test_training_rows_exclude_examples_and_repeat(self):
        cfg = C.load(ROOT / 'configs/experiments/d1_repro.json')
        rows = D.training_rows(cfg, P.example_expressions('fewshot3'))
        self.assertEqual(len(rows), 1792)
        ex = P.example_expressions('fewshot3')
        self.assertFalse(ex & {r['expression'] for r in rows})
        cfg2 = C.load(ROOT / 'configs/experiments/d1_repro.json', {'data': {'shape_repeat': {'N * N - N': 5}}})
        nnn = sum(D.shape_of(r['expression']) == 'N * N - N' for r in D.training_rows(cfg2, ex))
        self.assertEqual(nnn, 297 * 5)


class TestConfig(unittest.TestCase):
    def test_d1_defaults(self):
        cfg = C.load(ROOT / 'configs/experiments/d1_repro.json')
        g = cfg['grpo']
        self.assertEqual((g['group'], g['prompts_per_step'], g['steps'], g['lr'], g['beta']), (16, 8, 450, 8e-5, 0.0))
        self.assertEqual(L.check_budget(cfg['lora']), 964_608)

    def test_unknown_key_rejected(self):
        with self.assertRaises(KeyError):
            C.resolve({'name': 'x', 'grpo': {'lerning_rate': 1}})

    def test_hash_stable_and_sensitive(self):
        a = C.resolve({'name': 'x'}); b = C.resolve({'name': 'y', 'notes': 'z'})
        self.assertEqual(C.config_hash(a), C.config_hash(b))
        c = C.resolve({'name': 'x', 'grpo': {'lr': 1e-4}})
        self.assertNotEqual(C.config_hash(a), C.config_hash(c))

    def test_rules_enforced(self):
        with self.assertRaises(ValueError):
            C.resolve({'name': 'x', 'grpo': {'max_new': 256}})
        with self.assertRaises(ValueError):
            C.resolve({'name': 'x', 'lora': {'init': 'pissa'}})

    def test_inheritance(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'b.json').write_text(json.dumps({'name': 'b', 'grpo': {'lr': 1e-4}}))
            Path(d, 'c.json').write_text(json.dumps({'base': 'b.json', 'name': 'c', 'grpo': {'group': 32}}))
            cfg = C.load(Path(d, 'c.json'))
            self.assertEqual((cfg['name'], cfg['grpo']['lr'], cfg['grpo']['group']), ('c', 1e-4, 32))


class TestLoraBudget(unittest.TestCase):
    def test_known_counts(self):
        base = C.resolve({'name': 'x'})['lora']
        self.assertEqual(L.predicted_params(base), 964_608)
        qv8 = dict(base, targets=['q_proj', 'v_proj'], rank=8, rank_pattern={})
        self.assertEqual(L.predicted_params(qv8), 540_672)  # the starter's documented count

    def test_cap(self):
        big = dict(C.resolve({'name': 'x'})['lora'], rank=4, rank_pattern={})
        with self.assertRaises(ValueError):
            L.check_budget(big)


class TestMetrics(unittest.TestCase):
    def test_mcnemar(self):
        a = [True] * 13 + [False] * 2 + [True] * 285
        b = [False] * 13 + [True] * 2 + [True] * 285
        x, y, p = M.mcnemar_exact(a, b)
        self.assertEqual((x, y), (13, 2))
        self.assertAlmostEqual(p, 0.00739, places=4)

    def test_wilson(self):
        lo, hi = M.wilson(297, 300)
        self.assertAlmostEqual(lo, 0.971, places=3); self.assertAlmostEqual(hi, 0.997, places=3)


class TestFactorial(unittest.TestCase):
    def setUp(self):
        from arith_rl import factorial as F
        self.F = F
        self.design = json.loads((ROOT / 'configs' / 'queues' / 'ff5.json').read_text())['design']
        self.val = D.read_rows(ROOT / 'data' / 'validation.csv')

    def _evals(self, fn):
        """fn(levels, shape) -> sampled pass in [0, 1] for every question of that shape."""
        out = {}
        for run, lv in self.design.items():
            sp = {r['id']: fn(lv, D.shape_of(r['expression'])) for r in self.val}
            greedy = {'all': {'correct': 297, 'n': 300, 'acc': 0.99}}
            greedy.update({'shape:' + s: {'acc': 1.0} for s in D.SHAPES})
            out[run] = {'sampled_pass': sp, 'greedy': greedy, 'batch_flips': {'1': [], '32': []}}
        return out

    def test_design_is_the_stated_fraction(self):
        for lv in self.design.values():
            self.assertEqual(lv['D'], lv['A'] * lv['B'])
            self.assertEqual(lv['E'], lv['A'] * lv['C'])
        cols, _ = self.F.columns(self.design)
        self.F.check_orthogonal(cols)

    def test_effects_noise_and_shape_guard(self):
        def fn(lv, shape):
            bc = lv['B'] * lv['C']
            if shape == 'N * N - N':
                return 0.90 + 0.03 * lv['A'] + 0.02 * lv['E'] + 0.005 * bc
            if shape == 'N + N':
                return 0.98 - 0.015 * lv['E']   # E helps the target but costs N + N 3 points
            return 0.99
        rep = self.F.analyse(self.design, self._evals(fn), self.val)
        f = rep['factors']
        self.assertAlmostEqual(f['A']['effect'], 6.0, places=6)
        self.assertAlmostEqual(f['E']['effect'], 4.0, places=6)
        self.assertAlmostEqual(f['B']['effect'], 0.0, places=6)
        self.assertAlmostEqual(rep['noise_effects']['BC'], 1.0, places=6)
        self.assertAlmostEqual(rep['noise_scale'], math.sqrt(0.5), places=6)
        self.assertTrue(f['A']['active'])
        self.assertFalse(f['B']['active'])
        self.assertFalse(f['E']['active'], 'loses 3 points on N + N')
        self.assertEqual(rep['predicted_best'], {'A': 1, 'B': -1, 'C': -1, 'D': -1, 'E': -1})

    def test_incomplete_design_reports_runs_only(self):
        ev = self._evals(lambda lv, s: 0.9)
        del ev['8']
        rep = self.F.analyse(self.design, ev, self.val)
        self.assertEqual(rep['missing'], ['8'])
        self.assertNotIn('factors', rep)
        self.assertAlmostEqual(rep['runs']['1']['target'], 90.0, places=6)


class TestProbe(unittest.TestCase):
    """The generalisation probe: evaluation only, correct labels, one change per category."""
    def setUp(self):
        from arith_rl import probe as PR
        self.PR = PR
        self.rows = D.read_rows(ROOT / PR.PROBE_FILE)

    @staticmethod
    def _value(expr):
        import ast
        def ev(n):
            if isinstance(n, ast.Expression): return ev(n.body)
            if isinstance(n, ast.Constant) and type(n.value) is int: return n.value
            if isinstance(n, ast.BinOp):
                a, b = ev(n.left), ev(n.right)
                return {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(n.op)]
            raise ValueError(expr)
        return ev(ast.parse(expr, mode='eval'))

    @staticmethod
    def _in_distribution(expr, answer):
        """Same shape and operand ranges as the contest data, and a non-negative answer."""
        import re
        n = [int(x) for x in re.findall(r'\d+', expr)]
        two, one = (lambda x: 10 <= x <= 99), (lambda x: 2 <= x <= 9)
        rng = {'N + N': (two, two), 'N - N': (two, two), 'N * N': (two, one), 'N + N * N': (two, one, one),
               '(N - N) * N': (two, two, one), 'N * N - N': (two, two, two)}.get(D.shape_of(expr))
        return bool(rng) and all(f(x) for f, x in zip(rng, n)) and answer >= 0

    def test_file_is_the_committed_one(self):
        self.assertEqual(D.md5(ROOT / self.PR.PROBE_FILE), self.PR.PROBE_MD5)

    def test_counts_and_uniqueness(self):
        cats = {}
        for r in self.rows:
            cats[r['category']] = cats.get(r['category'], 0) + 1
        self.assertEqual(set(cats), set(self.PR.CATEGORIES))
        self.assertTrue(all(v == self.PR.PER_CATEGORY for v in cats.values()))
        self.assertEqual(len({r['id'] for r in self.rows}), len(self.rows))
        self.assertEqual(len({r['expression'] for r in self.rows}), len(self.rows))

    def test_no_overlap_with_contest_splits(self):
        contest = {r['expression'] for s in ('train', 'validation', 'test') for r in D.read_rows(ROOT / f'data/{s}.csv')}
        self.assertFalse(contest & {r['expression'] for r in self.rows})

    def test_labels_independently_correct(self):
        for r in self.rows:
            self.assertEqual(self._value(r['expression']), int(r['answer']), r['id'])

    def test_controls_in_distribution_and_others_not(self):
        for r in self.rows:
            ind = self._in_distribution(r['expression'], int(r['answer']))
            self.assertEqual(ind, r['family'] == 'control', r['id'])

    def test_never_trainable(self):
        with self.assertRaises(ValueError):
            C.load(ROOT / 'configs' / 'base.json', {'data': {'train_file': self.PR.PROBE_FILE}})

    def test_summarise(self):
        rows = [{'family': 'f', 'category': 'c', 'answer': '7'}, {'family': 'f', 'category': 'c', 'answer': '-3'}]
        by = self.PR.summarise(rows, ['FINAL: 7', 'FINAL: 3'], [5, 128], [True, False])
        self.assertEqual((by['all']['correct'], by['all']['truncated'], by['category:c']['max_tokens']), (1, 1, 128))


class TestAnatomy(unittest.TestCase):
    def setUp(self):
        from arith_rl import anatomy as A
        self.A = A

    def test_digit_conditions(self):
        A = self.A
        self.assertEqual(A.carries_add(3990, 228), 2)
        self.assertEqual(A.borrows_sub(3005, 67), (3, 3))
        self.assertEqual(A.borrows_sub(6992, 36), (1, 1))
        self.assertEqual(A.carries_mul_digit(57, 7), 2)
        self.assertEqual(A.wrong_place(2005, 3005), 3)
        self.assertEqual(A.wrong_place(4151, 4161), 1)
        self.assertEqual(A.classify_line(57, '*', 70)[0], 'mul_t')
        self.assertEqual(A.classify_line(7, '*', 4)[0], 'mul_d')
        self.assertEqual(A.classify_line(76, '*', 92)[0], 'mul_other')

    def test_negative_operands_terminate(self):
        """Regression: a line such as '5 - -3' once looped forever (session cancelled by the idle-GPU monitor, twice)."""
        A = self.A
        for a, op, b in [(5, '-', -3), (-5, '-', -10), (-53, '-', 7), (-37, '+', 100), (-4, '*', 7), (-12, '*', -30),
                         (0, '-', 0), (-1, '-', -1)]:
            kind, cond = A.classify_line(a, op, b)
            self.assertTrue(kind)
        self.assertEqual(A.classify_line(5, '-', -3), ('sub', 'signed operand'))
        with self.assertRaises(ValueError):
            A.borrows_sub(5, -3)
        self.assertIsNotNone(A.analyse_completion('5 - 3', '2', '5 - -3 = 8\n-1 - -2 = 1\nFINAL: 8'))

    def test_first_failure(self):
        f = lambda t, e='76 * 92 - 36', a='6956': self.A.analyse_completion(e, a, t)[0]
        right = '76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956'
        self.assertIsNone(f(right))
        self.assertEqual(f(right.replace('6992 - 36 = 6956', '6992 - 36 = 6966').replace('FINAL: 6956', 'FINAL: 6966')), 'arith:sub')
        self.assertEqual(f(right.replace('76 * 90 = 6840', '76 * 90 = 6640').replace('6840 + 152 = 6992', '6640 + 152 = 6792')
                           .replace('6992 - 36 = 6956', '6792 - 36 = 6756').replace('FINAL: 6956', 'FINAL: 6756')), 'arith:mul_t')
        self.assertEqual(f('76 * 90 = 6840\n76 * 2 = 152\n6480 + 152 = 6632\n6632 - 36 = 6596\nFINAL: 6596'), 'copy')
        self.assertEqual(f(right.replace('FINAL: 6956', 'FINAL: 6965')), 'final_copy')
        self.assertEqual(f('76 * 90 = 6840\n6840 - 36 = 6804\nFINAL: 6804'), 'plan')
        self.assertEqual(f('6956'), 'format')

    def test_examples_parse_clean(self):
        for e, w in P.FEWSHOT + P.FEWSHOT3_EXTRA + P.cover_shots() + P.cover_shots(True) + P.cover_shots('sdiff'):
            fail, lines = self.A.analyse_completion(e, str(eval(e)), w)
            self.assertIsNone(fail, e)
            self.assertTrue(lines and all(x['right'] for x in lines), e)

    def test_summary_counts(self):
        recs = [('q', '7 * 4', '28', '7 * 4 = 28\nFINAL: 28'), ('q', '7 * 4', '28', '7 * 4 = 29\nFINAL: 29')]
        s = self.A.summarise(recs)
        self.assertEqual((s['completions'], s['correct'], s['failures'], s['per_question']['q']), (2, 1, {'arith:mul_d': 1}, [1, 2]))


class TestPartialReward(unittest.TestCase):
    def test_reference_plans(self):
        self.assertEqual(rewards.reference_plans('57 * 74 - 67'), [{3990, 228, 4218}, {3700, 518, 4218}])
        self.assertEqual(rewards.reference_plans('36 + 7 * 8'), [{56}])
        self.assertEqual(rewards.reference_plans('(43 - 17) * 6'), [{26}])
        self.assertEqual(rewards.reference_plans('47 + 38'), [])
        self.assertEqual(rewards.reference_plans('17 * 6'), [])

    def test_ordering_and_bounds(self):
        t = '57 * 70 = 3990\n57 * 4 = 228\n3990 + 228 = 4218\n4218 - 67 = 4161\nFINAL: 4161'
        late = t
        early = t.replace('3990 + 228 = 4218', '3990 + 228 = 4228').replace('4218 - 67 = 4161', '4228 - 67 = 4161')
        r = rewards.get('partial')([late, early, 'FINAL: 4151', 'nothing'], [4151] * 4, expression=['57 * 74 - 67'] * 4)
        self.assertAlmostEqual(r[0], 0.5); self.assertAlmostEqual(r[1], 0.1 + 0.4 * 2 / 3); self.assertEqual(r[2:], [1.0, 0.0])
        self.assertTrue(1.0 > r[0] > r[1] > 0.1 > r[3])

    def test_no_credit_for_false_lines_or_single_ops(self):
        fake = '4000 + 200 = 4218\nFINAL: 4161'
        self.assertAlmostEqual(rewards.get('partial')([fake], [4151], expression=['57 * 74 - 67'])[0], 0.1)
        self.assertEqual(rewards.get('partial')(['FINAL: 84'], [85], expression=['47 + 38']), [0.1])

    def test_starter_unchanged_on_right_and_invalid(self):
        c, a, e = ['FINAL: 7', 'x', 'FINAL: 8'], [7, 7, 7], ['3 + 4'] * 3
        self.assertEqual(rewards.get('partial')(c, a, expression=e), rewards.get('starter')(c, a))


class TestAdaptiveSampling(unittest.TestCase):
    class FakeRepeat:  # TRL RepeatSampler attributes and length
        def __init__(self, n, mini, batch, repeat):
            self.mini_repeat_count, self.batch_size, self.repeat_count, self.n = mini, batch, repeat, n
        def __len__(self):
            return (self.n // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count

    def test_layout_matches_repeat_sampler(self):
        from arith_rl import sampling as S
        base = self.FakeRepeat(20, 4, 3, 2)
        smp = S.AdaptiveRepeatSampler(base, [f'q{i}' for i in range(20)], S.PassTracker(), 0.04, seed=1)
        idx = list(smp)
        self.assertEqual(len(idx), len(base))
        per_chunk = 3 * 2 * 4
        for c in range(0, len(idx), per_chunk):
            chunk = idx[c:c + per_chunk]
            first = chunk[:12]
            self.assertEqual(chunk[12:], first)                         # chunk repeated repeat_count times
            qs = [first[i] for i in range(0, 12, 4)]
            self.assertEqual(len(set(qs)), 3)                           # distinct questions within a chunk
            for i, q in enumerate(qs):
                self.assertEqual(first[4 * i:4 * i + 4], [q] * 4)       # each repeated mini_repeat_count times in a row

    def test_weights_follow_p_times_one_minus_p(self):
        from arith_rl import sampling as S
        t = S.PassTracker()
        qids = [f'q{i}' for i in range(10)]
        for q in qids[:9]:
            t.update(q, 1.0)                                            # solved
        t.update('q9', 0.5)                                             # maximal signal
        self.assertAlmostEqual(t.weight('q0', 0.04), 0.04)
        self.assertAlmostEqual(t.weight('q9', 0.04), 0.25)
        self.assertAlmostEqual(t.weight('new', 0.04), 0.25)             # unseen: prior 0.5
        smp = S.AdaptiveRepeatSampler(self.FakeRepeat(10, 1, 1, 1), qids, t, 0.04, seed=0)
        picks = [i for _ in range(200) for i in smp]
        share = picks.count(9) / len(picks)
        self.assertGreater(share, 0.25)                                 # 0.25 / (0.25 + 9 * 0.04) = 0.41 expected
        self.assertLess(share, 0.6)

    def test_tracker_groups_and_ema(self):
        from arith_rl import sampling as S
        t = S.PassTracker(alpha=0.5)
        t.update_groups(['a'] * 4 + ['b'] * 4, [True, True, False, False, True, True, True, True])
        self.assertEqual((t.p['a'], t.p['b']), (0.5, 1.0))
        t.update('a', 1.0)
        self.assertAlmostEqual(t.p['a'], 0.75)

    def test_rejects_non_repeat_sampler(self):
        from arith_rl import sampling as S
        with self.assertRaises(TypeError):
            S.AdaptiveRepeatSampler(object(), ['q'], S.PassTracker(), 0.04)

    def test_existing_run_ids_unchanged(self):
        known = {'configs/experiments/d1_repro.json': 'd1_repro-c0b352ff-s42', 'configs/experiments/ff5/ff5_r1.json': 'ff5_r1-cf53bbee-s42',
                 'configs/experiments/ff5/ff5_r8.json': 'ff5_r8-f57e1938-s42', 'configs/experiments/fp/sdiff3_s42.json': 'sdiff3-c13b5706-s42',
                 'configs/experiments/fp/cover3_s42.json': 'cover3-bf404d3d-s42'}
        for f, rid in known.items():
            self.assertEqual(C.run_id(C.load(ROOT / f)), rid, f)
        a = C.load(ROOT / 'configs/experiments/d1_repro.json', {'data': {'sampling': 'adaptive'}})
        self.assertNotEqual(C.run_id(a), 'd1_repro-c0b352ff-s42')
        with self.assertRaises(ValueError):
            C.load(ROOT / 'configs/base.json', {'data': {'sampling': 'weird'}})


class TestGateAndSearch(unittest.TestCase):
    def test_gate(self):
        from arith_rl import anatomy as A
        mk = lambda c, n, ne: {'correct': c, 'completions': n, 'near_equal': {'borrow': ne, 'no_borrow': [0, 0]}}
        base, bg = mk(400, 1000, [10, 50]), mk(900, 1000, [0, 0])
        self.assertTrue(A.gate(mk(430, 1000, [8, 50]), mk(895, 1000, [0, 0]), base, bg)['pass'])
        self.assertFalse(A.gate(mk(410, 1000, [8, 50]), bg, base, bg)['pass'])                 # gain < 2 points
        self.assertFalse(A.gate(mk(430, 1000, [8, 50]), mk(880, 1000, [0, 0]), base, bg)['pass'])  # greedy loss > 1 point
        self.assertFalse(A.gate(mk(430, 1000, [20, 50]), bg, base, bg)['pass'])                # close-call error worse

    def test_old_summary_recomputed_from_texts(self):
        import gzip
        from arith_rl import anatomy as A
        t = '68 * 70 = 4760\n68 * 3 = 204\n4760 + 204 = 4964\n4964 - 66 = 4998\nFINAL: 4998'
        recs = [('q', '68 * 73 - 66', '4898', t)]
        s = A.summarise(recs); s.pop('near_equal')
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 'x.json'; f.write_text(json.dumps(s))
            with gzip.open(f.with_suffix('.texts.jsonl.gz'), 'wt') as g:
                g.write(json.dumps({'id': 'q', 'expression': '68 * 73 - 66', 'answer': '4898', 'text': t}) + '\n')
            self.assertEqual(A.load_summary(f)['near_equal']['borrow'], [1, 1])

    def test_near_equal_counted(self):
        from arith_rl import anatomy as A
        t = '68 * 70 = 4760\n68 * 3 = 204\n4760 + 204 = 4964\n4964 - 66 = 4998\nFINAL: 4998'
        s = A.summarise([('q', '68 * 73 - 66', '4898', t)])
        self.assertEqual(s['near_equal']['borrow'], [1, 1])

    def test_search_prompts(self):
        import re
        for name in ('ne3', 'more5', 'sysc'):
            shots, system = P.SEARCH[name]
            for e, w in shots:
                self.assertEqual(parse_answer(w), eval(e, {'__builtins__': {}}), e)
                for line in w.splitlines()[:-1]:
                    a, op, b, c = re.fullmatch(r'(\d+) ([-+*]) (\d+) = (-?\d+)', line).groups()
                    self.assertEqual(eval(f'{a}{op}{b}'), int(c), line)
            self.assertEqual(P.example_expressions(name), {e for e, _ in shots})
        rows = {r['expression']: r for r in D.read_rows(ROOT / 'data/train.csv')}
        self.assertEqual(int(rows['68 * 73 - 66']['answer']), 4898)


class TestManyShot(unittest.TestCase):
    def test_every_example_is_true_and_matches_provided_answer(self):
        import re
        from arith_rl import manyshot as MS
        train = {r['expression']: int(r['answer']) for r in D.read_rows(ROOT / 'data/train.csv')}
        for k in (16, 32, 64):
            for style in ('d1', 'sdiff'):
                sh = MS.shots(k, style)
                self.assertEqual(len(sh), k)
                self.assertEqual(len({e for e, _ in sh}), k)
                for e, w in sh:
                    self.assertIn(e, train)
                    self.assertEqual(parse_answer(w), train[e], e)
                    for line in w.splitlines()[:-1]:
                        a, op, b, c = re.fullmatch(r'(\d+) ([-+*]) (\d+) = (-?\d+)', line).groups()
                        self.assertEqual(eval(f'{a}{op}{b}'), int(c), line)

    def test_selection_deterministic_and_stratified(self):
        from arith_rl import manyshot as MS
        a = [e for e, _ in MS.shots(32, 'd1')]
        self.assertEqual(a, [e for e, _ in MS.shots(32, 'sdiff')])           # same questions, only the working differs
        nnn = [e for e in a if D.shape_of(e) == 'N * N - N']
        self.assertEqual(len(nnn), round(0.4 * 32))
        self.assertGreaterEqual(sum(MS.close_call(e) for e in nnn), len(nnn) // 2)
        self.assertEqual(P.example_expressions('many32'), set(a))
        self.assertTrue(set(e for e, _ in MS.shots(16, 'd1')))

    def test_sdiff_borrow_case(self):
        from arith_rl import manyshot as MS
        self.assertEqual(MS.working('31 * 91 - 22', 'sdiff')[-3:], ['21 - 22 = -1', '100 - 1 = 99', '2700 + 99 = 2799'])
        self.assertEqual(MS.working('76 * 92 - 36', 'sdiff')[-2:], ['92 - 36 = 56', '6900 + 56 = 6956'])
        self.assertEqual(MS.working('76 * 92 - 36', 'd1'), ['76 * 90 = 6840', '76 * 2 = 152', '6840 + 152 = 6992', '6992 - 36 = 6956'])
        self.assertEqual(MS.working('47 * 4'), ['40 * 4 = 160', '7 * 4 = 28', '160 + 28 = 188'])
        self.assertIsNone(MS.parse('fewshot3'))


class TestSFT(unittest.TestCase):
    def test_targets_match_provided_answers(self):
        from arith_rl.sft import target_text
        from arith_rl.data import read_rows
        rows = read_rows(ROOT / 'data' / 'train.csv')
        for style in ('d1', 'sdiff'):
            for r in rows:
                t = target_text(r['expression'], r['answer'], style)
                self.assertTrue(t.endswith(f"FINAL: {int(r['answer'])}"))
        with self.assertRaises(AssertionError):
            target_text('76 * 92 - 36', 6957, 'sdiff')

    def test_sft_section_keeps_run_ids_and_validates(self):
        a = C.load(ROOT / 'configs/experiments/d1_repro.json')
        self.assertEqual(C.run_id(a), 'd1_repro-c0b352ff-s42')
        b = C.load(ROOT / 'configs/experiments/d1_repro.json', {'sft': {'style': 'sdiff'}})
        self.assertNotEqual(C.run_id(b), C.run_id(a))
        with self.assertRaises(ValueError):
            C.load(ROOT / 'configs/base.json', {'sft': {'style': 'weird'}})

    def test_label_mask(self):
        from arith_rl import sft

        class Tok:
            eos_token = '<e>'
            def apply_chat_template(self, m, tokenize=False, add_generation_prompt=True):
                return 'P:' + m[-1]['content']
            def __call__(self, t, add_special_tokens=False):
                return {'input_ids': [ord(c) for c in t]}
        import arith_rl.generation as G
        ex, longest = sft.build_examples(Tok(), [{'expression': '47 * 4', 'answer': '188'}], 'plain', 'd1')
        ids, lab = ex[0]
        p_len = len(G.prompt_texts(Tok(), 'plain', ['47 * 4'])[0])
        self.assertEqual(lab[:p_len], [-100] * p_len)
        self.assertEqual(lab[p_len:], ids[p_len:])
        self.assertEqual(''.join(map(chr, ids[p_len:])), '40 * 4 = 160\n7 * 4 = 28\n160 + 28 = 188\nFINAL: 188<e>')


if __name__ == '__main__':
    unittest.main()


class TestHoldoutAndNewArms(unittest.TestCase):
    def test_holdout_is_stratified_fixed_and_unseen(self):
        h = D.holdout_rows('h300s0')
        self.assertEqual(len(h), 300)
        from collections import Counter
        self.assertEqual(set(Counter(D.shape_of(r['expression']) for r in h).values()), {50})
        self.assertEqual([r['id'] for r in h], [r['id'] for r in D.holdout_rows('h300s0')])
        shown = set().union(*(P.example_expressions(n) for n in P.PROMPT_NAMES))
        self.assertFalse({r['expression'] for r in h} & shown)
        self.assertEqual(len({r['id'] for r in h}), 300)

    def test_training_rows_drop_holdout(self):
        c = C.load(ROOT / 'configs/experiments/h300/d1_h300_s42.json')
        rows = D.training_rows(c, P.example_expressions(c['prompt']))
        full = D.training_rows(C.load(ROOT / 'configs/experiments/d1_repro.json'), P.example_expressions('fewshot3'))
        held = {r['id'] for r in D.holdout_rows('h300s0')}
        self.assertFalse({r['id'] for r in rows} & held)
        self.assertEqual(len(rows), len(full) - 300)
        self.assertEqual(D.eval_rows('holdout:h300s0'), D.holdout_rows('h300s0'))
        with self.assertRaises(ValueError):
            D.eval_rows('test')

    def test_new_keys_keep_run_ids(self):
        self.assertEqual(C.run_id(C.load(ROOT / 'configs/experiments/d1_repro.json')), 'd1_repro-c0b352ff-s42')
        for over in ({'data': {'holdout': 'h300s0'}}, {'grpo': {'entropy_coef': 0.001}},
                     {'lora': {'layer_rank': [{'layers': [0, 1], 'rank': {'up_proj': 1}}]}}):
            self.assertNotEqual(C.run_id(C.load(ROOT / 'configs/experiments/d1_repro.json', over)), 'd1_repro-c0b352ff-s42')
        for bad in ({'grpo': {'entropy_coef': -0.1}}, {'data': {'holdout': 'nope'}},
                    {'lora': {'layer_rank': [{'layers': [5, 30], 'rank': {'up_proj': 1}}]}},
                    {'lora': {'layer_rank': [{'layers': [0, 1], 'rank': {'lm_head': 1}}]}}):
            with self.assertRaises((ValueError, KeyError)):
                C.load(ROOT / 'configs/base.json', bad)

    def test_arm_parameter_counts(self):
        want = {'d1_h300_s42': 964608, 'ent_h300_s42': 964608, 'late_h300_s42': 964608, 'dora_h300_s42': 854016,
                'rand_h300_s42': 964608}
        for f, n in want.items():
            self.assertEqual(L.predicted_params(C.load(ROOT / f'configs/experiments/h300/{f}.json')['lora']), n, f)

    def test_layer_rank_resolution_and_keys(self):
        lc = C.load(ROOT / 'configs/experiments/h300/late_h300_s42.json')['lora']
        self.assertEqual((L.rank_of(lc, 'up_proj', 3), L.rank_of(lc, 'up_proj', 12), L.rank_of(lc, 'q_proj', 20)), (1, 3, 1))
        import re
        keys = L._layer_keys(lc)
        name = 'base_model.model.model.layers.12.mlp.up_proj'
        hits = [k for k in keys if re.match(rf'(.*\.)?({k})$', name)]  # PEFT's get_pattern_key rule
        self.assertEqual([keys[k] for k in hits], [3])
        self.assertFalse([k for k in keys if re.match(rf'(.*\.)?({k})$', 'base_model.model.model.layers.2.mlp.up_proj') and keys[k] == 3])
        self.assertFalse([k for k in keys if re.match(rf'(.*\.)?({k})$', 'base_model.model.model.layers.12.self_attn.q_proj')])


class TestZVP(unittest.TestCase):
    def test_config_guards(self):
        c = C.load(ROOT / 'configs/experiments/h300/zvp_h300_s42.json')
        self.assertEqual((c['grpo']['zvp_alpha'], L.predicted_params(c['lora'])), (0.1, 964608))
        for bad in ({'grpo': {'zvp_alpha': 0.1, 'beta': 0.01}}, {'grpo': {'zvp_alpha': 0.1, 'loss_type': 'bnpo'}},
                    {'grpo': {'zvp_alpha': 0.1, 'entropy_coef': 0.001}}, {'grpo': {'zvp_alpha': 2.0}}):
            with self.assertRaises(ValueError):
                C.load(ROOT / 'configs/base.json', bad)
        self.assertEqual(C.run_id(C.load(ROOT / 'configs/experiments/d1_repro.json')), 'd1_repro-c0b352ff-s42')

    @unittest.skipUnless(__import__('importlib').util.find_spec('torch'), 'needs torch')
    def test_zvp_advantages(self):
        import torch
        from arith_rl.train import zvp_advantages
        ent = torch.tensor([[0.0, 2.0, 1.0, 9.0], [0.5, 0.0, 1.5, 0.0], [1.0, 1.0, 1.0, 1.0]])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float32)
        adv = torch.tensor([0.0, 0.0, 0.7])
        sign = torch.tensor([1.0, -1.0, 0.0])
        a = zvp_advantages(adv, sign, ent, mask, 0.1)
        self.assertTrue(torch.allclose(a[0, :3], torch.tensor([0.0, 0.2, 0.1])))        # +alpha*H; masked token ignored
        self.assertTrue(torch.allclose(a[1], torch.tensor([-0.1, -0.15, 0.0, -0.15])))  # -alpha*(max H - H)
        self.assertTrue(torch.allclose(a[2], torch.full((4,), 0.7)))                    # ordinary group: GRPO advantage


class TestDiagnose(unittest.TestCase):
    def test_depths_sub(self):
        from arith_rl.diagnose import depths
        # 5230 - 1228: place 1 reads place 0 (0 vs 8 differ) -> 1; place 2 reads place 1 (3 vs 2) -> 1;
        # place 3 reads place 2 (2 vs 2 equal) then place 1 -> 2
        self.assertEqual(depths(5230, '-', 1228)[:4], [0, 1, 1, 2])

    def test_depths_add(self):
        from arith_rl.diagnose import depths
        # 451 + 548: column sums 9, 9, 9 -> place 3 has no deciding column below -> depth 3
        self.assertEqual(depths(451, '+', 548)[:4], [0, 1, 2, 3])

    def test_hazard_stops_at_first_wrong(self):
        from arith_rl.diagnose import hazard_records
        self.assertEqual(hazard_records(5230, '-', 1228, 5002), [(2, True)])
        self.assertEqual(hazard_records(5230, '-', 1228, 4002), [(2, False), (1, False), (1, False), (0, False)])
        self.assertEqual(hazard_records(5230, '-', 1228, 4012), [(2, False), (1, False), (1, True)])
        self.assertIsNone(hazard_records(12, '-', 30, 18))
        self.assertIsNone(hazard_records(12, '*', 3, 36))

    def test_mul_error(self):
        from arith_rl.diagnose import mul_error
        # 78 * 7 = 546; 556 is +1 at place 1, which receives carry 5 from 8*7 -> carried
        self.assertEqual(mul_error(78, 7, 556), (True, 1, True))
        # 78 * 70 = 5460; 6460 is +1 at place 3 (carry from 8*7 into place 2 then 7*7+5): carried
        self.assertEqual(mul_error(78, 70, 6460), (True, 3, True))
        # 21 * 3 = 63; 73: place 1 gets no carry (1*3 = 3)
        self.assertEqual(mul_error(21, 3, 73), (True, 1, False))
        self.assertEqual(mul_error(21, 3, 99)[0], False)
        self.assertIsNone(mul_error(23, 45, 1000))

    def test_scan_and_mde(self):
        import gzip, os, tempfile
        from arith_rl.diagnose import scan_texts, hazard_summary, mde
        d = tempfile.mkdtemp()
        p = os.path.join(d, 'x.texts.jsonl.gz')
        with gzip.open(p, 'wt') as f:
            f.write(json.dumps({'text': '78 * 7 = 556\n5230 - 1228 = 5002\nFINAL: 1'}) + '\n')
        haz, mul, seen = scan_texts([p])
        self.assertEqual(mul['pm1_carried'], 1)
        self.assertEqual(haz['sub']['2'], [1, 1])
        self.assertEqual(hazard_summary(haz['sub'])['ratio_ge2_vs_1'], None)
        m = mde([0.0, 1.0] * 50)
        self.assertAlmostEqual(m['sd_pts'], 50.25, places=1)


class TestFacts(unittest.TestCase):
    def test_questions_exclude_held_out(self):
        from arith_rl.facts import questions
        from arith_rl.data import ROOT, read_rows
        held = {r['expression'] for s in ('validation', 'test') for r in read_rows(ROOT / f'data/{s}.csv')}
        qs = questions()
        self.assertFalse({q[0] for q in qs} & held)
        self.assertTrue(1200 <= len(qs) <= 1440)
        self.assertTrue(all(eval(e) == v for e, v, _ in qs[:50]))

    def test_summarise(self):
        from arith_rl.facts import summarise
        qs = [('57 * 70', 3990, 'x10s'), ('57 * 7', 399, 'x1')]
        r = summarise(qs, ['57 * 70 = 4090\nFINAL: 4090', '50 * 7 = 350\n7 * 7 = 49\n350 + 49 = 399\nFINAL: 399'])
        self.assertEqual(r['by_kind']['x10s']['correct'], 0)
        self.assertEqual(r['by_kind']['x10s']['direct_lines'], 1)
        self.assertEqual(r['by_kind']['x1']['direct_lines'], 0)
        self.assertEqual(len(r['wrong']), 1)


class TestHelper3(unittest.TestCase):
    def test_helper3(self):
        from arith_rl import prompts as P
        from arith_rl.anatomy import LINE
        m = P.build('helper3', '57 * 79 - 22')
        base = P.build('fewshot3', '57 * 79 - 22')
        self.assertEqual(len(m), len(base))
        self.assertEqual(P.example_expressions('helper3'), P.example_expressions('fewshot3'))
        for e, w in P.HELPER_NNN.items():
            for raw in w.splitlines()[:-1]:
                g = LINE.match(raw)
                a, op, b, c = int(g.group(1)), g.group(2), int(g.group(3)), int(g.group(4))
                self.assertEqual(c, a + b if op == '+' else a - b if op == '-' else a * b, raw)
            self.assertEqual(int(w.split('FINAL: ')[1]), eval(e))
        diff = [(x['content'], y['content']) for x, y in zip(m, base) if x != y]
        self.assertEqual(len(diff), 3)


class TestSafeProcedure(unittest.TestCase):
    def test_safe_working_lines_are_correct_and_end_at_answer(self):
        from arith_rl.manyshot import working
        from arith_rl.anatomy import LINE
        from arith_rl.data import ROOT, read_rows, shape_of
        rows = [r for r in read_rows(ROOT / 'data/train.csv') if shape_of(r['expression']) == 'N * N - N']
        for r in rows:
            lines = working(r['expression'], 'safe')
            for raw in lines:
                g = LINE.match(raw)
                a, op, b, c = int(g.group(1)), g.group(2), int(g.group(3)), int(g.group(4))
                self.assertEqual(c, a + b if op == '+' else a - b if op == '-' else a * b, raw)
            self.assertEqual(int(lines[-1].rsplit('= ', 1)[1]), int(r['answer']), r['expression'])
            self.assertIn(' * ', lines[0])
            self.assertLess(int(lines[0].split(' * ')[1].split(' =')[0]), 10)  # helper product first

    def test_safe3_prompt(self):
        from arith_rl import prompts as P
        m = P.build('safe3', '57 * 79 - 22')
        nnn = [x['content'] for x in m if x['role'] == 'assistant' and '100 - ' in x['content']]
        self.assertEqual(len(nnn), 1)  # the borrow example 59 * 63 - 54
        self.assertIn('59 * 6 = 354\n59 * 60 = 3540', nnn[0])
        self.assertTrue(nnn[0].endswith('FINAL: 3663'))
        self.assertEqual(P.example_expressions('safe3'), P.example_expressions('sdiff3'))

    def test_safe_sft_targets_fit(self):
        from arith_rl.sft import target_text
        from arith_rl.data import ROOT, read_rows
        for r in read_rows(ROOT / 'data/train.csv'):
            t = target_text(r['expression'], r['answer'], 'safe')
            self.assertLess(len(t), 200)


class TestColumnProcedure(unittest.TestCase):
    """'col': safe products, then the final subtraction right to left, one column per line (no step needs a digit to its right)."""

    def test_col_sub_exhaustive(self):
        from arith_rl.manyshot import _col_sub
        from arith_rl.anatomy import LINE
        for x in range(100, 9802):
            for c in range(10, 100):
                lines = _col_sub(x, c)
                self.assertEqual(lines[-1], f'{x} - {c} = {x - c}')
                for raw in lines[:-1]:
                    a, _, b, r = LINE.match(raw).groups()
                    self.assertEqual(int(a) - int(b), int(r))
                    self.assertTrue(0 <= int(r) <= 9 and int(a) <= 19 and int(b) <= 10, raw)

    def test_col_examples(self):
        from arith_rl.manyshot import _col_sub
        self.assertEqual(_col_sub(4003, 22), ['3 - 2 = 1', '10 - 2 = 8', '10 - 1 = 9', '4 - 1 = 3', '4003 - 22 = 3981'])
        self.assertEqual(_col_sub(3717, 54), ['7 - 4 = 3', '11 - 5 = 6', '7 - 1 = 6', '3717 - 54 = 3663'])
        self.assertEqual(_col_sub(3139, 39), ['9 - 9 = 0', '3 - 3 = 0', '3139 - 39 = 3100'])
        self.assertEqual(_col_sub(100, 99), ['10 - 9 = 1', '10 - 10 = 0', '1 - 1 = 0', '100 - 99 = 1'])

    def test_col_targets_end_at_answer_and_fit(self):
        import re
        from arith_rl.sft import target_text
        from arith_rl.data import ROOT, read_rows
        # Qwen2 pre-tokenisation splits every digit; this estimate gives 62 for D1's longest target (measured: 63)
        pre = re.compile(r' ?[A-Za-z]+| ?[^\sA-Za-z0-9]+\n*|\d|\s+')
        longest = max(len(pre.findall(target_text(r['expression'], r['answer'], 'col')))
                      for r in read_rows(ROOT / 'data/train.csv'))
        self.assertLessEqual(longest, 118)

    def test_col3_prompt(self):
        m = P.build('col3', '57 * 79 - 22')
        nnn = [x['content'] for x in m if x['role'] == 'assistant' and '59 * 6 = 354' in x['content']]
        self.assertEqual(len(nnn), 1)
        self.assertIn('7 - 4 = 3\n11 - 5 = 6\n7 - 1 = 6\n3717 - 54 = 3663\nFINAL: 3663', nnn[0])
        self.assertEqual(P.example_expressions('col3'), P.example_expressions('safe3'))
        self.assertIn('col3', P.PROMPT_NAMES)


class TestMicroBatch(unittest.TestCase):
    def test_micro_batch_validation_and_hash(self):
        base = C.load(ROOT / 'configs/experiments/full/sftp_d1p_s42.json')
        self.assertEqual(C.run_id(base), 'sftp_d1p-29b7b78c-s42')  # unchanged by the new key at its default
        with self.assertRaises(ValueError):
            C.load(ROOT / 'configs/experiments/full/sftp_d1p_s42.json', {'sft': {'micro_batch': 5}})
        mb = C.load(ROOT / 'configs/experiments/full/sftp_d1p_s42.json', {'sft': {'micro_batch': 4}})
        self.assertNotEqual(C.run_id(mb), C.run_id(base))


class TestBench(unittest.TestCase):
    def test_questions_fixed_and_disjoint(self):
        from arith_rl import bench as B
        from arith_rl.data import ROOT, read_rows
        held = {r['expression'] for s in ('train', 'validation', 'test') for r in read_rows(ROOT / f'data/{s}.csv')}
        md5 = {'v1': '994350ad2ae90491d1d0b2e1219e0ab6', 'main': 'babdbd601e66a6e1e662a6567a87a9a2',
               'confirm': '58c7b6ee9545a7429fa5b3d5c2b3290b'}
        sets = {}
        for w, d in md5.items():
            qs = B.questions(which=w)
            self.assertEqual((len(qs), len({e for e, _ in qs}), B.digest(qs)), (10000, 10000, d))
            self.assertFalse(held & {e for e, _ in qs})
            sets[w] = {e for e, _ in qs}
        self.assertFalse(sets['main'] & sets['confirm'])
        for w in ('main', 'confirm'):  # contest-like: first factor <= second, as in all 450 contest N * N - N questions
            self.assertTrue(all(int(e.split(' * ')[0]) <= int(e.split(' * ')[1].split(' - ')[0]) for e in sets[w]))

    def test_shapes_set(self):
        from arith_rl import bench as B
        qs = B.questions(which='shapes')
        self.assertEqual((len(qs), len({e for e, _ in qs}), B.digest(qs)), (8270, 8270, 'dfc4111fe2f917299f6dfc39bdcc89f6'))
        self.assertFalse(B._held() & {e for e, _ in qs})
        sp = B.shape_spans(qs)
        self.assertEqual(list(sp), list(B.SHAPES))
        self.assertEqual({k: j - i for k, (i, j) in sp.items()}['N * N'], 270)
        for e, v in qs:  # exact labels; contest ordering (N + N: a <= b; N - N and (N - N) * N: a >= b)
            self.assertEqual(eval(e), v)
            a, b = (int(x) for x in e.replace('(', '').replace(')', '').split()[0:3:2])
            if ' + ' in e and '*' not in e:
                self.assertLessEqual(a, b)
            if e.startswith('(') or ('-' in e and '*' not in e):
                self.assertGreaterEqual(a, b)
        a = {'md5': 'x', 'ok': '1' * 8270, 'correct': 8270, 'spans': sp}
        b = dict(a, ok='0' + '1' * 8269, correct=8269)
        r = B.compare_shapes(a, b)
        self.assertEqual((r['N + N']['only_a'], r['N - N']['only_a'], r['all']['only_a']), (1, 0, 1))

    def test_summarise_and_compare(self):
        from arith_rl import bench as B
        qs = [('10 * 10 - 1', 99), ('11 * 11 - 21', 100), ('12 * 10 - 20', 100)]
        a = B.summarise(qs, ['FINAL: 99', 'FINAL: 100', 'FINAL: 7'], [5, 5, 5], [True, True, True])
        b = B.summarise(qs, ['FINAL: 99', 'FINAL: 1', 'FINAL: 100'], [5, 5, 5], [True, True, True])
        self.assertEqual((a['correct'], a['ok'], b['ok']), (2, '110', '101'))
        a['md5'] = b['md5'] = 'x'
        r = B.compare(a, b)
        self.assertEqual((r['only_a'], r['only_b'], r['diff_points'], r['mcnemar_p']), (1, 1, 0.0, 1.0))
        b['md5'] = 'y'
        with self.assertRaises(ValueError):
            B.compare(a, b)
