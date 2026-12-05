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


if __name__ == '__main__':
    unittest.main()
