"""Figures for the report, from measured results (training logs and benchmark comparisons)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent if (ROOT.parent / 'results').exists() else ROOT.parent / 'project2'  # inside or beside the repo
GREY, BLUE = '#9a9a9a', '#1f5fbf'

# Training reward: 25-step means. Final model from results/runs/gsft_safe_s42/history.json (in the repo);
# D1 from its run's history.json on the cluster (same computation).
h = [x for x in json.loads((REPO / 'results/runs/gsft_safe_s42/history.json').read_text()) if 'reward' in x]
safe = [(h[min(i + 4, len(h) - 1)]['step'], sum(x['reward'] for x in h[i:i + 5]) / len(h[i:i + 5])) for i in range(0, len(h), 5)]
d1 = [(25, .798), (50, .952), (75, .975), (100, .983), (125, .98), (150, .981), (175, .976), (200, .975), (225, .972),
      (250, .988), (275, .988), (300, .983), (325, .986), (350, .983), (375, .989), (400, .995), (425, .979), (450, .989)]
fig, ax = plt.subplots(figsize=(6.2, 2.4))
ax.plot(*zip(*d1), color=GREY, marker='o', ms=3, lw=1.6, label='D1: GRPO from the untrained model')
ax.plot(*zip(*safe), color=BLUE, marker='o', ms=3, lw=1.6, label='B: GRPO after the safe-procedure SFT')
ax.set(xlabel='GRPO step', ylabel='mean reward', ylim=(0.75, 1.005), xlim=(0, 460))
ax.grid(axis='y', alpha=.3); ax.legend(frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(ROOT / 'figures/reward.pdf')

# Paired gain over D1 seed 42 on the 10,000-question main set (points, 95% interval).
rows = [('B: safe procedure, seed 42 (submitted)', 2.08, 1.43, 2.73), ('Safe procedure, seed 43', .94, .27, 1.61),
        ('Safe procedure, seed 46', .88, .21, 1.55), ('D2: a * b - c repeated 5x', .87, .44, 1.30),
        ('Factorial screen, run 5', .79, .41, 1.17), ('Column procedure, SFT + GRPO', .61, .04, 1.18),
        ('SFT on D1 procedure + GRPO', .59, .14, 1.04), ('Hard-question GRPO, group 32', .53, -.02, 1.08),
        ('Safe procedure, seed 44', .06, -.63, .75), ('D1, seed 43', .01, -.38, .40)]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
for i, (name, g, lo, hi) in enumerate(rows):
    c = BLUE if i == 0 else GREY
    ax.plot([lo, hi], [i, i], color=c, lw=1.6); ax.plot(g, i, 'o', color=c, ms=5)
    ax.text(hi + .06, i, f'{g:+.2f}', va='center', fontsize=8, color='#444')
ax.axvline(0, color='#555', ls='--', lw=.8)
ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
ax.set(xlabel='gain over D1 seed 42 (9,119 correct), percentage points', xlim=(-1, 3.2))
ax.grid(axis='x', alpha=.3)
fig.tight_layout(); fig.savefig(ROOT / 'figures/bench_gain.pdf')
print('ok', len(safe))

# Submission A, S4 curve: values from S4's training log in notebooks/submissionA_final.ipynb (logged every 25 steps;
# step 0 = S3). The right panel is the log's val_acc: an overall estimate with a * b - c taken from the 150 pooled
# questions (weight 1/6) and the other five shapes from validation (all 1.00), not a score on the 300 validation questions.
steps = list(range(0, 301, 25))
val_nn = [.90, .92, .92, .92, .94, .94, .94, .96, .94, .96, .94, .92, .96]
hold_nn = [.94, .94, .95, .97, .96, .98, .97, .97, .95, .97, .98, .98, .97]
pooled = [(50 * v + 100 * h) / 150 for v, h in zip(val_nn, hold_nn)]
est = [p / 6 + 5 / 6 for p in pooled]
ORANGE = '#c0692b'
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
ax[0].plot(steps, pooled, color=BLUE, marker='o', ms=3, lw=1.6, label='pooled (150)')
ax[0].plot(steps, val_nn, color=GREY, marker='s', ms=3, lw=1, ls='--', label='validation (50)')
ax[0].plot(steps, hold_nn, color=ORANGE, marker='^', ms=3, lw=1, ls='--', label='holdout (100)')
ax[0].set(title='a * b - c accuracy', xlabel='GRPO step', ylim=(0.88, 1.0))
ax[0].legend(frameon=False, fontsize=7, loc='upper left')
ax[1].plot(steps, est, color=BLUE, marker='o', ms=3, lw=1.6)
ax[1].set(title='estimated overall accuracy', xlabel='GRPO step', ylim=(0.98, 1.0))
for a in ax:
    a.grid(alpha=.3)
    for s in (250, 300):
        a.axvline(s, color='#999', ls=':', lw=.8)
fig.tight_layout(); fig.savefig(ROOT / 'figures/a_s4_curve.pdf')
print('pooled', [round(p, 3) for p in pooled]); print('est', [round(e, 3) for e in est])
