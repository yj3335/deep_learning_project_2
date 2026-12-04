"""Rule 1 (stated before results): among atomic_* prompts, pick the one with the highest untrained N*N-N sampled pass
if it beats fewshot3 by >= 0.03, loses <= 0.02 greedy accuracy on every other shape, and generates <= 110 tokens.
Writes results/f_choice.txt and exits 0, or exits 3 when none qualifies."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results'
d = json.load(open(R / 'diag5.json')); base = d['fewshot3']
others = ['N + N', 'N - N', 'N * N', 'N + N * N', '(N - N) * N']
ok = []
for name, v in d.items():
    if not name.startswith('atomic_'): continue
    gain = v['nnn_sampled_pass'] - base['nnn_sampled_pass']
    drops = {s: base['greedy']['shape:' + s]['acc'] - v['greedy']['shape:' + s]['acc'] for s in others}
    mx = max(v['max_tokens_greedy'], v['max_tokens_sampled'])
    passed = gain >= 0.03 and max(drops.values()) <= 0.02 and mx <= 110
    print(f"{name}: N*N-N sampled {v['nnn_sampled_pass']:.3f} (fewshot3 {base['nnn_sampled_pass']:.3f}, gain {gain:+.3f}); "
          f"worst other-shape drop {max(drops.values()):+.3f}; max tokens {mx}; {'PASS' if passed else 'fail'}")
    if passed: ok.append((v['nnn_sampled_pass'], name))
if not ok:
    print('GATE: no variant qualifies'); sys.exit(3)
choice = max(ok)[1]; (R / 'f_choice.txt').write_text(choice); print('GATE: chose', choice)
