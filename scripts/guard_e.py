"""Refuse to start Run 1 unless it finishes with >= 20 min of Slurm time to spare. Uses the smoke run's measured speed."""
import json, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results'
steps, smoke_steps = int(sys.argv[1]), int(sys.argv[2])
stats = sys.argv[3] if len(sys.argv) > 3 else 'smoke_ours_stats.json'
sec = json.load(open(R / stats))['seconds']
per_step = sec / smoke_steps  # includes start-up and final eval, so conservative
left = subprocess.run("squeue -h -j $SLURM_JOB_ID -o %L", shell=True, capture_output=True, text=True).stdout.strip()
parts = [int(x) for x in left.replace('-', ':').split(':')]
while len(parts) < 3: parts.insert(0, 0)
if len(parts) == 4: parts = [parts[0] * 24 + parts[1]] + parts[2:]
left_s = parts[0] * 3600 + parts[1] * 60 + parts[2]
est = steps * per_step * 1.1 + 300  # 10% slack + eval and prediction
print(f'smoke {per_step:.1f} s/step; estimate {est/60:.0f} min for {steps} steps; slurm time left {left_s/60:.0f} min')
if left_s - est < 20 * 60:
    print('GUARD STOP: margin below 20 minutes'); sys.exit(4)
print('GUARD OK')
