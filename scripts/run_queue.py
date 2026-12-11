"""Sequential job runner for one GPU. Usage: python scripts/run_queue.py [--wait] QUEUE.json [QUEUE2.json ...]
Several queues run in the given order under one lock (chain work this way; never with scripts that watch PIDs:
a finished child that its parent has not reaped still looks alive). --wait blocks until the lock is free.
QUEUE.json: {"jobs": [{"id": "...", "cmd": ["python", "-m", "arith_rl", ...], "done": "path/that/marks/done"}, ...],
             "stop_on_error": true}
- kills a job that runs longer than `timeout_minutes` (default 3 x needs_minutes) so a hang cannot idle the GPU,
- skips jobs whose `requires` file is missing (e.g. an eval whose training did not run),
- holds an exclusive lock (only one runner per machine), skips jobs whose `done` file exists,
- logs start/end/exit to logs/queue.log, each job's output to logs/<id>.log; "{RELEASE}" in commands = $RELEASE.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get('PROJECT_HOME', Path.home() / 'project2'))
LOGS = HOME / 'logs'


def note(msg):
    LOGS.mkdir(exist_ok=True)
    with open(LOGS / 'queue.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()) + 'Z ' + msg + '\n')


def minutes_left():
    """Minutes left in this Slurm allocation (None outside Slurm)."""
    jid = os.environ.get('SLURM_JOB_ID')
    if not jid:
        return None
    out = subprocess.run(['squeue', '-h', '-j', jid, '-o', '%L'], capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    days, _, rest = out.rpartition('-')
    parts = [int(x) for x in rest.split(':')]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(days) if days else 0) * 1440 + parts[0] * 60 + parts[1]


def main(paths, wait=False):
    lock = open(HOME / os.environ.get('RUNNER_LOCK', '.runner.lock'), 'w')  # one runner per GPU: set RUNNER_LOCK per GPU
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except OSError:
        print('another runner is active; not starting'); sys.exit(2)
    for path in paths:
        run_one(path)


def run_one(path):
    q = json.loads(Path(path).read_text())
    note(f'runner start {Path(path).name} ({len(q["jobs"])} jobs)')
    for job in q['jobs']:
        done = job.get('done')
        if done and (HOME / done).exists():
            note(f'skip {job["id"]} (done)'); continue
        reqs = job.get('requires') or []
        missing = [r for r in ([reqs] if isinstance(reqs, str) else reqs) if not (HOME / r).exists()]
        if missing:
            note(f'skip {job["id"]} (missing {missing[0]})'); continue
        need = job.get('needs_minutes')
        left = minutes_left()
        if need and left is not None and left < need + 10:
            note(f'skip {job["id"]} (needs {need} min, {left} left)'); continue
        cmd = [c.replace('{RELEASE}', os.environ['RELEASE']) for c in job['cmd']]
        note(f'start {job["id"]}')
        limit = job.get('timeout_minutes') or (3 * need if need else None)
        with open(LOGS / f'{job["id"]}.log', 'w') as out:
            try:
                rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=job.get('cwd', HOME),
                                    timeout=limit * 60 if limit else None).returncode
            except subprocess.TimeoutExpired:  # subprocess.run kills the job; a hung job must never idle the GPU
                note(f'TIMEOUT {job["id"]} after {limit} min (killed)'); rc = 124
        note(f'end {job["id"]} exit {rc}')
        if rc and q.get('stop_on_error', True):
            note(f'STOPPED at {job["id"]}'); sys.exit(rc)
    note(f'runner done {Path(path).name}')


if __name__ == '__main__':
    args = sys.argv[1:]
    wait = '--wait' in args
    main([a for a in args if a != '--wait'], wait)
