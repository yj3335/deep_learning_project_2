"""Run identity, manifests and the run registry."""
import json
import platform
import subprocess
import time
from pathlib import Path

from . import config as C
from .data import ROOT, verify_checksums


def git_commit(root=ROOT):
    """Commit of this code. Releases carry a COMMIT file; a git checkout is queried directly."""
    f = root / 'COMMIT'
    if f.exists():
        return f.read_text().strip()
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=True)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'arith_rl', 'configs'], cwd=root,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def results_root():
    """Results live outside releases so every release writes to the same place."""
    import os
    return Path(os.environ.get('ARITH_RESULTS', ROOT / 'results'))


def run_dir(cfg):
    return results_root() / C.run_id(cfg)


def write_manifest(cfg, extra=None):
    d = run_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    m = {'run_id': C.run_id(cfg), 'config': cfg, 'config_hash': C.config_hash(cfg), 'commit': git_commit(),
         'code_root': str(ROOT), 'data_md5': verify_checksums(), 'python': platform.python_version(),
         'started': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()) + 'Z'}
    m.update(extra or {})
    (d / 'manifest.json').write_text(json.dumps(m, indent=1))
    return d


def append_registry(entry):
    f = results_root() / 'registry.jsonl'
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, 'a') as fh:
        fh.write(json.dumps(entry) + '\n')
