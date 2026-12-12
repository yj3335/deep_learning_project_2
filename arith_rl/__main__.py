"""CLI.
  python -m arith_rl check   --config C          # validate config, predict trainable params, print run_id (CPU)
  python -m arith_rl train   --config C [--set grpo.lr=1e-4 ...]
  python -m arith_rl sft     --config C [--set ...]  # optional SFT warm start (config section sft); GRPO follows via lora.init_adapter
  python -m arith_rl eval    --run DIR | --base PROMPT  --out FILE [--memory-fraction 0.22]
  python -m arith_rl predict --run DIR --data data/test.csv --out FILE
  python -m arith_rl compare A.json B.json [--shape "N * N - N"]
  python -m arith_rl probe   --run DIR | --base PROMPT  --out FILE   # generalisation probe (evaluation only)
  python -m arith_rl anatomy --run DIR | --base PROMPT --data data/train.csv [--shape S] (--n 32 | --greedy) --out FILE
  python -m arith_rl factorial --queue configs/queues/ff5.json --evals results/eval --prefix ff5_r
"""
import argparse
import json

from . import config as C


def parse_sets(items):
    """--set a.b=value (value parsed as JSON when possible)."""
    out = {}
    for it in items or []:
        key, val = it.split('=', 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        d = out
        parts = key.split('.')
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = val
    return out


def run_prompt(run_dir):
    """Prompt a run was trained with: new runs have manifest.json, legacy runs (src/) have meta.json."""
    from pathlib import Path
    d = Path(run_dir)
    if (d / 'manifest.json').exists():
        return json.loads((d / 'manifest.json').read_text())['config']['prompt']
    return json.loads((d / 'meta.json').read_text())['prompt']


def main(argv=None):
    ap = argparse.ArgumentParser(prog='arith_rl')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('check', 'train', 'sft'):
        s = sub.add_parser(name); s.add_argument('--config', required=True); s.add_argument('--set', nargs='*')
    s = sub.add_parser('eval'); s.add_argument('--run'); s.add_argument('--base'); s.add_argument('--out', required=True)
    s.add_argument('--memory-fraction', type=float); s.add_argument('--no-determinism', action='store_true')
    s.add_argument('--split', default='validation')
    s = sub.add_parser('predict'); s.add_argument('--run'); s.add_argument('--prompt'); s.add_argument('--data', required=True)
    s.add_argument('--out', required=True); s.add_argument('--batch', type=int, default=128)
    s.add_argument('--memory-fraction', type=float)
    s = sub.add_parser('compare'); s.add_argument('a'); s.add_argument('b'); s.add_argument('--shape')
    s = sub.add_parser('probe'); s.add_argument('--run'); s.add_argument('--base'); s.add_argument('--out', required=True)
    s.add_argument('--memory-fraction', type=float)
    s = sub.add_parser('anatomy'); s.add_argument('--run'); s.add_argument('--base'); s.add_argument('--data', required=True)
    s.add_argument('--shape'); s.add_argument('--n', type=int, default=16); s.add_argument('--greedy', action='store_true')
    s.add_argument('--temperature', type=float, default=1.0); s.add_argument('--out', required=True)
    s = sub.add_parser('gate'); s.add_argument('--cand'); s.add_argument('--cand-greedy'); s.add_argument('--base')
    s.add_argument('--base-greedy'); s.add_argument('--out', required=True)
    s = sub.add_parser('factorial'); s.add_argument('--queue', required=True); s.add_argument('--evals', required=True)
    s.add_argument('--prefix', required=True); s.add_argument('--out')
    a = ap.parse_args(argv)

    if a.cmd == 'check':
        from . import lora as L
        cfg = C.load(a.config, parse_sets(a.set))
        print(json.dumps({'run_id': C.run_id(cfg), 'trainable_parameters': L.check_budget(cfg['lora']),
                          'config_hash': C.config_hash(cfg)}, indent=1))
    elif a.cmd == 'train':
        from . import train
        train.main(a.config, parse_sets(a.set))
    elif a.cmd == 'sft':
        from . import sft
        sft.main(a.config, parse_sets(a.set))
    elif a.cmd == 'eval':
        from . import evaluate as E
        if bool(a.run) == bool(a.base):
            ap.error('give exactly one of --run or --base')
        prompt = a.base or run_prompt(a.run)
        cfg_eval = C.SCHEMA['eval']
        r = E.run(a.run, prompt, cfg_eval, a.out, determinism=not a.no_determinism, memory_fraction=a.memory_fraction,
                  split=a.split)
        g = r['greedy']['all']
        print(f"greedy {g['correct']}/{g['n']}; batch flips {r.get('batch_flips')}; wrote {a.out}")
    elif a.cmd == 'predict':
        from . import predict
        predict.main(a.run, a.data, a.out, a.prompt or (run_prompt(a.run) if a.run else None), a.batch, a.memory_fraction)
    elif a.cmd == 'compare':
        from . import evaluate as E
        print(json.dumps(E.compare(a.a, a.b, a.shape), indent=1))
    elif a.cmd == 'probe':
        from . import probe as PR
        if bool(a.run) == bool(a.base):
            ap.error('give exactly one of --run or --base')
        r = PR.run(a.run, a.base or run_prompt(a.run), a.out, memory_fraction=a.memory_fraction)
        print(' '.join(f"{k.split(':')[-1]} {v['correct']}/{v['n']}" for k, v in r['by'].items() if not k.startswith('category')))
    elif a.cmd == 'anatomy':
        from . import anatomy as AN
        if bool(a.run) == bool(a.base):
            ap.error('give exactly one of --run or --base')
        r = AN.run(a.run, a.base or run_prompt(a.run), a.data, a.shape, a.n, a.out, a.temperature, a.greedy)
        print(r['correct'], r['completions'], json.dumps(r['failures']))
    elif a.cmd == 'gate':
        from pathlib import Path
        from . import anatomy as AN
        rd = AN.load_summary
        r = AN.gate(rd(a.cand), rd(a.cand_greedy), rd(a.base), rd(a.base_greedy))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1))
        if r['pass']:
            Path(a.out).with_suffix('.pass').write_text('pass\n')  # training jobs `require` this marker
        print('pass' if r['pass'] else 'fail', round(r['gain'], 1))
    elif a.cmd == 'factorial':
        from . import factorial as F
        rep = F.analyse(*F.load(a.queue, a.evals, a.prefix))
        if a.out:
            from pathlib import Path
            Path(a.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
