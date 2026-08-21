#!/usr/bin/env python
"""jnn_rho_by_root.py -- the per-(member, dT) amplification table (Sanaa
order 2026-07-27): rho of the NN-AUGMENTED scheme at TRUTH states, one row
per sweep root (= one (member, dT) cell), alongside the bare and analytic
(r3anal) controls that the unit checks measure in the same invocation.

WHY: (a) never pooled -- the pooled rho mean hid the lambda-insensitivity for
two weeks; (b) acceptance ordering -- rho(truth) <= 1 per cell must PASS
BEFORE rolled states are even considered (a perfect closure's rolled states
ARE truth states); (c) the analytic scheme is stable at these dts by the
stability-region theory, so rho_r3anal is the per-cell control that the
accurate-and-stable target exists.

Runs one nn_amplification.py subprocess per root (IC-only: --dev-steps 0,
--freeze-sigma, --u1-informational per the 2026-07-27 ruling), parses the
JSON payload + stdout, appends one CSV row per cell. Chunkable for an SGE
array job via --chunk-id/--n-chunks. From training/ (flat sibling imports).

Usage:
  python ../diagnostics/jnn_rho_by_root.py --ckpt <best.pt> \
      --roots-from <training_runs/.../config.json> \
      --out-dir <dir> [--chunk-id K --n-chunks N] [--n-iter 40]
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--roots-from', required=True,
                    help='config.json whose "roots" list defines the cells')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--chunk-id', type=int, default=1)
    ap.add_argument('--n-chunks', type=int, default=1)
    ap.add_argument('--n-iter', type=int, default=40)
    ap.add_argument('--dev-steps', default='0',
                    help='comma dev-step list forwarded to nn_amplification '
                         '(goal-spec 2026-08-21: rho at w0 AND NN-rolled '
                         'states, e.g. "0,15,30"; was hardcoded 0)')
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    cfg = json.load(open(args.roots_from))
    roots = cfg.get('roots') or cfg.get('deep_roots')
    if not roots:
        raise SystemExit(f"{args.roots_from}: no 'roots'/'deep_roots' key "
                         f"(rollout-FT configs carry 'deep_roots'; a-priori "
                         f"configs carry 'roots')")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = Path(args.ckpt).resolve().parent.name

    for i, root in enumerate(sorted(roots)):
        if i % args.n_chunks != (args.chunk_id - 1):
            continue
        root = Path(root)
        member = root.parent.name
        man = json.loads((root / 'manifest.json').read_text())
        dT = float(man['Delta_T'])
        n = int(np.load(root / 'packed' / 'inputs.npy',
                        mmap_mode='r').shape[0])
        ic = n // 2
        # NB: nn_amplification appends '.json' to --out itself -- pass the
        # stem (the old code passed *.json and produced *.json.json)
        oj = out_dir / f'rho_{tag}_{member}_dT{dT:g}'
        cmd = [sys.executable, '-u', str(HERE / 'nn_amplification.py'),
               '--ckpt', str(args.ckpt), '--root-dir', str(root),
               '--ic-index', str(ic), '--Delta-T', f'{dT:g}',
               '--dev-steps', str(args.dev_steps),
               '--n-iter', str(args.n_iter),
               '--device', args.device, '--freeze-sigma',
               '--u1-informational', '--out', str(oj)]
        print(f'[cell] {member} dT={dT:g} ic={ic} (n={n}) '
              f'dev_steps={args.dev_steps}', flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        txt = r.stdout + r.stderr
        # controls from the unit-check lines; closure IC rho from U4 (the
        # power-iterated closure operator at the IC base state)
        g = lambda pat: (re.search(pat, txt) or [None, 'nan'])[1]
        row = {
            'member': member, 'dT': dT, 'ic': ic, 'ckpt': tag,
            'rho_bare': g(r'U1 bare operator: rho_power=([0-9.eE+-]+)'),
            'rho_vn_ref': g(r'vs\s+analytic vN=([0-9.eE+-]+)'),
            'rho_r3anal': g(r'U2 analytic-closure \(r3anal\) operator: '
                            r'rho=([0-9.eE+-]+)'),
            'rho_closure_ic': g(r'U4 seed x1 rho=([0-9.eE+-]+)'),
            'gates': ('PASS' if 'UNIT CHECKS PASSED' in txt
                      else ('FAIL' if 'UNIT CHECKS FAILED' in txt
                            else f'rc={r.returncode}')),
        }
        # per-dev-state rho, both arms, from the JSON payload (Route A(ii)
        # + B(ii)): columns rho_closure_dev<k> / rho_anal_dev<k>
        try:
            payload = json.loads(Path(str(oj) + '.json').read_text())
            for pr in payload.get('rows', []):
                st, kind = int(pr['step']), str(pr['kind'])
                if st == 0 and kind in ('truth',):
                    continue
                col = ('rho_anal_dev' if kind.startswith('anal')
                       else 'rho_closure_dev') + str(st)
                if kind == 'anal-ic':
                    col = 'rho_anal_ic'
                row[col] = f"{float(pr['rho']):.6f}"
        except (OSError, ValueError, KeyError) as e:
            row['payload_note'] = f'json-unreadable:{e}'
        cf = out_dir / f'rho_by_root_{tag}_chunk{args.chunk_id}.csv'
        new = not cf.exists()
        # stable header across cells (dev columns are payload-dependent):
        # derive the superset from --dev-steps so every row fits
        devs = [int(s) for s in str(args.dev_steps).split(',') if s.strip()]
        fields = (['member', 'dT', 'ic', 'ckpt', 'rho_bare', 'rho_vn_ref',
                   'rho_r3anal', 'rho_closure_ic', 'gates', 'rho_anal_ic']
                  + [f'rho_closure_dev{k}' for k in devs if k > 0]
                  + [f'rho_anal_dev{k}' for k in devs if k > 0]
                  + ['payload_note'])
        with open(cf, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            if new:
                w.writeheader()
            w.writerow(row)
        print(f'[cell] {member} dT={dT:g}: bare={row["rho_bare"]} '
              f'r3anal={row["rho_r3anal"]} closure={row["rho_closure_ic"]} '
              f'gates={row["gates"]}', flush=True)
    print('RHO-BY-ROOT-CHUNK-DONE', flush=True)


if __name__ == '__main__':
    main()
