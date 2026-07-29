#!/usr/bin/env python
"""ladder_check_v3e.py -- mechanical fit-to-proceed verdict for the EnsCon arm
(Sanaa chain order 2026-07-27: "team analyzes ... check? GP res fired").

PRE-REGISTERED BARS (fixed here BEFORE the v3e runs exist -- decision-hygiene
per the eval-suite rationale; do NOT tune after seeing results):
  L : val_loss(v3e champion) <= 1.02 * val_loss(v3r champion)
      (val_loss is the UNWEIGHTED standardized MSE selection scalar --
       evaluate() never includes the EnsCon term, so the two arms are
       directly comparable)
  R : per-member WAKE R2(v3e) >= WAKE R2(v3r) - 0.005, every member
      (from the two evals' metrics_by_member.csv, predfilter_ylp75 suite)
Verdict:
  GO        both bars met            -> exit 0 (ladder fires gpres on v3e)
  HOLD      any bar missed           -> exit 3 (ladder emails a FLAG; a
                                       session diagnoses bug-vs-design first
                                       -- NO auto-gpres on a regressed arm)
Usage: python ladder_check_v3e.py --geometry fpc \
           --new-run runs_piff/piff_fpc_cnn_v3e_ext1200 \
           --base-run runs_piff/piff_fpc_cnn_v3r_ext1200
Writes <new-run>/ladder_verdict.txt and prints the comparison table.
"""
import argparse
import csv
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GEOM = {'fpc': 'flow_past_cylinder', 'cape': 'flow_past_cape'}


def best_val(run_dir):
    fy = Path(run_dir) / 'final.yaml'
    if not fy.exists():
        sys.exit(f"HOLD: {fy} missing (run not finished?)")
    return float(yaml.safe_load(fy.read_text())['best_val_loss'])


def wake_r2(geometry, run_name):
    # ladder suite evals use ylp75+iso+lowk (ORDER H3 2026-07-28); older
    # chains accepted as fallback for pre-H3 / pre-A2 artifacts
    base = HERE / 'results' / GEOM[geometry] / run_name
    p = base / 'evaluation_predfilter_ylp75+iso+lowk' / 'metrics_by_member.csv'
    if not p.exists():
        p = base / 'evaluation_predfilter_ylp75+iso' / 'metrics_by_member.csv'
    if not p.exists():
        p = base / 'evaluation_predfilter_ylp75' / 'metrics_by_member.csv'
    if not p.exists():
        sys.exit(f"HOLD: eval artifact {p} missing")
    out = {}
    with open(p) as f:
        for row in csv.DictReader(f):
            if row['region'] == 'wake':
                out[row['member']] = float(row['r2'])
    if not out:
        sys.exit(f"HOLD: no wake rows in {p}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geometry', required=True, choices=('fpc', 'cape'))
    ap.add_argument('--new-run', required=True, help='v3e champion run dir')
    ap.add_argument('--base-run', required=True, help='v3r champion run dir')
    args = ap.parse_args()

    lv_new, lv_base = best_val(args.new_run), best_val(args.base_run)
    bar_L = lv_new <= 1.02 * lv_base
    r2_new = wake_r2(args.geometry, Path(args.new_run).name)
    r2_base = wake_r2(args.geometry, Path(args.base_run).name)
    members = sorted(set(r2_base) & set(r2_new))
    if not members or set(r2_base) != set(r2_new):
        sys.exit(f"HOLD: member mismatch {sorted(r2_base)} vs {sorted(r2_new)}")
    rows, bar_R = [], True
    for m in members:
        ok = r2_new[m] >= r2_base[m] - 0.005
        bar_R &= ok
        rows.append(f"  {m:<14} wakeR2 {r2_base[m]:.4f} -> {r2_new[m]:.4f} "
                    f"{'ok' if ok else 'REGRESSED'}")
    verdict = 'GO' if (bar_L and bar_R) else 'HOLD'
    lines = [f"ladder_check_v3e [{args.geometry}]  verdict: {verdict}",
             f"  L: val_loss {lv_base:.6f} -> {lv_new:.6f} "
             f"(bar <= {1.02 * lv_base:.6f}) {'ok' if bar_L else 'MISSED'}",
             *rows]
    text = '\n'.join(lines)
    print(text)
    (Path(args.new_run) / 'ladder_verdict.txt').write_text(text + '\n')
    sys.exit(0 if verdict == 'GO' else 3)


if __name__ == '__main__':
    main()
