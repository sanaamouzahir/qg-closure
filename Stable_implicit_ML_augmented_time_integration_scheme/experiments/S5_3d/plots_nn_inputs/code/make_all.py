"""make_all.py -- the FULL plotting job (ORCD CPU, env_plots): every case with records, through nn3d_plots.py (the same
code that made the approved samples).  NOT for the login node.  Writes PNGs + CAPTIONS.md per folder, and the plan /
skips / checks as JSON in a SEPARATE folder (PNG folders hold PNGs and CAPTIONS.md only).

  python -B make_all.py --si-root SI --out OUT --json JSONDIR [--rungs r1] [--nn nn1,nn2,nn3] [--gate FILE] [--dry-run]

NN2: every g7 family point (families.points train + val) x the rungs asked, one record per (point, rung), the sample rule
     (FIELD_LIST.md 4.2; select_samples.py): kind three, has_target, newton_ok, ustar + xN present, placeholder 0,
     1 <= k <= 6, time third 1 (else 0, then 2), median q_in, ties lower k.  Runs only when the gate file (Job 1's
     data_oof.ok.json) exists; otherwise NN2 is skipped and the skip recorded.
NN1: every case under the NN1 record root that has verified equations (nn3d_plots.E31_CASES); the middle dt folder, the
     middle anchor.  Others are skipped and listed.
NN3: every (case, M) estimate-data file of a verified case; the middle M of each case.
--dry-run: the selection and the plan only (scalars read, nothing rendered)."""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn3d_plots as P  # noqa: E402
import numpy as np  # noqa: E402

NN2_ROOT = '/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_base'
NN1_ROOT = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/nn1'
NN1_MODEL = '/orcd/pool/005/sanaamz/S5_3d/nn12_job/run_20261026/models/nn1/manifest.json'
EST = os.path.join(os.path.expanduser('~'), 'Stable_implicit_ML_augmented_time_integration_scheme', 'experiments', 'S5_3d',
                   'warm_start_and_learned_estimate', 'run_20261025')


def scalars(p):
    with np.load(p, allow_pickle=False) as z:
        sc = json.loads(str(z['_scalars']))
        sc['_files'] = list(z.files)
    return sc


def pick_record(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, 'r_*.npz'))):
        sc = scalars(p)
        if (sc.get('kind', 'three') == 'three' and int(sc.get('has_target', 0)) == 1
                and float(sc.get('newton_ok', 0.0)) == 1.0 and 'ustar' in sc['_files'] and 'xN' in sc['_files']
                and int(sc.get('placeholder', 1)) == 0 and 1 <= int(sc['k']) <= 6 and sc.get('q_in') is not None):
            rows.append((p, sc))
    for third in (1, 0, 2):
        sel = [r for r in rows if int(r[1].get('third', -1)) == third]
        if sel:
            sel.sort(key=lambda r: (float(r[1]['q_in']), int(r[1]['k'])))
            return sel[(len(sel) - 1) // 2][0], third, len(sel), len(rows)
    return None, None, 0, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--si-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--rungs', default='r1')
    ap.add_argument('--nn', default='nn1,nn2,nn3')
    ap.add_argument('--gate', default=None)
    ap.add_argument('--est', default=EST)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--ignore-gate', action='store_true', help='dry run only: select NN2 on the finished Job 1 runs')
    a = ap.parse_args()
    if a.ignore_gate and not a.dry_run:
        raise SystemExit('REFUSED: --ignore-gate is a dry-run switch only (the real job keeps the strict gate)')
    P._si(a.si_root)
    from ml3d.g7 import families as FA
    plan = dict(nn2=[], nn1=[], nn3=[], skipped=[])
    caps = dict(nn1=[], nn2=[], nn3=[])
    nns = a.nn.split(',')
    if 'nn2' in nns:
        if not a.ignore_gate and not (a.gate and os.path.isfile(a.gate)):
            plan['skipped'].append(dict(net='nn2', reason='gate file missing: %s' % a.gate))
        else:
            for split in ('train', 'val'):
                for pid, fam, par in FA.points(split):
                    for rung in a.rungs.split(','):
                        d = os.path.join(NN2_ROOT, split, pid, rung)
                        if not os.path.exists(os.path.join(d, 'meta.json')):
                            plan['skipped'].append(dict(net='nn2', point=pid, rung=rung, reason='run not finished'))
                            continue
                        rec, third, n_t, n_r = pick_record(d)
                        if rec is None:
                            plan['skipped'].append(dict(net='nn2', point=pid, rung=rung, reason='no eligible record',
                                                        n_eligible=n_r))
                            continue
                        if not a.dry_run:
                            try:
                                c = P.plot_nn2(a.si_root, rec, os.path.join(d, 'meta.json'), pid, split,
                                               os.path.join(a.out, 'NN2'))
                            except P.SkipRecord as e:          # legitimately unplottable (all-zero d_k): logged + listed
                                print('SKIP nn2 %s %s: %s' % (pid, rung, e), flush=True)
                                plan['skipped'].append(dict(net='nn2', point=pid, rung=rung, record=rec,
                                                            reason=str(e)))
                                continue
                            c.update(rung=rung)
                            caps['nn2'].append(c)
                        plan['nn2'].append(dict(point=pid, split=split, rung=rung, record=rec, third=third,
                                                n_in_third=n_t, n_eligible=n_r))
    if 'nn1' in nns:
        for cd in sorted(glob.glob(os.path.join(NN1_ROOT, '*', '*'))):
            case = os.path.basename(cd)
            if case not in P.E31_CASES:
                plan['skipped'].append(dict(net='nn1', case=case, reason='no verified case equations'))
                continue
            dirs = sorted(glob.glob(os.path.join(cd, 'dt*')),
                          key=lambda x: float(os.path.basename(x)[2:].replace('p', '.').replace('m', '-')))
            if not dirs:
                continue
            d = dirs[len(dirs) // 2]
            fs = sorted(glob.glob(os.path.join(d, 's_*.npz')))
            if not fs:
                plan['skipped'].append(dict(net='nn1', case=case, reason='no record in %s' % d))
                continue
            rec = fs[len(fs) // 2]
            plan['nn1'].append(dict(case=case, record=rec))
            if not a.dry_run:
                caps['nn1'].append(P.plot_nn1(a.si_root, rec, NN1_MODEL if os.path.exists(NN1_MODEL) else None, case,
                                              os.path.join(a.out, 'NN1')))
    if 'nn3' in nns:
        files = sorted(glob.glob(os.path.join(a.est, 'json', 'estimate_data', '*_M*.json')))
        by = {}
        for f in files:
            if f.endswith('.error.json'):
                continue
            case = os.path.basename(f).split('_M')[0]
            by.setdefault(case, []).append((float(json.load(open(f))['M']), f))
        for case, lst in sorted(by.items()):
            if case not in P.E31_CASES:
                plan['skipped'].append(dict(net='nn3', case=case, reason='no verified case equations'))
                continue
            lst.sort()
            M, f = lst[(len(lst) - 1) // 2]
            plan['nn3'].append(dict(case=case, M=M, file=f))
            if not a.dry_run:
                caps['nn3'].append(P.plot_nn3(f, os.path.join(a.est, 'json', 'learned_estimate', 'a_priori.json'),
                                              os.path.join(a.est, 'models', 'learned_estimate', 'manifest.json'), case,
                                              os.path.join(a.out, 'NN3')))
    for k, sub in (('nn1', 'NN1'), ('nn2', 'NN2'), ('nn3', 'NN3')):
        if caps[k]:
            P.write_captions(os.path.join(a.out, sub), caps[k])
    os.makedirs(a.json, exist_ok=True)
    with open(os.path.join(a.json, 'plan%s.json' % ('_dry' if a.dry_run else '')), 'w') as fh:
        json.dump(dict(plan=plan, checks=[dict(names=c['names'], checks=c.get('checks')) for c in caps['nn2']]), fh,
                  indent=1, default=str)
    print('plan: nn2 %d, nn1 %d, nn3 %d, skipped %d%s' % (len(plan['nn2']), len(plan['nn1']), len(plan['nn3']),
                                                           len(plan['skipped']), ' (DRY RUN)' if a.dry_run else ''))


if __name__ == '__main__':
    main()
