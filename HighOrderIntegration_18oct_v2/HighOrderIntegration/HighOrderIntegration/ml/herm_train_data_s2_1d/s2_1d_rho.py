"""s2_1d_rho.py -- R0 of the retrain coverage gate (10 Dec): rho(L(u0)) of every PRESENT 1-D (case, grid), by the 1-D probe's
own task (herm_step_probe_1d/sp1d_job.task_rho, imported and called unchanged: numpy.linalg.eigvals of the dense form of the
scheme's own L = eq.L(u0); rho = max |eigenvalue|), on the configurations of sp1d_cases.configs('A') (the five present keys,
settings from b1_cases.ROWS, M 512 / 1024 / 2048).  D of a record = its dt x rho.  CPU, numpy only.
    python -B -s s2_1d_rho.py --out RUN/rho_present
-> <out>/rho/<case>.json per (case, grid) (task_rho's cache) + <out>/rho_present.json (all 15)."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)
for _d in (os.path.join(ML, 'herm_step_probe_1d'), os.path.join(ML, 'big1_rec1d')):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    import sp1d_cases as SC
    import sp1d_job as PJ
    cfgs = SC.configs('A')
    out = {}
    for c in cfgs:
        r = PJ.task_rho(dict(out=a.out, cfg=c))
        out[c['case']] = dict(key=c['key'], M=c['M'], kappa0=c['kappa0'], n_exp=c['n_exp'], family=c['family'],
                              rho=r['rho'], lam_maxabs_re=r['lam_maxabs_re'], lam_maxabs_im=r['lam_maxabs_im'],
                              gershgorin_bound=r['gershgorin_bound'], method=r['method'], wall_s=r['wall_s'])
        print('%s rho %.6g (%.1f s)' % (c['case'], r['rho'], r['wall_s']), flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, 'rho_present.json'), 'w') as fh:
        json.dump(dict(rule='D = dt x rho, rho = max |eig| of eq.L(u0) (sp1d_job.task_rho)', cases=out), fh, indent=1)
    print('rho_present: %d (case, grid)' % len(out))
    return 0 if len(out) == 15 else 1


if __name__ == '__main__':
    sys.exit(main())
