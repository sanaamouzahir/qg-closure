"""s2_1d_job.py -- STAGE 2 of TRAINING_DATA_SPEC (8 Dec 2026), d = 1: out-of-loop records with plain locked HERM (the 1-D lock,
exit rule ON, B = 19, no network) for the NEW 1-D cases only (spec 2b: kappa0 0.075 Burgers, kappa0 0.05 advection-diffusion,
bistable without transport; run LAST, behind the lead's skip switch).  ADDITIVE: the whole record path is ml/big1_rec1d's,
imported and called UNCHANGED, one configuration per task exactly as stage 1 ran it:
    b1_job.case_task(t)  = census (b1_rec.run, HLRecorder) -> rows (bn_census.read_solver_dir) -> class_v2 -> bn_select
                           (quotas QUOTA_DEFAULT: FIT M 150 / S 200 / L 150 / E 150, SELECT tail 17 / class, SELECT case 100 /
                           class) -> capture (+ the fallback pieces of L / E steps) -> labels (b1_label) -> raw records (b1_write)
    b1_job.merge(...)    = record_index.csv, tables, MANIFEST.csv
with the stage-2 wrappers of s2_1d_wrap (the lead's rulings of 8 Dec evening: F4 plain-first labels, F5 log, F3 extras;
record_path_version "spec-v1, 8 Dec"; --stage1 runs the stage-1 path bare, record_path_version "stage1", tests only),
then s2_records.finish (from the S5 tree's herm_step_probe_20261208) adds the section-6 fields and the section-7 checks:
s2_record_index.csv, RECORDS_MANIFEST.csv, RECORD_COUNTS.md, s2_checks.json, SHA256_MANIFEST.csv.
The only new thing is the configuration dict: built from the case json (base row of b1_cases.ROWS + the changed kwargs,
the json's ladder, grids 512 / 1024 / 2048), with the probe's F4RD family through sp1d_cases.install_make_eq when the
json asks for it (the 1-D probe lane's wrapper; never an edit of b1_cases).

    python -B -s s2_1d_job.py all  --cases CASES.json --run RUN --s5-tree S5 [--workers N] [--only KEY ...] [--resume]
    python -B -s s2_1d_job.py plan --cases CASES.json --run RUN --s5-tree S5
Refused (rc 2): a json key equal to a stage-1 configuration key (present cases are never regenerated), a case without
ladder_status, an existing RUN without --resume.  Exit: 0 ok; 1 a configuration failed; 2 refused; 5 a section-7 STOP."""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ML = os.path.dirname(HERE)
for _d in (os.path.join(ML, 'big1_rec1d'), HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)

GRIDS = (512, 1024, 2048)
RC_REFUSED, RC_STOP = 2, 5


def echo(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def s2r(s5_tree):
    d = os.path.join(os.path.abspath(s5_tree), 'herm_step_probe_20261208')
    if d not in sys.path:
        sys.path.insert(0, d)
    import s2_records as SR
    return SR


def install_family(fam):
    """F4RD (bistable without transport): the 1-D probe lane's make_eq wrapper (herm_step_probe_1d/sp1d_cases.py)"""
    if fam != 'F4RD':
        return
    d = os.path.join(ML, 'herm_step_probe_1d')
    if not os.path.isfile(os.path.join(d, 'sp1d_cases.py')):
        raise SystemExit('s2_1d_job: family F4RD needs ml/herm_step_probe_1d (the probe lane, merged first)')
    if d not in sys.path:
        sys.path.insert(0, d)
    import sp1d_cases as SC
    SC.install_make_eq()


def configs(cases, allow_present=False):
    """case json entries (d = 1) -> b1_cases-form configuration dicts, one per grid (allow_present: tests only, to rebuild a
    stage-1 configuration through this wrapper and prove it equals b1_cases.configs' and reproduces its records)"""
    import b1_cases as C
    rows = {r[0]: r for r in C.ROWS}
    out = []
    for c in cases:
        key = c['case']
        if key in rows and not allow_present:
            raise SystemExit('s2_1d_job: %s is a stage-1 configuration key: present cases are never regenerated' % key)
        b = rows[c.get('base') or key]
        fam = c.get('family') or b[3]
        install_family(fam)
        kw0 = dict(b[4], **(c.get('kw_change') or {}))
        role = C.FIT if c['role'] == 'train' else C.VAL
        for M in c.get('grids') or GRIDS:
            kw = dict(kw0, M=int(M))
            eq = C.make_eq(fam, kw)
            out.append(dict(case='%s__M%d' % (key, M), key=key, role=role, words=c.get('words', key), family=fam, kw=kw,
                            M=int(M), T=float(eq.T), rungs=sorted(int(N) for N in c['ladder']), stored_rungs=[],
                            fill_rungs=[], kind='stage2_new_case', ladder_from=c['base'],
                            ladder_source='case json (%s)' % c['ladder_status'], campaign_case='',
                            kappa0=float(kw['kappa0']), n_exp=float(kw['n_exp'])))
    return out


def metas_of(cases, cfgs, version=None):
    m = {}
    for c in cases:
        for g in cfgs:
            if g['key'] == c['case']:
                m[g['case']] = dict(c, grid=str(g['M']), lock='1-D lock (hl_driver.build_scheme on, B 19, piece_tol off)')
                if version:
                    m[g['case']]['record_path_version'] = version
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('all', 'plan'))
    ap.add_argument('--cases', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--s5-tree', required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--rungs', nargs='*', type=int, default=None, help='tests only')
    ap.add_argument('--max-n', type=int, default=None, help='tests only')
    ap.add_argument('--stage1', action='store_true', help='tests only: the stage-1 path bare (no stage-2 wrappers)')
    a = ap.parse_args(argv)
    SR = s2r(a.s5_tree)
    cases, jsha = SR.load_cases(a.cases)
    cases = [c for c in cases if int(c['dim']) == 1 and (not a.only or c['case'] in a.only)]
    if not cases:
        echo('no 1-D case in %s' % a.cases)
        return RC_REFUSED
    import b1_cases as C
    import b1_job as J
    cfgs = configs(cases)
    if a.stage == 'plan':
        for g in cfgs:
            echo('%s family %s kw %s rungs %s T %s' % (g['case'], g['family'], g['kw'], g['rungs'], g['T']))
        return 0
    if os.path.exists(a.run) and not a.resume:
        echo('REFUSED: %s exists (--resume to continue)' % a.run)
        return RC_REFUSED
    os.makedirs(a.run, exist_ok=True)
    idp = os.path.join(a.run, 's2_identity.json')
    version = SR.V_STAGE1 if a.stage1 else SR.V_NEW
    ident = dict(cases_json_sha256=jsha, s5_tree=os.path.abspath(a.s5_tree), cases=[g['case'] for g in cfgs],
                 rungs=a.rungs or 'all', max_n=a.max_n, record_path_version=version)
    if os.path.isfile(idp) and json.load(open(idp)) != ident:
        echo('REFUSED: --resume with a different identity')
        return RC_REFUSED
    json.dump(ident, open(idp, 'w'), indent=1)
    fit_cases = [g['case'] for g in C.configs(roles=(C.FIT,))] + [g['case'] for g in cfgs if g['role'] == C.FIT]
    tasks = []
    for g in cfgs:
        if os.path.isfile(os.path.join(a.run, 'done', g['case'] + '.DONE')):
            continue
        tasks.append(dict(case=g['case'], cfg=g, run=a.run, s5_tree=a.s5_tree, fit_cases=fit_cases, quota=None,
                          rungs=a.rungs, max_n=a.max_n, cost=g['M'] * sum(g['rungs'])))
    tasks.sort(key=lambda t: -t['cost'])
    echo('s2_1d: %d configurations, %d to run, workers %d' % (len(cfgs), len(tasks), a.workers))
    if not a.stage1:
        import s2_1d_wrap as WP
        WP.install(os.path.join(a.run, 'data', 's2_label_log'))
    res = J.pool_run(tasks, a.workers)
    fails = [r for r in res if not r['ok']]
    m = J.merge(a.run, a.s5_tree, cfgs)
    echo('merge: %d records, %d files' % (m['records'], m['files']))
    data = os.path.join(a.run, 'data')
    out = os.path.join(a.run, 's2')
    os.makedirs(out, exist_ok=True)
    chk = SR.finish(data, metas_of(cases, cfgs, version), 1, out)
    echo('s2 checks: %d records; STOP %s' % (chk['records'], chk['stop'] or 'none'))
    if fails:
        return 1
    return RC_STOP if chk['stop'] else 0


if __name__ == '__main__':
    sys.exit(main())
