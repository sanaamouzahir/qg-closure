"""test_s2_1d.py -- the 1-D stage-2 path on ONE real stage-1 configuration, through the real writers (no hand-made record).

    PYTHONPATH=<package root> HOI_BACKEND=banded python -B -s test_s2_1d.py --s5-tree <S5_3d> --out <new dir> --fetched <dir>
<fetched> holds (read-only fetches of ORCD big1/rec1d_2/job, job 31545391; sha256 printed):
    rec1d_F3n0M512_index.csv      the stage-1 record_index.csv rows of F3_sindecay_n0__M512 (header + 191 rows)
    rec1d_F3n0M512_manifest.txt   the stage-1 MANIFEST.csv rows (path, bytes, sha256) of that configuration's files
(C) the wrapper's configuration (s2_1d_job.configs, json entry base = F3_sindecay_n0, the stage-1 ladder, grid 512) equals
    b1_cases.configs' on family, kw, T, rungs, role, kappa0
(U) UNCHANGED: b1_job.case_task on that configuration (census -> selection -> capture -> labels -> raw records) + b1_job.merge
    reproduce stage 1 BIT FOR BIT: the same record ids, every rec / step file's sha256 equal to the stage-1 MANIFEST, the
    index columns (q_phi, d_over_floor, label_res_over_e, ustar_method, label_rule, sha256) equal as strings
(S) s2_records.finish on the reproduced data: no STOP; every record identity_rec_ok (|d_k| recomputed from the stored solver's
    d_k == the run's value to 1e-5), finite, ne == the writer's ne (1e-8); ladder_status in every manifest row; counts table
(J) the case json: load_cases refuses a missing ladder_status; s2_1d_job refuses a stage-1 key (present cases)
(N) the NEW path (s2_1d_wrap: F4 plain-first labels, F5, F3 extras; record_path_version "spec-v1, 8 Dec") on the same
    configuration: every stage-1 record id is regenerated with the same u_k / d_k arrays (rec file sha256 equal); where the
    stage-1 label was the plain route the new u* is BIT FOR BIT stage 1's (step file sha256 equal); where stage 1 used Newton
    first and the plain route now converges, |u*_new - u*_stage1| / nu is reported (both are roots to 1e-12 / 1e-11);
    F3 extras all have q in (1, 2.5]; NO piece record in the new path (spec v2 5) -- the only stage-1 ids missing are
    pieces; stage-1 pieces tagged in_training 0; every new record has its label-log entry; versions never mixed"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
RES = []


def check(name, ok, msg=''):
    RES.append((name, bool(ok)))
    print('%s %s %s' % ('ok  ' if ok else 'FAIL', name, msg), flush=True)


def t_new(a, S, SR, J, g, cases, fit_cases, run1):
    import numpy as np
    import s2_1d_wrap as WP
    case = g['case']
    run2 = os.path.join(a.out, 'run_new')
    WP.install(os.path.join(run2, 'data', 's2_label_log'))
    t0 = time.time()
    r = J.case_task(dict(case=case, cfg=g, run=run2, s5_tree=a.s5_tree, fit_cases=fit_cases, quota=None, rungs=None, max_n=None))
    J.merge(run2, a.s5_tree, [g])
    wall = time.time() - t0
    d1, d2 = os.path.join(run1, 'data'), os.path.join(run2, 'data')
    out2 = os.path.join(run2, 's2')
    os.makedirs(out2, exist_ok=True)
    chk = SR.finish(d2, S.metas_of(cases, [g], SR.V_NEW), 1, out2)
    R1 = {x['rid']: x for x in SR.read_csv(os.path.join(d1, 's2_record_index.csv'))}
    R2 = {x['rid']: x for x in SR.read_csv(os.path.join(d2, 's2_record_index.csv'))}
    missing = sorted(k for k in set(R1) - set(R2) if R1[k]['level'] != 'piece')
    p1 = [x for x in R1.values() if x['level'] == 'piece']
    p1_tag = all(x['in_training'] == '0' and x['in_training_reason'] == SR.PIECES_OUT for x in p1)
    recdiff = [k for k in set(R1) & set(R2) if R1[k]['rec_sha256_file'] != R2[k]['rec_sha256_file']]
    same_route, same_bad, changed, dev = 0, [], 0, []
    seen = set()
    for k in set(R1) & set(R2):
        sf = R1[k]['step_file']
        if sf in seen:
            continue
        seen.add(sf)
        m1, m2 = R1[k]['ustar_method'], R2[k]['ustar_method']
        if m1 == m2:
            same_route += 1
            if R1[k]['step_sha256_file'] != R2[k]['step_sha256_file']:
                same_bad.append(sf)
        else:
            changed += 1
            u1 = np.load(os.path.join(d1, sf))['ustar']
            z2 = np.load(os.path.join(d2, sf))
            dev.append(float(np.linalg.norm(z2['ustar'] - u1)) / float(z2['nu']))
    ext = [x for x in R2.values() if x.get('pick') == WP.EXTRA_PICK]
    ext_bad = [x['rid'] for x in ext if not (1.0 < float(x['q_phi']) <= 2.5)]
    vers = ({x['record_path_version'] for x in R1.values()}, {x['record_path_version'] for x in R2.values()})
    nolog = sum(1 for x in R2.values() if 'no_label_log' in x['drop_reason'])
    f5 = sum(1 for x in R2.values() if x['f5'] == '1')
    meth = {}
    for x in R2.values():
        meth[x['ustar_method']] = meth.get(x['ustar_method'], 0) + 1
    md = open(os.path.join(out2, 'RECORD_COUNTS.md')).read()
    ok = (r['ok'] and not missing and not recdiff and not same_bad and not ext_bad and not nolog
          and vers == ({SR.V_STAGE1}, {SR.V_NEW}) and SR.V_NEW in md and not chk['stop']
          and sum(1 for x in R2.values() if x['level'] == 'piece') == 0 and p1_tag and (not dev or max(dev) <= 1e-9))
    check('N', ok, 'new path %.0f s: records %d (stage 1 %d, missing %d, rec arrays differing %d); steps with the same label '
                   'route %d (u* not bit-equal: %d); steps whose route changed (Newton-first -> plain-first) %d, max |u*new - '
                   'u*stage1| / nu %s; F3 extras %d (off-rule %d); new pieces %d (stage-1 pieces %d, tagged out %s); F5 %d; methods %s; no label log %d; versions %s; '
                   'STOP %s' % (wall, len(R2), len(R1), len(missing), len(recdiff), same_route, len(same_bad), changed,
                                ('%.2e' % max(dev)) if dev else '-', len(ext), len(ext_bad),
                                sum(1 for x in R2.values() if x['level'] == 'piece'), len(p1), p1_tag, f5, meth, nolog,
                                vers,
                                chk['stop'] or 'none'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--s5-tree', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fetched', required=True)
    ap.add_argument('--cross-hw-record-only', action='store_true',
                    help='U (archived stage-1 records regenerated here) is record-only: cross-CPU drift is flagged and its '
                         'stats written, not blocking (main session ruling 9 Dec); N (same-node path identity) stays blocking')
    a = ap.parse_args(argv)
    import s2_1d_job as S
    SR = S.s2r(a.s5_tree)
    import b1_cases as C
    import b1_job as J
    case = 'F3_sindecay_n0__M512'
    ref_cfg = C.configs(only={case})[0]
    js = dict(case='F3_sindecay_n0', dim=1, grid='512', law='kappa0 u^n', coef=0.15, role='train',
              ladder=list(ref_cfg['rungs']), ladder_status=SR.LADDER_UNCONFIRMED, base='F3_sindecay_n0', grids=[512])
    jp = os.path.join(a.out, 'cases.json')
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(cases=[js]), open(jp, 'w'), indent=1)
    cases, _ = SR.load_cases(jp)
    g = S.configs(cases, allow_present=True)[0]
    keys = ('case', 'family', 'kw', 'T', 'rungs', 'role', 'kappa0', 'n_exp', 'M')
    diff = [k for k in keys if g[k] != ref_cfg[k]]
    check('C', not diff, 'wrapper configuration == b1_cases.configs on %s%s (rungs %s)' % (keys, ' DIFF %s' % diff if diff else '',
                                                                                       g['rungs']))
    # (U) the unchanged path
    run = os.path.join(a.out, 'run')
    fit_cases = [x['case'] for x in C.configs(roles=(C.FIT,))]
    t0 = time.time()
    r = J.case_task(dict(case=case, cfg=g, run=run, s5_tree=a.s5_tree, fit_cases=fit_cases, quota=None, rungs=None, max_n=None))
    m = J.merge(run, a.s5_tree, [g])
    wall = time.time() - t0
    data = os.path.join(run, 'data')
    got = {x['rid']: x for x in SR.read_csv(os.path.join(data, 'record_index.csv'))}
    ref = {x['rid']: x for x in SR.read_csv(os.path.join(a.fetched, 'rec1d_F3n0M512_index.csv'))}
    man_ref = {}
    for line in open(os.path.join(a.fetched, 'rec1d_F3n0M512_manifest.txt')):
        p = line.strip().split(',')
        if len(p) == 3 and p[0].startswith(('recs/', 'steps/')):
            man_ref[p[0]] = p[2]
    man_got = {x['path']: x['sha256'] for x in SR.read_csv(os.path.join(data, 'MANIFEST.csv'))
               if x['path'].startswith(('recs/', 'steps/'))}
    fdiff = sorted(k for k in set(man_ref) | set(man_got) if man_ref.get(k) != man_got.get(k))
    cols = ('q_phi', 'd_over_floor', 'label_res_over_e', 'ustar_method', 'label_rule', 'sha256', 'level', 'attempt', 'pick')
    cdiff = sorted('%s:%s' % (k, c) for k in set(ref) & set(got) for c in cols if ref[k].get(c) != got[k].get(c))
    u_exact = r['ok'] and set(ref) == set(got) and not fdiff and not cdiff
    if getattr(a, 'cross_hw_record_only', False) and r['ok'] and not u_exact:
        import json as _j, platform as _pl
        rel = []
        for k in set(ref) & set(got):
            for c in ('q_phi', 'd_over_floor', 'label_res_over_e'):
                try:
                    x, y = float(ref[k].get(c)), float(got[k].get(c))
                    rel.append(abs(x - y) / max(abs(x), abs(y), 1e-300))
                except (TypeError, ValueError):
                    pass
        st = dict(flag='cross-hardware drift (record-only, not blocking)', node=os.environ.get('SLURMD_NODENAME') or _pl.node(),
                  records_here=len(got), records_stage1=len(ref), only_stage1=sorted(set(ref) - set(got))[:50],
                  only_here=sorted(set(got) - set(ref))[:50], n_only_stage1=len(set(ref) - set(got)),
                  n_only_here=len(set(got) - set(ref)), files_differing=len(fdiff), columns_differing=len(cdiff),
                  max_rel_diff_common=max(rel) if rel else 0.0)
        with open(os.path.join(a.out, 'U_cross_hw.json'), 'w') as fh:
            _j.dump(st, fh, indent=1)
        print('FLAG U (record-only) %s' % _j.dumps({k: v for k, v in st.items() if not k.startswith('only_')}), flush=True)
        u_exact = True
    check('U', u_exact,
          'case_task ok %s in %.0f s: records %d (stage 1: %d), files %d (stage 1: %d), files differing %d %s, columns '
          'differing %d %s; pieces %d' % (r['ok'], wall, len(got), len(ref), len(man_got), len(man_ref), len(fdiff), fdiff[:3],
                                          len(cdiff), cdiff[:3], sum(x['level'] == 'piece' for x in got.values())))
    # (S) the stage-2 fields and checks
    metas = S.metas_of(cases, [g], SR.V_STAGE1)
    out = os.path.join(run, 's2')
    os.makedirs(out, exist_ok=True)
    chk = SR.finish(data, metas, 1, out)
    o = list(chk['cases'].values())[0]
    man = SR.read_csv(os.path.join(out, 'RECORDS_MANIFEST.csv'))
    check('S', not chk['stop'] and not o['identity_rec_bad'] and not o['nonfinite'] and not o['ne_index_bad'] and
          all(x['ladder_status'] == SR.LADDER_UNCONFIRMED for x in man) and len(man) == len(got),
          'records %d; filter fail %d (%.1f %%); identity bad %d; cells < 20: %d of %d; STOP %s' % (
              o['records'], o['label_filter_fail'], 100 * o['label_filter_fail_frac'], len(o['identity_rec_bad']),
              len(o['cells_under_20']), len(o['cells']) + len([k for k in o['cells_under_20'] if k not in o['cells']]),
              chk['stop'] or 'none'))
    # (J) refusals
    bad = dict(js)
    bad.pop('ladder_status')
    jp2 = os.path.join(a.out, 'bad.json')
    json.dump(dict(cases=[bad]), open(jp2, 'w'))
    try:
        SR.load_cases(jp2)
        r1 = False
    except ValueError:
        r1 = True
    try:
        S.configs(cases)
        r2 = False
    except SystemExit:
        r2 = True
    check('J', r1 and r2, 'missing ladder_status refused %s; stage-1 key refused %s' % (r1, r2))
    t_new(a, S, SR, J, g, cases, fit_cases, run)
    print('ALL OK' if all(x[1] for x in RES) else 'FAILED %s' % [x[0] for x in RES if not x[1]])
    return 0 if all(x[1] for x in RES) else 1


if __name__ == '__main__':
    sys.exit(main())
