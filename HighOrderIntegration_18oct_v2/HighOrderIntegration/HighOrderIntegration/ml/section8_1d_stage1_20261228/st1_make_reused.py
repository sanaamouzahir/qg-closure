"""st1_make_reused.py -- LAPTOP ONLY (never run on mseas): the reused/ files of the Stage-1 package.

  python -s st1_make_reused.py rows  --all-runs <final job tables/all_runs.csv> --out reused/
      final_job_rows.csv   byte-exact rows (same header) of the final job's all_runs.csv for the four cases: every ETDRK4 row (reused
                           runs, spec 4.3) and every HERM row (the old version, for comparison only; never in the Stage-1 tables)
      expected_refs.json   per cell: the reference hash and floor the final job recorded (the gate compares the stored references)
      SOURCES.json         sha256 of the all_runs.csv read
  python -s st1_make_reused.py calib --all-runs <...> --out reused/ --ref-dir <scratch>
      estimate_calibration.json   the preflight wall model: the final job's ARK3 median per-step wall per cell (mseas), its HERM wall
                           per run per cell; laptop at M 256 (references built in --ref-dir by refcache.build, the final job's
                           procedure): per-step wall of each new scheme / ARK3 and the error of each new scheme at the largest HERM N"""
import os, sys, csv, json, math, time, hashlib, argparse, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
KEYS = ('F1_n1', 'F6_n0p7', 'F3_sindecay_n0', 'F9_zeldovich')


def rows(all_runs, out):
    os.makedirs(out, exist_ok=True)
    raw = open(all_runs, 'rb').read(); sha = hashlib.sha256(raw).hexdigest()
    rd = csv.reader(open(all_runs, newline='')); hdr = next(rd); ic = hdr.index('cell'); isch = hdr.index('scheme')
    keep = [r for r in rd if r[ic].split('__M')[0] in KEYS and r[isch] in ('ETDRK4', 'HERM')]
    with open(os.path.join(out, 'final_job_rows.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n'); w.writerow(hdr); w.writerows(keep)
    exp = {}
    for r in csv.DictReader(open(all_runs, newline='')):
        c = r['cell']
        if c.split('__M')[0] not in KEYS or not r.get('ref_sha'): continue
        e = exp.setdefault(c, dict(ref_sha=r['ref_sha'], ref_floor=r['ref_floor'], n_rows=0))
        if e['ref_sha'] != r['ref_sha']: raise SystemExit(f'{c}: two reference hashes in the final job')
        e['n_rows'] += 1
    json.dump(exp, open(os.path.join(out, 'expected_refs.json'), 'w'), indent=1, sort_keys=True)
    json.dump(dict(all_runs_csv=os.path.basename(all_runs), all_runs_sha256=sha, n_rows_kept=len(keep),
                   note='the final 1-D job (mseas SGE 1929265) tables/all_runs.csv as delivered to Downloads/HERM_vs_comparators_1D_partI_20261226'),
              open(os.path.join(out, 'SOURCES.json'), 'w'), indent=1)
    print(f'{len(keep)} rows, {len(exp)} cells, all_runs sha {sha[:16]}')


def calib(all_runs, out, ref_dir):
    os.environ['HOI_REF_DIR'] = ref_dir
    import numpy as np
    import st1_plan as P
    P.P1._mods()
    import hermes_cases as HC, s8_methods as M
    from HighOrderIntegration.benchmark import refcache as RC, protocols as PR
    from HighOrderIntegration.integrators.competitors import ARK3
    import hermes_core as CO
    ark3 = {}; hw = {}; floors = {}
    for r in csv.DictReader(open(all_runs, newline='')):
        c = r['cell']
        if c.split('__M')[0] not in KEYS: continue
        try: w = float(r['wall']); N = int(float(r['N']))
        except ValueError: continue
        if r['scheme'] == 'ARK3' and N >= 256: ark3.setdefault(c, []).append(w / N)
        if r['scheme'] == 'HERM': hw.setdefault(c, []).append(w)
        floors[c] = float(r['ref_floor']) if r['ref_floor'] else 0.0
    cal = dict(ark3_step_s_mseas={c: statistics.median(v) for c, v in ark3.items()},
               herm_wall_s_per_run={c: sum(v) / len(v) for c, v in hw.items()}, ref_floor=floors, ratio_to_ark3={}, err_at_largest_herm_N={},
               laptop_runs=[])
    for c in P.cells():
        if c['M'] != 256: continue
        k = c['key']; eq = HC.make_eq(c['case']); p, how = RC.build(eq); RC.install(eq); Nh = max(P.herm_N(c))
        print(k, 'reference', how, flush=True)
        def one(make):
            s = make(); t0 = time.perf_counter()
            try: u = s.advance(eq.u0(), eq.T / Nh, eq.T, start=PR.START)
            except Exception: u = None
            w = time.perf_counter() - t0; e2, _ = CO.errors(eq, u); return w / Nh, e2
        wa, ea = one(lambda: ARK3(eq, backend=PR.BACKEND))
        cal['ratio_to_ark3'][k] = {}; cal['err_at_largest_herm_N'][k] = {}
        for s in ('ARK4', 'ARK5', 'SBDF4', 'SBDF5', 'AdamsPade5'):
            w, e = one(lambda: M.NEW_SCHEMES[s](eq, backend=PR.BACKEND))
            cal['ratio_to_ark3'][k][s] = w / wa; cal['err_at_largest_herm_N'][k][s] = e if math.isfinite(e) else None
            cal['laptop_runs'].append(dict(case=k, M=256, N=Nh, scheme=s, step_s=w, err_l2=e, ark3_step_s=wa, ark3_err=ea))
            print(f'  {k} N {Nh} {s}: step {w * 1e3:.2f} ms (ARK3 {wa * 1e3:.2f} ms) err {e:.3e}', flush=True)
    json.dump(cal, open(os.path.join(out, 'estimate_calibration.json'), 'w'), indent=1, sort_keys=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('what', choices=('rows', 'calib')); ap.add_argument('--all-runs', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--ref-dir', default='')
    a = ap.parse_args()
    if a.what == 'rows': rows(a.all_runs, a.out)
    else: calib(a.all_runs, a.out, a.ref_dir)
