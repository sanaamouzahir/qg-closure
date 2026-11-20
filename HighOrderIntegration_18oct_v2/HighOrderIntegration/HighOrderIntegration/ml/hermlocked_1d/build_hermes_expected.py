"""build_hermes_expected.py -- the expected inputs of the HERMES-on-the-lock job (laptop only; reads local copies whose provenance is
checked here; runs nothing). Writes <out>/{refs.csv, recost_tables.csv, net_price_stored.csv, identity_hermes.json, herm_v3_recost.csv,
PROVENANCE.json}.
  --inventory   herm_locked_inventory_20261118/evidence/1d (item2_refs_all60.csv: the 60 cells' stored references, mseas paths + hash)
  --recost      herm_locked_1d_recost_20261119 (inputs_from_mseas/SHA256_on_mseas*.txt: the recost tables' mseas sha256; tables/
                repriced_runs.csv: job 1906830's runs on the recost basis, identity-checked by that lane)
  --n1904010    a local copy of job 1904010's records (ledger sidecars, shared price tables, the arm's error tables); every file used is
                hashed here and its sha256 recorded (the identity ledger: 3740e3cc..., equal to mseas, read 19 Nov)
mseas roots (fixed): D = /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator, R = D/data/comparators/testing."""
import os, sys, csv, json, hashlib, argparse

D = '/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator'
R = D + '/data/comparators/testing'
SHARED_REFS = D + '/data/benchmark/references'
IDENTITY_LEDGER = 'ledger_N2loop_Drate_gate20__F3_burgers_sindecay_m2.2_a1.1_kappa0.15T1_diff2_arith_Lexact_upw5__N256_Nt16_t1.json'
IDENTITY_LEDGER_SHA = '3740e3cc3a8667732b88fc2397080ae76285031e1e466feb3b08294f3139f9ed'
IDENTITY_RM_KEYS = ('m_passes_main', 'm_passes_subfb', 'm_nsubfb', 'm_net_calls_total', 'm_net_calls_pass', 'm_attempts',
                    'm_attempts_rejected', 'm_net_skip_gate', 'm_stop_bound', 'm_stop_floor')


def sha(p):
    with open(p, 'rb') as fh: return hashlib.sha256(fh.read()).hexdigest()


def wcsv(p, cols, rows):
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore', lineterminator='\n'); w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--inventory', required=True)
    ap.add_argument('--recost', required=True); ap.add_argument('--n1904010', required=True)
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
    import hl_hermes_cases as C, hermes_cases as HC
    from HighOrderIntegration.benchmark import refcache as RC
    os.makedirs(a.out, exist_ok=True); prov = {}
    ex, nw = C.cells(); allc = ex + nw
    # references
    inv = {r['case_id']: r for r in csv.DictReader(open(os.path.join(a.inventory, 'item2_refs_all60.csv')))}
    rows = []
    for c in ex:
        r = inv[c['case_id']]; rows.append(dict(case_id=c['case_id'], job_id=r['job_id'], ref_id_hash=r['ref_id_hash'], ref_floor=r['ref_floor'], ref_path=r['ref_path']))
    os.environ.setdefault('HOI_REF_DIR', SHARED_REFS)
    for c in nw:
        name = os.path.basename(RC.cache_path(HC.make_eq(c)))
        rows.append(dict(case_id=c['case_id'], job_id='1904010', ref_id_hash='', ref_floor='', ref_path=f'{SHARED_REFS}/{name}'))
    wcsv(os.path.join(a.out, 'refs.csv'), ['case_id', 'job_id', 'ref_id_hash', 'ref_floor', 'ref_path'], rows)
    # recost tables
    shas = {}
    for fn in ('SHA256_on_mseas.txt', 'SHA256_on_mseas_missing6_job1907171.txt'):
        for line in open(os.path.join(a.recost, 'inputs_from_mseas', fn)):
            if line.strip():
                h, p = line.split(None, 1); p = p.strip().lstrip('*')
                if '/prices_analytic/csv/prices_' in p: shas[os.path.basename(p)] = (h, R + '/' + p)
    rows = []
    for f, M in sorted({(c['family'], c['M']) for c in allc}):
        k = f'prices_{f}_M{M}.csv'
        if k in shas: rows.append(dict(family=f, M=M, path=shas[k][1], sha256=shas[k][0]))
    wcsv(os.path.join(a.out, 'recost_tables.csv'), ['family', 'M', 'path', 'sha256'], rows)
    # stored CPU-timed net price (job 1904010's shared tables; families F1-F6 only)
    tdir = os.path.join(a.n1904010, 'run_2026-10-25_2341_price_tables_shared_copy', 'csv'); rows = []
    for f, M in sorted({(c['family'], c['M']) for c in allc}):
        p = os.path.join(tdir, f'prices_{f}_M{M}.csv')
        if not os.path.isfile(p): continue
        t = {r['key']: float(r['median_s']) for r in csv.DictReader(open(p))}
        nk = [k for k in t if k.startswith('nn[ConvNet')]
        if nk: rows.append(dict(family=f, M=M, key=nk[0], price_s=t[nk[0]], f_s=t['f'], price_feq=t[nk[0]] / t['f'], table_sha256=sha(p)))
    wcsv(os.path.join(a.out, 'net_price_stored.csv'), ['family', 'M', 'key', 'price_s', 'f_s', 'price_feq', 'table_sha256'], rows)
    # identity (ii)
    lp = os.path.join(a.n1904010, 'ledger', IDENTITY_LEDGER)
    if sha(lp) != IDENTITY_LEDGER_SHA: raise SystemExit(f'identity ledger sha {sha(lp)} != {IDENTITY_LEDGER_SHA}')
    L = json.load(open(lp))
    ep = os.path.join(a.n1904010, 'arms', 'inloop_net_Dk_stop_gate_q0p2', 'run_2026-10-25_2341_rules_g7_20261024', 'error_and_cost_per_run_test_group_1_M256.csv')
    err = [r for r in csv.DictReader(open(ep)) if r['label'] == L['run_id'].split('__', 1)[1] or r['label'] == IDENTITY_LEDGER[len('ledger_N2loop_Drate_gate20__'):-5]]
    if len(err) != 1: raise SystemExit(f'identity error row not unique: {len(err)}')
    ident = dict(case_id=C.new_cases()[4]['case_id'], Nt=16, source_ledger=IDENTITY_LEDGER, source_ledger_sha256=IDENTITY_LEDGER_SHA,
                 source_ledger_mseas=R + '/csv/Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/full_T_test_groups_1_and_5/'
                 'all_arms_stop_trace_and_raw_runs/run_2026-10-25_2341_rules_g7_20261024/full_T_runs_raw/json/ledger/' + IDENTITY_LEDGER,
                 error_table=os.path.basename(ep), error_table_sha256=sha(ep), err_rel_l2=float(err[0]['err']),
                 counts_by_component=L['counts_by_component'], counts_bk_by_kind=L['counts_bk_by_kind'],
                 run_metrics={k: L['run_metrics'][k] for k in IDENTITY_RM_KEYS}, arm_opts_json=L['run_metrics']['arm_opts_json'],
                 scheme_code_sha256=L['run_metrics']['scheme_code_sha256'])
    if ident['case_id'] != 'F3_sindecay_n1__M256': raise SystemExit(ident['case_id'])
    with open(os.path.join(a.out, 'identity_hermes.json'), 'w') as fh: json.dump(ident, fh, indent=1, sort_keys=True)
    # HERM v3 on the recost basis, the 18 existing cells
    rp = os.path.join(a.recost, 'tables', 'repriced_runs.csv')
    want = {c['case_id'] for c in ex}
    rows = [r for r in csv.DictReader(open(rp)) if r['case_code'] in want]
    wcsv(os.path.join(a.out, 'herm_v3_recost.csv'), ['series', 'run', 'case_code', 'N', 'status', 'steps_fell_back', 'err_rel_l2', 'err_rel_linf',
                                                      'C_stored', 'C_recost'], rows)
    prov.update(repriced_runs_csv_sha256=sha(rp), herm_v3_rows=len(rows), identity_error_table_sha256=sha(ep))
    with open(os.path.join(a.out, 'PROVENANCE.json'), 'w') as fh: json.dump(prov, fh, indent=1, sort_keys=True)
    print(json.dumps(dict(refs=len(allc), recost_tables=sum(1 for _ in open(os.path.join(a.out, 'recost_tables.csv'))) - 1, **prov)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
