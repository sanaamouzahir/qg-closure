"""benchmark/retime_prices.py — RE-TIME selected nn[...] / feat[...] price keys on THIS node (Sanaa, 22 Oct) and write a NEW,
MERGED price folder: the old tables copied, the re-timed keys replaced. The old folder is never written.

WHY  feat[_ef_v3] / feat[_pc_v3] of F1 and F2 at M = 512, 1024, 2048 are 10-60x above the in-run cost (e.g. F2 M2048: 7844 us
     priced, ~500 us in the run). They were appended later on another node (ibamd-compute-0-1) from a captured input.

USAGE (bundle root; the CLI sets OMP/MKL/OPENBLAS_NUM_THREADS=1 before numpy is imported)
  python -m HighOrderIntegration.benchmark.retime_prices --src OLD_PRICE_DIR --out NEW_PRICE_DIR
         [--families F1,F2] [--M 512,1024,2048] [--keys 'feat[_ef_v3],feat[_pc_v3]'] [--controls 'f,gbtrs[bw=1,r]']
         [--groups val,T1hiM,T5hiM] [--arms '<evaluate --arms spec>'] [--drift 1.5]

METHOD (the SAME as the original price stage: evaluate prices -> group.price_arm_nets; prices.time_call; prices.measure_prices)
  per (family, M): the first setting of the groups (evaluate._price_cells, the representative stage 0 used); every arm of
  --arms (default evaluate.DEFAULT_ARMS, in order) built through the registry and advanced with group._arm_keys (capture drive
  D1 = 8 steps of T/256 from u0; drives 2, 3 only when a statically enumerated key was not met), so every key is timed on the
  REAL input of its call site; the first arm that captures a key owns it.
    nn[...]   : time_call(forward(captured x))                                     (control: the n2_v3 / n3_v3 forwards)
    feat[...] : time_call(build(captured args)) - sum inner_count x OLD-table inner price; a negative residual is clipped to 0
                with a warning (exactly price_arm_nets). Also recorded, not written: the residual with the inner keys re-timed now.
    base keys : prices.measure_prices(keys=..., write=False) with the protocol inherited from the old table's json
                (state, h, dense, gmres_m_max: prices.table_plan); controls --controls + every inner key of the feature sets.
  protocol: single thread, K doubled to a batch >= 10 ms, 3 warm-up batches, 10 trial batches, median per call.
OUTPUT  NEW_PRICE_DIR/csv, json : the old tables, copied; in each (family, M) table only the --keys rows are replaced (same
        position, same columns; node = this node, warning = 'retimed 20261022: old <s> s on <node>' [+ clip warning]); the
        table json gets a 'retimed' entry. Control keys are NEVER written into the tables (measured for the node check only).
        NEW_PRICE_DIR/retime_provenance.json : node, time, git sha, method, protocol, per key old / new / ratio, controls,
        node verdict.   NEW_PRICE_DIR/retimed_rows.csv : the same per-key rows, flat.
NODE CHECK  control ratio new / old per key; any control outside [1 / drift, drift] (default 1.5) -> node_differs = true in the
        provenance, 'NODE DIFFERS' in the summary and the file NEW_PRICE_DIR/NODE_DIFFERS.txt (exit code unchanged: 0).
HARD FAILS (exit 2, nothing written, NEW_PRICE_DIR not created): a --keys key not captured by any arm, a --keys key or an inner
        key absent from the old table, a non-finite / non-positive gross time, a missing control, NEW_PRICE_DIR existing,
        NEW_PRICE_DIR == OLD_PRICE_DIR. An old value is never re-used under a re-timed key name.
        Per-key hang guard: prices.KeyWatchdog (HOI_PRICE_KEY_TIMEOUT_S, default 900 s, exit 75)."""
import os, sys

THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
if __name__ == '__main__':                                       # CLI path: single thread BEFORE numpy is imported
    for _v in THREAD_VARS: os.environ[_v] = '1'

import csv, io, json, math, shutil, socket, datetime
import numpy as np

STAMP = '20261022'
DEFAULT_FAMILIES = ('F1', 'F2'); DEFAULT_MS = (512, 1024, 2048)
DEFAULT_KEYS = ('feat[_ef_v3]', 'feat[_pc_v3]')
DEFAULT_CONTROLS = ('f', 'gbtrs[bw=1,r]')                         # one rhs and the per-pass Phi solve; + the nets + inner keys
DEFAULT_GROUPS = ('val', 'T1hiM', 'T5hiM')
Q = ('median_s', 'min_s', 'max_s', 'q25_s', 'q75_s')
EXIT_FAIL = 2

class RetimeError(RuntimeError):
    """a key cannot be re-timed: the whole step fails (never a silent fallback to the old value)"""

def _split(s): return [x.strip() for x in str(s).split(',') if x.strip()] if isinstance(s, str) else list(s)

def _read_table(path):
    """(header, rows as list of dicts, eol, raw bytes) of a price csv"""
    with open(path, 'rb') as fh: raw = fh.read()
    text = raw.decode('utf-8'); eol = '\r\n' if '\r\n' in text else '\n'
    rd = csv.DictReader(io.StringIO(text, newline='')); rows = list(rd)
    return tuple(rd.fieldnames or ()), rows, eol, raw

def _n_subnormal(build, args):
    """subnormal float count in the captured inputs (args + one level of the builder's closure cells): denormal arithmetic is
    a known 10-100x slowdown, recorded so a still-high price can be told apart from a node effect"""
    objs = list(args)
    for fn in (build, getattr(build, '__defaults__', None) and build.__defaults__[0]):
        for c in (getattr(fn, '__closure__', None) or ()):
            try: objs.append(c.cell_contents)
            except ValueError: pass
    n = 0
    for o in objs:
        if isinstance(o, np.ndarray) and np.issubdtype(o.dtype, np.inexact):
            a = np.abs(np.concatenate([o.real.ravel(), o.imag.ravel()]) if np.iscomplexobj(o) else o.ravel())
            n += int(np.count_nonzero((a > 0) & (a < np.finfo(a.dtype).tiny)))
        elif isinstance(o, float) and 0 < abs(o) < np.finfo(float).tiny: n += 1
    return n

def default_capture(table, M, groups, arms_spec, want):
    """(problem description, {key: (kind, owner arm, payload)}) for the wanted keys of (table, M): the first setting of the
    groups, every arm advanced with group._arm_keys exactly as group.price_arm_nets (D1, then drives 2-3 if a static key was
    not met). payload: (forward, x) for nn keys, (build, args, inner) for feat keys."""
    from . import group as BG
    from ..ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import evaluate as EV
    from ..ml.training import splits
    cells = EV._price_cells(list(groups), [int(M)], None, False, 'retime_prices')
    if (table, int(M)) not in cells: raise RetimeError(f'{table} M={M}: no setting of groups {list(groups)} at this M')
    f, kw = cells[(table, int(M))][0]
    arms = EV.parse_arms(arms_spec or EV.DEFAULT_ARMS); got = {}
    drives = ((8, BG.CAPTURE_DRIVES[0][1]),) + tuple(BG.CAPTURE_DRIVES[1:])
    for arm, (scheme, o) in arms.items():
        problem = splits.make_equation(f, kw)
        static, nets, feats = BG._arm_keys(scheme, problem, dict(o), drives=drives[:1], label=f'arm {arm}')
        if any(k not in nets and k not in feats for k in static if k in want and k not in got):
            BG._arm_keys(scheme, problem, dict(o), drives=drives[1:], want_all=True, nets=nets, feats=feats, first=2, label=f'arm {arm}')
        for k, v in nets.items(): got.setdefault(k, ('nn', arm, v))
        for k, v in feats.items(): got.setdefault(k, ('feat', arm, v))
    return dict(family=f, setting=kw), got

def retime(src, out, families=DEFAULT_FAMILIES, Ms=DEFAULT_MS, keys=DEFAULT_KEYS, controls=DEFAULT_CONTROLS,
           groups=DEFAULT_GROUPS, arms_spec=None, drift=1.5, protocol=None, capture=None, echo=print):
    """re-time `keys` (+ controls) per (family, M) and write the merged folder `out`; returns the provenance dict.
    capture(table, M, groups, arms_spec, want) -> (where, {key: (kind, arm, payload)}) (default: default_capture).
    protocol: time_call overrides (tests only). RetimeError on any key that cannot be re-timed (nothing written)."""
    from . import prices as PZ
    from . import ledger as LG
    from .group import torch_threads1
    src = os.path.abspath(src); out = os.path.abspath(out)
    if src == out: raise RetimeError(f'--out must differ from --src ({src}): the old folder is never written')
    if os.path.exists(out): raise RetimeError(f'--out {out} exists: refusing (a new folder each time; never overwritten)')
    if not os.path.isdir(os.path.join(src, 'csv')): raise RetimeError(f'--src {src}: no csv/ folder')
    keys = _split_keys(keys) if isinstance(keys, str) else list(keys); controls = _split_keys(controls) if isinstance(controls, str) else list(controls); families = _split(families); Ms = [int(m) for m in _split(Ms)]
    if not keys: raise RetimeError('no --keys')
    bad = [k for k in keys if not (k.startswith('feat[') or k.startswith('nn['))]
    if bad: raise RetimeError(f'--keys must be nn[...] / feat[...] keys (base keys: prices --append), got {bad}')
    capture = capture or default_capture
    proto = dict(n_warm=PZ.N_WARM, n_trials=PZ.N_TRIALS, min_batch_s=PZ.MIN_BATCH_S); proto.update(protocol or {})
    node = socket.gethostname(); fsp = PZ.fs_provenance()
    t_start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    tables = {}; per_key = []
    for fam in families:
        for M in Ms:
            wd = PZ.KeyWatchdog(fam, M); step = wd.step
            csvp = os.path.join(src, 'csv', f'prices_{fam}_M{M}.csv')
            if not os.path.isfile(csvp): raise RetimeError(f'old table missing: {csvp}')
            hdr, old_rows, _, _ = _read_table(csvp)
            if hdr != PZ.COLUMNS: raise RetimeError(f'{csvp}: columns {hdr} != {PZ.COLUMNS}')
            old = {r['key']: r for r in old_rows}; oldv = LG.load_prices(fam, M, src)
            miss = [k for k in keys if k not in old]
            if miss: raise RetimeError(f'{fam} M={M}: key(s) {miss} not in the old table {csvp}: nothing to re-time against')
            with step('capture'): where, got = capture(fam, M, groups, arms_spec, set(keys))
            unmet = [k for k in keys if k not in got]
            if unmet: raise RetimeError(f'{fam} M={M}: key(s) {unmet} not reached by any capture drive of the arms: no real input to time them')
            netc = sorted(k for k, v in got.items() if v[0] == 'nn' and k in old and k not in keys)      # control nets
            inner = sorted({kk for k in keys if got[k][0] == 'feat' for kk in got[k][2][2]})
            lack = [kk for kk in inner if kk not in oldv]
            if lack: raise RetimeError(f'{fam} M={M}: inner key(s) {lack} of the feature sets not in the old table')
            # ---- base controls + inner keys: the price tool itself, protocol inherited from the old table json
            pl = PZ.table_plan(fam, M, src)
            base_want = sorted(set(controls) | set(inner))
            brows, _ = PZ.measure_prices(pl['spec'], M, out, keys=base_want, state=pl['state'], h=pl['h'], gmres_m_max=0,
                                         gmres_m_cap=0, dense=pl['dense'], expm_m_max=pl['expm_m_max'], kmax_set=pl['kmax_set'],
                                         protocol=protocol, write=False)
            lackc = [k for k in base_want if k not in brows]
            if lackc: raise RetimeError(f'{fam} M={M}: control / inner key(s) {lackc} not measured by prices.measure_prices')
            new_rows = {}; ctrl = []
            for k in keys + netc:
                kind, arm, pay = got[k]
                with step(f'retime {k}') as info:
                    if kind == 'nn':
                        fwd, xin = pay; torch_threads1(); fwd(xin); r = PZ.time_call(lambda: fwd(xin), **proto)
                        gross = r['median_s']; inner_old = inner_new = 0.0; nsub = _n_subnormal(fwd, (xin,) if isinstance(xin, np.ndarray) else ())
                        warn = ''
                    else:
                        build, args, inn = pay; build(*args); r = PZ.time_call(lambda: build(*args), **proto)
                        gross = r['median_s']; nsub = _n_subnormal(build, args)
                        inner_old = sum(float(c) * oldv[kk] for kk, c in inn.items())
                        inner_new = sum(float(c) * brows[kk]['median_s'] for kk, c in inn.items())
                        for q in Q: r[q] = r[q] - inner_old
                        warn = f'negative residual {r["median_s"]:.3e} s clipped to 0' if r['median_s'] < 0 else ''
                        for q in Q: r[q] = max(r[q], 0.0)
                    if not (math.isfinite(gross) and gross > 0): raise RetimeError(f'{fam} M={M}: {k}: bad gross time {gross}')
                    if not all(math.isfinite(r[q]) for q in Q): raise RetimeError(f'{fam} M={M}: {k}: non-finite price {r}')
                    if kind == 'nn' and not r['median_s'] > 0: raise RetimeError(f'{fam} M={M}: {k}: non-positive price')
                    info['tail'] = PZ._key_tail(r)
                o = float(old[k]['median_s']); n = float(r['median_s'])
                rec = dict(family=fam, M=M, key=k, role='target' if k in keys else 'control', kind=kind, owner_arm=arm,
                           old_s=o, new_s=n, ratio_new_over_old=(n / o if o > 0 else None), old_node=old[k]['node'], new_node=node,
                           gross_build_s=gross, inner_old_s=inner_old, inner_new_s=inner_new,
                           resid_with_new_inner_s=(gross - inner_new) if kind == 'feat' else None,
                           K_per_batch=r['K_per_batch'], n_subnormal_inputs=nsub, warning=warn,
                           inner_counts=(dict(pay[2]) if kind == 'feat' else None))
                per_key.append(rec)
                if k in keys:
                    r.update(key=k, node=node, warning=(f'retimed {STAMP}: old {o!r} s on {old[k]["node"]}' + (f'; {warn}' if warn else '')))
                    new_rows[k] = r
                else: ctrl.append(rec)
            lackold = [k for k in controls if k not in old]
            if lackold: raise RetimeError(f'{fam} M={M}: control key(s) {lackold} not in the old table: no old value to compare')
            for k in base_want:
                o = float(old[k]['median_s']); n = float(brows[k]['median_s'])
                rec = dict(family=fam, M=M, key=k, role='control' if k in controls else 'control(inner)', kind='base',
                           owner_arm='', old_s=o, new_s=n, ratio_new_over_old=(n / o if o > 0 else None), old_node=old[k]['node'],
                           new_node=node, K_per_batch=brows[k]['K_per_batch'], warning='')
                per_key.append(rec); ctrl.append(rec)
            tables[(fam, M)] = dict(csv=csvp, rows=new_rows, where=where, plan={k: pl[k] for k in ('state', 'h', 'dense', 'spec')})
    # ---- node verdict from the controls
    crs = [r for r in per_key if r['role'] != 'target' and r['ratio_new_over_old'] is not None]
    off = [r for r in crs if not (1.0 / drift <= r['ratio_new_over_old'] <= drift)]
    lr = np.log([r['ratio_new_over_old'] for r in crs]) if crs else np.array([])
    verdict = dict(n_controls=len(crs), drift_band=[1.0 / drift, drift], n_outside=len(off), node_differs=bool(off),
                   control_ratio_geomean=(float(np.exp(lr.mean())) if lr.size else None),
                   control_ratio_min=(float(np.exp(lr.min())) if lr.size else None), control_ratio_max=(float(np.exp(lr.max())) if lr.size else None),
                   outside=[f"{r['family']} M={r['M']} {r['key']}: {r['ratio_new_over_old']:.3f}" for r in off])
    prov = dict(what='re-timed price keys, merged price folder (old tables copied, target keys replaced)', stamp=STAMP,
                src=src, out=out, node=node, time_utc_start=t_start,
                time_utc_end=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                git_hash=fsp.get('git_hash'), job_id=os.environ.get('JOB_ID', ''), python=sys.version.split()[0],
                numpy=np.__version__, scipy=fsp.get('scipy'), torch=fsp.get('torch'),
                threads={v: os.environ.get(v, '') for v in THREAD_VARS},
                method=('evaluate._price_cells first setting; arms built through the registry and advanced with group._arm_keys '
                        '(capture drive D1 = 8 steps of T/256 from u0, drives 2-3 if a static key was not met); prices.time_call; '
                        'feat = build - sum inner counts x OLD-table inner prices (clip at 0), as group.price_arm_nets; base controls '
                        'by prices.measure_prices with the old table protocol (prices.table_plan)'),
                protocol=proto, families=families, M=Ms, keys=keys, controls=controls, groups=list(groups),
                arms=arms_spec or 'evaluate.DEFAULT_ARMS', settings={f'{f}_M{m}': t['where'] for (f, m), t in tables.items()},
                table_plans={f'{f}_M{m}': t['plan'] for (f, m), t in tables.items()}, verdict=verdict, keys_detail=per_key)
    _write(src, out, tables, prov)
    return prov

def _write(src, out, tables, prov):
    """the merged folder: copytree csv/ json/ of src into a temp dir, replace the target rows, add the json entries, rename"""
    from . import prices as PZ
    tmp = f'{out}.tmp{os.getpid()}'
    if os.path.exists(tmp): shutil.rmtree(tmp)
    os.makedirs(tmp)
    for sub in ('csv', 'json'):
        if os.path.isdir(os.path.join(src, sub)): shutil.copytree(os.path.join(src, sub), os.path.join(tmp, sub))
    for (fam, M), t in tables.items():
        p = os.path.join(tmp, 'csv', f'prices_{fam}_M{M}.csv')
        hdr, rows, eol, _ = _read_table(p); seen = set()
        buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(PZ.COLUMNS), lineterminator=eol); w.writeheader()
        for r in rows:
            k = r['key']
            if k in t['rows']:
                nr = t['rows'][k]; seen.add(k)
                w.writerow({c: (repr(nr[c]) if isinstance(nr[c], float) else nr[c]) for c in PZ.COLUMNS})
            else: w.writerow(r)
        if seen != set(t['rows']): raise RetimeError(f'{p}: rows {sorted(set(t["rows"]) - seen)} not replaced')
        with open(p, 'w', newline='') as fh: fh.write(buf.getvalue())
        from . import ledger as LG
        tab = LG.load_prices(fam, M, tmp)                                       # duplicates / non-finite -> error
        for k, nr in t['rows'].items():
            if tab[k] != float(repr(nr['median_s'])): raise AssertionError(f'{p}: {k} written {tab[k]} != {nr["median_s"]}')
        jp = os.path.join(tmp, 'json', f'prices_{fam}_M{M}.json')
        doc = {}
        if os.path.isfile(jp):
            with open(jp) as fh: doc = json.load(fh)
        doc.setdefault('retimed', []).append(dict(stamp=STAMP, node=prov['node'], time_utc=prov['time_utc_end'], git_hash=prov['git_hash'],
                                                 job_id=prov['job_id'], keys=sorted(t['rows']), where=t['where'],
                                                 detail=[r for r in prov['keys_detail'] if r['family'] == fam and r['M'] == M]))
        with open(jp, 'w') as fh: json.dump(doc, fh, indent=1, default=str)
    with open(os.path.join(tmp, 'retime_provenance.json'), 'w') as fh: json.dump(prov, fh, indent=1, default=str)
    cols = ('family', 'M', 'key', 'role', 'kind', 'owner_arm', 'old_s', 'new_s', 'ratio_new_over_old', 'old_node', 'new_node',
            'gross_build_s', 'inner_old_s', 'inner_new_s', 'resid_with_new_inner_s', 'K_per_batch', 'n_subnormal_inputs', 'warning')
    with open(os.path.join(tmp, 'retimed_rows.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(cols), extrasaction='ignore'); w.writeheader()
        for r in prov['keys_detail']: w.writerow(r)
    if prov['verdict']['node_differs']:
        with open(os.path.join(tmp, 'NODE_DIFFERS.txt'), 'w') as fh:
            fh.write('control keys shifted outside the drift band: this node differs from the old price node(s)\n')
            for s in prov['verdict']['outside']: fh.write(s + '\n')
    os.replace(tmp, out)

def summary(prov, echo=print):
    echo(f"retime_prices: node {prov['node']}, git {prov['git_hash']}, job {prov['job_id'] or '-'} -> {prov['out']}", flush=True)
    echo(f"  {'table':<10} {'key':<26} {'role':<15} {'old us':>10} {'new us':>10} {'new/old':>8}  old node", flush=True)
    for r in prov['keys_detail']:
        rt = r['ratio_new_over_old']
        echo(f"  {r['family']}_M{r['M']:<6} {r['key']:<26} {r['role']:<15} {r['old_s'] * 1e6:10.2f} {r['new_s'] * 1e6:10.2f} "
             f"{(f'{rt:8.3f}' if rt is not None else '     n/a')}  {r['old_node']}" + (f"  [{r['warning']}]" if r.get('warning') else ''), flush=True)
    v = prov['verdict']
    gm = v['control_ratio_geomean']
    echo(f"  controls: {v['n_controls']} keys, new/old geomean {gm if gm is None else round(gm, 3)}, range "
         f"[{v['control_ratio_min'] if v['control_ratio_min'] is None else round(v['control_ratio_min'], 3)}, "
         f"{v['control_ratio_max'] if v['control_ratio_max'] is None else round(v['control_ratio_max'], 3)}], band {[round(x, 3) for x in v['drift_band']]}", flush=True)
    if v['node_differs']:
        echo(f"  NODE DIFFERS: {v['n_outside']} control key(s) outside the band -> this node is not the old price node; "
             f"compare re-timed targets with the control shift, not 1:1", flush=True)
        for s in v['outside']: echo(f'    {s}', flush=True)
    else: echo('  node check: controls within the band (same-speed node)', flush=True)

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog='python -m HighOrderIntegration.benchmark.retime_prices', description=__doc__.split('\n')[0])
    ap.add_argument('--src', required=True, help='the old price dir (read only)')
    ap.add_argument('--out', required=True, help='the NEW merged price dir (must not exist)')
    ap.add_argument('--families', default=','.join(DEFAULT_FAMILIES)); ap.add_argument('--M', default=','.join(map(str, DEFAULT_MS)))
    ap.add_argument('--keys', default=','.join(DEFAULT_KEYS)); ap.add_argument('--controls', default=','.join(DEFAULT_CONTROLS))
    ap.add_argument('--groups', default=','.join(DEFAULT_GROUPS)); ap.add_argument('--arms', default=None)
    ap.add_argument('--drift', type=float, default=1.5)
    a = ap.parse_args(argv)
    try:
        prov = retime(a.src, a.out, a.families, a.M, _split_keys(a.keys), _split_keys(a.controls), _split(a.groups), a.arms, a.drift)
    except Exception as e:                                      # any failure: exit 2, nothing written (the merged dir is renamed last)
        print(f'retime_prices: FAILED: {type(e).__name__}: {e}', flush=True); return EXIT_FAIL
    summary(prov); return 0

def _split_keys(s):
    """'feat[_ef_v3],gbtrs[bw=1,r]' -> keys, splitting on commas OUTSIDE brackets"""
    out, cur, depth = [], '', 0
    for ch in str(s):
        if ch == '[': depth += 1
        elif ch == ']': depth -= 1
        if ch == ',' and depth == 0:
            if cur.strip(): out.append(cur.strip())
            cur = ''
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out

if __name__ == '__main__': sys.exit(main())
