"""benchmark/group.py — the benchmark of one group (splits.py setting list x a list of schemes), one (setting, scheme) pair
per array task. Replaces the heredoc of scripts/orcd_benchmark.sbatch and scripts/run_group.sh.

  python -m HighOrderIntegration.benchmark.group count <group> "<scheme> <scheme> ..."      -> number of pairs (the array size)
  python -m HighOrderIntegration.benchmark.group list  <group> "<schemes>"                  -> index, scheme, setting, ladder
  python -m HighOrderIntegration.benchmark.group run   <group> "<schemes>" <index>          -> rows of pair <index>
  python -m HighOrderIntegration.benchmark.group all   <group> "<schemes>"                  -> every pair, serially
  per-setting mode (Sanaa, 20 Oct; one task = one setting, ALL its schemes in one process, one reference; see run_setting):
  python -m HighOrderIntegration.benchmark.group count-settings <group> "<schemes>" [Mmax]   -> number of setting tasks
  python -m HighOrderIntegration.benchmark.group list-settings  <group> "<schemes>" [Mmax]   -> task, setting index, setting, schemes
  python -m HighOrderIntegration.benchmark.group run-setting    <group> "<schemes>" <index> [Mmax]   -> rows of every scheme

Ladder (Sanaa ruling, 18 Oct evening; supersedes the 18:30 splits-ladder ruling): every constant-step benchmark runs the
CAMPAIGN ladder Nt = Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER = (4, 2^15), whatever ladder the
splits.py setting carries (splits ladders are for data generation and validation only; no benchmark table is built from
them). Each Nt is one protocols.run_one (frozen rules: ramp start, Radau reference, counted cost); the protocol's stop rule
is kept: stop once err <= FLOOR at two stable points. After the ladder the largest stable step is bisected
(protocols.stability_limit) and stored by protocols.save_limit in results/testing/json/limits/<group>/ (read by figures.fig_D).
Adaptive settings ('tol', ...) run protocols.run_adaptive per tolerance. Resumable: an Nt whose row file already exists is
read, not rerun, and when every rung was read and the limits file exists the bisection is not redone (review L2).
Forced rerun (Sanaa R6: wall rows at M >= 512 are redone after the v5 banded solver): HOI_RERUN_MMIN=<M> reruns and
overwrites every rung of settings with M >= <M> (and redoes the bisection); unset = resume as above.
References (comparator-lane spec §1, R13): refcache.prepare installs the setting's reference before the ladder - the cache file
at M >= 512 (orcd_refcache.sbatch; missing = error), else Radau computed in the task (banded Jacobian; dense on F5) with the
floor solve at rtol 1e-10; F3 sindecay n = 0 too (Sanaa ruling 2026-10-20, option A: Radau error reference; the Cole-Hopf series is
recorded beside it as err_coleHopf / ref_coleHopf_dist). Its provenance goes on every row.
Measurements (comparator-lane spec §0/§2/§3; benchmark/instrument.py): every row = the minimum-wall run of REPEATS timed runs
after WARMUP discarded ones (counts identical across runs, checked), with the per-primitive timers t_*, the measured weights,
the timer overhead, the start-up wall, q_loc, the environment and the net manifest; the final state .npz under
results/testing/npz/states/<group>/ (snapshots, 65 frames, on T0campaign M <= 512 only). Each saved row passes
instrument.check_row (the §0 checklist) or the task stops with RowCheckError. Unstable rungs are rows (stable=False, reason).
Ladder stop: two stable rungs with err <= FLOOR (1e-9). T0 (= T0campaign) is not paired; T3 pairs only its settings that are
not in T3sweep (DUPLICATE_OF).
v5 (Sanaa, 19 Oct): phi-actions are sparse (shift-and-invert Arnoldi on banded solves) and every local family has a stencil
Jacobian, so ETDRK4 and EXPRB43 run the full ladder; only EXPRB43 on F5 (dense Jacobian: global coupling) stays at M <= 512.

Start fields (v5 merge, 19 Oct): every constant-step row carries the start's own measured counters nf_start, nft_start, nJ_start,
nL_start, nS_start, nMAC_start (Counters.start_counts, snapshotted by Integrator.advance at the end of the start) and
cost_start / cost_start1d / cost_start3d = cost.reprice of them (protocols.start_fields); no start cost is derived from
another currency or assumed. With them cost.steady_rows forms the steady cost exactly in every currency."""
import os, sys, csv, math, json, time, numpy as np
from ..ml.training import splits
from ..integrators import registry
from .protocols import run_one, run_adaptive, save_row, save_limit, stability_limit, FLOOR
from ..io.naming import run_label
from .. import paths
from . import refcache, instrument
from .cost import limit_path
from ..io.naming import physics_label

DENSE_CAP = {'EXPRB43': ('F5',)}; DENSE_CAP_MAX_M = 512      # (scheme, families) with a dense n x n object left: only to M = 512 (v5, 19 Oct)

def campaign_ladder():
    """the benchmark ladder: Nmin, 2 Nmin, ... <= Nmax with (Nmin, Nmax) = splits.CAMPAIGN_LADDER"""
    nmin, nmax = splits.CAMPAIGN_LADDER; out = []; N = int(nmin)
    while N <= nmax: out.append(N); N *= 2
    return out

DUPLICATE_OF = {'T3': 'T3sweep', 'T0': 'T0campaign'}     # R13: T0 dropped (= T0campaign); T3 = its settings not already in T3sweep

def _dup_labels(group):
    other = DUPLICATE_OF.get(group)
    if not other: return set()
    return {f"{physics_label(splits.make_equation(f, kw))}__N{kw.get('M', 128)}" for f, kw, _ in splits.settings(other)}

def pairs(group, schemes):
    """[(setting index, (family, kwargs, ladder), scheme)] in a fixed order: settings outer, schemes inner; dense-phi
    EXPRB43 is not paired with F5 settings of M > 512 (its dense Jacobian; v5); a setting that already belongs to the group
    named in DUPLICATE_OF is not paired (the same rows would be computed twice; R13)"""
    S = splits.settings(group); dup = _dup_labels(group)
    keep = [(i, st) for i, st in enumerate(S) if f"{physics_label(splits.make_equation(st[0], st[1]))}__N{st[1].get('M', 128)}" not in dup]
    return [(i, st, s) for i, st in keep for s in schemes if not (st[0] in DENSE_CAP.get(s, ()) and int(st[1].get('M', 128)) > DENSE_CAP_MAX_M)]

def _row_path(label, scheme, group):
    return os.path.join(paths.rows_dir(group), f'{label}__{scheme}.csv')

def _read_row(path):
    with open(path, newline='') as fh: r = next(csv.DictReader(fh))
    err = float(r['err']); return dict(err=err, N=int(r['N']), dt=float(r['dt']), stable=r['stable'] == 'True', rejected_regime=r.get('rejected_regime') == 'True')

REPEATS = int(os.environ.get('HOI_TIMING_REPEATS', 3)); WARMUP = int(os.environ.get('HOI_TIMING_WARMUP', 1))   # spec §3: warm-up discarded, 3 repeats, minimum
SNAPSHOT_GROUPS = ('T0campaign',); SNAPSHOT_MMAX = 512; NSNAP = 65                                            # spec §2: snapshots on T0campaign, M <= 512 only
_TIMING_EXCLUDE = ('wall', 'w_ft')

def _instrumented(scheme, run, snapshot_times=None):
    """run() (a protocols call that builds the integrator through the registry) with the integrator instrumented:
    timers on the counted primitives, the wall split, the nets it loads -> (row, integrator, timers, loaded model files)"""
    from ..integrators.sanaa import rhem2, rhem3
    make = registry.REGISTRY[scheme]; box = {}; loaded = []; orig = (rhem2.model_path, rhem3.model_path)
    def mp(name):
        p = paths.model_path(name); loaded.append(p); return p
    def factory(p, **kw):
        rhem2.model_path = rhem3.model_path = mp
        try: s = make(p, **kw)
        finally: rhem2.model_path, rhem3.model_path = orig
        T = instrument.Timers(); instrument.install(s, T); instrument.hook_wall(s, snapshot_times); box.update(s=s, T=T); return s
    registry.REGISTRY[scheme] = factory
    try: row = run()
    finally: registry.REGISTRY[scheme] = make
    return row, box['s'], box['T'], loaded

def _counts_equal(a, b):
    from ..integrators.base import Counters
    same = lambda x, y: (x == y) or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
    return all(same(a.get(k), b.get(k)) for k in Counters.FIELDS if k not in _TIMING_EXCLUDE) and same(a['err'], b['err'])

def measured_row(eq, scheme, run, group=None, refprov=None, adaptive=False):
    """one benchmark row with the comparator-lane measurements: WARMUP discarded runs + REPEATS timed runs (the minimum
    wall is reported, its timers / weights with it; the counts must agree across all runs), the reference provenance,
    the environment, the net manifest, the final state (.npz) and on T0campaign M <= 512 the 65 snapshots (q_loc / dt_cap /
    reason come from protocols.run_one, v5 core)"""
    M = int(getattr(eq, 'M', eq.n)); snap = (not adaptive) and group in SNAPSHOT_GROUPS and M <= SNAPSHOT_MMAX
    times = np.linspace(0.0, eq.T, NSNAP) if snap else None; runs = []; nrun = WARMUP + max(REPEATS, 1)
    for k in range(nrun):
        runs.append(_instrumented(scheme, run, times if k == nrun - 1 else None))
    timed = runs[WARMUP:]
    best = min(timed, key=lambda x: float(x[0]['wall'])); row, s, T, loaded = best; row = dict(row)
    row.update(instrument.timing_fields(s, T, row))
    row['wall_reps'] = json.dumps([float(x[0]['wall']) for x in timed]); row['wall_warmup'] = float(runs[0][0]['wall']) if WARMUP else math.nan
    row['n_repeats'] = len(timed); row['repeat_counts_identical'] = all(_counts_equal(runs[0][0], x[0]) for x in runs)
    row.update(instrument.env_fields()); row['net_manifest'] = instrument.manifest_hash(loaded); row.update(refprov or {})
    row.setdefault('q_loc', None); row.setdefault('dt_cap', None)             # adaptive rows: no envelope (core: constant-step rows)
    if 'rejected_regime' not in row:               # adaptive rows (protocols.run_adaptive sets none; check_row requires it, 20 Oct):
        row['rejected_regime'] = bool(float(row.get('nsubfb') or 0) > 0.5 * max(int(row.get('nsteps') or 0), 1))   # run_one's definition
    bw = getattr(eq, 'jac_bw', None); row['jac_bw'] = -1 if bw is None else int(bw)
    ns = int(row.get('nsteps') or 0); nJs = row.get('nJ_start')
    row['nJ_per_step'] = (float(row['nJ']) - float(nJs)) / ns if (ns > 0 and nJs is not None and np.isfinite(float(nJs))) else math.nan
    if scheme == 'EXPRB43' and not adaptive:
        from ..equations import operators as op
        row['nJ_per_step_expected'] = float(op.comb_period(eq.n, bw) if bw is not None else eq.n)
    if group:
        snap_s = runs[-1][1]                        # the run that recorded the snapshots (the counts are identical across runs)
        u = getattr(s, '_u_final', None); d = paths.results_dir('testing', 'npz', 'states', group); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{row['label']}__{scheme}.npz")
        np.savez_compressed(p, u=np.asarray(u) if u is not None else np.zeros(0), err=row['err'], T=eq.T, Nt=row.get('Nt', 0), stable=row['stable'])
        row['state_path'] = p
        if snap:
            d = paths.results_dir('testing', 'npz', 'snapshots', group); os.makedirs(d, exist_ok=True); sn = getattr(snap_s, '_snaps', {})
            ts = sorted(sn); p = os.path.join(d, f"{row['label']}__{scheme}.npz")
            np.savez_compressed(p, t=np.array(ts), u=np.array([sn[t] for t in ts]) if ts else np.zeros((0, eq.n)))
            row['snapshot_path'] = p; row['n_snapshots'] = len(ts)
    return row

def run_one_counted(eq, scheme, Nt, group=None, refprov=None):
    """protocols.run_one (frozen rules) under the comparator-lane measurements (measured_row)"""
    return measured_row(eq, scheme, lambda: run_one(eq, scheme, Nt), group=group, refprov=refprov)

def run_adaptive_counted(eq, scheme, tol, group=None, refprov=None):
    return measured_row(eq, scheme, lambda: run_adaptive(eq, scheme, tol), group=group, refprov=refprov, adaptive=True)

def _save_checked(r, group):
    p = save_row(r, group); instrument.check_row(r); return p      # the row is on disk first; a failed checklist then stops the task loudly

def run_pair(group, setting, scheme, verbose=True, floor=None):
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw)
    refprov = refcache.prepare(eq)                                   # cache at M >= 512 (else computed here), floor + provenance
    if verbose: print(f"  reference {refprov['ref_kind']} {refprov['ref_path']} floor {refprov['ref_floor']:.2e}", flush=True)
    _scheme_ladder(group, eq, lad, scheme, refprov, verbose=verbose, floor=floor)

def _scheme_ladder(group, eq, lad, scheme, refprov, verbose=True, floor=None):
    """the rows of one scheme on one setting whose reference is installed in eq (refprov = refcache.prepare(eq)): the CAMPAIGN
    ladder + the bisection, or the tolerances of an adaptive setting. Shared by run_pair (per-pair mode) and run_setting
    (per-setting mode), so both write the same rows, states, snapshots and limits."""
    floor = FLOOR if floor is None else floor
    os.makedirs(paths.rows_dir(group), exist_ok=True)
    if lad and lad[0] == 'tol':
        for tol in lad[1:]:
            r = run_adaptive_counted(eq, scheme, tol, group=group, refprov=refprov); p = _save_checked(r, group)
            if verbose: print(f'  {scheme} tol={tol:g} err={r["err"]:.2e} C={r["cost"]:.0f} -> {os.path.basename(p)}', flush=True)
        return
    M = int(getattr(eq, 'M', eq.n)); rerun = _rerun(M)
    nbelow = 0; rows = []; all_kept = True
    for Nt in campaign_ladder():
        path = _row_path(run_label(eq, Nt=Nt), scheme, group)
        if os.path.exists(path) and not rerun: r = _read_row(path); how = 'kept'
        else: r = run_one_counted(eq, scheme, Nt, group=group, refprov=refprov); _save_checked(r, group); how = 'rerun' if rerun else 'run'; all_kept = False
        rows.append(r)                                               # unstable rungs are rows too (stable=False, q_loc, reason; v5 core): never dropped
        if verbose: print(f'  {scheme:16s} Nt={Nt:5d} err={r["err"]:.2e} ({how})', flush=True)
        if r['stable'] and not r['rejected_regime'] and r['err'] <= floor:
            nbelow += 1
            if nbelow >= 2: break                                    # spec §1: stop at two stable rungs below the floor
    lp = limit_path(group, physics_label(eq), M, scheme)
    if all_kept and _limit_ok(lp):
        if verbose: print(f'  {scheme:16s} limit kept -> {os.path.basename(lp)}', flush=True)
        return
    lim = stability_limit(eq, scheme, rows); p = save_limit(lim, eq, scheme, group)
    if verbose: print(f'  {scheme:16s} dt_max={lim["dt_max"]:.4e} capped={lim["capped"]} -> {os.path.basename(p)}', flush=True)

def _limit_ok(lp):
    """a limits file that exists AND parses (a killed / preempted task may have left a truncated one: then the bisection is redone)"""
    if not os.path.exists(lp): return False
    try:
        with open(lp) as fh: return 'dt_max' in json.load(fh)
    except (ValueError, OSError): return False

def _rerun(M):
    mmin = os.environ.get('HOI_RERUN_MMIN', '').strip()
    return bool(mmin) and M >= int(mmin)

# ---------------- per-setting mode (Sanaa, 20 Oct): one task = one setting x ALL its schemes, one process ----------------
# Spec §3 "one process, one back-end, one build for all schemes": the equation is built once and its reference (refcache.prepare:
# the cache at M >= 512, else Radau + the floor solve in the process) is installed ONCE and shared by every scheme; each scheme
# then runs _scheme_ladder, the per-pair code path, so the rows / states / snapshots / limits are the same files with the same
# non-timing values as the per-pair mode. A scheme that raises is recorded as a failure row (results/testing/csv/failures/
# <group>/, NOT in the rows folder, so no table reads it) and the task goes on with the next scheme; the command exits 1 at the
# end when any scheme failed. A scheme that finished gets a done marker (results/testing/json/done/<group>/; a failure row of
# the same scheme is then superseded: the marker names it); a resubmitted task skips the marked schemes (and builds no
# reference when all are marked), the others resume rung by rung as in the per-pair mode. HOI_RERUN_MMIN forces a rerun
# regardless of the marker, as it does for the rungs.
def setting_tasks(group, schemes, mmax=None):
    """[(setting index, setting, [schemes])]: the settings of pairs(group, schemes) (same exclusions) in splits order, each with
    its paired schemes in the given order; mmax keeps only the settings with M <= mmax (e.g. 256: no reference cache needed)"""
    out = {}; order = []
    for i, st, s in pairs(group, schemes):
        if mmax is not None and int(st[1].get('M', 128)) > int(mmax): continue
        if i not in out: out[i] = (st, []); order.append(i)
        out[i][1].append(s)
    return [(i, out[i][0], out[i][1]) for i in order]

def _setting_file(kind, group, eq, scheme):
    ext, sub = {'done': ('json', 'done'), 'failure': ('csv', 'failures')}[kind]
    return os.path.join(paths.results_dir('testing', ext, sub, group), f"{physics_label(eq)}__N{int(getattr(eq, 'M', eq.n))}__{scheme}.{ext}")

def done_path(group, eq, scheme): return _setting_file('done', group, eq, scheme)
def failure_path(group, eq, scheme): return _setting_file('failure', group, eq, scheme)

def _write_failure(group, eq, scheme, index, exc, tb):
    from ..io.records import write_row
    row = dict(group=group, setting_index=index, label=physics_label(eq), family=eq.family, M=int(getattr(eq, 'M', eq.n)), scheme=scheme,
               error_type=type(exc).__name__, error=str(exc)[:2000], traceback=tb[-4000:], time=time.strftime('%Y-%m-%d %H:%M:%S'))
    row.update(instrument.env_fields()); p = failure_path(group, eq, scheme); write_row(p, row); return p

def run_setting(group, setting, schemes, verbose=True, floor=None, index=None):
    """every scheme of one setting in this process (per-setting mode); returns [(scheme, failure-row path)] of the failed ones"""
    import traceback
    fam, kw, lad = setting; eq = splits.make_equation(fam, kw); M = int(getattr(eq, 'M', eq.n)); rerun = _rerun(M)
    todo = [s for s in schemes if rerun or not os.path.exists(done_path(group, eq, s))]
    for s in schemes:
        if s not in todo and verbose: print(f'  {s:16s} done (marker kept) -> skipped', flush=True)
    if not todo: return []
    failed = []
    try: refprov = refcache.prepare(eq)                              # ONE reference for all schemes of the setting
    except Exception as e:
        tb = traceback.format_exc(); print(tb, file=sys.stderr, flush=True)
        return [(s, _write_failure(group, eq, s, index, e, tb)) for s in todo]
    if verbose: print(f"  reference {refprov['ref_kind']} {refprov['ref_path']} floor {refprov['ref_floor']:.2e}", flush=True)
    for s in todo:
        t0 = time.perf_counter()
        try: _scheme_ladder(group, eq, lad, s, refprov, verbose=verbose, floor=floor)
        except Exception as e:
            tb = traceback.format_exc(); print(f'  {s:16s} FAILED: {type(e).__name__}: {e}\n{tb}', file=sys.stderr, flush=True)
            failed.append((s, _write_failure(group, eq, s, index, e, tb))); continue
        fp = failure_path(group, eq, s); dp = done_path(group, eq, s); os.makedirs(os.path.dirname(dp), exist_ok=True)
        tmp = f'{dp}.tmp{os.getpid()}'
        with open(tmp, 'w') as fh:
            json.dump(dict(group=group, setting_index=index, label=physics_label(eq), M=M, scheme=s, wall_s=time.perf_counter() - t0,
                           git_hash=instrument.git_hash(), time=time.strftime('%Y-%m-%d %H:%M:%S'),
                           supersedes_failure=fp if os.path.exists(fp) else '', node=instrument.env_fields()['node'], cpu_model=instrument.cpu_model()), fh)
        os.replace(tmp, dp)                                          # atomic: a marker exists only for a finished scheme
        if verbose: print(f'  {s:16s} done in {time.perf_counter() - t0:.0f} s', flush=True)
    return failed

def _mmax(argv, k):
    return int(argv[k]) if len(argv) > k and argv[k] not in ('', 'all') else None

def main(argv):
    cmd, group, schemes = argv[0], argv[1], argv[2].split()
    for s in schemes:
        if s not in registry.REGISTRY: raise SystemExit(f'unknown scheme {s!r} (not in integrators/registry.py)')
    if cmd in ('count-settings', 'list-settings', 'run-setting'):     # per-setting mode: <index> = setting task, optional [Mmax]
        S = setting_tasks(group, schemes, _mmax(argv, 4 if cmd == 'run-setting' else 3))
        if cmd == 'count-settings': print(len(S)); return
        if cmd == 'list-settings':
            for k, (i, (fam, kw, lad), ss) in enumerate(S): print(k, i, fam, kw, ' '.join(ss))
            return
        k = int(argv[3])
        if not 0 <= k < len(S): raise SystemExit(f'index {k} out of range: group {group} has {len(S)} settings with these schemes')
        i, st, ss = S[k]; print(f'setting task {k}/{len(S)}: setting {i} {st[0]} {st[1]} schemes [{" ".join(ss)}]', flush=True)
        failed = run_setting(group, st, ss, index=i)
        if failed:
            print(f'setting task {k}: {len(failed)} of {len(ss)} schemes FAILED: ' + ', '.join(f'{s} -> {p}' for s, p in failed), file=sys.stderr, flush=True)
            raise SystemExit(1)
        return
    P = pairs(group, schemes)
    if cmd == 'count': print(len(P))
    elif cmd == 'list':
        for k, (i, (fam, kw, lad), s) in enumerate(P): print(k, s, i, fam, kw, lad)
    elif cmd == 'run':
        k = int(argv[3])
        if not 0 <= k < len(P): raise SystemExit(f'index {k} out of range: group {group} x {len(schemes)} schemes has {len(P)} pairs')
        i, st, s = P[k]; print(f'pair {k}/{len(P)}: setting {i} {st[0]} {st[1]} scheme {s}', flush=True); run_pair(group, st, s)
    elif cmd == 'all':
        for k, (i, st, s) in enumerate(P): print(f'pair {k}/{len(P)}', flush=True); run_pair(group, st, s)
    else: raise SystemExit(__doc__)

if __name__ == '__main__': main(sys.argv[1:])
