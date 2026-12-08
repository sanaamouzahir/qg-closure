"""ml/nn2/sample.py — trajectory-independent NN2 records (training variants 2 and 3).

The target of the correction net, c*(u) = u* - G_hat(u), is computable for ANY iterate u once the step's fixed point u*
is known. So the training inputs need not come from running the iteration: we choose them. For every accepted step of
the base-scheme records (data/<split>/..., ml/training/datasets.py) this module
  1. recomputes u* exactly (stepmap.solve_exact from the accepted state, ~5-30 passes),
  2. builds a library of error fields e so that u = u* - e covers everything an iteration can produce:
       picard   the actual Picard iterates from the predictor (the on-policy base records)
       scaled   those same errors shrunk by lambda in [1e-3, 3] (what a net-corrected iterate looks like: same shape, smaller)
       smooth   the low-wavenumber part of the predictor error      (an iterate whose rough part was already removed)
       rough    the high-wavenumber part                            (the opposite)
       bump     a localized bump of width 4-16 cells at a random place (front-type errors: Burgers, bistable)
       random   random Fourier modes with a 1/k spectrum             (anything else)
  3. writes one record per sampled point: u, d = G_hat(u) - u, c*, the point's exact contraction q_loc = ||u*-G_hat(u)||/||u*-u||,
     and — for a fraction p_hist of the records — the quasi-Newton history (design B): the point is reached by one pass
     from another sampled point u_prev with a surrogate net of random quality rho in [0, 1.25]:
         u = G_hat(u_prev) + rho * (u* - G_hat(u_prev)),  D_prev = u - u_prev,  d_prev = G_hat(u_prev) - u_prev
     (rho = 0: plain Picard; rho = 1: a perfect net; rho > 1: an overshooting net).
Records with ||c*|| / ||d|| < q_min are dropped: below the gate the net is never called.
Guards (review 24 Oct; every skip COUNTED in meta.json, never silent):
  - Lvar 'lagged' (T6 split): G_hat is not a function of u -> the setting is skipped (skip_reason), no records;
  - the generator must be a constant-weight rHEM3 (meta scheme in BASE_SCHEMES, varstep off): its map is HEM3 whatever the
    spacing, with the history VALUES (fn, fm, fq, J f + f_t) taken from the record itself (stepmap.from_record);
  - the history times tm / tq are resolved from the record chain (u_{n-1} / u_{n-2} matched byte for byte to an earlier
    record's u_n or u_{n+1}) and RECORDED with a uniformity flag (1 uniform, 0 non-uniform, -1 unresolved: the ramp levels);
  - basin guard: |u* - u1| <= max(e_sharp, 1e-12 (1 + |u1|)) (stepmap.basin_ok), else the step is skipped (steps_skipped.basin);
  - velocity channel: features.velocity under velocity_convention (default 'transport_speed'), stored in meta / record_fields.

One dataset serves both designs: design A reads (u, d, ...) and ignores the history; design B reads the flag.

  python -m HighOrderIntegration.ml.nn2.sample generate <split> [--per-step 8] [--p-hist 0.6] [--q-min 0.02] [--limit K] [--workers W]
                                                     [--seed 0] [--families F3,F4] [--velocity-convention transport_speed|prescribed_only]
                                                     [--out-root DIR] [--max-missing-frac 0.01] [--max-errors 20] [--summary FILE.json]
  python -m HighOrderIntegration.ml.nn2.sample preflight <split> [--families ..] [--limit K] [--max-missing-frac 0.01] [--summary FILE.json]
  python -m HighOrderIntegration.ml.nn2.sample count <split> [--out-root DIR]
Missing base data (26 Oct, job 1903876): every planned base folder is classified (classify_source): 'source_empty' (0 step records,
no records.npz BY DESIGN) is a counted skip written to meta.json; 'base_missing' (folder / meta.json absent or unreadable, or
records.npz absent although step records are claimed) is listed, nothing is written (a resubmission retries it) and the split
continues; at the end of the split generate exits 1 if base_missing > --max-missing-frac of the planned settings or any unexpected
per-setting error occurred (errors are counted too; more than --max-errors aborts at once). preflight exits 2 above the limit.
Output: <out-root>/<split>/<family>/<run_label>/records.npz + meta.json; out-root default data/nn2_sampled (resumable: a setting
with meta.json is skipped). Pure numpy, CPU."""
import os, sys, json, time, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.linear.solvers import KrylovRational
from ...integrators.linear.banded import Banded
# the step map's linear back-end (26 Oct, approved): Banded = the data lane's own back-end (the base records were generated with it);
# 40-100x faster than KrylovRational (dense LU) on the step map, u* agrees to 6e-15, c* to round-off. Recorded in every meta.json as
# stepmap_backend; settings written before this change (job 1903876, kept on resume) carry no key = KrylovRational.
STEPMAP_BACKEND = Banded
PRE_CHANGE_BACKEND = 'KrylovRational'
from ...io.records import write_records, read_records
from ..training import splits
from .stepmap import from_record, basin_ok, check_map_ok, NotAFixedMap
from .features import velocity, check_convention, VELOCITY_DEFAULT

MODES = ('picard', 'scaled', 'smooth', 'rough', 'bump', 'random')
RECORD_KEYS = ('u', 'd', 'cstar', 'un', 'kappa', 'a', 'h', 'dx', 't', 'tm', 'tq', 'uniform', 'q_loc', 'e_norm', 'mode', 'lam', 'has_history',
               'D_prev', 'd_prev', 'rho', 'step')
BASE_SCHEMES = ('rHEM3', 'rHEM3-base')      # constant-weight generators (no varstep option): the map is HEM3 at any spacing
SKIP_REASONS = ('not_converged', 'basin', 'predictor_exact', 'nonfinite_source', 'nonfinite_iterate')
SOURCE_KEYS = ('un', 'um', 'uq', 'u1', 'uP', 'fn', 'fm', 'fq', 'h', 'dx', 't')   # the base-record arrays a step map reads
MAX_ERROR_FRAC = 0.005          # unexpected per-setting exceptions allowed per split (counted, listed); above = the split FAILS

def _nonfinite_error(e):
    """True for the numerical blow-up signatures of a diverging iterate (scipy/numpy refuse inf / nan, overflow traps)"""
    if isinstance(e, (FloatingPointError, np.linalg.LinAlgError)): return True
    m = str(e).lower(); return isinstance(e, ValueError) and ('inf' in m or 'nan' in m)

def default_root(): return os.path.join(paths.DATA, 'nn2_sampled')

def out_dir(split, family=None, root=None):
    base = os.path.join(root or default_root(), split); return os.path.join(base, family) if family else base

def history_times(recs):
    """[(tm, tq, uniform)] per record: tm / tq = the time of the record's u_{n-1} / u_{n-2}, found by an exact byte match among the
    states with a known time (every record's u_n at t, its u_{n+1} at t + h); nan and uniform = -1 when unresolved"""
    T = {}
    for r in recs:
        T.setdefault(np.asarray(r['un'], float).tobytes(), float(r['t'])); T.setdefault(np.asarray(r['u1'], float).tobytes(), float(r['t']) + float(r['h']))
    out = []
    for r in recs:
        tm = T.get(np.asarray(r['um'], float).tobytes(), np.nan); tq = T.get(np.asarray(r['uq'], float).tobytes(), np.nan); h = float(r['h'])
        if not (np.isfinite(tm) and np.isfinite(tq)): out.append((tm, tq, -1)); continue
        w1, w2 = (float(r['t']) - tm) / h, (tm - tq) / h
        out.append((tm, tq, int(abs(w1 - 1.0) <= 1e-9 and abs(w2 - 1.0) <= 1e-9)))
    return out

# ---------------------------------------------------------------- error-field library ----
def _lowpass(e, kcut):
    E = np.fft.rfft(e); E[kcut:] = 0.0; return np.fft.irfft(E, n=e.size)
def _bump(n, rng):
    c = rng.uniform(0, n); w = rng.uniform(4.0, 16.0); x = np.arange(n)
    dxp = np.minimum(np.abs(x - c), n - np.abs(x - c)); b = np.exp(-0.5 * (dxp / w) ** 2); return b / (np.abs(b).max() + 1e-300)
def _random_modes(n, rng, kmax=None):
    kmax = kmax or max(2, n // 4); k = np.arange(1, kmax + 1); ph = rng.uniform(0, 2 * np.pi, kmax); amp = rng.standard_normal(kmax) / k
    x = 2 * np.pi * np.arange(n) / n; e = sum(a * np.cos(kk * x + p) for a, kk, p in zip(amp, k, ph)); return e / (np.abs(e).max() + 1e-300)

def error_library(eP, picard_errors, rng, n_extra):
    """list of (e, mode_index, lam): the Picard iterates first, then n_extra sampled fields of random mode and amplitude"""
    n = eP.size; lib = [(e, 0, 1.0) for e in picard_errors]
    base = max(float(np.abs(eP).max()), 1e-300)
    for _ in range(n_extra):
        mode = rng.integers(1, len(MODES)); lam = float(10 ** rng.uniform(-3, 0.5))
        if mode == 1: src = picard_errors[rng.integers(len(picard_errors))]; e = lam * src
        elif mode == 2: e = lam * base * _lowpass(eP, max(2, n // 16)) / (np.abs(_lowpass(eP, max(2, n // 16))).max() + 1e-300)
        elif mode == 3: hp = eP - _lowpass(eP, max(2, n // 16)); e = lam * base * hp / (np.abs(hp).max() + 1e-300)
        elif mode == 4: e = lam * base * _bump(n, rng) * rng.choice([-1.0, 1.0])
        else: e = lam * base * _random_modes(n, rng)
        lib.append((e, mode, lam))
    return lib

def _kappa(eq, u):
    return np.asarray(eq.diffusivity(u) if hasattr(eq, 'diffusivity') else getattr(eq, 'k0', 1.0) * u ** 3, float)

# ---------------------------------------------------------------- one step -> records ----
def records_for_step(sm, r, rng, per_step=8, p_hist=0.6, q_min=0.02, step_index=0, velocity_convention=VELOCITY_DEFAULT, times=(np.nan, np.nan, -1)):
    """(records, info) of one base record; info['ok'] False with info['reason'] in SKIP_REASONS when the step gives none.
    Job 1904080 (26 Oct): a non-finite base state is 'nonfinite_source'; an iterate that blows up (exact-root Picard/Anderson or a
    sampled point; scipy lu_solve 'array must not contain infs or NaNs', identical on Banded and KrylovRational) is
    'nonfinite_iterate' -- counted per step, never an exception"""
    check_convention(velocity_convention)
    bad = [k for k in SOURCE_KEYS if k in r and not np.isfinite(np.asarray(r[k], float)).all()]
    if bad: return [], dict(ok=False, passes=0, reason='nonfinite_source', detail=f'non-finite {bad}')
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            return _records_for_step(sm, r, rng, per_step, p_hist, q_min, step_index, velocity_convention, times)
    except Exception as e:
        if not _nonfinite_error(e): raise
        return [], dict(ok=False, passes=-1, reason='nonfinite_iterate', detail=f'{type(e).__name__}: {e}')

def _records_for_step(sm, r, rng, per_step, p_hist, q_min, step_index, velocity_convention, times):
    eq = sm.p
    un = r['un']; h, dx, t1 = float(r['h']), float(r['dx']), float(r['t']) + float(r['h'])
    ustar, npass, ok = sm.solve_exact(r['u1'])
    if not np.isfinite(ustar).all(): return [], dict(ok=False, passes=npass, reason='nonfinite_iterate', detail='exact-root iterate not finite')
    if not ok: return [], dict(ok=False, passes=npass, reason='not_converged')
    bok, bdist = basin_ok(ustar, r['u1'], float(r['e_sharp']) if 'e_sharp' in r else None)
    if not bok: return [], dict(ok=False, passes=npass, reason='basin', basin_dist=bdist)
    uP = r['uP']; eP = ustar - uP
    if not np.isfinite(eP).all() or np.abs(eP).max() == 0: return [], dict(ok=False, passes=npass, reason='predictor_exact')
    # the Picard chain from the predictor: the on-policy base iterates
    pic = []; u = uP.copy()
    for j in range(8):
        e = ustar - u
        if np.linalg.norm(e) < 1e-9 * np.linalg.norm(eP): break
        pic.append(e); u = sm.G(u)
        if not (np.isfinite(u).all() and eq.admissible(u)): break
    if not pic: pic = [eP]
    lib = error_library(eP, pic, rng, max(0, per_step - min(3, len(pic))))
    lib = lib[:3] + lib[len(pic):] if len(pic) > 3 else lib                      # at most 3 raw Picard iterates per step
    out = []
    for e, mode, lam in lib[:per_step]:
        hist = rng.uniform() < p_hist
        if hist:
            u_prev = ustar - e
            if not eq.admissible(u_prev): continue
            g_prev = sm.G(u_prev)
            if not np.isfinite(g_prev).all(): continue
            d_prev = g_prev - u_prev; rho = 0.0 if rng.uniform() < 0.2 else float(rng.uniform(0.0, 1.25))
            u = g_prev + rho * (ustar - g_prev); D_prev = u - u_prev
        else:
            u = ustar - e; d_prev = np.zeros_like(u); D_prev = np.zeros_like(u); rho = -1.0
        if not eq.admissible(u): continue
        g = sm.G(u)
        if not np.isfinite(g).all(): continue
        d = g - u; cstar = ustar - g; nd = np.linalg.norm(d); ne = np.linalg.norm(ustar - u)
        if nd == 0 or ne == 0: continue
        q_loc = float(np.linalg.norm(cstar) / ne)
        if np.linalg.norm(cstar) / nd < q_min: continue
        out.append(dict(u=u, d=d, cstar=cstar, un=un, kappa=_kappa(eq, u), a=velocity(eq, u, t1, velocity_convention), h=h, dx=dx, t=float(r['t']),
                        tm=float(times[0]), tq=float(times[1]), uniform=int(times[2]), q_loc=q_loc, e_norm=float(ne), mode=int(mode), lam=float(lam),
                        has_history=int(hist), D_prev=D_prev, d_prev=d_prev, rho=rho, step=int(step_index)))
    return out, dict(ok=True, passes=npass, basin_dist=bdist, q_pred=float(np.linalg.norm(ustar - sm.G(uP)) / np.linalg.norm(eP)))

# ---------------------------------------------------------------- settings / splits ----
class BaseMissing(Exception):
    """a base-record setting folder the plan needs is absent / unreadable / claims records it does not hold (job 1903876, 26 Oct)"""

def classify_source(src_dir):
    """(status, reason) of one base-record setting folder, from file presence + meta.json only (no records are loaded):
         'ok'           meta.json readable and records.npz present
         'source_empty' meta.json readable, n_step_records == 0, no records.npz: BY DESIGN (io.records.write_records writes no
                        records.npz for an empty list; e.g. an Nt=4 run whose only step is the ramp start) -> a counted skip
         'base_missing' the folder / meta.json is absent or unreadable, or meta.json claims step records but records.npz is absent"""
    mp, rp = os.path.join(src_dir, 'meta.json'), os.path.join(src_dir, 'records.npz')
    if not os.path.isdir(src_dir): return 'base_missing', 'setting folder absent'
    if not os.path.exists(mp): return 'base_missing', 'meta.json absent (base run never finished writing)'
    try: meta = json.load(open(mp))
    except (OSError, ValueError) as e: return 'base_missing', f'meta.json unreadable ({type(e).__name__}: {e})'
    if os.path.exists(rp) and os.path.getsize(rp) > 0: return 'ok', None
    nsr = meta.get('n_step_records')
    if nsr is not None and int(nsr) == 0:
        return 'source_empty', f"base run has 0 step records (finished={meta.get('finished')}, fail={meta.get('fail')!r}): no records.npz by design"
    return 'base_missing', f'records.npz absent although meta.json gives n_step_records={nsr!r}'

def _done(d):
    """an output setting is finished when its meta.json parses and its records.npz exists whenever nrecords > 0 (a worker killed by
    Pool.terminate between the two writes, or mid-write, leaves a setting that is redone, never read as finished)"""
    mp = os.path.join(d, 'meta.json')
    if not os.path.exists(mp): return False
    try: m = json.load(open(mp))
    except (OSError, ValueError): return False
    return int(m.get('nrecords', 0) or 0) == 0 or os.path.exists(os.path.join(d, 'records.npz'))

def generate_setting(src_dir, split, per_step=8, p_hist=0.6, q_min=0.02, seed=0, verbose=True, velocity_convention=VELOCITY_DEFAULT, root=None):
    """src_dir: a base-record setting folder data/<split>/<family>/<label>; writes the sampled records of the same label.
    Raises BaseMissing (nothing written, so a resubmission retries it) when the base folder cannot be used; a by-design empty
    base run (classify_source 'source_empty') is a counted skip written to meta.json (skip_reason), as an unfinished one."""
    check_convention(velocity_convention)
    status, why = classify_source(src_dir)
    if status == 'base_missing': raise BaseMissing(why)
    if status == 'source_empty': recs, meta = [], json.load(open(os.path.join(src_dir, 'meta.json')))
    else:
        try: recs, meta = read_records(src_dir)
        except (OSError, ValueError, EOFError, KeyError) as e: raise BaseMissing(f'records.npz unreadable ({type(e).__name__}: {e})')
    fam = meta['family']; label = meta['label']
    d = os.path.join(out_dir(split, fam, root), label)
    if _done(d): return d
    base = dict(meta, source=src_dir, nrecords=0, sampled=False, velocity_convention=velocity_convention, stepmap_backend=STEPMAP_BACKEND.__name__)
    if status == 'source_empty':
        write_records(d, [], dict(base, skip_reason=f'source has no step records ({why})'))
        if verbose: print(f"  {fam} {label}: SKIPPED source_empty ({why})", flush=True)
        return d
    if not meta.get('finished') or not recs: write_records(d, [], dict(base, skip_reason='source not finished / no records')); return d
    gen = meta.get('scheme', 'rHEM3')
    if gen not in BASE_SCHEMES: write_records(d, [], dict(base, skip_reason=f'generator {gen!r} not a constant-weight rHEM3 {BASE_SCHEMES}')); return d
    eq = splits.make_equation(fam, meta['kwargs']); s = REGISTRY['rHEM3'](eq, backend=STEPMAP_BACKEND)
    try: check_map_ok(s)
    except NotAFixedMap as e: write_records(d, [], dict(base, skip_reason=str(e))); return d
    import zlib; rng = np.random.default_rng(seed + zlib.crc32(label.encode()) % 10 ** 6); out = []; t0 = time.time()
    skips = {k: 0 for k in SKIP_REASONS}; times = history_times(recs); bd = []; nf_detail = []
    for i, r in enumerate(recs):
        rs, info = records_for_step(from_record(s, r), r, rng, per_step, p_hist, q_min, i, velocity_convention, times[i])
        if not info['ok']:
            skips[info['reason']] += 1
            if info['reason'].startswith('nonfinite') and len(nf_detail) < 10: nf_detail.append(dict(step=i, reason=info['reason'], detail=info.get('detail')))
        if info.get('basin_dist') is not None and float(r['e_sharp']) > 0: bd.append(info['basin_dist'] / float(r['e_sharp']))
        out += rs
    fl = [t[2] for t in times]
    m = dict(meta, split_source=meta['split'], split=split, source=src_dir, nrecords=len(out), per_step=per_step, p_hist=p_hist, q_min=q_min,
             steps=len(recs), steps_failed=sum(skips.values()), steps_skipped=skips, steps_nonfinite_detail=nf_detail, steps_uniform=fl.count(1), steps_nonuniform=fl.count(0),
             steps_times_unresolved=fl.count(-1), basin_dist_over_e_sharp_max=(float(max(bd)) if bd else None), velocity_convention=velocity_convention,
             sampled=True, stepmap_backend=type(s.lin).__name__, **({'skip_reason': f'no step gave a record (steps skipped {skips})'} if not out else {}), wall=time.time() - t0, record_fields=dict(kind=fam, N=meta['Nt'], label=label, velocity_convention=velocity_convention))
    write_records(d, out, m)
    if verbose: print(f"  {fam} {label}: {len(out)} sampled records from {len(recs)} steps (skipped {skips}) ({time.time() - t0:.0f}s)", flush=True)
    return d

def source_dirs(split, families=None, limit=None, include_incomplete=False):
    """the base setting folders of a split; include_incomplete also returns folders WITHOUT meta.json (the plan then counts them as
    base_missing instead of dropping them silently)"""
    base = paths.data_dir(split); dirs = []
    if not os.path.isdir(base): return dirs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        if not os.path.isdir(os.path.join(base, fam)): continue
        for lab in sorted(os.listdir(os.path.join(base, fam))):
            dd = os.path.join(base, fam, lab)
            if not os.path.isdir(dd): continue
            if include_incomplete or os.path.exists(os.path.join(dd, 'meta.json')): dirs.append(dd)
    return dirs[:limit] if limit else dirs

HIGH_Q_FAMILIES = ('F4', 'F3', 'F6', 'F5')     # 26 Oct (approved): the high-q families are sampled first, in this order

def picard_per_step(src_dir):
    """the base run's measured Picard passes per accepted step, counters npicard / nsteps of its meta.json (the base meta holds
    no q); -1 when unreadable (sorted last in its family)"""
    try:
        c = json.load(open(os.path.join(src_dir, 'meta.json'))).get('counters', {}); return float(c.get('npicard', 0)) / max(1.0, float(c.get('nsteps', 0)))
    except (OSError, ValueError, TypeError): return -1.0

def order_high_q(dirs):
    """PURE ORDERING of the work list (nothing dropped, records unchanged: each setting's rng is seeded by its label alone):
    families HIGH_Q_FAMILIES first in that order, then every other family in name order; within a family the base run's Picard
    passes per step, highest first (ties: label). A job stopped early then already holds the high-q data."""
    rank = {f: i for i, f in enumerate(HIGH_Q_FAMILIES)}
    def key(dd):
        fam = os.path.basename(os.path.dirname(dd))
        return (rank.get(fam, len(rank)), '' if fam in rank else fam, -picard_per_step(dd), os.path.basename(dd))
    out = sorted(dirs, key=key); assert len(out) == len(dirs) and set(out) == set(dirs); return out

def family_filter(split, families, root=None):
    """the DELIBERATE family filter of a run (not a skip by error): per excluded family, its base settings, the ones already written
    by an earlier job (kept, still loaded by training) and the ones not sampled by this run"""
    if not families: return dict(families='all', excluded={})
    base = paths.data_dir(split); ex = {}
    for fam in (sorted(os.listdir(base)) if os.path.isdir(base) else []):
        if fam in families or not os.path.isdir(os.path.join(base, fam)): continue
        labs = [l for l in os.listdir(os.path.join(base, fam)) if os.path.isdir(os.path.join(base, fam, l))]
        w = sum(_done(os.path.join(out_dir(split, fam, root), l)) for l in labs)
        ex[fam] = dict(base_settings=len(labs), already_written_kept=int(w), not_sampled_by_this_run=len(labs) - int(w))
    return dict(families=list(families), excluded=ex, reason='deliberate family filter (--families), not a skip by error')

MAX_MISSING_FRAC = 0.01        # base_missing above this fraction of a split's planned settings = exit 1 (at the END of the split)
MAX_ERRORS = 20                  # unexpected per-setting exceptions: counted and the split continues; more than this = abort now

def preflight(split, families=None, limit=None, max_missing_frac=MAX_MISSING_FRAC, show=40):
    """classify every base setting folder the split will need (no records loaded); returns the summary dict"""
    dirs = source_dirs(split, families, limit, include_incomplete=True); cnt = {'ok': 0, 'source_empty': 0, 'base_missing': 0}; miss = []; empty = []
    for dd in dirs:
        s, why = classify_source(dd); cnt[s] += 1
        if s == 'base_missing': miss.append(dict(setting=dd, reason=why))
        elif s == 'source_empty': empty.append(dict(setting=dd, reason=why))
    n = len(dirs); frac = cnt['base_missing'] / n if n else 0.0
    ok = n > 0 and frac <= max_missing_frac
    print(f"nn2 preflight {split}: {n} base settings under {paths.data_dir(split)}: ok {cnt['ok']}, source_empty {cnt['source_empty']} "
          f"(by design: 0 step records, counted skip), base_missing {cnt['base_missing']} ({100 * frac:.2f}%, limit {100 * max_missing_frac:.2f}%) "
          f"-> {'PASS' if ok else 'REFUSED'}", flush=True)
    for m in miss[:show]: print(f"  MISSING  {m['setting']}  ({m['reason']})", flush=True)
    if len(miss) > show: print(f"  ... and {len(miss) - show} more missing", flush=True)
    return dict(split=split, n=n, counts=cnt, missing_frac=frac, max_missing_frac=max_missing_frac, ok=ok, missing=miss, source_empty=empty)

def _task(*a):
    """one setting in a worker: ('done', dir) | ('base_missing', src, reason) | ('error', src, traceback); never raises, so one bad
    setting can neither abort its Pool chunk (Pool.starmap dropped the rest of the chunk and raised only after EVERY chunk had
    finished: job 1903876 ran 41 h and then reported one FileNotFoundError for many abandoned settings)"""
    try:
        d = generate_setting(*a)
        try: m = json.load(open(os.path.join(d, 'meta.json')))
        except (OSError, ValueError): m = {}
        return ('done', d, dict(backend=m.get('stepmap_backend', PRE_CHANGE_BACKEND) if m else 'unknown', nrecords=int(m.get('nrecords', 0) or 0),
                                sampled=bool(m.get('sampled')), skip_reason=m.get('skip_reason'), steps_skipped=m.get('steps_skipped') or {}))
    except BaseMissing as e: return ('base_missing', a[0], str(e))
    except Exception:
        import traceback; return ('error', a[0], traceback.format_exc())

def generate(split, per_step=8, p_hist=0.6, q_min=0.02, limit=None, workers=1, seed=0, families=None, velocity_convention=VELOCITY_DEFAULT, root=None,
             max_missing_frac=MAX_MISSING_FRAC, max_errors=MAX_ERRORS, summary=None, max_error_frac=MAX_ERROR_FRAC):
    """returns the summary dict (summary['ok'] False = the caller exits 1); per-setting results are streamed (imap_unordered,
    chunksize 1), every base_missing / error is listed in the log and in the summary json (if summary is a path)"""
    check_convention(velocity_convention)
    dirs = order_high_q(source_dirs(split, families, limit, include_incomplete=True))
    fo = []
    for dd in dirs:
        f = os.path.basename(os.path.dirname(dd))
        if not fo or fo[-1][0] != f: fo.append([f, 0])
        fo[-1][1] += 1
    print(f"nn2 sample order (high-q families first, Picard passes per step highest first): {', '.join(f'{f} {n}' for f, n in fo)}", flush=True)
    print(f"nn2 sample: {len(dirs)} settings of {split} -> {out_dir(split, root=root)} (step-map back-end {STEPMAP_BACKEND.__name__}; velocity_convention {velocity_convention}; "
          f"threads OMP {os.environ.get('OMP_NUM_THREADS')} MKL {os.environ.get('MKL_NUM_THREADS')} OPENBLAS {os.environ.get('OPENBLAS_NUM_THREADS')})", flush=True)
    args = [(dd, split, per_step, p_hist, q_min, seed, True, velocity_convention, root) for dd in dirs]
    res = {'done': 0, 'base_missing': [], 'error': []}; aborted = False; by_backend = {}; no_rec = []; step_skips = {k: 0 for k in SKIP_REASONS}
    def take(r):
        nonlocal aborted
        if r[0] == 'done':
            res['done'] += 1; i = r[2]; by_backend[i['backend']] = by_backend.get(i['backend'], 0) + 1
            for k, v in i['steps_skipped'].items(): step_skips[k] = step_skips.get(k, 0) + int(v)
            if i['nrecords'] == 0: no_rec.append(dict(setting=r[1], reason=i['skip_reason'] or 'no records'))
            return
        res[r[0]].append(dict(setting=r[1], reason=r[2]))
        print(f"  {'MISSING BASE' if r[0] == 'base_missing' else 'ERROR'} {r[1]}: {r[2]}", flush=True)
        if len(res['error']) > max(max_errors, int(max_error_frac * len(dirs))): aborted = True
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            for r in pool.imap_unordered(_star, args, chunksize=1):
                take(r)
                if aborted: pool.terminate(); break
    else:
        for a in args:
            take(_task(*a))
            if aborted: break
    n = len(dirs); nm = len(res['base_missing']); ne = len(res['error']); frac = nm / n if n else 0.0
    ok = (not aborted) and ne <= max_error_frac * n and frac <= max_missing_frac and n > 0
    out = dict(split=split, n=n, done=res['done'], base_missing=nm, missing_frac=frac, max_missing_frac=max_missing_frac, errors=ne, max_error_frac=max_error_frac, aborted=aborted,
               settings_no_records=len(no_rec), settings_no_records_list=no_rec, steps_skipped_total=step_skips,
               ok=ok, missing=res['base_missing'], error_list=res['error'], out_root=out_dir(split, root=root),
               stepmap_backend=STEPMAP_BACKEND.__name__, settings_by_stepmap_backend=by_backend, family_filter=family_filter(split, families, root),
               stepmap_backend_note=f'settings written before the 26 Oct back-end change (no stepmap_backend key in meta.json) used {PRE_CHANGE_BACKEND}')
    print(f"nn2 sample {split} SUMMARY: {n} planned, {res['done']} written or done earlier, base_missing {nm} ({100 * frac:.2f}%, limit "
          f"{100 * max_missing_frac:.2f}%), errors {ne} (limit {100 * max_error_frac:.2f}%){' (ABORTED: more than %d)' % max_errors if aborted else ''} -> {'OK' if ok else 'FAILED'}; "
          f"step-map back-end now {STEPMAP_BACKEND.__name__}, settings by back-end {by_backend} (no key = {PRE_CHANGE_BACKEND}, before 26 Oct)", flush=True)
    print(f"nn2 sample {split} SKIPS: settings with no record {len(no_rec)}; steps skipped by reason {step_skips}", flush=True)
    if out['family_filter']['excluded']:
        print(f"nn2 sample {split} FAMILY FILTER (deliberate, not an error): families {out['family_filter']['families']}; excluded "
              f"{out['family_filter']['excluded']}", flush=True)
    if summary:
        os.makedirs(os.path.dirname(os.path.abspath(summary)), exist_ok=True)
        tmp = f'{summary}.tmp{os.getpid()}'; json.dump(out, open(tmp, 'w'), indent=1); os.replace(tmp, summary)
    return out

def _star(a): return _task(*a)

def load(split, families=None, max_settings=None, root=None):
    recs = []; base = out_dir(split, root=root)
    if not os.path.isdir(base): return recs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam)))[:max_settings]:
            dd = os.path.join(base, fam, lab)
            if not os.path.exists(os.path.join(dd, 'records.npz')): continue
            r, meta = read_records(dd); recs += r
    return recs

if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]; args = sys.argv[3:]
    def opt(name, default, cast=str): return cast(args[args.index(name) + 1]) if name in args else default
    root = opt('--out-root', None)
    fam = opt('--families', None); fams = fam.split(',') if fam else None; mmf = opt('--max-missing-frac', MAX_MISSING_FRAC, float)
    if cmd == 'generate':
        S = generate(split, opt('--per-step', 8, int), opt('--p-hist', 0.6, float), opt('--q-min', 0.02, float), opt('--limit', None, int), opt('--workers', 1, int),
                     opt('--seed', 0, int), fams, opt('--velocity-convention', VELOCITY_DEFAULT), root, mmf, opt('--max-errors', MAX_ERRORS, int), opt('--summary', None), opt('--max-error-frac', MAX_ERROR_FRAC, float))
        sys.exit(0 if S['ok'] else 1)
    elif cmd == 'status':          # 26 Oct (fix3): every planned setting already written? exit 0 = generate has nothing to do
        dirs = source_dirs(split, fams, opt('--limit', None, int), include_incomplete=True); done = todo = miss = 0
        for dd in dirs:
            st, _ = classify_source(dd)
            if st == 'base_missing': miss += 1; continue
            if _done(os.path.join(out_dir(split, os.path.basename(os.path.dirname(dd)), root), os.path.basename(dd))): done += 1
            else: todo += 1
        print(f'nn2 sample status {split}: {len(dirs)} planned, {done} written, {todo} to write, {miss} base_missing', flush=True)
        sys.exit(0 if todo == 0 else 3)
    elif cmd == 'preflight':
        P = preflight(split, fams, opt('--limit', None, int), mmf)
        if opt('--summary', None):
            sp = opt('--summary', None); os.makedirs(os.path.dirname(os.path.abspath(sp)), exist_ok=True); json.dump(P, open(sp, 'w'), indent=1)
        sys.exit(0 if P['ok'] else 2)
    elif cmd == 'count':
        R = load(split, root=root); print(split, 'sampled records', len(R), 'with history', sum(int(r['has_history']) for r in R))
    else: raise SystemExit(f'unknown command {cmd!r} (generate | count)')
