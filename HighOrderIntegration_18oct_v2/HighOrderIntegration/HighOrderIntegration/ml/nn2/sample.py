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
                                                     [--out-root DIR]
  python -m HighOrderIntegration.ml.nn2.sample count <split> [--out-root DIR]
Output: <out-root>/<split>/<family>/<run_label>/records.npz + meta.json; out-root default data/nn2_sampled (resumable: a setting
with meta.json is skipped). Pure numpy, CPU."""
import os, sys, json, time, numpy as np
from ... import paths
from ...integrators.registry import REGISTRY
from ...integrators.linear.solvers import KrylovRational
from ...io.records import write_records, read_records
from ..training import splits
from .stepmap import from_record, basin_ok, check_map_ok, NotAFixedMap
from .features import velocity, check_convention, VELOCITY_DEFAULT

MODES = ('picard', 'scaled', 'smooth', 'rough', 'bump', 'random')
RECORD_KEYS = ('u', 'd', 'cstar', 'un', 'kappa', 'a', 'h', 'dx', 't', 'tm', 'tq', 'uniform', 'q_loc', 'e_norm', 'mode', 'lam', 'has_history',
               'D_prev', 'd_prev', 'rho', 'step')
BASE_SCHEMES = ('rHEM3', 'rHEM3-base')      # constant-weight generators (no varstep option): the map is HEM3 at any spacing
SKIP_REASONS = ('not_converged', 'basin', 'predictor_exact')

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
    """(records, info) of one base record; info['ok'] False with info['reason'] in SKIP_REASONS when the step gives none"""
    check_convention(velocity_convention)
    eq = sm.p; un = r['un']; h, dx, t1 = float(r['h']), float(r['dx']), float(r['t']) + float(r['h'])
    ustar, npass, ok = sm.solve_exact(r['u1'])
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
def generate_setting(src_dir, split, per_step=8, p_hist=0.6, q_min=0.02, seed=0, verbose=True, velocity_convention=VELOCITY_DEFAULT, root=None):
    """src_dir: a base-record setting folder data/<split>/<family>/<label>; writes the sampled records of the same label"""
    check_convention(velocity_convention)
    recs, meta = read_records(src_dir); fam = meta['family']; label = meta['label']
    d = os.path.join(out_dir(split, fam, root), label)
    if os.path.exists(os.path.join(d, 'meta.json')): return d
    base = dict(meta, source=src_dir, nrecords=0, sampled=False, velocity_convention=velocity_convention)
    if not meta.get('finished') or not recs: write_records(d, [], dict(base, skip_reason='source not finished / no records')); return d
    gen = meta.get('scheme', 'rHEM3')
    if gen not in BASE_SCHEMES: write_records(d, [], dict(base, skip_reason=f'generator {gen!r} not a constant-weight rHEM3 {BASE_SCHEMES}')); return d
    eq = splits.make_equation(fam, meta['kwargs']); s = REGISTRY['rHEM3'](eq, backend=KrylovRational)
    try: check_map_ok(s)
    except NotAFixedMap as e: write_records(d, [], dict(base, skip_reason=str(e))); return d
    import zlib; rng = np.random.default_rng(seed + zlib.crc32(label.encode()) % 10 ** 6); out = []; t0 = time.time()
    skips = {k: 0 for k in SKIP_REASONS}; times = history_times(recs); bd = []
    for i, r in enumerate(recs):
        rs, info = records_for_step(from_record(s, r), r, rng, per_step, p_hist, q_min, i, velocity_convention, times[i])
        if not info['ok']: skips[info['reason']] += 1
        if info.get('basin_dist') is not None and float(r['e_sharp']) > 0: bd.append(info['basin_dist'] / float(r['e_sharp']))
        out += rs
    fl = [t[2] for t in times]
    m = dict(meta, split_source=meta['split'], split=split, source=src_dir, nrecords=len(out), per_step=per_step, p_hist=p_hist, q_min=q_min,
             steps=len(recs), steps_failed=sum(skips.values()), steps_skipped=skips, steps_uniform=fl.count(1), steps_nonuniform=fl.count(0),
             steps_times_unresolved=fl.count(-1), basin_dist_over_e_sharp_max=(float(max(bd)) if bd else None), velocity_convention=velocity_convention,
             sampled=True, wall=time.time() - t0, record_fields=dict(kind=fam, N=meta['Nt'], label=label, velocity_convention=velocity_convention))
    write_records(d, out, m)
    if verbose: print(f"  {fam} {label}: {len(out)} sampled records from {len(recs)} steps (skipped {skips}) ({time.time() - t0:.0f}s)", flush=True)
    return d

def source_dirs(split, families=None, limit=None):
    base = paths.data_dir(split); dirs = []
    if not os.path.isdir(base): return dirs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam))):
            dd = os.path.join(base, fam, lab)
            if os.path.exists(os.path.join(dd, 'meta.json')): dirs.append(dd)
    return dirs[:limit] if limit else dirs

def generate(split, per_step=8, p_hist=0.6, q_min=0.02, limit=None, workers=1, seed=0, families=None, velocity_convention=VELOCITY_DEFAULT, root=None):
    check_convention(velocity_convention)
    dirs = source_dirs(split, families, limit)
    print(f"nn2 sample: {len(dirs)} settings of {split} -> {out_dir(split, root=root)} (velocity_convention {velocity_convention})", flush=True)
    args = [(dd, split, per_step, p_hist, q_min, seed, True, velocity_convention, root) for dd in dirs]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, args)
    else:
        for a in args: generate_setting(*a)
    return out_dir(split, root=root)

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
    if cmd == 'generate':
        fam = opt('--families', None)
        generate(split, opt('--per-step', 8, int), opt('--p-hist', 0.6, float), opt('--q-min', 0.02, float), opt('--limit', None, int), opt('--workers', 1, int),
                 opt('--seed', 0, int), fam.split(',') if fam else None, opt('--velocity-convention', VELOCITY_DEFAULT), root)
    elif cmd == 'count':
        R = load(split, root=root); print(split, 'sampled records', len(R), 'with history', sum(int(r['has_history']) for r in R))
    else: raise SystemExit(f'unknown command {cmd!r} (generate | count)')
