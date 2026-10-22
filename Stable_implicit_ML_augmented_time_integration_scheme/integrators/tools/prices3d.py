"""integrators.tools.prices3d -- the per-key price table of the 3-D lane, measured COMPONENT BY COMPONENT (the 1-D rule):
one price (seconds per call) for every key the ledger (tools/ledger3d.py) counts, per (case, resolution N, GPU model), so
that the cost of any run is   T_model = sum_k n_k pi_k (s),   Cmeas = T_model / pi_f   (never a wall).

Keys and how each is measured, each BY ITSELF at a fixed realistic state u0 with v = f(u0):
  f, jv, hv, L_apply, admissible, kappa, speed       one call
  L_form[3d]                                         forming L at a new point (the adapter's Lmake, without set-ups)
  axpy / scale / norm / dot / vop [n = 5 N^3]        one vector operation of the state size
  rfft3[N=N]                                         one real 3-D FFT of an N^3 field
  solve_setup_<r|c>                                  the set-up of a new shift on a NEW L (L3D._setup: the multigrid's
                                                     Jacobi diagonal), timed on fresh L objects
  gmres_it_<r|c>, solve_<r|c>                        the shifted solve (I - g dt L) w = v split as t = a + b k by a least-
                                                     squares fit over converged solves at several dt (k = their GMRES
                                                     iterations): b = the price of ONE GMRES iteration (one V-cycle, one
                                                     operator application, its orthogonalisation), a = the per-solve
                                                     overhead (right side, energy-row reduction, final true residual);
                                                     the fit's points and residual are written beside the price
  feat[<builder>], nn[<net>]                         through `extra` (ml3d/nnprice.py): one feature build on precomputed
                                                     kappa / speed fields (net of them), one forward pass of a net
Protocol (the rhs.jaxfluids_heat._unit_costs protocol): one warm call (compiles), then 11 timed calls per round, 3
interleaved rounds, price = median of the round medians; every timer stops after jax.block_until_ready on the output.
CSV columns: key, median_s, round_medians_s, n_timings, gpu, case, N, dt, detail, note
(<out_root>/<case>/N<N>/csv/prices3d_<case>_N<N>_<gpu>.csv, out_root = experiments/S5_3d/prices/<campaign>), written
atomically, with a json beside it (<case>/N<N>/json/<same name>.json: every row with its raw round medians and the
solve fits, plus provenance: node, GPU, platform, time, Slurm job, sha256 of the pricing code); append_rows adds rows
(e.g. the trained nets after training) and refuses a duplicate key unless replace=True.  ORCD GPU (jax); pure python at import.
"""
import csv
import os
import platform
import time

from integrators.tools import ledger3d as LG

N_UNIT = 11
ROUNDS = 3
COLUMNS = ["key", "median_s", "round_medians_s", "n_timings", "gpu", "case", "N", "dt", "detail", "note"]
SOLVE_KEYS = ("solve_r", "solve_c", "gmres_it_r", "gmres_it_c", "solve_setup_r", "solve_setup_c")
SOLVE_DT_MULTS = (0.25, 1.0, 4.0, 16.0)
SOLVE_REPS = 5
SETUP_REPS = 5


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def _time_batch(fn, n=N_UNIT):
    """n synchronised calls: (median, every timing)"""
    ts = []
    for _ in range(n):
        t1 = time.perf_counter()
        LG.block(fn())
        ts.append(time.perf_counter() - t1)
    return _median(ts), ts


def _time_once(fn, n=N_UNIT):
    return _time_batch(fn, n)[0]


def _q(xs, f):
    xs = sorted(xs)
    i = f * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def spread(raw):
    """every timing of a key (all rounds x calls): n, min, max, IQR (linear-interpolated quartiles)"""
    xs = [t for r in raw for t in r]
    if not xs:
        return {}
    return {"n": len(xs), "min_s": min(xs), "max_s": max(xs), "q25_s": _q(xs, 0.25), "q75_s": _q(xs, 0.75),
            "iqr_s": _q(xs, 0.75) - _q(xs, 0.25)}


def gpu_model():
    try:
        import jax
        d = jax.devices()[0]
        return "%s:%s" % (d.platform, getattr(d, "device_kind", "?"))
    except Exception:                                    # noqa: BLE001
        return "cpu:%s" % platform.processor()


def grid_of_state(u0):
    return int(round((u0.size // u0.shape[0]) ** (1.0 / 3.0))) if getattr(u0, "ndim", 1) == 4 else None


def price_keys(prob, u0, dt, fields=None, extra=None):
    """({key: callable}, SOLVE_KEYS): every non-solve key at the state u0 (callables return device arrays); the solve
    keys are measured by solve_prices"""
    xp = prob.xp
    f0 = prob.f(u0, 0.0)
    LG.block(f0)
    L = prob.Lmake(u0)
    n = int(u0.size)
    N = grid_of_state(u0)
    a = 0.3
    keys = {
        "f": lambda: prob.f(u0, 0.0),
        "jv": lambda: prob.jvp(u0, f0),
        "hv": lambda: prob.hvp(u0, f0, f0),
        "L_apply": lambda: L.apply(f0),
        "L_form[3d]": lambda: prob.Lmake(u0).uP,
        "admissible": lambda: prob.admissible(u0),
        LG.vkey("axpy", n): lambda: u0 + a * f0,
        LG.vkey("scale", n): lambda: a * f0,
        LG.vkey("vop", n): lambda: xp.isfinite(f0),
        LG.vkey("norm", n): lambda: prob.norm(f0),
        LG.vkey("dot", n): lambda: prob.dot(f0, u0),
    }
    if fields is not None:
        keys["kappa"] = lambda: fields.kappa(u0)
        keys["speed"] = lambda: fields.speed(u0)
    if N is not None:
        keys[LG.fft_key(N)] = lambda: xp.fft.rfftn(u0[4])
    for k, fn in (extra or {}).items():
        keys[k] = fn
    return keys, SOLVE_KEYS


def measure(keys, raw_out=None):
    """{key: (median_s, per-round medians)}: warm call each, then ROUNDS interleaved rounds of N_UNIT timings.
    raw_out (dict): receives {key: {"raw_s": ROUNDS lists of N_UNIT timings, "calls_per_batch", + spread()}}"""
    for fn in keys.values():
        LG.block(fn())
    rounds = {k: [] for k in keys}
    raws = {k: [] for k in keys}
    for _ in range(ROUNDS):
        for k, fn in keys.items():
            m, ts = _time_batch(fn)
            rounds[k].append(m)
            raws[k].append(ts)
    if raw_out is not None:
        for k in keys:
            raw_out[k] = dict({"raw_s": raws[k], "calls_per_batch": N_UNIT, "batches": ROUNDS}, **spread(raws[k]))
    return {k: (_median(v), v) for k, v in rounds.items()}


def fit_overhead_per_iteration(points):
    """least squares t = a + b k over (k, t) points: (a, b, note).  Degenerate spread or a non-positive slope: b = the
    median of t / k, a = 0, and the note says so"""
    ks = [float(k) for k, _ in points]
    ts = [float(t) for _, t in points]
    m = len(points)
    mk, mt = sum(ks) / m, sum(ts) / m
    var = sum((k - mk) ** 2 for k in ks)
    if var > 0:
        b = sum((k - mk) * (t - mt) for k, t in zip(ks, ts)) / var
        a = mt - b * mk
        if b > 0 and a >= 0:
            res = max(abs(t - (a + b * k)) / t for k, t in zip(ks, ts) if t > 0)
            return a, b, "fit over %d dt: max rel residual %.2g" % (m, res)
        if b > 0:
            return 0.0, mt / mk, "fit gave a negative overhead: overhead 0, slope = mean t / mean k"
    pos = [t / k for k, t in zip(ks, ts) if k > 0]
    return 0.0, (_median(pos) if pos else mt), "no iteration spread over the dt points: overhead 0, slope = median t / k"


def fit_details(points, a, b):
    """per fit point: GMRES iterations k, measured t, fitted a + b k, relative residual"""
    return [{"its": int(k), "t_s": float(t), "fit_s": a + b * k, "rel_residual": ((t - (a + b * k)) / t) if t > 0 else None}
            for k, t in points]


def solve_prices(prob, u0, dt, g, kind, mults=SOLVE_DT_MULTS, reps=SOLVE_REPS, setup_reps=SETUP_REPS, raw_out=None):
    """rows {solve_<kind>: overhead, gmres_it_<kind>: per iteration, solve_setup_<kind>: set-up} (median_s, detail)"""
    f0 = prob.f(u0, 0.0)
    LG.block(f0)
    L = prob.Lmake(u0)
    pts, raw, per = [], [], []
    for mlt in mults:
        dtm = float(dt) * mlt
        w, its = L.solve(g, f0, dtm)                     # warm: compiles + this L's set-up of (g, dtm)
        LG.block(w)
        ts = []
        for _ in range(int(reps)):
            t1 = time.perf_counter()
            w, its = L.solve(g, f0, dtm)
            LG.block(w)
            ts.append(time.perf_counter() - t1)
        pts.append((int(its), _median(ts)))
        raw.append("dt x%g: %d its %.4g s" % (mlt, int(its), _median(ts)))
        sv = getattr(prob, "solves", None)
        rel = sv[-1].get("rel_true") if sv else None
        per.append({"dt_mult": mlt, "dt": dtm, "its": int(its), "rel_true": rel, "raw_s": ts, "median_s": _median(ts)})
    a, b, note = fit_overhead_per_iteration(pts)
    st = []
    for i in range(int(setup_reps) + 1):                 # the set-up of a new shift on a new L (first one = compile)
        Lf = prob.Lmake(u0)
        t1 = time.perf_counter()
        LG.block(Lf._setup(g, float(dt)))
        if i:
            st.append(time.perf_counter() - t1)
    detail = "; ".join(raw) + " | " + note
    if hasattr(prob, "take"):
        prob.take()                                      # the price runs' solve log is not a run's
    if raw_out is not None:
        fit = {"shift": str(g), "a_overhead_s": a, "b_per_iteration_s": b, "rule": note, "points": fit_details(pts, a, b),
               "per_dt": per}
        raw_out["solve_" + kind] = dict(fit, **spread([x["raw_s"] for x in per]))
        raw_out["gmres_it_" + kind] = raw_out["solve_" + kind]
        raw_out["solve_setup_" + kind] = dict({"raw_s": [st], "calls_per_batch": len(st), "batches": 1}, **spread([st]))
    return {"solve_" + kind: (a, [a], detail), "gmres_it_" + kind: (b, [b], detail),
            "solve_setup_" + kind: (_median(st), st, "fresh L x %d" % len(st))}


def _provenance():
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    sha = {}
    for f in ("prices3d.py", "ledger3d.py"):
        try:
            sha[f] = hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest()
        except OSError:
            sha[f] = None
    return {"node": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "code_sha256": sha,
            "protocol": "one warm call, then %d rounds of %d synchronised calls; price = median of the round medians"
                        % (ROUNDS, N_UNIT)}


def _write(path, rows, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())                # atomic: a killed job never leaves a half table
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    import json
    jp = LG.price_json_path(path)                          # the json twin: rows (raw round medians, fits) + provenance
    os.makedirs(os.path.dirname(jp), exist_ok=True)
    jt = "%s.tmp.%d" % (jp, os.getpid())
    with open(jt, "w") as fh:
        json.dump(dict({"table": os.path.basename(path), "rows": rows, "provenance": _provenance()}, **(meta or {})),
                  fh, indent=1)
    os.replace(jt, jp)
    os.replace(tmp, path)                                  # the csv last: it is the finished marker


def _rows(res, gpu, case, N, dt, note, n_timings):
    out = []
    for k in sorted(res):
        med, rr, *det = res[k]
        out.append({"key": k, "median_s": repr(float(med)), "round_medians_s": ";".join(repr(float(x)) for x in rr),
                    "n_timings": n_timings, "gpu": gpu, "case": case, "N": int(N), "dt": repr(float(dt)),
                    "detail": det[0] if det else "", "note": note})
    return out


def state_info(u0, case=None, t=None):
    """the state a table was measured on: case, N, t, shape, sha256 of its float64 bytes"""
    import hashlib
    import numpy as np
    a = np.ascontiguousarray(np.asarray(u0, dtype=np.float64))
    return {"case": case, "N": grid_of_state(u0), "t": t, "shape": list(a.shape),
            "sha256_float64": hashlib.sha256(a.tobytes()).hexdigest()}


def build_price_table(prob, u0, dt, case, N, out_root, fields=None, extra=None, note="", poles=None, group=None,
                      state=None):
    """measure every key (solves by solve_prices at the three-step scheme's poles) and write the CSV (+ json: every
    raw timing, spreads, the solve fits with their points and residuals, the state); returns (path, {key: median_s})"""
    from integrators.scheme import rhem3 as R3
    g1, g2 = poles if poles is not None else (R3.G1, R3.G2)
    keys, _ = price_keys(prob, u0, dt, fields=fields, extra=extra)
    t0 = time.perf_counter()
    raw = {}
    res = {k: (m, rr) for k, (m, rr) in measure(keys, raw).items()}
    res.update(solve_prices(prob, u0, dt, g1, "r", raw_out=raw))
    res.update(solve_prices(prob, u0, dt, g2, "c", raw_out=raw))
    gpu = gpu_model()
    path = LG.price_table_path(out_root, case, N, gpu, group=group)
    rows = _rows(res, gpu, case, N, dt, note, N_UNIT * ROUNDS)
    for r in rows:
        r["timings"] = raw.get(r["key"])
    st = dict(state_info(u0, case), **(state or {}))
    _write(path, rows, {"state": st})
    out = {k: v[0] for k, v in res.items()}
    out["_measure_wall_s"] = time.perf_counter() - t0
    return path, out


def append_rows(path, keys, case, N, dt, note="", replace=False):
    """measure {key: callable} by the same protocol and add the rows to an existing table (atomic); a key already in the
    table is refused unless replace=True (then its row is replaced)"""
    with open(path, newline="") as fh:
        old = list(csv.DictReader(fh))
    have = set(r["key"] for r in old)
    dup = sorted(set(keys) & have)
    if dup and not replace:
        raise ValueError("%s: keys already priced: %s (replace=True to re-measure)" % (path, dup))
    gpu = gpu_model()
    if old and old[0].get("gpu") and old[0]["gpu"] != gpu:
        raise ValueError("%s was measured on %s, this node is %s: prices of one table come from one GPU model"
                         % (path, old[0]["gpu"], gpu))
    raw = {}
    res = measure(keys, raw)
    new = _rows(res, gpu, case, N, dt, note, N_UNIT * ROUNDS)
    for r in new:
        r["timings"] = raw.get(r["key"])
    import json
    jp = LG.price_json_path(path)                        # keep the json rows (raw timings) of the untouched keys
    try:
        jd = json.load(open(jp))
    except (OSError, ValueError):
        jd = {}
    jrows = {r["key"]: r for r in jd.get("rows", [])}
    keep = [jrows.get(r["key"], r) for r in old if r["key"] not in keys]
    meta = {k: v for k, v in jd.items() if k not in ("table", "rows", "provenance")}
    meta.setdefault("appended", []).append({"keys": sorted(keys), "note": note, "provenance": _provenance()})
    _write(path, keep + new, meta)
    return {k: v[0] for k, v in res.items()}
