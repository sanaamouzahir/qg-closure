"""Write <run>/setup/run.json (keys of runplots README section 3) for one run root, derived ONLY from that run's own files:
the case JSON in <run>/setup/ (located by the sha256 recorded in run_meta.json / run_summary.json), setup/run_meta.json
(or tables/run_summary.json), and tables/diagnostics.csv (t = 0 row, for E0).  Nothing is typed from memory.

Layout (restructure 2026-09-25): <run> = experiments/<family>/cases/<case>/runs/<run>/.  "case" and "run" are taken from
that path; "lane" (the OLD lane id -- colours are keyed on it) from --lane or, when omitted, from the existing run.json.
Old-layout results_<N>/ dirs (run.json, run_meta.json, diagnostics/diagnostics.csv inside, case_*.json one level up)
still resolve through the runplots/paths.py fallbacks; they get case/run keys only via --case/--run.

    cd <project root>
    python tools/runplots/tools/make_runjson.py <run_dir> --experiment P2 [--lane C3_mu1em6] [--T0-fixed 1.0] [--dry]
    python tools/runplots/tools/make_runjson.py --add-keys <run_dir> [<run_dir> ...] [--dry]
    python tools/runplots/tools/make_runjson.py --add-setup-keys <run_dir> [<run_dir> ...] [--dry]
    P3: the same two calls (full mode --experiment P3 --lane TGV_k2, then --add-setup-keys); see "P3" below.

--add-keys: load the EXISTING run.json of each run (setup/run.json, else ./run.json), append "case" and "run" (from the
path) and write it back to the same file with the same json.dump(indent=1) formatting.  Nothing else is derived or
rewritten.  After the write the file is re-read: every old key must be present with an equal value of the same type, and
the key set must be old + {case, run}; otherwise the original content is written back and the run fails.  A run.json
without "lane", or with an existing case/run that disagrees with the path, is a hard fail.  A run.json that already
carries the right case/run is not touched (reported UNCHANGED), so a re-run is a no-op.

--add-setup-keys (user orders 2026-09-25 A/B/C): append to the EXISTING run.json the keys the figures' slice planes and
definitions block need, all parsed from the run's own case JSON (located by the sha256 in run_meta / run_summary, as in
full mode) and each parse verified numerically against the case file's own lambda (max rel. error <= 1e-9 at the cell
centres of the run's grid):
    case_file       basename of that case JSON
    domain          [[x0,x1],[y0,y1],[z0,z1]] (domain.<x|y|z>.range)
    bulk_viscosity  transport.bulk_viscosity (hard fail if absent)
    ic              P2 (tanh ball in p, uniform rho): {"kind": "ball", "Ts", "T0", "r0", "delta", "centre", "rho"} from
                        p = R (T0 + (Ts - T0) 0.5 (1 - tanh((r - r0)/delta))); R must equal the EOS R, T0 the run.json T0
                    P1 (Gaussian hot spots in 1/rho, uniform p): {"kind": "blobs", "A", "sigma", "centres", "p"} from
                        rho = 1/(1 + (A - 1) sum_k exp(-|x - x_k|^2/(2 sigma^2))); p/R must be 1 (then T(x,0) = 1/rho)
    heater          forced runs only: {"Q0", "s", "centre"} from Q = Q0 exp(-|x - x_c|^2/(2 s^2)) (custom_forcing "p"),
                    and sum(Q dV) recomputed (source_power) must equal the run.json Q_power
    slice_planes_z  P1: the z of every hot-spot centre (case order); P2: the z of the ball centre
    geometry        P3 only: periodic_3d (tgv) / planar_x (slab, shock_blobs) / shear_y (kh)
    P3 ic           {"kind": "tgv", V0, p0, rho0, Tbar, dT} | {"kind": "slab", variant isobaric|pressurized, Ts, T0, xc, w,
                    delta, p0|rho} | {"kind": "kh", dU, Th, Tc, a, y1, y2, p0, A, sigma, kx, kz_amp} | {"kind": "shock_blobs",
                    Ms, rho1, p1, rho2, p2, u2, x_slab, ds, Tb, rhob = p1/(R Tb), rb, db, centres (sorted by x, y, z);
                    hot blobs Tb > T_1 (sec. 1.4) or cold dense clouds Tb < T_1 (sec. 7)} (P3_DESIGN sec. 1/5/7):
                    recognised from which primitives vary along which axis, the parameters recovered numerically from the
                    case lambdas (probe points + least-squares polish on dense lines, snapped to the shortest decimal within
                    1e-12; BLOBS rho2, u2 = the exact RH values once the RH check holds) and the design formula then verified on every cell centre (TOL 1e-9); BLOBS also checks the
                    Rankine-Hugoniot relations p2/p1, rho2/rho1, u2 at Ms.  slice_planes_z = the box-centre z (0.5).
                    Full mode: T0 = the reference temperature (TGV Tbar, SLAB T0, KH Tc, BLOBS p1/(R rho1)), rho0 the
                    matching density, E0 = xi0 = None.  All six faces must be PERIODIC.  Needs scipy (env_plots has it).
An existing key with a different value is a hard fail (nothing written); equal values are left alone (re-run = no-op).
Every old key must re-read equal, else the original content is written back.

Derivations (full mode)
    gamma, R        material_properties.equation_of_state
    mu              transport.dynamic_viscosity.value
    kappa0, b       transport.thermal_conductivity.value: number -> (value, 0); "lambda T: a * T**b" / "a * T" -> (a, b);
                    b is also checked numerically: log2(kappa(2)/kappa(1)).
    N               domain.x.cells
    T0              P2: far-field p/(rho R) of the IC lambda evaluated at the box corner (tanh -> 1 there);
                    P1: --T0-fixed (1.0, background temperature; README: then not printed).
    E0              t = 0 blast energy measured by the lane: E_thermal_minus_bg (C3-family) | E_blast (S) |
                    E_th - p0 V/(gamma-1) (C03); None for P1.
    rho0            IC rho (P2 constant); xi0 = 1.1517 for gamma = 5/3 (Sedov, spherical), else None.
    Q_power         (only when the case has forcings.custom_forcing) discrete source power sum(Q dV): the case file's own
                    "p" lambda (energy source Q(x,y,z,t)) evaluated at the cell centres of the run's grid, summed, times
                    dV.  Hard fail if rho/u/v/w forcings are nonzero or Q depends on t (not a single power).  Cross-checked
                    against run_meta P_discrete / source.P_discrete_jaxfluids_t0 when the lane recorded them.  Key absent
                    = unforced run.
    case, run       from the path cases/<case>/runs/<run> (or --case/--run)
Cross-checks (hard fail): kappa0 / mu / gamma / R / T0 against run_meta where run_meta records them.
"""
import argparse, csv, glob, hashlib, json, math, os, re, sys
import numpy as np

# this file is tools/runplots/tools/make_runjson.py; the package is tools/runplots/, so its parent tools/ goes on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from runplots.paths import run_file                   # the one definition of where run inputs live (no matplotlib)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_meta(res):
    for n in ("run_meta.json", "run_summary.json"):
        p = run_file(res, n)                            # setup/run_meta.json, tables/run_summary.json (old: ./)
        if os.path.exists(p):
            return json.load(open(p)), n
    raise FileNotFoundError(f"no run_meta.json / run_summary.json in {res} (setup/, tables/ or ./)")


def find_case(res, meta):
    """the run's case JSON: <run>/setup/case_*.json (new layout); old layout: case_*.json in the lane dir above
    results_<N>/.  Q10_128's seg2_case.json does not match case_*.json and is never a candidate."""
    setup = os.path.join(os.path.abspath(res), "setup")
    case_dir = setup if os.path.isdir(setup) else os.path.dirname(os.path.abspath(res))
    want = meta.get("case_sha256")
    cands = sorted(glob.glob(os.path.join(case_dir, "case_*.json")))
    if want:
        hit = [c for c in cands if sha(c) == want]
        if len(hit) != 1: raise RuntimeError(f"case sha {want} matched {hit}")
        return hit[0]
    if meta.get("case_json") and os.path.exists(meta["case_json"]):
        return meta["case_json"]
    raise RuntimeError("cannot locate case JSON")


def kappa_law(v):
    if isinstance(v, (int, float)): return float(v), 0
    m = re.fullmatch(r"\s*lambda\s+T\s*:\s*([0-9.eE+-]+)\s*\*\s*T(?:\s*\*\*\s*([0-9.]+))?\s*", v)
    if not m: raise ValueError(f"unparsed kappa law {v!r}")
    a = float(m.group(1)); b = float(m.group(2)) if m.group(2) else 1.0
    f = eval(v, {"__builtins__": {}})                       # the case file's own law, checked numerically
    b_num = math.log2(f(2.0) / f(1.0))
    if abs(b_num - b) > 1e-9 or abs(f(1.0) - a) > 1e-15 * max(1, a): raise ValueError("kappa law parse mismatch")
    return a, int(b) if b == int(b) else b


def ic_value(expr, x, y, z):
    if isinstance(expr, (int, float)): return float(expr)
    return float(eval(expr, {"__builtins__": {}, "jnp": np})(x, y, z))


def source_power(case, meta):
    """sum(Q dV) of the case's custom energy source on its own cell-centred grid; None if the case is unforced"""
    cf = (case.get("forcings") or {}).get("custom_forcing")
    if not cf: return None
    act = meta.get("active_forcings")
    if act is not None and not act.get("is_custom_forcing", False):
        raise ValueError("case has custom_forcing but run_meta active_forcings disables it")
    for k in ("rho", "u", "v", "w"):
        if not (isinstance(cf[k], (int, float)) and float(cf[k]) == 0.0): raise ValueError(f"custom_forcing[{k}] nonzero")
    Q = eval(cf["p"], {"__builtins__": {}, "jnp": np})                 # the case file's own source law
    ax = []
    for k in ("x", "y", "z"):
        lo, hi = case["domain"][k]["range"]; n = int(case["domain"][k]["cells"]); d = (hi - lo) / n
        ax.append((lo + (np.arange(n) + 0.5) * d, d))
    X, Y, Z = np.meshgrid(ax[0][0], ax[1][0], ax[2][0], indexing="ij")
    dV = ax[0][1] * ax[1][1] * ax[2][1]
    q0, q1 = np.asarray(Q(X, Y, Z, 0.0), dtype=np.float64), np.asarray(Q(X, Y, Z, 1.0), dtype=np.float64)
    if not np.array_equal(q0, q1): raise ValueError("custom source depends on t: no single Q_power")
    P = float(q0.sum() * dV)
    for rec in (meta.get("P_discrete"), (meta.get("source") or {}).get("P_discrete_jaxfluids_t0")):
        if rec is not None and abs(float(rec) - P) > 1e-12 * abs(P):
            raise ValueError(f"Q_power {P} vs lane-recorded {rec}")
    return P


def first_row(res):
    p = run_file(res, "diagnostics.csv")                # tables/diagnostics.csv (old: diagnostics/diagnostics.csv)
    with open(p) as fh:
        return next(csv.DictReader(fh))


def case_run_of(res):
    """(case, run) of a run root <exp_dir>/cases/<case>/runs/<run>; (None, None) for any other path"""
    r = os.path.abspath(res)
    runs = os.path.dirname(r); case_dir = os.path.dirname(runs); cases = os.path.dirname(case_dir)
    if os.path.basename(runs) == "runs" and os.path.basename(cases) == "cases":
        return os.path.basename(case_dir), os.path.basename(r)
    return None, None


def dump(obj, p):
    """the formatting every run.json has been written with: json.dump(indent=1), no trailing newline"""
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1)


def add_keys(res, case_cli=None, run_cli=None, dry=False):
    """append case + run to the existing run.json; every other key keeps its value (verified by re-reading)"""
    p = run_file(res, "run.json")
    if not os.path.exists(p): raise FileNotFoundError(f"no run.json (setup/ or ./) in {res}")
    old = json.load(open(p))
    case, run = case_run_of(res)
    case, run = case_cli or case, run_cli or run
    if not case or not run: raise ValueError(f"{res}: not a cases/<case>/runs/<run> path and no --case/--run given")
    if "lane" not in old: raise KeyError(f"{p} has no 'lane' key (the old lane id); refusing to edit it")
    for k, v in (("case", case), ("run", run)):
        if k in old and old[k] != v: raise ValueError(f"{p}: existing {k}={old[k]!r} disagrees with the path ({v!r})")
    if old.get("case") == case and old.get("run") == run:
        print(f"UNCHANGED {p}  lane={old['lane']} case={case} run={run}"); return
    new = dict(old); new["case"] = case; new["run"] = run          # old keys keep order and value; two keys appended
    print(f"{'DRY ' if dry else ''}ADD {p}  lane={old['lane']} case={case} run={run}")
    if dry: return
    dump(new, p)
    back = json.load(open(p))
    bad = [k for k in old if k not in back or back[k] != old[k] or type(back[k]) is not type(old[k])]
    if bad or back.get("case") != case or back.get("run") != run or set(back) != set(old) | {"case", "run"}:
        dump(old, p)                                                 # put the original content back
        raise RuntimeError(f"{p}: re-read mismatch on {bad}; original content restored")


NUM = r"([0-9.]+(?:[eE][+-]?[0-9]+)?)"
BALL_P = re.compile(r"\s*lambda x, y, z:\s*" + NUM + r"\*\(" + NUM + r"\s*\+\s*" + NUM + r"\*0\.5\*\(1\.0\s*-\s*jnp\.tanh\(\("
                    r"jnp\.sqrt\(\(x-" + NUM + r"\)\*\*2\+\(y-" + NUM + r"\)\*\*2\+\(z-" + NUM + r"\)\*\*2\)\s*-\s*" + NUM +
                    r"\)\*" + NUM + r"\)\)\)\s*")
BLOB_RHO = re.compile(r"\s*lambda x, y, z:\s*1\.0/\(1\.0\s*\+\s*" + NUM + r"\*\((.*)\)\)\s*")
BLOB_TERM = re.compile(r"jnp\.exp\(-\(\(x-" + NUM + r"\)\*\*2\+\(y-" + NUM + r"\)\*\*2\+\(z-" + NUM + r"\)\*\*2\)/" + NUM + r"\)")
HEAT_Q = re.compile(r"\s*lambda x, y, z, t:\s*" + NUM + r"\s*\*\s*jnp\.exp\(-\(\(x-" + NUM + r"\)\*\*2\s*\+\s*\(y-" + NUM +
                    r"\)\*\*2\s*\+\s*\(z-" + NUM + r"\)\*\*2\)\s*/\s*" + NUM + r"\)\s*")
TOL = 1e-9


def _r12(v):
    return float(f"{float(v):.12g}")


def _grid(case):
    ax = []
    for k in ("x", "y", "z"):
        lo, hi = case["domain"][k]["range"]; n = int(case["domain"][k]["cells"]); d = (hi - lo) / n
        ax.append(lo + (np.arange(n) + 0.5) * d)
    return np.meshgrid(*ax, indexing="ij")


def _verify(name, got, want):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    err = float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-300)))
    if not err <= TOL: raise ValueError(f"{name}: parsed form differs from the case lambda, max rel err {err:.3e}")
    return err


# ---- P3 initial conditions (P3_DESIGN sec. 1 / 5) ------------------------------------------------------------------
# The P3 case JSONs are written by another lane, so their lambda strings are not pattern-matched: each IC is recognised
# from which primitives vary along which axis, its parameters are RECOVERED NUMERICALLY from the case file's own lambdas
# (exact probe points, and a least-squares polish of the tanh/Gaussian widths and positions on dense 1-D lines through
# the lambdas), snapped to the shortest decimal within 1e-12 relative, and then the design formula with those values is
# VERIFIED against the lambdas on every cell centre of the run's grid (TOL = 1e-9: relative for T, p, rho; relative to
# max|f| for the signed velocities).  A case that verifies against no P3 form is a hard fail.
P3_GEOMETRY = {"tgv": "periodic_3d", "slab": "planar_x", "kh": "shear_y", "shock_blobs": "planar_x"}


def _nice(v, rel=1e-12):
    """shortest decimal within `rel` of v (0.0078125000000001 -> 0.0078125; 16/7 is kept unrounded); the verification uses the snapped value"""
    v = float(v)
    if v == 0.0: return 0.0
    for nd in range(1, 16):
        c = float(f"{v:.{nd}g}")
        if abs(c - v) <= rel * abs(v): return c
    return v


def _field(ic, k, X, Y, Z):
    """primitive k of the case IC on arrays X, Y, Z (a number or the case file's own lambda)"""
    e = ic[k]
    if isinstance(e, (int, float)): return np.full(np.shape(X), float(e))
    return np.broadcast_to(np.asarray(eval(e, {"__builtins__": {}, "jnp": np})(X, Y, Z), dtype=float), np.shape(X)).copy()


def _pt(ic, k, x, y, z):
    return float(_field(ic, k, np.array([x], float), np.array([y], float), np.array([z], float))[0])


def _line(ic, k, axis, n=8192, at=(0.5, 0.5, 0.5)):
    """(s, f(s)) of primitive k along a dense cell-centred line in `axis` (0 x, 1 y, 2 z) through `at` (unit box)"""
    s = (np.arange(n) + 0.5) / n
    xyz = [np.full(n, float(a)) for a in at]; xyz[axis] = s
    return s, _field(ic, k, *xyz)


def _lsq(res, x0):
    from scipy.optimize import least_squares                # only the P3 path needs scipy (env_plots has it)
    r = least_squares(res, np.asarray(x0, dtype=float), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
    return r.x


def _vary(F, axis):
    """max change of F between neighbouring cells along `axis` (0 = does not depend on that coordinate)"""
    return float(np.max(np.abs(np.diff(F, axis=axis)))) if F.shape[axis] > 1 else 0.0


def _verify_signed(name, got, want):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    sc = float(np.max(np.abs(want)))
    err = float(np.max(np.abs(got - want))) / sc if sc > 0 else float(np.max(np.abs(got)))
    if not err <= TOL: raise ValueError(f"{name}: design formula differs from the case lambda, max err/max|f| {err:.3e}")
    return err


def _zero(name, F):
    if float(np.max(np.abs(F))) != 0.0: raise ValueError(f"{name}: expected identically 0, max |.| = {np.max(np.abs(F)):.3e}")
    return 0.0


def _front_seeds(s, f):
    """seeds of a hot/high band f = lo + (hi - lo) band(s): lo, hi, the two half-level crossings, width = amplitude/(2 max slope)"""
    lo, hi = float(f.min()), float(f.max()); mid = 0.5 * (lo + hi)
    up = s[f > mid]
    width = (hi - lo) / (2.0 * float(np.max(np.abs(np.gradient(f, s)))))
    return lo, hi, float(up.min()), float(up.max()), width


def _tanh_band(s, a, b, d):
    return 0.5 * (np.tanh((s - a) / d) - np.tanh((s - b) / d))


def _inv_tgv(ic, R, X, Y, Z, F):
    V0 = _pt(ic, "u", 0.25, 0.0, 0.0)
    T = lambda x, y, z: _pt(ic, "p", x, y, z) / (_pt(ic, "rho", x, y, z) * R)
    Ta, Tb = T(0.0, 0.0, 0.0), T(0.5, 0.0, 0.0)
    p0 = _pt(ic, "p", 0.125, 0.125, 0.125)
    rho0 = (_pt(ic, "p", 0.0, 0.0, 0.0) - p0) * 16.0 / (6.0 * V0 ** 2)
    d = dict(kind="tgv", V0=_nice(V0), p0=_nice(p0), rho0=_nice(rho0), Tbar=_nice(0.5 * (Ta + Tb)), dT=_nice((Ta - Tb) / (Ta + Tb)))
    tp = 2 * np.pi
    ck = [("u tgv", _verify_signed("u tgv", F["u"], d["V0"] * np.sin(tp * X) * np.cos(tp * Y) * np.cos(tp * Z))),
          ("v tgv", _verify_signed("v tgv", F["v"], -d["V0"] * np.cos(tp * X) * np.sin(tp * Y) * np.cos(tp * Z))),
          ("w tgv", _zero("w tgv", F["w"]))]
    pf = d["p0"] + d["rho0"] * d["V0"] ** 2 / 16.0 * (np.cos(2 * tp * X) + np.cos(2 * tp * Y)) * (np.cos(2 * tp * Z) + 2.0)
    ck.append(("p tgv", _verify("p tgv", pf, F["p"])))
    Tf = d["Tbar"] * (1.0 + d["dT"] * np.cos(tp * X) * np.cos(tp * Y) * np.cos(tp * Z))
    ck.append(("T tgv", _verify("T tgv", Tf, F["p"] / (F["rho"] * R))))
    return d, ck, d["Tbar"], d["rho0"]


def _inv_slab(ic, R, X, Y, Z, F):
    for k in ("u", "v", "w"): _zero(f"{k} slab", F[k])
    s, p = _line(ic, "p", 0); _, rho = _line(ic, "rho", 0); T = p / (rho * R)
    T0, Ts, a, b, d0 = _front_seeds(s, T)
    th = _lsq(lambda q: q[0] + (q[1] - q[0]) * _tanh_band(s, q[2] - q[3], q[2] + q[3], q[4]) - T,
              [T0, Ts, 0.5 * (a + b), 0.5 * (b - a), d0])
    d = dict(kind="slab", Ts=_nice(th[1]), T0=_nice(th[0]), xc=_nice(th[2]), w=_nice(th[3]), delta=_nice(th[4]))
    Tf = d["T0"] + (d["Ts"] - d["T0"]) * _tanh_band(X, d["xc"] - d["w"], d["xc"] + d["w"], d["delta"])
    Tc = F["p"] / (F["rho"] * R)
    ck = [("T slab", _verify("T slab", Tf, Tc))]
    if _vary(F["p"], 0) == 0.0 and _vary(F["p"], 1) == 0.0 and _vary(F["p"], 2) == 0.0:
        d = dict(kind="slab", variant="isobaric", **{k: v for k, v in d.items() if k != "kind"}, p0=_nice(F["p"].flat[0]))
        ck.append(("rho slab isobaric", _verify("rho slab isobaric", d["p0"] / (R * Tf), F["rho"])))
        rho_ref = d["p0"] / (R * d["T0"])
    elif max(_vary(F["rho"], a_) for a_ in range(3)) == 0.0:
        d = dict(kind="slab", variant="pressurized", **{k: v for k, v in d.items() if k != "kind"}, rho=_nice(F["rho"].flat[0]))
        ck.append(("p slab pressurized", _verify("p slab pressurized", R * d["rho"] * Tf, F["p"])))
        rho_ref = d["rho"]
    else:
        raise ValueError("slab with neither uniform p (isobaric) nor uniform rho (pressurized)")
    return d, ck, d["T0"], rho_ref


def _inv_kh(ic, R, X, Y, Z, F):
    _zero("w kh", F["w"])
    if max(_vary(F["p"], a_) for a_ in range(3)) != 0.0: raise ValueError("KH with non-uniform p")
    p0 = _nice(F["p"].flat[0])
    s, p = _line(ic, "p", 1, at=(0.3, 0.5, 0.3)); _, rho = _line(ic, "rho", 1, at=(0.3, 0.5, 0.3)); T = p / (rho * R)
    Tc, Th, a, b, d0 = _front_seeds(s, T)
    th = _lsq(lambda q: q[0] + (q[1] - q[0]) * _tanh_band(s, q[2], q[3], q[4]) - T, [Tc, Th, a, b, d0])
    Tc, Th, y1, y2, aw = (_nice(v) for v in th)
    sy = _tanh_band(s, y1, y2, aw)
    _, u = _line(ic, "u", 1, at=(0.3, 0.5, 0.3))
    dU = _nice(float(np.sum(u * (sy - 0.5)) / np.sum((sy - 0.5) ** 2)))
    # perturbation v = A sin(2 pi kx x)(1 + ez cos 2 pi z)[G(y - y1) + G(y - y2)]
    sx, vx = _line(ic, "v", 0, at=(0.5, y1, 0.0))
    sg = np.sign(vx); sg = sg[sg != 0]
    nz = int(np.sum(sg != np.roll(sg, 1)))                        # sign changes on the periodic line = 2 kx
    if nz == 0 or nz % 2: raise ValueError(f"KH v: {nz} sign changes along x (expected 2 kx)")
    kx = nz // 2; x0 = 0.25 / kx
    g = lambda y, sig: np.exp(-(y - y1) ** 2 / (2 * sig ** 2)) + np.exp(-(y - y2) ** 2 / (2 * sig ** 2))
    v0, v5 = _pt(ic, "v", x0, y1, 0.0), _pt(ic, "v", x0, y1, 0.5)
    sy_, vy = _line(ic, "v", 1, at=(x0, 0.5, 0.0))
    m = np.abs(sy_ - y1) < 0.25
    sig0 = float(np.sqrt(np.sum((sy_[m] - y1) ** 2 * np.abs(vy[m])) / np.sum(np.abs(vy[m]))))
    A0 = 0.5 * (v0 + v5); ez0 = (v0 - v5) / (v0 + v5)
    V = lambda q, X_, Y_, Z_: q[0] * np.sin(2 * np.pi * kx * X_) * (1 + q[2] * np.cos(2 * np.pi * Z_)) * g(Y_, q[1])
    th = _lsq(lambda q: (V(q, X, Y, Z) - F["v"]).ravel(), [A0, sig0, ez0])
    d = dict(kind="kh", dU=dU, Th=Th, Tc=Tc, a=aw, y1=y1, y2=y2, p0=p0, A=_nice(th[0]), sigma=_nice(abs(th[1])),
             kx=int(kx), kz_amp=_nice(th[2]))
    s3 = _tanh_band(Y, y1, y2, aw)
    ck = [("u kh", _verify_signed("u kh", F["u"], dU * (s3 - 0.5))),
          ("T kh", _verify("T kh", Tc + (Th - Tc) * s3, F["p"] / (F["rho"] * R))),
          ("rho kh", _verify("rho kh", p0 / (R * (Tc + (Th - Tc) * s3)), F["rho"])),
          ("v kh", _verify_signed("v kh", F["v"], V([d["A"], d["sigma"], d["kz_amp"]], X, Y, Z)))]
    return d, ck, Tc, p0 / (R * Tc)


def _inv_blobs(ic, R, X, Y, Z, F, gamma):
    from scipy import ndimage
    for k in ("v", "w"): _zero(f"{k} blobs", F[k])
    s, p = _line(ic, "p", 0)
    p1, p2, a, b, d0 = _front_seeds(s, p)
    th = _lsq(lambda q: q[0] + (q[1] - q[0]) * _tanh_band(s, q[2], q[3], q[4]) - p, [p1, p2, a, b, d0])
    p1, p2, xL, xR, ds = (_nice(v) for v in th)
    H = _tanh_band(X, xL, xR, ds)
    u2 = _nice(float(np.sum(F["u"] * H) / np.sum(H * H)))
    rho1 = _nice(float(np.median(F["rho"][H < 1e-12])))
    xm = 0.5 * (xL + xR); Hm = float(_tanh_band(np.array([xm]), xL, xR, ds)[0])
    rho2 = _nice((_pt(ic, "rho", xm, 0.5, 0.5) - (1 - Hm) * rho1) / Hm)
    T1 = p1 / (R * rho1)
    amb = (1 - H) > 0.5
    rho_amb = np.where(amb, (F["rho"] - H * rho2) / np.where(amb, 1 - H, 1.0), rho1)
    Tamb = p1 / (R * rho_amb)
    sgn = 1.0 if (Tamb.max() - T1) >= (T1 - Tamb.min()) else -1.0      # hot blobs (sec. 1.4) or cold clouds (sec. 7)
    ext = Tamb.max() if sgn > 0 else Tamb.min()
    mask = sgn * (Tamb - T1) > 0.5 * sgn * (ext - T1)
    lab, nb = ndimage.label(mask)
    if nb == 0: raise ValueError("BLOBS: no blob/cloud found in the ambient gas")
    dx = float(X[1, 0, 0] - X[0, 0, 0])
    seeds = []
    for j in range(1, nb + 1):
        mj = lab == j; wgt = sgn * (Tamb - T1) * mj
        seeds += [float(np.sum(X * wgt) / wgt.sum()), float(np.sum(Y * wgt) / wgt.sum()), float(np.sum(Z * wgt) / wgt.sum())]
    rb0 = float((3.0 * mask.sum() * dx ** 3 / (4.0 * np.pi * nb)) ** (1.0 / 3.0))
    cen = np.array(seeds).reshape(nb, 3)
    near = np.zeros(X.shape, bool)
    for c in cen: near |= np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) < rb0 + 8 * dx
    near &= amb
    Xn, Yn, Zn, Tn = X[near], Y[near], Z[near], Tamb[near]
    def model(q, X_, Y_, Z_):
        Tb, rb, db = q[:3]; out = 0.0
        for c in np.asarray(q[3:]).reshape(-1, 3):
            out = out + 0.5 * (1 - np.tanh((np.sqrt((X_ - c[0]) ** 2 + (Y_ - c[1]) ** 2 + (Z_ - c[2]) ** 2) - rb) / db))
        return T1 + (Tb - T1) * out
    th = _lsq(lambda q: model(q, Xn, Yn, Zn) - Tn, [float(ext), rb0, dx] + list(cen.ravel()))
    Tb, rb, db = _nice(th[0]), _nice(th[1]), _nice(abs(th[2]))
    cents = sorted([[_nice(v) for v in c] for c in np.asarray(th[3:]).reshape(-1, 3)])      # sorted by (x, y, z)
    Ms = _nice(np.sqrt(((gamma + 1) * p2 / p1 + (gamma - 1)) / (2 * gamma)))
    c1 = np.sqrt(gamma * p1 / rho1)
    for nm, got, want in (("rho2/rho1 (Rankine-Hugoniot)", rho2 / rho1, (gamma + 1) * Ms ** 2 / ((gamma - 1) * Ms ** 2 + 2)),
                          ("u2 (Rankine-Hugoniot)", u2, Ms * c1 * (1 - rho1 / rho2)),
                          ("p2/p1 (Rankine-Hugoniot)", p2 / p1, (2 * gamma * Ms ** 2 - (gamma - 1)) / (gamma + 1))):
        _verify(nm, got, want)
    # the recovered rho2, u2 carry ~1e-13 extraction noise (16/7 has no short decimal): once the RH relations hold to TOL,
    # record the exact RH values; the full-grid verification below then runs with them against the lambdas
    rho2 = rho1 * (gamma + 1) * Ms ** 2 / ((gamma - 1) * Ms ** 2 + 2); u2 = _nice(Ms * c1 * (1 - rho1 / rho2))
    d = dict(kind="shock_blobs", Ms=Ms, rho1=rho1, p1=p1, rho2=rho2, p2=p2, u2=u2, x_slab=[xL, xR], ds=ds, Tb=Tb,
             rhob=_nice(p1 / (R * Tb)), rb=rb, db=db, centres=cents)        # rhob = p1/(R Tb): isobaric blobs (sec. 7)
    Tamb_f = model([Tb, rb, db] + [v for c in cents for v in c], X, Y, Z)
    ck = [("p blobs", _verify("p blobs", H * p2 + (1 - H) * p1, F["p"])),
          ("u blobs", _verify_signed("u blobs", F["u"], H * u2)),
          ("rho blobs", _verify("rho blobs", H * rho2 + (1 - H) * p1 / (R * Tamb_f), F["rho"]))]
    return d, ck, T1, rho1


def p3_ic(case, R, gamma):
    """(ic dict, geometry, checks, T0 reference, rho reference) of a P3 case JSON; ValueError if the IC is no P3 form"""
    bc = case.get("boundary_conditions") or {}
    types = {f: (v or {}).get("type") for f, v in bc.items() if isinstance(v, dict)}
    if types and set(types.values()) != {"PERIODIC"}: raise ValueError(f"P3 cases are periodic on all faces, got {types}")
    X, Y, Z = _grid(case); ic = case["initial_condition"]
    for k in ("x", "y", "z"):
        if [float(v) for v in case["domain"][k]["range"]] != [0.0, 1.0]: raise ValueError("P3 cases live in the unit box")
    F = {k: _field(ic, k, X, Y, Z) for k in ("rho", "u", "v", "w", "p")}
    mv = lambda k: float(np.max(np.abs(F[k])))
    only = lambda k, ax: all(_vary(F[k], a_) == 0.0 for a_ in range(3) if a_ != ax)
    if mv("u") == mv("v") == mv("w") == 0.0: kind = "slab"
    elif mv("v") == mv("w") == 0.0 and only("u", 0): kind = "shock_blobs"
    elif mv("w") == 0.0 and only("u", 1) and mv("v") > 0: kind = "kh"
    elif mv("w") == 0.0 and mv("u") > 0 and mv("v") > 0: kind = "tgv"
    else: raise ValueError("initial condition matches no P3 form (tgv / slab / kh / shock_blobs)")
    if kind == "shock_blobs": d, ck, T0ref, rho_ref = _inv_blobs(ic, R, X, Y, Z, F, gamma)
    else: d, ck, T0ref, rho_ref = {"tgv": _inv_tgv, "slab": _inv_slab, "kh": _inv_kh}[kind](ic, R, X, Y, Z, F)
    return d, P3_GEOMETRY[kind], ck, float(T0ref), float(rho_ref)


def setup_keys(res, rj):
    """the keys of --add-setup-keys for one run, from its own case JSON (see the module docstring)"""
    meta, _ = load_meta(res)
    case_p = find_case(res, meta); case = json.load(open(case_p))
    mp = case["material_properties"]; R = float(mp["equation_of_state"]["specific_gas_constant"])
    tr = mp["transport"]
    if "bulk_viscosity" not in tr: raise KeyError(f"{case_p}: no transport.bulk_viscosity")
    X, Y, Z = _grid(case)
    ic = case["initial_condition"]
    out = dict(case_file=os.path.basename(case_p), domain=[list(map(float, case["domain"][k]["range"])) for k in ("x", "y", "z")],
               bulk_viscosity=float(tr["bulk_viscosity"]))
    checks = []
    if isinstance(ic["p"], str) and (m := BALL_P.fullmatch(ic["p"])):                     # P2 blast
        Rp, T0, dT, cx, cy, cz, r0, K = map(float, m.groups())
        if abs(Rp - R) > 1e-12 * R: raise ValueError(f"p lambda prefactor {Rp} != EOS R {R}")
        if not isinstance(ic["rho"], (int, float)): raise ValueError("P2 ball with non-uniform rho")
        rho = float(ic["rho"])
        d = dict(kind="ball", Ts=_r12(T0 + dT), T0=_r12(T0), r0=r0, delta=_r12(1.0 / K), centre=[cx, cy, cz], rho=rho)
        r = np.sqrt((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)
        Tform = d["T0"] + (d["Ts"] - d["T0"]) * (1.0 - np.tanh((r - d["r0"]) / d["delta"])) / 2.0
        Tcase = ic_value_arr(ic["p"], X, Y, Z) / (rho * R)
        checks.append(("T(r,0) ball", _verify("T(r,0) ball", Tform, Tcase)))
        if abs(d["T0"] - float(rj["T0"])) > 1e-9 * float(rj["T0"]): raise ValueError(f"ic T0 {d['T0']} vs run.json T0 {rj['T0']}")
        out["ic"] = d; out["slice_planes_z"] = [cz]
    elif isinstance(ic["rho"], str) and (m := BLOB_RHO.fullmatch(ic["rho"])):              # P1 hot spots
        Am1 = float(m.group(1)); terms = BLOB_TERM.findall(m.group(2))
        if len(terms) != m.group(2).count("jnp.exp") or not terms: raise ValueError("unparsed hot-spot term")
        Ds = {float(t[3]) for t in terms}
        if len(Ds) != 1: raise ValueError(f"hot spots with different widths {Ds}")
        sigma = _r12(np.sqrt(Ds.pop() / 2.0)); cents = [[float(t[0]), float(t[1]), float(t[2])] for t in terms]
        if not isinstance(ic["p"], (int, float)): raise ValueError("P1 hot spots with non-uniform p")
        p = float(ic["p"])
        if abs(p / R - 1.0) > 1e-12: raise ValueError(f"p/R = {p / R} != 1: T(x,0) = 1 + (A-1) sum ... would not hold")
        d = dict(kind="blobs", A=_r12(1.0 + Am1), sigma=sigma, centres=cents, p=p)
        S = sum(np.exp(-((X - c[0])**2 + (Y - c[1])**2 + (Z - c[2])**2) / (2 * sigma**2)) for c in cents)
        Tform = 1.0 + (d["A"] - 1.0) * S
        Tcase = p / (ic_value_arr(ic["rho"], X, Y, Z) * R)
        checks.append(("T(x,0) hot spots", _verify("T(x,0) hot spots", Tform, Tcase)))
        out["ic"] = d; out["slice_planes_z"] = [c[2] for c in cents]
    else:                                                                                  # P3 (tgv, slab, kh, shock_blobs)
        try:
            d, geo, ck, T0ref, _ = p3_ic(case, R, float(mp["equation_of_state"]["specific_heat_ratio"]))
        except ValueError as e:
            raise ValueError(f"{case_p}: initial condition matches neither the P2 ball, the P1 hot-spot nor a P3 form ({e})")
        checks += ck
        if abs(T0ref - float(rj["T0"])) > 1e-9 * max(1.0, abs(T0ref)): raise ValueError(f"P3 reference T0 {T0ref} vs run.json T0 {rj['T0']}")
        zc = 0.5 * sum(map(float, case["domain"]["z"]["range"]))
        out["geometry"] = geo; out["ic"] = d; out["slice_planes_z"] = [zc]                  # P3_DESIGN: slice z = 0.5 for every case
    cf = (case.get("forcings") or {}).get("custom_forcing")
    if cf:
        m = HEAT_Q.fullmatch(cf["p"])
        if not m: raise ValueError(f"unparsed heat source {cf['p']!r}")
        Q0, hx, hy, hz, D = map(float, m.groups())
        h = dict(Q0=Q0, s=_r12(np.sqrt(D / 2.0)), centre=[hx, hy, hz])
        Qform = h["Q0"] * np.exp(-((X - hx)**2 + (Y - hy)**2 + (Z - hz)**2) / (2 * h["s"]**2))
        Qcase = np.asarray(eval(cf["p"], {"__builtins__": {}, "jnp": np})(X, Y, Z, 0.0), dtype=float)
        checks.append(("Q heater", _verify("Q heater", Qform, Qcase)))
        P = source_power(case, meta)
        if rj.get("Q_power") is None or abs(P - float(rj["Q_power"])) > 1e-12 * abs(P):
            raise ValueError(f"sum(Q dV) {P} vs run.json Q_power {rj.get('Q_power')}")
        out["heater"] = h
    elif rj.get("Q_power"):
        raise ValueError("run.json has Q_power but the case has no custom_forcing")
    return out, checks, case_p


def ic_value_arr(expr, X, Y, Z):
    return np.asarray(eval(expr, {"__builtins__": {}, "jnp": np})(X, Y, Z), dtype=float)


def add_setup_keys(res, dry=False):
    p = run_file(res, "run.json")
    if not os.path.exists(p): raise FileNotFoundError(f"no run.json (setup/ or ./) in {res}")
    old = json.load(open(p))
    keys, checks, case_p = setup_keys(res, old)
    clash = {k: (old[k], v) for k, v in keys.items() if k in old and old[k] != v}
    if clash: raise ValueError(f"{p}: existing keys differ from the case-derived values {clash}")
    add = {k: v for k, v in keys.items() if k not in old}
    ck = "  ".join(f"{n} rel.err {e:.1e}" for n, e in checks)
    if not add:
        print(f"UNCHANGED {p}  ({os.path.basename(case_p)}; {ck})"); return
    new = dict(old); new.update(add)
    print(f"{'DRY ' if dry else ''}ADD {p}  <- {os.path.basename(case_p)}  {json.dumps(add)}  [{ck}]")
    if dry: return
    dump(new, p)
    back = json.load(open(p))
    bad = [k for k in old if k not in back or back[k] != old[k] or type(back[k]) is not type(old[k])]
    if bad or set(back) != set(old) | set(add) or any(back[k] != v for k, v in add.items()):
        dump(old, p)
        raise RuntimeError(f"{p}: re-read mismatch on {bad}; original content restored")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", help="run root(s) experiments/<family>/cases/<case>/runs/<run>")
    ap.add_argument("--add-keys", action="store_true", help="only append case + run to each run's existing run.json")
    ap.add_argument("--add-setup-keys", action="store_true",
                    help="append case_file, domain, bulk_viscosity, ic, heater, slice_planes_z (parsed + verified from the case JSON)")
    ap.add_argument("--experiment", help="P1 / P2 (full mode; enters the 'name' key)")
    ap.add_argument("--lane", help="OLD lane id (full mode); default: 'lane' of the run's existing run.json")
    ap.add_argument("--case", help="override the case name taken from the path")
    ap.add_argument("--run", help="override the run name taken from the path")
    ap.add_argument("--T0-fixed", type=float, default=None); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.add_keys:
        for d in a.run_dirs: add_keys(d, a.case, a.run, a.dry)
        return
    if a.add_setup_keys:
        for d in a.run_dirs: add_setup_keys(d, a.dry)
        return
    if len(a.run_dirs) != 1: ap.error("full mode takes exactly one run dir (--add-keys takes many)")
    if not a.experiment: ap.error("--experiment is required in full mode")
    res = os.path.abspath(a.run_dirs[0])
    lane = a.lane
    if lane is None:
        prev = run_file(res, "run.json")
        if not os.path.exists(prev): ap.error("--lane is required when the run has no run.json yet")
        lane = json.load(open(prev))["lane"]
    case_name, run_name = case_run_of(res)
    case_name, run_name = a.case or case_name, a.run or run_name
    meta, meta_name = load_meta(res)
    case_p = find_case(res, meta); case = json.load(open(case_p))
    mp = case["material_properties"]; eos = mp["equation_of_state"]; tr = mp["transport"]
    gamma = float(eos["specific_heat_ratio"]); R = float(eos["specific_gas_constant"])
    mu = float(tr["dynamic_viscosity"]["value"]); kappa0, b = kappa_law(tr["thermal_conductivity"]["value"])
    N = int(case["domain"]["x"]["cells"])
    ic = case["initial_condition"]
    L = [case["domain"][k]["range"] for k in ("x", "y", "z")]
    x0, y0, z0 = L[0][0], L[1][0], L[2][0]
    p3 = None
    if not (isinstance(ic["p"], str) and BALL_P.fullmatch(ic["p"])) and not (isinstance(ic["rho"], str) and BLOB_RHO.fullmatch(ic["rho"])):
        p3 = p3_ic(case, R, gamma)                                   # P3: T0 = the case's reference temperature (P3_DESIGN sec. 5)
    if p3 is not None:
        if a.T0_fixed is not None: ap.error("--T0-fixed is for P1; a P3 run takes T0 from its IC")
        T0, rho0, E0 = p3[3], p3[4], None
        print("P3 ic", json.dumps(p3[0]), "geometry", p3[1], "  ".join(f"{n} err {e:.1e}" for n, e in p3[2]))
    elif a.T0_fixed is not None:
        T0 = a.T0_fixed; rho0 = 1.0 if isinstance(ic["rho"], str) else float(ic["rho"])
        E0 = None
    else:
        rho0 = ic_value(ic["rho"], x0, y0, z0)
        p_far = ic_value(ic["p"], x0, y0, z0)
        T0 = p_far / (rho0 * R)
        r0 = first_row(res)
        if "E_thermal_minus_bg" in r0: E0 = float(r0["E_thermal_minus_bg"])
        elif "E_blast" in r0: E0 = float(r0["E_blast"])
        elif "E_th" in r0:
            V = np.prod([hi - lo for lo, hi in L]); E0 = float(r0["E_th"]) - p_far * V / (gamma - 1)
        else: raise KeyError("no t=0 blast-energy column")
        if abs(float(r0["t"])) > 0: raise ValueError("first diagnostics row is not t = 0")
    # cross-checks against the lane's own run_meta (only keys it records)
    for key, val in (("kappa0", kappa0), ("mu", mu), ("gamma", gamma), ("R", R), ("T0", T0)):
        if key in meta and meta[key] is not None:
            if abs(float(meta[key]) - val) > 1e-12 * max(1.0, abs(val)):
                raise ValueError(f"{key}: case {val} vs {meta_name} {meta[key]}")
    if int(meta.get("N", N)) != N: raise ValueError("N mismatch")
    xi0 = 1.1517 if (abs(gamma - 5.0 / 3.0) < 1e-12 and E0 is not None) else None   # blast runs only
    out = dict(name=f"{a.experiment}_{lane}_{N}", lane=lane, gamma=gamma, R=R, kappa0=kappa0, kappa_exponent=b,
               mu=mu, N=N, T0=T0, E0=E0, rho0=rho0, xi0=xi0)
    P = source_power(case, meta)
    if P is not None: out["Q_power"] = P
    if case_name and run_name: out["case"] = case_name; out["run"] = run_name
    setup = os.path.join(res, "setup")
    dest = os.path.join(setup, "run.json") if os.path.isdir(setup) else os.path.join(res, "run.json")
    print(json.dumps(out), "<-", os.path.basename(case_p), meta_name, meta.get("status"), "->", dest)
    if not a.dry:
        dump(out, dest)


if __name__ == "__main__":
    main()
