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

--add-keys: load the EXISTING run.json of each run (setup/run.json, else ./run.json), append "case" and "run" (from the
path) and write it back to the same file with the same json.dump(indent=1) formatting.  Nothing else is derived or
rewritten.  After the write the file is re-read: every old key must be present with an equal value of the same type, and
the key set must be old + {case, run}; otherwise the original content is written back and the run fails.  A run.json
without "lane", or with an existing case/run that disagrees with the path, is a hard fail.  A run.json that already
carries the right case/run is not touched (reported UNCHANGED), so a re-run is a no-op.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", help="run root(s) experiments/<family>/cases/<case>/runs/<run>")
    ap.add_argument("--add-keys", action="store_true", help="only append case + run to each run's existing run.json")
    ap.add_argument("--experiment", help="P1 / P2 (full mode; enters the 'name' key)")
    ap.add_argument("--lane", help="OLD lane id (full mode); default: 'lane' of the run's existing run.json")
    ap.add_argument("--case", help="override the case name taken from the path")
    ap.add_argument("--run", help="override the run name taken from the path")
    ap.add_argument("--T0-fixed", type=float, default=None); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.add_keys:
        for d in a.run_dirs: add_keys(d, a.case, a.run, a.dry)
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
    if a.T0_fixed is not None:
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
