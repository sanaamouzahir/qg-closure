"""Write run.json (keys of runplots README section 3) into a lane's results_<N>/ directory, derived ONLY from that run's
own files: the case JSON (located by the sha256 recorded in run_meta.json / run_summary.json), run_meta/run_summary,
and diagnostics/diagnostics.csv (t = 0 row, for E0).  Nothing is typed from memory.

    python make_runjson.py <results_dir> --experiment P2 --lane C3_mu1em6 [--T0-fixed 1.0] [--dry]

Derivations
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
Cross-checks (hard fail): kappa0 / mu / gamma / R / T0 against run_meta where run_meta records them.
"""
import argparse, csv, glob, hashlib, json, math, os, re, sys
import numpy as np


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_meta(res):
    for n in ("run_meta.json", "run_summary.json"):
        p = os.path.join(res, n)
        if os.path.exists(p):
            return json.load(open(p)), n
    raise FileNotFoundError(f"no run_meta.json / run_summary.json in {res}")


def find_case(res, meta):
    lane_dir = os.path.dirname(os.path.abspath(res))
    want = meta.get("case_sha256")
    cands = sorted(glob.glob(os.path.join(lane_dir, "case_*.json")))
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


def first_row(res):
    p = os.path.join(res, "diagnostics", "diagnostics.csv")
    with open(p) as fh:
        return next(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir"); ap.add_argument("--experiment", required=True); ap.add_argument("--lane", required=True)
    ap.add_argument("--T0-fixed", type=float, default=None); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    res = os.path.abspath(a.results_dir)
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
    out = dict(name=f"{a.experiment}_{a.lane}_{N}", lane=a.lane, gamma=gamma, R=R, kappa0=kappa0, kappa_exponent=b,
               mu=mu, N=N, T0=T0, E0=E0, rho0=rho0, xi0=xi0)
    print(json.dumps(out), "<-", os.path.basename(case_p), meta_name, meta.get("status"))
    if not a.dry:
        json.dump(out, open(os.path.join(res, "run.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
