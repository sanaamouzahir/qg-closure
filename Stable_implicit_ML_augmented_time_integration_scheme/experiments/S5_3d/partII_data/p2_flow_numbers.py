"""p2_flow_numbers.py -- Part II data spec (20 Nov 2026), job J3: the flow numbers of the nine 3-D cases at the window
start t0 and at T, and the acoustic Courant number of every N; CPU only, numpy only (no jax), read-only on every input.

Inputs (nothing is re-derived that the pipeline already fixes):
  * each case's REFERENCE RECORD (json; the one the lock runs pinned): the window start state = files_read_sha256["0"]
    (the warmed start, c 0) and the state at T = files_written_sha256[str(window)]; t0, T, h_rk3, window from the record.
    Every state file is sha256-checked against the record before use (mismatch = STOP, no fallback).
  * each case's SETUP (JAX-Fluids case json of the repo, the parent of every 3-D conduction case): gamma, gas constant R,
    dynamic viscosity mu, the conductivity string lambda(T), the domain and the cells.  The conduction sweep cases are
    the parent with ONLY the conductivity coefficient replaced, by the sweep's own builder (ljc.tgc_case, the code
    cs_case.py used; cs_case.FLOWS gives the parent of each flow).
  * the cell temperature and the convection speed |v| + c come from ml3d.fields3d.Fields (the nets' own field code):
    T = (gamma - 1)(E - ke) / (rho R), speed = |v| + sqrt(gamma p / rho).
Definitions (spec J3): L = 1 (the unit box), U = V0 = 0.35 (Taylor-Green) or U0 = 1 (Kelvin-Helmholtz; also L = delta =
0.03); c_p = gamma R / (gamma - 1); chi = lambda(T) / (rho c_p) (the SPEC's chi, with c_p; the net's own diffusivity
lambda(T) / (rho c_v) is reported beside it as chi_cv, never in its place); Re = rho0 U L / mu; Pr = c_p mu / lambda(T0);
Pe = U L / chi_max; Pe_a = max(|u| + c_s) dx / chi_max; Ma_max = max(|u| / c_s); CFL_a = max(|u| + c_s) dt / dx with
dt = (T - t0) / N.  Nominal rho0, T0 (and T1 for KH) are the case's own initial-condition values, read from the setup
(p_inf / (R T0)); the job checks them against the initial condition evaluated on the grid (ljc.eval_ic).
Check (spec): Pe = Re Pr when chi is taken at rho0, T0 (written per case; |relative difference| <= 1e-12 or STOP).

    python -B p2_flow_numbers.py run   --cases cases_flow_numbers.csv --out OUT     (ORCD CPU job: p2_flow.slurm)
    python -B p2_flow_numbers.py state --record R --case C --which t0|T [--state-root D]   one state, printed (tests)
Outputs (OUT): flow_numbers.csv (case, lambda0, t, ... one row per case and time), cfl.csv (case, N, dt, CFL_a at t0, at
T, and their max), inputs_sha256.json (every file read, its sha), README_columns.md.  Exit 0 ok; 2 STOP (a check)."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (SI, os.path.join(S5, "lean_two_jobs", "code"), os.path.join(S5, "nn2_inloop1", "cs16")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import ljc  # noqa: E402  (pure python at import)
import cs_case  # noqa: E402  (pure python at import)
from ml3d.fields3d import Fields  # noqa: E402  (numpy)

FLOW_U = {"TGV": dict(U=0.35, L=1.0, words="Taylor-Green vortex"),
          "KH": dict(U=1.0, L=1.0, delta=0.03, words="Kelvin-Helmholtz instability")}


class Stop(Exception):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def local_path(p, state_root):
    """the record's absolute ORCD path, or the same path re-rooted under state_root (tests on a fetched copy)"""
    if state_root is None or os.path.isfile(p):
        return p
    parts = p.replace("\\", "/").split("/")
    for i in range(len(parts)):
        q = os.path.join(state_root, *parts[i:])
        if os.path.isfile(q):
            return q
    return p


def setup_of(flow, kappa0):
    """the case setup dict: the flow's parent setup, conductivity coefficient replaced by kappa0 (cs_case / ljc rule)"""
    fd = cs_case.FLOWS[flow]
    d = os.path.join(SI, "experiments", *fd["rel"])
    p = os.path.join(d, fd["case"])
    with open(p, encoding="utf-8") as fh:
        parent = json.load(fh)
    case = parent if float(kappa0) == float(fd["kappa_parent"]) else ljc.tgc_case(parent, float(kappa0))
    return case, p, sha256_file(p)


def constants_of(case):
    mp = case["material_properties"]
    g = float(mp["equation_of_state"]["specific_heat_ratio"])
    R = float(mp["equation_of_state"]["specific_gas_constant"])
    mu = float(mp["transport"]["dynamic_viscosity"]["value"])
    lam_s = mp["transport"]["thermal_conductivity"]["value"]
    lam = eval(lam_s, {"np": np})  # the setup's own string, e.g. "lambda T: 0.2 * T**3"  # noqa: S307
    dom = case["domain"]
    dx = [(float(dom[a]["range"][1]) - float(dom[a]["range"][0])) / int(dom[a]["cells"]) for a in ("x", "y", "z")]
    return dict(gamma=g, R=R, mu=mu, lam_str=lam_s, lam=lam, dx=dx, cp=g * R / (g - 1.0), cv=R / (g - 1.0),
                N=int(dom["x"]["cells"]))


# nominal stream values = the setup parameters the spec names (TGV: p_inf 0.6, T0 1 -> rho0 1; KH: Th4_Tc1, p 0.6);
# checked against the initial condition evaluated on the grid (tanh tails leave ~3e-7 there, so the check is 1e-5)
NOMINAL = {"TGV": dict(T0=1.0, p0=0.6), "KH": dict(T0=1.0, T1=4.0, p0=0.6)}
NOMINAL_TOL = 1e-5


def nominal(flow, case, C):
    """rho0, T0 (+ T1, rho1 for KH): the setup's nominal values, checked on the grid (ljc.eval_ic)"""
    ic = ljc.eval_ic(case, N=C["N"])
    n = NOMINAL[flow]
    if flow == "TGV":
        got = dict(T0=float(np.mean(ic["T"])), p0=float(np.mean(ic["p"])))
    else:
        got = dict(T0=float(np.min(ic["T"])), T1=float(np.max(ic["T"])), p0=float(np.mean(ic["p"])))
    for k, v in n.items():
        if abs(got[k] - v) > NOMINAL_TOL * abs(v):
            raise Stop("%s nominal %s: setup grid gives %r, expected %r" % (flow, k, got[k], v))
    out = dict(rho0=n["p0"] / (C["R"] * n["T0"]), T0=n["T0"], p0=n["p0"], ic_check=got)
    if flow == "KH":
        out.update(T1=n["T1"], rho1=n["p0"] / (C["R"] * n["T1"]))
    return out


def state_numbers(u, C):
    F = Fields.from_constants(C["gamma"], C["R"], C["lam"], C["dx"])
    rho = u[0]
    v2 = (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / (rho * rho)
    p = (C["gamma"] - 1.0) * (u[4] - 0.5 * rho * v2)
    cs = np.sqrt(np.maximum(C["gamma"] * p / rho, 0.0))
    T = F.temperature(u)
    lamT = C["lam"](T)
    chi = lamT / (rho * C["cp"])
    chi_cv = F.kappa(u)
    speed = F.speed(u)
    if not (np.all(np.isfinite(u)) and np.all(rho > 0) and np.all(p > 0)):
        raise Stop("state not admissible (non-finite, rho <= 0 or p <= 0)")
    return dict(speed_max=float(np.max(speed)), Ma_max=float(np.max(np.sqrt(v2) / cs)), chi_max=float(np.max(chi)),
                chi_cv_max=float(np.max(chi_cv)), T_min=float(np.min(T)), T_max=float(np.max(T)),
                rho_min=float(np.min(rho)), rho_max=float(np.max(rho)), p_min=float(np.min(p)))


def load_state(rec, which, state_root, shas):
    if which == "t0":
        e = rec["files_read_sha256"]["0"]
        t = float(rec["t0"])
    else:
        e = rec["files_written_sha256"][str(int(rec["window"]))]
        t = float(rec["T"])
    p = local_path(e["path"], state_root)
    s = sha256_file(p)
    if s != e["sha256"]:
        raise Stop("sha mismatch %s: %s != record %s" % (p, s, e["sha256"]))
    shas[e["path"]] = s
    u = np.load(p)
    if u.shape[0] != 5:
        raise Stop("state %s: shape %s (expected 5 conserved fields first)" % (p, u.shape))
    return u, t


def case_rows(row, state_root, shas):
    flow, case_code, k0 = row["flow"], row["case"], float(row["kappa0"])
    case, setup_path, setup_sha = setup_of(flow, k0)
    shas[setup_path] = setup_sha
    C = constants_of(case)
    if abs(C["lam"](1.0) - k0) > 1e-12 * k0:
        raise Stop("%s: lambda(1) = %r, kappa0 %r" % (case_code, C["lam"](1.0), k0))
    rp = local_path(row["record"], state_root)
    shas[row["record"]] = sha256_file(rp)
    with open(rp, encoding="utf-8") as fh:
        rec = json.load(fh)
    if rec.get("case") != case_code:
        raise Stop("record %s is for %r, not %s" % (rp, rec.get("case"), case_code))
    nm = nominal(flow, case, C)
    fu = FLOW_U[flow]
    U, L = fu["U"], fu["L"]
    Re = nm["rho0"] * U * L / C["mu"]
    Pr = C["cp"] * C["mu"] / C["lam"](nm["T0"])
    chi0 = C["lam"](nm["T0"]) / (nm["rho0"] * C["cp"])
    Pe0 = U * L / chi0
    if abs(Pe0 - Re * Pr) > 1e-12 * Pe0:
        raise Stop("%s: Pe(rho0, T0) = %r != Re Pr = %r" % (case_code, Pe0, Re * Pr))
    out, states = [], {}
    for which in ("t0", "T"):
        u, t = load_state(rec, which, state_root, shas)
        s = state_numbers(u, C)
        states[which] = s
        r = dict(case=case_code, flow=fu["words"], lambda0=k0, lambda_law=C["lam_str"], which=which, t=t,
                 Re=Re, Pr=Pr, Pe=U * L / s["chi_max"], Pe_a=s["speed_max"] * C["dx"][0] / s["chi_max"],
                 Ma_max=s["Ma_max"], max_speed_plus_sound=s["speed_max"], chi_max=s["chi_max"],
                 chi_cv_max=s["chi_cv_max"], Pe_at_rho0_T0=Pe0, Re_times_Pr=Re * Pr,
                 Pe_check_rel=abs(Pe0 - Re * Pr) / Pe0, U=U, L=L, rho0=nm["rho0"], T0=nm["T0"], mu=C["mu"],
                 gamma=C["gamma"], R=C["R"], c_p=C["cp"], dx=C["dx"][0], T_min=s["T_min"], T_max=s["T_max"],
                 rho_min=s["rho_min"], rho_max=s["rho_max"], p_min=s["p_min"])
        if flow == "KH":
            d = fu["delta"]
            chi1 = C["lam"](nm["T1"]) / (nm["rho1"] * C["cp"])
            r.update(Re_delta=nm["rho0"] * U * d / C["mu"], Pe_delta=U * d / s["chi_max"],
                     Pe_cold=U * L / chi0, Pe_hot=U * L / chi1, Pe_cold_delta=U * d / chi0, Pe_hot_delta=U * d / chi1,
                     T1=nm["T1"], rho1=nm["rho1"])
        out.append(r)
    cfl = []
    W = float(rec["T"]) - float(rec["t0"])
    for N in [int(x) for x in row["N_list"].split()]:
        dt = W / N
        a, b = (states[w]["speed_max"] * dt / C["dx"][0] for w in ("t0", "T"))
        cfl.append(dict(case=case_code, N=N, dt=dt, CFL_a_t0=a, CFL_a_T=b, CFL_a=max(a, b)))
    return out, cfl


COLUMNS_DOC = """# flow_numbers.csv / cfl.csv columns (p2_flow_numbers.py)
flow_numbers.csv, one row per case and time (which = t0 window start, T window end):
case, flow, lambda0 (conductivity coefficient, lambda(T) = lambda0 T^3), lambda_law (the setup string), which, t,
Re = rho0 U L / mu, Pr = c_p mu / lambda(T0), Pe = U L / chi_max, Pe_a = max(|u| + c_s) dx / chi_max, Ma_max,
max_speed_plus_sound, chi_max (lambda / (rho c_p)), chi_cv_max (lambda / (rho c_v): the net input's diffusivity, for
comparison only), Pe_at_rho0_T0, Re_times_Pr, Pe_check_rel (the spec's check), U, L, rho0, T0, mu, gamma, R, c_p, dx,
T_min, T_max, rho_min, rho_max, p_min; Kelvin-Helmholtz only: Re_delta, Pe_delta (L = delta = 0.03), Pe_cold, Pe_hot
(chi at the cold stream rho0, T0 and the hot stream rho1, T1), Pe_cold_delta, Pe_hot_delta, T1, rho1.
cfl.csv: case, N, dt = (T - t0) / N, CFL_a_t0, CFL_a_T (= max(|u| + c_s) dt / dx at that state), CFL_a = their max.
"""


def run(a):
    os.makedirs(a.out, exist_ok=True)
    shas, fn, cf = {}, [], []
    with open(a.cases, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if not r["case"].startswith("#")]
    for r in rows:
        x, y = case_rows(r, a.state_root, shas)
        fn += x
        cf += y
        print("ok %s" % r["case"], flush=True)
    keys = []
    for r in fn:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(a.out, "flow_numbers.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(fn)
    with open(os.path.join(a.out, "cfl.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cf[0].keys()))
        w.writeheader()
        w.writerows(cf)
    with open(os.path.join(a.out, "inputs_sha256.json"), "w") as fh:
        json.dump(dict(files=shas, code=sha256_file(os.path.abspath(__file__)),
                       commit=os.environ.get("RUN_TREE_COMMIT", "")), fh, indent=1)
    with open(os.path.join(a.out, "README_columns.md"), "w") as fh:
        fh.write(COLUMNS_DOC)
    return 0


def one_state(a):
    flow = "KH" if a.case.startswith("KH") else "TGV"
    k0 = cs_case.FLOWS[flow]["kappa_parent"] if a.case in ("KHr_64", "TGVL_64") else cs_case.CASES[a.case]["kappa0"]
    case, _p, _s = setup_of(flow, k0)
    C = constants_of(case)
    with open(local_path(a.record, a.state_root), encoding="utf-8") as fh:
        rec = json.load(fh)
    u, t = load_state(rec, a.which, a.state_root, {})
    print(json.dumps(dict(case=a.case, t=t, **state_numbers(u, C)), indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--cases", default=os.path.join(HERE, "cases_flow_numbers.csv"))
    r.add_argument("--out", required=True)
    r.add_argument("--state-root", default=None)
    s = sp.add_parser("state")
    s.add_argument("--record", required=True)
    s.add_argument("--case", required=True)
    s.add_argument("--which", choices=("t0", "T"), default="t0")
    s.add_argument("--state-root", default=None)
    a = ap.parse_args(argv)
    try:
        return run(a) if a.cmd == "run" else one_state(a)
    except Stop as ex:
        print("STOP: %s" % ex, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
