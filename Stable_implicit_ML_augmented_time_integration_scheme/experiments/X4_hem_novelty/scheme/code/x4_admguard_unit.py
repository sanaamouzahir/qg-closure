"""Unit + static checks of X4 '+admguard' (x4s_admguard.py) and the versioned runner e31_run_x4g.py.  numpy only (no
jax): the guard's core is backend-agnostic (xp = numpy here, jax.numpy in the runner) and the predicate is passed in
(the runner passes e16_gpu.pos_ok itself; here a numpy twin of the same formula, rho / p / T > 0 and finite).
    python x4_admguard_unit.py   -> ../checks/admguard_unit.json, exit 0 iff every check passes
U1 silent on an admissible guess: the SAME object returned, no arithmetic.
U2 p < 0 in one cell (synthetic hot-bump-like overshoot): theta in (0, 1), u0 admissible, bracket [theta, hi] of width
   <= 2^-52, inadmissible at hi; theta equals the exact root theta* of p(theta) = 0 in that cell (closed form, quadratic)
   to the bracket width.
U3 rho < 0: theta = exact root of the linear rho(theta) to the bracket width.
U4 non-finite entries in u^P: masked (no move there), counted, u0 finite and admissible.
U5 theta* below 2^-60: theta = 0 and u0 == u_n bitwise (the u_n fallback is the limit of the rule).
U6 inadmissible u_n refused (AssertionError).
U7 bisect_theta equals E35's e35_arms.bisect_theta (the R3 rule) on 200 random monotone predicates, bitwise.
U8 convexity used in the justification: on 300 random (u_n admissible, u^P random) pairs the admissible thetas on a
   2001-point grid form ONE interval starting at 0.
U9 wiring with a fake runner module: the guard is the outermost predictor wrapper; silent -> object identity and
   rec['admguard'] = {'fired': False}; fired -> the step receives the guarded guess, st._e16_u / _e16_pred follow it,
   st.t_diag grows, post_step writes rec['admguard'], KEEP_RAMP gets the key once; install idempotent.
S1 static: e31_run_x4g.py == the builder's output from the committed e31_run_x3.py, and its diff to e31_run_x3.py is
   only the header, the tokens, the install blocks and the row keys (22 lines since +posdamp was added).
S2 static fresh-process parse (X3 harness): OFF ids never import x4s_admguard and replace no function object; ON ids
   are accepted by the option check (they reach the setup stub, before jax); +admguard alone stays off the X4S module.
"""
import json
import math
import os
import random
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, HERE)
import x4s_admguard as G  # noqa: E402

GAS = (1.4, 1.0)


def pos_ok_np(u, gas=GAS):
    """numpy twin of e16_gpu.pos_ok (same statements: finite u, p, T; rho, p, T > 0)."""
    g, Rg = gas
    with np.errstate(all="ignore"):
        rho = u[0]
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        T = p / (rho * Rg)
        return bool(np.all(np.isfinite(u)) & np.all(np.isfinite(p)) & np.all(np.isfinite(T)) & (np.min(rho) > 0)
                    & (np.min(p) > 0) & (np.min(T) > 0))


def pos_info_np(u, gas=GAS):
    g, Rg = gas
    with np.errstate(all="ignore"):
        rho = u[0]
        p = (g - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / rho)
        T = p / (rho * Rg)
    out = {"finite": bool(np.all(np.isfinite(u)))}
    for nm, a in (("rho", rho), ("p", p), ("T", T)):
        out["min_" + nm] = float(np.nanmin(np.where(np.isfinite(a), a, -np.inf)))
    out["positive"] = pos_ok_np(u, gas)
    out["lost"] = None if out["positive"] else "rho/p/T"
    return out


def state(n=6, seed=0, p0=0.6e-3, rho0=6.4e-4):
    """Hot-bump-like admissible conserved state on n^3 (rho ~ 6.4e-4, p ~ 6e-4, small momenta)."""
    r = np.random.default_rng(seed)
    rho = rho0 * (1.0 + 0.1 * r.random((n, n, n)))
    v = 1e-2 * (r.random((3, n, n, n)) - 0.5)
    p = p0 * (1.0 + 0.5 * r.random((n, n, n)))
    E = p / (GAS[0] - 1.0) + 0.5 * rho * np.sum(v ** 2, axis=0)
    return np.stack([rho, rho * v[0], rho * v[1], rho * v[2], E])


def p_of(u):
    return (GAS[0] - 1.0) * (u[4] - 0.5 * (u[1] ** 2 + u[2] ** 2 + u[3] ** 2) / u[0])


def theta_root_p(un, du, c):
    """Exact theta* where p = 0 in cell c along un + theta du: rho(E) - |m|^2/2 = 0 is a quadratic in theta."""
    r0, r1 = un[0][c], du[0][c]
    E0, E1 = un[4][c], du[4][c]
    m0 = np.array([un[k][c] for k in (1, 2, 3)])
    m1 = np.array([du[k][c] for k in (1, 2, 3)])
    a = r1 * E1 - 0.5 * m1 @ m1
    b = r0 * E1 + r1 * E0 - m0 @ m1
    cc = r0 * E0 - 0.5 * m0 @ m0
    rts = np.roots([a, b, cc]) if abs(a) > 0 else np.array([-cc / b])
    rts = [float(x.real) for x in np.atleast_1d(rts) if abs(x.imag) < 1e-12 and 0.0 < x.real <= 1.0]
    return min(rts)


def check(name, ok, **kw):
    return dict(kw, check=name, pass_=bool(ok))


def u1():
    un = state()
    uP = un * 1.01
    u0, rec = G.guard(un, uP, pos_ok_np, np)
    return check("U1 silent: same object", (u0 is uP) and rec == {"fired": False})


def u2():
    un = state(seed=1)
    uP = un.copy()
    c = (3, 2, 4)
    uP[4][c] = -50.0 * un[4][c]                          # energy overshoot -> p < 0 (T < 0, kappa < 0) in one cell
    u0, rec = G.guard(un, uP, pos_ok_np, np)
    du = uP - un
    ts = theta_root_p(un, du, c)
    th, hi = rec["theta"], rec["theta_bracket_hi"]
    ok = (rec["fired"] and 0.0 < th < 1.0 and pos_ok_np(u0) and not pos_ok_np(un + hi * du)
          and hi - th <= 2.0 ** -52 and th <= ts <= hi + 4e-16 and abs(th - ts) <= 2.0 ** -51)
    return check("U2 p<0 one cell: theta = exact root", ok, theta=th, hi=hi, theta_exact=ts,
                 raw_min_p=float(np.min(p_of(uP))), guarded_min_p=float(np.min(p_of(u0))))


def u3():
    un = state(seed=2)
    uP = un.copy()
    c = (1, 1, 1)
    uP[0][c] = -3.0 * un[0][c]
    u0, rec = G.guard(un, uP, pos_ok_np, np)
    du = uP - un
    tr = un[0][c] / (un[0][c] - uP[0][c])                 # rho(theta) = 0 (linear)
    tp = theta_root_p(un, du, c)                          # p may vanish first (rho e concave): take the smaller
    ts = min(tr, tp)
    th, hi = rec["theta"], rec["theta_bracket_hi"]
    ok = rec["fired"] and pos_ok_np(u0) and th <= ts <= hi + 4e-16 and hi - th <= 2.0 ** -52
    return check("U3 rho<0: theta = first root of rho or p", ok, theta=th, theta_rho=tr, theta_p=tp)


def u4():
    un = state(seed=3)
    uP = un * 1.001
    uP[2][(0, 5, 2)] = np.nan
    uP[4][(4, 4, 4)] = np.inf
    u0, rec = G.guard(un, uP, pos_ok_np, np)
    # the masked direction is admissible all the way: bisection (which never tests theta = 1, as in E35 R3) returns the
    # largest float below 1 it reaches, 1 - 2^-53
    ok = (rec["fired"] and rec["nonfinite_masked"] == 2 and bool(np.all(np.isfinite(u0))) and pos_ok_np(u0)
          and u0[2][(0, 5, 2)] == un[2][(0, 5, 2)] and u0[4][(4, 4, 4)] == un[4][(4, 4, 4)]
          and 1.0 - 2.0 ** -52 <= rec["theta"] < 1.0)
    return check("U4 non-finite entries masked", ok, theta=rec.get("theta"), masked=rec.get("nonfinite_masked"))


def u5():
    un = state(seed=4)
    c = (2, 2, 2)
    for k in (1, 2, 3):
        un[k][c] = 0.0
    un[4][c] = 1e-30                                      # p(u_n) = 4e-31 > 0 in that cell (still admissible)
    assert pos_ok_np(un)
    uP = un.copy()
    uP[4][c] = -1.0                                       # theta* = 1e-30 / (1 + 1e-30) << 2^-60
    u0, rec = G.guard(un, uP, pos_ok_np, np)
    ok = rec["fired"] and rec["theta"] == 0.0 and rec["theta_is_zero_u_n_fallback"] and u0.tobytes() == un.tobytes()
    return check("U5 theta*<2^-60 -> u_n bitwise", ok, theta=rec.get("theta"))


def u6():
    un = state(seed=5)
    un[4][(0, 0, 0)] = -1.0
    uP = un.copy()
    try:
        G.guard(un, uP, pos_ok_np, np)
        return check("U6 inadmissible u_n refused", False)
    except AssertionError:
        return check("U6 inadmissible u_n refused", True)


def u7():
    sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
    import e35_arms as A
    rnd = random.Random(7)
    bad = 0
    for _ in range(200):
        t = rnd.random() if rnd.random() < 0.9 else rnd.random() * 1e-15
        f = (lambda x, t=t: x < t)
        if G.bisect_theta(f, 60) != A.bisect_theta(f, 60):
            bad += 1
    return check("U7 bisect_theta == e35_arms.bisect_theta (R3 rule)", bad == 0, mismatches=bad)


def u8():
    rnd = np.random.default_rng(8)
    grid = np.linspace(0.0, 1.0, 2001)
    viol = 0
    for k in range(300):
        un = state(n=3, seed=100 + k)
        uP = un + rnd.normal(0.0, 1.0, un.shape) * np.abs(un) * rnd.choice([0.5, 2.0, 20.0])
        adm = np.array([pos_ok_np(un + t * (uP - un)) for t in grid])
        first_bad = np.argmax(~adm) if not adm.all() else len(adm)
        if adm[first_bad:].any():
            viol += 1
    return check("U8 admissible thetas form one interval [0, theta*)", viol == 0, violations=viol, pairs=300)


def u9():
    log = []
    CUR = {"st": None}
    calls = {"orig": 0}

    def orig_pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        calls["orig"] += 1
        return ops.next_uP, {"kind_detail": "fake SBDF2"}, None
    S8 = types.SimpleNamespace(pred_exactL_pc=orig_pred)
    F = types.SimpleNamespace(R=types.SimpleNamespace(S8=S8), CUR=CUR)
    Zg = types.SimpleNamespace(pos_ok=lambda u, gas: pos_ok_np(u, gas), pos_info=lambda u, gas: pos_info_np(u, gas))
    Z = types.SimpleNamespace(G=Zg, jnp=np, S6=types.SimpleNamespace(Norm=lambda w: (lambda v: float(np.sqrt(np.sum(v * v))))))

    def post_step(S, st, rec, fam, ramp=False):
        rec["base_post"] = True
        return rec
    R31 = types.SimpleNamespace(F=F, Z=Z, post_step=post_step, KEEP_RAMP=("j", "e16"), log=log.append)
    G.ADMG.update(on=False, installed=False, n_checked=0, n_fired=0, thetas=[])
    info = G.install(R31)
    info2 = G.install(R31)
    res = {"install": info, "install_again": info2}
    un = state(seed=9)
    st = types.SimpleNamespace(e16_gas=GAS, _e16_pass=[], _e16_u=None, _e16_pred=None, t_diag=0.0)
    CUR["st"] = st
    ops = types.SimpleNamespace(next_uP=un * 1.0001, sc=types.SimpleNamespace(g=GAS[0], R=GAS[1]))
    st._e16_u = ops.next_uP
    uA, iA, _ = S8.pred_exactL_pc(ops, un, None, None, None, 1.0, 1e-3, 1e-3)
    recA = {}
    R31.post_step(None, st, recA, "H")
    silent_ok = uA is ops.next_uP and recA["admguard"]["fired"] is False and recA["base_post"] and \
        "x4_admguard" not in iA and st._e16_u is ops.next_uP
    st2 = types.SimpleNamespace(e16_gas=GAS, _e16_pass=[], _e16_u=None, _e16_pred=None, t_diag=0.0)
    CUR["st"] = st2
    bad = un.copy()
    bad[4][(1, 2, 3)] = -10.0 * un[4][(1, 2, 3)]
    ops.next_uP = bad
    st2._e16_u = bad
    uB, iB, _ = S8.pred_exactL_pc(ops, un, None, None, None, 1.0, 1e-3, 1e-3)
    recB = {}
    R31.post_step(None, st2, recB, "H")
    fired_ok = (uB is not bad and pos_ok_np(uB) and recB["admguard"]["fired"] and iB["x4_admguard"]["fired"]
                and st2._e16_u is uB and st2._e16_pred["positive"] and st2.t_diag > 0.0
                and recB["admguard"]["raw"]["positive"] is False and recB["admguard"]["guarded"]["positive"]
                and 0.0 < recB["admguard"]["theta"] < 1.0 and len(log) == 1)
    keep_ok = R31.KEEP_RAMP.count("admguard") == 1 and info2["installed"] == "already"
    res.update(silent_ok=silent_ok, fired_ok=fired_ok, keep_ok=keep_ok, theta=recB["admguard"].get("theta"),
               summary=G.summary(info))
    return check("U9 wiring (fake runner)", silent_ok and fired_ok and keep_ok and calls["orig"] == 2, **res)


def s1():
    import build_runner_x4g as B
    commit, src, s, out, job2 = B.build()
    on_disk = open(os.path.join(E31C, "e31_run_x4g.py"), encoding="utf-8", newline="").read()
    job_disk = open(os.path.join(E31C, "e31_job_x4g.slurm"), encoding="utf-8", newline="").read()
    import difflib
    d = [ln for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
         if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    allowed = all(("admguard" in ln or "admg_info" in ln or "X4G" in ln or "x4s_admguard" in ln or "VERSIONED COPY" in ln
                   or "e31_run_x3.py at commit" in ln or "present).  Own name" in ln or ln.strip() in ("+", "-")
                   or "X4_hem_novelty" in ln or "posdamp" in ln or "pd_info" in ln or "X4PD" in ln
                   or ln.startswith("-        \"xtan\"")) for ln in d)
    return check("S1 runner = builder output; diff only header/token/install/row", on_disk == out and job_disk == job2
                 and allowed and len(d) == 22, changed_lines=len(d), source_commit=commit)


def s2():
    sys.path.insert(0, os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc"))
    import check_off_static as A
    child = A.CHILD.replace("import e31_run as R", "import e31_run_x4g as R").replace(
        'res["x3_imported"] = "x3_heatpc" in sys.modules\n',
        'res["x3_imported"] = "x3_heatpc" in sys.modules\nres["admg_imported"] = "x4s_admguard" in sys.modules\n'
        'res["x4s_imported"] = "x4s_switch" in sys.modules\n')
    assert "import e31_run_x4g as R" in child and "admg_imported" in child
    cases = [("SMOKE|TGVm_64|x10|n43", "off"), ("OURS|HOT_64|x1000|base+e36", "off"),
             ("OURS|HOT_64|x1000|base+e36+edeg3+hems", "off_x4s"), ("OURS|HOT_64|x1000|base+e36+hpred", "off_x4s"),
             ("OURS|HOT_64|x1000|base+e36+edeg3+hems+admguard", "on"), ("OURS|HOT_64|x750|base+e36+admguard", "on"),
             ("OURS|HOT_64|x1000|base+e36+psbdf2+admguard", "on"), ("SMOKE|TGVm_64|x10|n3+admguard", "on"),
             ("OURS|HOT_64|x1000|base+e36+admgard", "refuse")]
    rows = []
    for eid, exp in cases:
        env = dict(os.environ, E31_LANE="R")
        p = subprocess.run([sys.executable, "-c", child % {"cwd": E31C, "eid": eid, "dh": False}], capture_output=True,
                           text=True, env=env, timeout=300)
        line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            rows.append({"eid": eid, "expect": exp, "pass": False, "error": (p.stdout + p.stderr)[-800:]})
            continue
        r = json.loads(line[0][7:])
        stub = r["reached"].startswith("setup stub")
        clean = stub and not r["jax_imported"] and not r["replaced"] and not r["admg_imported"]
        if exp == "off":
            ok = clean and not r["x4s_imported"]
        elif exp == "off_x4s":
            ok = clean and r["x4s_imported"]
        elif exp == "on":                      # accepted by the parse; the guard installs after setup (not reached)
            ok = clean
        else:
            ok = r["reached"].startswith("refused") and not r["jax_imported"]
        rows.append({"eid": eid, "expect": exp, "pass": bool(ok), "reached": r["reached"],
                     "admg_imported": r["admg_imported"], "replaced": r["replaced"]})
    return check("S2 fresh-process parse (OFF never imports the guard)", all(x["pass"] for x in rows), rows=rows)


def main():
    out = []
    for fn in (u1, u2, u3, u4, u5, u6, u7, u8, u9, s1, s2):
        try:
            r = fn()
        except Exception as ex:                              # noqa: BLE001
            import traceback
            r = check(fn.__name__, False, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()[-1500:])
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "tb", "summary", "install", "install_again")},
                         default=str), flush=True)
        if not r["pass_"] and ("rows" in r or "tb" in r):
            print(json.dumps(r.get("rows") or r.get("tb"), default=str)[:3000])
    ok = all(r["pass_"] for r in out)
    os.makedirs(os.path.join(HERE, "..", "checks"), exist_ok=True)
    with open(os.path.join(HERE, "..", "checks", "admguard_unit.json"), "w", newline="\n") as fh:
        json.dump({"pass": ok, "checks": out}, fh, indent=1, default=str)
        fh.write("\n")
    print("ADMGUARD UNIT+STATIC", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
