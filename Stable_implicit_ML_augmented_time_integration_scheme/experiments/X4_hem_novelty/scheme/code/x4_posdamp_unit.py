"""Unit + static checks of X4 '+posdamp' (x4s_posdamp.py) and the rebuilt e31_run_x4g.py.  numpy only (no jax).
    python x4_posdamp_unit.py   -> ../checks/posdamp_unit.json, exit 0 iff every check passes
P1 silent: a full step inside the margin -> theta = 1 and damp_out returns the SAME tuple object (no arithmetic).
P2 a full Newton step loses positivity (synthetic hot-bump-like state; one cell overshoots to T < 0): theta in (0, 1),
   the damped iterate keeps min T >= eta T_ref and min rho >= eta rho_ref, and theta = the exact root of
   T(theta) = T_floor in that cell (closed-form quadratic) to the bracket width.
P3 linear-residual identity: for a linear A, (1 - theta) b + theta (b - A delta) == b - A (theta delta) (roundoff),
   dh1 / dh2 scaled by theta.
P4 the margin removes the edge: plain largest-admissible theta (+admguard rule) leaves min p ~ 1e-19 on the same case;
   +posdamp leaves min T = eta T_ref (> 0.039 here).
P5 no ratchet: 10 hostile passes (each tries to drive the coldest cell to T = -10 T_ref): with the fixed reference u^0
   min T stays >= eta T_ref after every pass; a per-pass reference would allow eta^10.
P6 theta = 0: an iterate already ON the floor with an update pushing down -> theta = 0, iterate unchanged bitwise.
P7 convexity of the margin set: 300 random pairs, the feasible thetas on a 2001-point grid form one interval [0, theta*].
P8 wiring with a fake runner (numpy backend): predictor wrapper stores u^0 and the floors; the patched GCRO damps; the
   tracked iterate equals StepR's u + dS/w bitwise; post_step writes rec['posdamp'] with theta per pass; KEEP_RAMP once;
   install idempotent; the base GCRO class is untouched (subclass installed).
S1 e31_run_x4g.py == builder output; diff to e31_run_x3.py = 22 lines (header, tokens, two install blocks, two row keys).
S2 fresh-process parse: OFF ids import neither x4s_admguard nor x4s_posdamp and replace no function object; +posdamp ids
   pass the option check (reach the setup stub, before jax); a misspelt token is refused.
"""
import json
import os
import subprocess
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E31C = os.path.join(EXP, "E31_lock_scheme", "code")
sys.path.insert(0, HERE)
import x4s_posdamp as PDm  # noqa: E402
import x4s_admguard as G  # noqa: E402
from x4_admguard_unit import state, pos_ok_np, GAS, p_of, check  # noqa: E402

ETA = PDm.PD["eta"]
MINS = PDm.mins_fn(np, *GAS)


def T_of(u):
    return p_of(u) / (u[0] * GAS[1])


def ok_margin(u, dS, w, rf, tf):
    def ok(t):
        with np.errstate(all="ignore"):
            rmin, tmin, fin = MINS(u + (t * dS) / w)
        return bool(fin and rmin >= rf and tmin >= tf)
    return ok


def theta_root_T(un, du, c, Tf):
    """theta where T = Tf in cell c along un + theta du: p - Tf R rho = 0, quadratic after multiplying by rho."""
    g, Rg = GAS
    r0, r1 = un[0][c], du[0][c]
    E0, E1 = un[4][c], du[4][c]
    m0 = np.array([un[k][c] for k in (1, 2, 3)])
    m1 = np.array([du[k][c] for k in (1, 2, 3)])
    k = Tf * Rg / (g - 1.0)
    # rho (E - k rho) - |m|^2 / 2 = 0
    a = r1 * E1 - k * r1 * r1 - 0.5 * m1 @ m1
    b = r0 * E1 + r1 * E0 - 2.0 * k * r0 * r1 - m0 @ m1
    cc = r0 * E0 - k * r0 * r0 - 0.5 * m0 @ m0
    rts = np.roots([a, b, cc]) if abs(a) > 0 else np.array([-cc / b])
    rts = [float(x.real) for x in np.atleast_1d(rts) if abs(x.imag) < 1e-12 and 0.0 < x.real <= 1.0]
    return min(rts)


def setup_case(seed=11, c=(3, 2, 4), factor=-50.0):
    u0 = state(seed=seed)
    w = 1.0 + np.random.default_rng(seed).random(u0.shape)          # scaled space (StepR: d = dS / w)
    target = u0.copy()
    target[4][c] = factor * u0[4][c]                                 # full step -> p < 0, T < 0 in cell c
    dS = (target - u0) * w
    rho_ref, T_ref = float(np.min(u0[0])), float(np.min(T_of(u0)))
    return u0, w, dS, ETA * rho_ref, ETA * T_ref, T_ref


def p1():
    u0, w, dS, rf, tf, _ = setup_case()
    dS_ok = 1e-3 * (u0 * w)
    th, rec = PDm.choose_theta(ok_margin(u0, dS_ok, w, rf, tf))
    out = (dS_ok, np.zeros_like(dS_ok), None, None, {"status": "ok"})
    return check("P1 silent: theta 1, same object", th == 1.0 and not rec["fired"] and PDm.damp_out(th, None, out) is out)


def p2():
    c = (3, 2, 4)
    u0, w, dS, rf, tf, T_ref = setup_case(c=c)
    full = u0 + dS / w
    th, rec = PDm.choose_theta(ok_margin(u0, dS, w, rf, tf))
    u1 = u0 + (th * dS) / w
    ts = theta_root_T(u0, dS / w, c, tf)
    ok = (not pos_ok_np(full) and rec["fired"] and 0.0 < th < 1.0 and float(np.min(T_of(u1))) >= tf
          and float(np.min(u1[0])) >= rf and th <= ts + 1e-15 and abs(th - ts) <= 2.0 ** -48)
    return check("P2 full step loses positivity -> damped to the margin", ok, theta=th, theta_exact=ts,
                 full_min_T=float(np.min(T_of(full))), damped_min_T=float(np.min(T_of(u1))), T_floor=tf, T_ref=T_ref)


def p3():
    rng = np.random.default_rng(3)
    n = 12
    A = rng.normal(size=(n, n))
    b = rng.normal(size=n)
    delta = rng.normal(size=n)
    r = b - A @ delta
    th = 0.37
    out = PDm.damp_out(th, b, (delta, r, 2.0 * delta, 3.0 * delta, {"status": "ok"}))
    err = float(np.max(np.abs(out[1] - (b - A @ (th * delta)))))
    ok = err <= 1e-12 * float(np.max(np.abs(b)) + 1) and np.allclose(out[2], 2.0 * th * delta) \
        and np.allclose(out[3], 3.0 * th * delta) and out[4]["posdamp_theta"] == th
    return check("P3 damped linear residual = b - A(theta delta)", ok, max_err=err)


def p4():
    u0, w, dS, rf, tf, _ = setup_case()
    target = u0 + dS / w
    ug, rg = G.guard(u0, target, pos_ok_np, np)
    thp, _ = PDm.choose_theta(ok_margin(u0, dS, w, rf, tf))
    upd = u0 + (thp * dS) / w
    edge = float(np.min(p_of(ug)))
    ok = edge < 1e-15 and float(np.min(T_of(upd))) >= tf > 0.03
    return check("P4 margin removes the admguard edge", ok, admguard_min_p=edge,
                 posdamp_min_T=float(np.min(T_of(upd))), T_floor=tf)


def p5():
    u0, w, _, rf, tf, T_ref = setup_case()
    u = u0.copy()
    mins = []
    rng = np.random.default_rng(5)
    for k in range(10):
        c = tuple(int(x) for x in np.unravel_index(np.argmin(T_of(u)), u[0].shape))
        tgt = u.copy()
        tgt[4][c] = u[4][c] - 10.0 * T_ref * u[0][c] * GAS[1] / (GAS[0] - 1.0) - 1e-3 * rng.random()
        dS = (tgt - u) * w
        th, _ = PDm.choose_theta(ok_margin(u, dS, w, rf, tf))
        u = u + (th * dS) / w
        mins.append(float(np.min(T_of(u))))
    ok = min(mins) >= tf and min(mins) >= ETA * T_ref * (1 - 1e-12)
    return check("P5 no ratchet over 10 hostile passes", ok, min_T_per_pass=mins, T_floor=tf,
                 per_pass_reference_would_allow=ETA ** 10 * T_ref)


def p6():
    u0, w, _, rf, tf, T_ref = setup_case()
    c = (1, 1, 1)
    u = u0.copy()
    for k in (1, 2, 3):
        u[k][c] = 0.0
    u[4][c] = tf * GAS[1] * u[0][c] / (GAS[0] - 1.0)               # T = T_floor exactly in cell c
    while float(T_of(u)[c]) < tf:
        u[4][c] = np.nextafter(u[4][c], np.inf)
    tgt = u.copy()
    tgt[4][c] = -1.0
    dS = (tgt - u) * w
    th, rec = PDm.choose_theta(ok_margin(u, dS, w, rf, tf))
    out = PDm.damp_out(th, np.zeros_like(dS), (dS, np.zeros_like(dS), None, None, {"status": "ok"}))
    u1 = u + out[0] / w
    ok = th == 0.0 and rec["theta_zero"] and u1.tobytes() == u.tobytes()
    return check("P6 iterate on the floor -> theta 0, unchanged", ok, theta=th)


def p7():
    rng = np.random.default_rng(7)
    grid = np.linspace(0.0, 1.0, 2001)
    viol = 0
    for k in range(300):
        u = state(n=3, seed=500 + k)
        w = 1.0 + rng.random(u.shape)
        dS = rng.normal(0.0, 1.0, u.shape) * np.abs(u) * w * rng.choice([0.5, 2.0, 20.0])
        rf, tf = ETA * float(np.min(u[0])), ETA * float(np.min(T_of(u)))
        ok = ok_margin(u, dS, w, rf, tf)
        adm = np.array([ok(t) for t in grid])
        fb = np.argmax(~adm) if not adm.all() else len(adm)
        viol += bool(adm[fb:].any()) or not adm[0]
    return check("P7 margin-feasible thetas form one interval", viol == 0, violations=viol)


def p8():
    log = []
    CUR = {"st": None}
    u0, w, dS, rf, tf, T_ref = setup_case()

    class BaseGCRO:
        def __init__(self):
            pass

        def solve(self, b, kept):
            return dS, b - 0.5 * b, None, None, {"status": "ok", "final_rel": 0.5}

    def orig_pred(ops, un, un1, Nn, Nn1, dt, tau, tau_cg):
        return un, {"kind_detail": "fake u_n"}, None
    S8 = types.SimpleNamespace(pred_exactL_pc=orig_pred)
    Rm = types.SimpleNamespace(S8=S8, GCRO=BaseGCRO)
    F = types.SimpleNamespace(R=Rm, CUR=CUR)
    Z = types.SimpleNamespace(jnp=np)

    def post_step(S, st, rec, fam, ramp=False):
        return rec
    R31 = types.SimpleNamespace(F=F, Z=Z, post_step=post_step, KEEP_RAMP=("j",), log=log.append)
    PDm.PD.update(on=False, installed=False, n_pass=0, n_fired=0, theta_min=None)
    info = PDm.install(R31)
    info2 = PDm.install(R31)
    st = types.SimpleNamespace(norm=types.SimpleNamespace(w=w), t_diag=0.0)
    CUR["st"] = st
    ops = types.SimpleNamespace(sc=types.SimpleNamespace(g=GAS[0], R=GAS[1]))
    uP, _, _ = S8.pred_exactL_pc(ops, u0, None, None, None, 1.0, 1e-3, 1e-3)
    b = np.ones_like(u0)
    out = Rm.GCRO().solve(b, None)
    u_step = uP + out[0] / w                                       # what StepR forms
    rec = {}
    R31.post_step(None, st, rec, "H")
    pdr = rec["posdamp"]
    ok = (uP is u0 and Rm.GCRO is not BaseGCRO and issubclass(Rm.GCRO, BaseGCRO) and BaseGCRO.solve is not Rm.GCRO.solve
          and pdr["passes"][0]["fired"] and 0.0 < pdr["passes"][0]["theta"] < 1.0
          and st._pd["u"].tobytes() == u_step.tobytes() and float(np.min(T_of(u_step))) >= tf
          and abs(pdr["ref"]["T_floor"] - tf) <= 1e-18 and R31.KEEP_RAMP.count("posdamp") == 1
          and info2["installed"] == "already" and st.t_diag > 0.0 and len(log) == 1
          and out[4]["posdamp_theta"] == pdr["passes"][0]["theta"])
    return check("P8 wiring (fake runner)", ok, theta=pdr["passes"][0]["theta"], record=pdr["passes"][0],
                 summary=PDm.summary(info))


def s1():
    import build_runner_x4g as B
    import difflib
    commit, src, s, out, job2 = B.build()
    on_disk = open(os.path.join(E31C, "e31_run_x4g.py"), encoding="utf-8", newline="").read()
    job_disk = open(os.path.join(E31C, "e31_job_x4g.slurm"), encoding="utf-8", newline="").read()
    d = [ln for ln in difflib.unified_diff(s.splitlines(), out.splitlines(), lineterm="", n=0)
         if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    keys = ("admguard", "admg_info", "X4G", "posdamp", "pd_info", "X4PD", "VERSIONED COPY", "e31_run_x3.py at commit",
            "x4s_posdamp.py, imported", "X4_hem_novelty")
    allowed = all(any(k in ln for k in keys) or ln.strip() in ("+", "-") or ln.startswith('-        "xtan"') for ln in d)
    return check("S1 runner = builder output; 22-line diff", on_disk == out and job_disk == job2 and allowed
                 and len(d) == 22, changed_lines=len(d), source_commit=commit)


def s2():
    sys.path.insert(0, os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc"))
    import check_off_static as A
    child = A.CHILD.replace("import e31_run as R", "import e31_run_x4g as R").replace(
        'res["x3_imported"] = "x3_heatpc" in sys.modules\n',
        'res["x3_imported"] = "x3_heatpc" in sys.modules\nres["admg_imported"] = "x4s_admguard" in sys.modules\n'
        'res["pd_imported"] = "x4s_posdamp" in sys.modules\n')
    cases = [("SMOKE|TGVm_64|x10|n44", "off"), ("OURS|HOT_64|x3000|base+e36", "off"),
             ("OURS|HOT_64|x1000|base+e36+edeg3+hems", "off"),
             ("SMOKE|TGVm_64|x10|n3+posdamp", "on"), ("OURS|HOT_64|x3000|base+e36+posdamp", "on"),
             ("OURS|HOT_64|x2450|base+e36+posdamp", "on"), ("OURS|HOT_64|x750|base+e36+edeg3+hems+posdamp", "on"),
             ("OURS|HOT_64|x1000|base+e36+edeg3+hems+posdamp", "on"), ("SMOKE|HOT_64|x2450|n3+e36+posdamp", "on"),
             ("OURS|HOT_64|x3000|base+e36+posdmp", "refuse")]
    rows = []
    for eid, exp in cases:
        p = subprocess.run([sys.executable, "-c", child % {"cwd": E31C, "eid": eid, "dh": False}], capture_output=True,
                           text=True, env=dict(os.environ, E31_LANE="R"), timeout=300)
        line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            rows.append({"eid": eid, "pass": False, "error": (p.stdout + p.stderr)[-600:]})
            continue
        r = json.loads(line[0][7:])
        clean = (r["reached"].startswith("setup stub") and not r["jax_imported"] and not r["replaced"]
                 and not r["admg_imported"] and not r["pd_imported"])
        ok = clean if exp in ("off", "on") else (r["reached"].startswith("refused") and not r["jax_imported"])
        rows.append({"eid": eid, "expect": exp, "pass": bool(ok), "reached": r["reached"]})
    return check("S2 fresh-process parse", all(x["pass"] for x in rows), rows=rows)


def main():
    out = []
    for fn in (p1, p2, p3, p4, p5, p6, p7, p8, s1, s2):
        try:
            r = fn()
        except Exception as ex:                              # noqa: BLE001
            import traceback
            r = check(fn.__name__, False, error="%s: %s" % (type(ex).__name__, ex), tb=traceback.format_exc()[-1500:])
        out.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "tb", "summary", "record")}, default=str),
              flush=True)
        if not r["pass_"] and ("rows" in r or "tb" in r):
            print(json.dumps(r.get("rows") or r.get("tb"), default=str)[:3000])
    ok = all(r["pass_"] for r in out)
    with open(os.path.join(HERE, "..", "checks", "posdamp_unit.json"), "w", newline="\n") as fh:
        json.dump({"pass": ok, "checks": out}, fh, indent=1, default=str)
        fh.write("\n")
    print("POSDAMP UNIT+STATIC", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
