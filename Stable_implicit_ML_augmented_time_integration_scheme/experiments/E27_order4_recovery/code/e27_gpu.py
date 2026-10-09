"""E27 A4 (spec Part A4): Taylor-Green 128^3 (dx = 1/128), LINEAR reconstruction weights, the adopted configuration of
E26 arm 'gt' (implicit slope, x = dt L with L = exact heat Jacobian incl. kappa' at u_n, FD slope, exact-L SBDF2 predictor
tau_P 1e-3, 6c preconditioner, GCRO(10) item 1, tau_in 3e-3, chord at u_n, E1 + guard |G_k| <= 1e-3 |G0| + ruled
fail-safe, caps 10/100), at 10 x and 20 x h_RK3 (h_RK3 = 1.0200e-4), window 400 h_RK3, error vs E17's certified
linear-weight RK3 h/4 reference.  Arms (ONE change each against 'rat'):
  rat  : the running rational weights = E26 'gt' exactly (e26_gpu.run_new, imported read-only)
  kex  : EXACT phi-weights applied by Krylov (code/e27_krylov.py: Arnoldi on the augmented matrix, Expokit time
         stepping, Saad estimate, tol 1e-10, m <= 60), in the UNMULTIPLIED form
             u - dt W1(X) N(u) - dt^2 Wd(X) Ndot(u) = e^X u_n + dt Wn(X) N_n + dt Wm(X) N_{n-1}
         with the right preconditioner M_u^-1 = M^-1 E(X) (so A_u M_u^-1 = E^-1 (A M^-1) E, similar to production).
         Declared reason for the form: in the E-multiplied form the 1e-10 Krylov error is amplified by |E(X)|
         (test_krylov.py, laptop).
  ratu : the running rational weights in the same unmultiplied form through Krylov (rational functions of the Arnoldi
         Hessenberg matrix): isolates the form change from the weight change.
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e27_gpu.py --entries        ordered entry list (no jax)
    python e27_gpu.py --next           first unrecorded entry ('' if none; '' after a failed smoke)
    python e27_gpu.py --remaining      number of unrecorded entries (no jax)
    python e27_gpu.py --entry ID       run ONE entry in this process (fresh process per entry)
E26 / E17 / E16 / E15 / E12 / E10 / E8 code imported READ-ONLY; every module-level output path redirected to E27.
"""
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
RES = os.environ.get("E27_RES") or os.path.join(E27, "results", "A4")
ENT = os.path.join(RES, "entries")
LOGS = os.path.join(E27, "logs")
POOL = "/orcd/pool/005/sanaamz/E27"
os.environ["E26_RES"] = os.path.join(RES, "e26_redirect")          # E26 module paths -> E27 (nothing written in E26)
E26_CODE = os.path.join(EXP, "E26_linear_weights_fair", "code")
for _d in (E26_CODE, HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import e26_gpu as Z  # noqa: E402  (pure python at import)
import e27_krylov as K  # noqa: E402

F, X, GD = Z.F, Z.X, Z.GD
for _k, _v in (("RES", RES), ("ENT", ENT), ("LOGS", LOGS), ("POOL", POOL), ("REFDIR", os.path.join(POOL, "ref")),
               ("CKPT", os.path.join(POOL, "ckpt")), ("STEPS", os.path.join(RES, "steps")),
               ("SLICES", os.path.join(RES, "slices"))):
    setattr(Z, _k, _v)
Z.bind()

CASE = "TGVL_128"
MS = (20, 10)
ARMS = ("rat", "kex", "ratu")
ARM_DESC = {"rat": "running rational weights (E26 'gt' exactly)",
            "kex": "exact phi-weights by Krylov (tol 1e-10, m <= 60, time stepping), unmultiplied form, M_u^-1 = M^-1 E",
            "ratu": "running rational weights by Krylov rational functions, unmultiplied form, M_u^-1 = M^-1 E"}
SMOKE_IDS = ["SMOKE|KRY|TGVL_128", "SMOKE|STEP|TGVL_128|x20|kex", "SMOKE|STEP|TGVL_128|x20|ratu"]
CELLS = ["A4|%s|x%d|%s" % (CASE, M, a) for a in ARMS for M in MS]
MAX_ATTEMPTS = 3


def entries():
    return SMOKE_IDS + CELLS


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_A4.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


Z.log = log


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load_row(eid):
    try:
        return json.load(open(epath(eid)))["row"]
    except Exception:
        return None


def smoke_state():
    if os.path.exists(os.path.join(RES, "SMOKE_FAIL")):
        return "fail"
    if os.path.exists(os.path.join(RES, "SMOKE_PASS")):
        return "pass"
    return "pending"


def next_entry():
    for e in entries():
        if e.startswith("SMOKE") and done(e):
            continue
        if not e.startswith("SMOKE") and smoke_state() != "pass":
            return ""
        if not done(e):
            return e
    return ""


def write(eid, row):
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": _now(), "code_sha256": provenance()}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def provenance():
    out = {}
    for p in (os.path.abspath(__file__), os.path.join(HERE, "e27_krylov.py"), os.path.join(E26_CODE, "e26_gpu.py")):
        out[os.path.basename(p)] = Z.sha_file(p)
    return out


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


# ================================================================================================ jax part
MODE = {"arm": "rat"}
PATCH = {}


def scale_now():
    st = F.CUR.get("st")
    return st.norm.w if st is not None else None


def install_arm(arm):
    """Patch the step algebra for arm kex / ratu (process-wide; one arm per process: fresh process per entry)."""
    import e8_formulas as FMm
    import e10_prec
    R = F.R
    assert FMm is X.FM and R.FM is FMm, "e8_formulas module identity (patching would miss a caller)"
    MODE["arm"] = arm
    if arm == "rat":
        return
    W8 = R.W8
    ECO = list(W8.ECO)
    if arm == "kex":
        F8x, Lhs8x, A8x = K.make_exact_forms(None, scale_now, unmultiplied=True)
    else:
        F8x, Lhs8x, A8x = K.make_rational_u_forms(W8, scale_now)
    PATCH["orig"] = (FMm.F8, FMm.Lhs8, FMm.A8, R.StepR.Aparts, e10_prec.install)
    FMm.F8, FMm.Lhs8, FMm.A8 = F8x, Lhs8x, A8x
    PATCH["A8x"] = A8x

    def Aparts(self, v, refresh=False, diag=False):
        L = self.Ld if diag else self.L
        dt = self.dt
        assert 3 not in self.items, "E27 A4: item 3 (lagged slope term) is not used on Taylor-Green"
        Jv = self.jfd(v, "refresh" if refresh else "prod1", diag)
        JJv = self.jfd(Jv, "refresh" if refresh else "prod2", diag)
        Av = A8x(L, dt, v, Jv, JJv)
        return Av, None, None
    R.StepR.Aparts = Aparts
    orig_install = e10_prec.install

    def install_E(prec):
        out = orig_install(prec)
        Base = R.MHeat

        class MHeatE(Base):
            """M_u^-1 = M^-1 E(X): one Horner application of E with the exact heat Jacobian at u_n (own counter)."""
            def __init__(self, ops, un, dt, tau):
                Base.__init__(self, ops, un, dt, tau)
                self._LE = R.Lop(ops, un, "exact")
                self._dtE = float(dt)

            def apply(self, v, tau=None):
                return Base.apply(self, K.horner(self._LE, self._dtE, ECO, v), tau)
        MHeatE.arm = getattr(Base, "arm", None)
        R.MHeat = MHeatE
        return out
    e10_prec.install = install_E


def common_row():
    return {"krylov_stats": dict(K.STATS), "krylov_tol": K.TOL, "krylov_m_max": K.M_MAX, "arm": MODE["arm"],
            "arm_desc": ARM_DESC[MODE["arm"]]}


def run_cell(cx, M, arm):
    eid = "A4|%s|x%d|%s" % (CASE, M, arm)
    install_arm(arm)
    K.STATS.update(calls=0, L=0, substeps=0, m_max=0, est_max_rel=0.0, breakdowns=0)
    row = Z.run_new(cx, CASE, M, "gt", eid)
    if row is None:
        return None
    row.update(common_row())
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    return row


def xmax_power(cx, dt, its=30):
    """|x|_max = dt |lambda(L)|_max at u_0 by power iteration (scheme-scaled vectors); reported, not used."""
    import jax.numpy as jnp
    L = F.R.Lop(cx.ops, cx.S.u, "exact")
    v = cx.S.u * 0.0 + 1.0
    v = v.at[4].set(jnp.cos(jnp.arange(v[4].size).reshape(v[4].shape) * 0.7))
    lam = None
    for _ in range(its):
        w = L(v)
        n = float(jnp.sqrt(jnp.sum(w * w)))
        lam = n / float(jnp.sqrt(jnp.sum(v * v)))
        v = w / n
    return dt * lam


def run_smoke_kry(cx):
    """Krylov machine checks on the real 128^3 operator (u_0, dt = 20 h and 2 h):
    (a) identity X phi_1(X) v = e^X v - v (relative to |v|);  (b) tolerance 1e-10 vs 1e-12 on a full F8x-type
    combination;  (c) rational fun_apply: E(X) [(EW1/E)(X) v] = (EW1)(X) v at 2 h (E small there);  (d) |x|_max."""
    import jax.numpy as jnp
    u0 = cx.S.u
    h = cx.S.h_rk3
    R = F.R
    L = R.Lop(cx.ops, u0, "exact")
    w = Z.S6.Norm(u0).w
    nrm = lambda a: float(jnp.sqrt(jnp.sum((a * w) ** 2)))
    out = {"status": "ok"}
    fu = cx.ops._f(u0)
    v = fu - L(u0)                                       # N(u_0): a physical vector with all fields
    for M in (20, 2):
        dt = M * h
        t0 = time.perf_counter()
        e = K.phi_comb(L, dt, v, [None, None, None, None], scale=w)
        p1 = K.phi_comb(L, dt, None, [v, None, None, None], scale=w, like=v)
        idres = nrm(dt * L(p1) - (e - v)) / nrm(v)
        ws = K._comb_ws([(dt, "Wn", v), (dt, "Wnm1", fu)])
        a = K.phi_comb(L, dt, u0, ws, scale=w)
        b = K.phi_comb(L, dt, u0, ws, scale=w, tol=1e-12)
        tolchk = nrm(a - b) / nrm(b)
        out["M%d" % M] = {"identity_rel": idres, "tol_1e-10_vs_1e-12_rel": tolchk, "wall_s": time.perf_counter() - t0,
                          "stats": dict(K.STATS), "x_max_power": xmax_power(cx, dt)}
    dt = 2 * h
    fn = K.rational_fns(R.W8)
    r, = K.fun_apply(L, dt, v, [fn["Wnp1"]], scale=w)
    lhs = K.horner(L, dt, list(R.W8.ECO), r)
    rhs = K.horner(L, dt, list(R.W8.WNP1), v)
    out["rational_check_M2_rel"] = nrm(lhs - rhs) / nrm(rhs)
    ok = (out["M20"]["identity_rel"] <= 1e-8 and out["M2"]["identity_rel"] <= 1e-8
          and out["M20"]["tol_1e-10_vs_1e-12_rel"] <= 1e-8 and out["rational_check_M2_rel"] <= 1e-8)
    out["verdict"] = "pass" if ok else "fail"
    return out


def run_smoke_step(cx, M, arm, eid):
    install_arm(arm)
    row = F.march15(cx, CASE, M, eid, 2, probe=True, arm="gt")
    s = (row.get("steps") or [{}])[0]
    out = dict(common_row(), M=M, smoke=True, status="ok")
    out["step"] = {k: s.get(k) for k in ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0",
                                         "failed", "fail_reason", "n_f", "n_L", "n_Lk", "wall_s", "guard_refusals",
                                         "guard_c", "items", "finite")}
    ok = (s.get("finite") is True and s.get("stop_fired") in ("E1", "S0_rel1e-6", "S0_floor_passes")
          and s.get("guard_c") == 1e-3 and s.get("items") == [1] and not s.get("failed"))
    out["verdict"] = "pass" if ok else "fail"
    return out


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    if not eid.startswith("SMOKE") and smoke_state() != "pass":
        print("== %s refused: no SMOKE_PASS" % eid, flush=True)
        return
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    Z._imports(False)
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GD.install(F, "TGVr")
    assert GD.GUARD["c"] == 1e-3 and GD.GUARD["theta_clause"] is False, GD.GUARD
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = Z.make_ctx(CASE)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    if eid == "SMOKE|KRY|TGVL_128":
        row = Z.guarded(run_smoke_kry, cx)
    elif p[0] == "SMOKE":
        row = Z.guarded(run_smoke_step, cx, int(p[3][1:]), p[4], eid)
    elif p[0] == "A4":
        row = Z.guarded(run_cell, cx, int(p[2][1:]), p[3])
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return
    row["guard"] = dict(GD.GUARD)
    row.setdefault("krylov_stats", dict(K.STATS))
    write(eid, row)
    if p[0] == "SMOKE":
        if row.get("verdict") != "pass":
            open(os.path.join(RES, "SMOKE_FAIL"), "w").write("%s %s %s\n" % (_now(), eid, row.get("status")))
        elif all(done(e) for e in SMOKE_IDS) and all((load_row(e) or {}).get("verdict") == "pass" for e in SMOKE_IDS):
            open(os.path.join(RES, "SMOKE_PASS"), "w").write("%s\n" % _now())


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)) if smoke_state() != "fail" else 0)
    elif "--smoke-state" in a:
        print(smoke_state())
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
