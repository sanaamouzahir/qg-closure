"""E27 lane O1 (weekend orders 2026-10-09): candidate weight sets in the 3D cell of E27 A4.

Cell (identical to A4): Taylor-Green 128^3 (dx = 1/128), LINEAR reconstruction weights, the adopted configuration of
E26 arm 'gt' (implicit slope, x = dt L, L = exact heat Jacobian incl. kappa' at u_n, FD slope, exact-L SBDF2 predictor,
6c preconditioner, GCRO(10) item 1, tau_in 3e-3, chord at u_n, E1 + guard |G_k| <= 1e-3 |G0| + ruled fail-safe, caps
10/100), 10 x and 20 x h_RK3 (h_RK3 = 1.0200e-4), window 400 h_RK3, error vs E17's certified RK3 h/4 reference.

ONE change against A4 arm 'rat': the weight set (E, P, EW_{n+1}, EW_n, EW_{n-1}, EW_d) is replaced by a candidate set
read from results/O1/sets/<name>.json, applied CHEAPLY in the production E-multiplied form (Horner polynomials in X,
exactly the production code path: the e8_weights module attributes are swapped in memory).  The preconditioner follows
the new denominator (necessary consequence, declared): production M^-1 = prod_5 (I - gamma X_k)^-1 (6c: frozen-kappa CG
per factor + one exact-L Richardson correction) becomes, for E = prod_j (1 - x/p_j):
    real pole r       : (I - X/r)^-1          by the same 6c factor solve (real CG, shift 1/r)
    complex pair p, p*: [(I - X/p)(I - X/p*)]^-1 v = 2 Re[ A (I - X/p)^-1 v ],  A = 1/(1 - p/p*)  (partial fractions,
                        ONE complex solve per pair: COCG on the frozen-kappa energy row, complex Jacobi diagonal, + one
                        exact-L Richardson correction with the complex shift; exact L of a complex vector = L Re + i L Im)
A set with only real poles uses only real solves (a repeated real pole = the production structure).
Entries per set S (results/O1/sets/S.json, processed in the order of the "order" key):
    SMOKE|PREC|S   on the real operator at u_0, dt = 20 h: (a) partial-fraction vs product form (two complex solves per
                   pair), factor-only solves at tau 1e-12: rel. difference <= 1e-9 (one vs two solves to round-off);
                   (b) E(X_k) M_k^-1 v = v on the energy row (tau 1e-12) <= 1e-8; (c) Taylor/joint conditions of the
                   installed coefficients recomputed here (x -> 0 values, P - E e^x = O(x^5), joint moments);
                   (d) 6c apply at the production tau (record iterations, wall).
    SMOKE|STEP|x20|S   one scheme step (finite, E1/S0 stop, guard 1e-3, items [1])
    O1|TGVL_128|x20|S, O1|TGVL_128|x10|S   the A4 cells.
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python o1_gpu.py --entries | --next | --remaining | --entry ID
"""
import glob
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES_O1 = os.environ.get("O1_RES") or os.path.join(E27, "results", "O1")
os.environ["E27_RES"] = RES_O1                     # e27_gpu (and through it E26/E15/...) write under results/O1
SETS = os.path.join(RES_O1, "sets")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import e27_gpu as A4  # noqa: E402  (pure python at import)

Z, F, GD = A4.Z, A4.F, A4.GD
CASE = A4.CASE
MS = (20, 10)
MAX_ATTEMPTS = 3
FILE_TAG = "o1"


def log(msg):
    os.makedirs(A4.LOGS, exist_ok=True)
    with open(os.path.join(A4.LOGS, "progress_O1.log"), "a") as fh:
        fh.write("%s %s" % (A4._now(), msg) + chr(10))
    print(msg, flush=True)


A4.log = log
Z.log = log


def set_names():
    out = []
    for p in glob.glob(os.path.join(SETS, "*.json")):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if d.get("queue", True):
            out.append((float(d.get("order", 1e9)), d["name"]))
    return [n for _, n in sorted(out)]


def entries():
    E = []
    for s in set_names():
        E += ["SMOKE|PREC|%s" % s, "SMOKE|STEP|x20|%s" % s] + ["O1|%s|x%d|%s" % (CASE, M, s) for M in MS]
    return E


def epath(eid):
    return os.path.join(A4.ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def smoke_state(s):
    if os.path.exists(os.path.join(RES_O1, "SMOKE_FAIL__%s" % s)):
        return "fail"
    if os.path.exists(os.path.join(RES_O1, "SMOKE_PASS__%s" % s)):
        return "pass"
    return "pending"


def next_entry():
    for e in entries():
        s = e.split("|")[-1]
        if done(e):
            continue
        if e.startswith("SMOKE"):
            if smoke_state(s) == "fail":
                continue
            return e
        if smoke_state(s) != "pass":
            continue
        return e
    return ""


def remaining():
    return sum(1 for e in entries() if not done(e) and smoke_state(e.split("|")[-1]) != "fail")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def write(eid, row):
    s = eid.split("|")[-1]
    prov = {os.path.basename(p): sha_file(p) for p in (os.path.abspath(__file__), os.path.join(HERE, "e27_gpu.py"),
                                                         os.path.join(HERE, "e27_krylov.py"),
                                                         os.path.join(A4.E26_CODE, "e26_gpu.py"))}
    prov["set:" + s] = sha_file(os.path.join(SETS, s + ".json"))
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "finished_utc": A4._now(), "code_sha256": prov}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES_O1, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


# ------------------------------------------------------------------------------------------------ set (no jax)
def load_set(s):
    d = json.load(open(os.path.join(SETS, s + ".json")))
    poles = [complex(a, b) for a, b in d["poles"]]
    return d, poles


def taylor_checks(d):
    """Independent property checks of the coefficient lists (numpy, exact-arithmetic-free): x -> 0 values, P - E e^x =
    O(x^5), the four joint moment conditions (orders >= 4, 3, 2, 1 in x), E from the poles == stored E."""
    import numpy as np
    e = np.array(d["E"], dtype=float)
    out = {}
    ex = [1.0 / math.factorial(j) for j in range(12)]
    PEe = [sum(e[i] * ex[k - i] for i in range(min(k, len(e) - 1) + 1)) for k in range(5)]
    out["P_minus_T4(E e^x)_max"] = float(max(abs(a - b) for a, b in zip(d["P"], PEe)))
    out["x0_values"] = {k: d[k][0] for k in ("Wnp1", "Wn", "Wnm1", "Wd")}
    tgt = {"Wnp1": 29 / 48, "Wn": 5 / 12, "Wnm1": -1 / 48, "Wd": -1 / 8}
    out["x0_max_dev"] = float(max(abs(d[k][0] - v) for k, v in tgt.items()))

    def psi(m, n):
        return np.array([1.0 / (math.factorial(j) * (m + j + 1) * math.factorial(m)) for j in range(n)])

    def conv(a, b, n):
        o = np.zeros(n)
        for i, ai in enumerate(a[:n]):
            o[i:n] += ai * np.asarray(b[:n - i])
        return o

    def pad(a, n):
        a = np.asarray(a, dtype=float)
        return np.concatenate([a, np.zeros(max(0, n - len(a)))])[:n]
    n1, nn, nm, nd = (pad(d[k], 8) for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
    Ep = [conv(e, psi(m, 8), 8) for m in range(4)]
    R = [n1 + nn + nm - Ep[0], -nn - 2 * nm + nd + Ep[1], 0.5 * nn + 2 * nm - Ep[2], (-nn - 8 * nm) / 6 + Ep[3]]
    need = [4, 3, 2, 1]
    out["joint_low_coeff_max"] = float(max(abs(R[m][k]) for m in range(4) for k in range(need[m])))
    poly = np.array([1.0 + 0j])
    poles = [complex(a, b) for a, b in d["poles"]]
    for p in poles:
        poly = np.convolve(poly, np.array([1.0, -1.0 / p]))
    out["E_from_poles_vs_stored_max"] = float(np.max(np.abs(np.real(poly) - e)))
    out["E_from_poles_imag_max"] = float(np.max(np.abs(np.imag(poly))))
    out["pass"] = (out["P_minus_T4(E e^x)_max"] <= 1e-12 and out["x0_max_dev"] <= 1e-12
                   and out["joint_low_coeff_max"] <= 1e-12 and out["E_from_poles_vs_stored_max"] <= 1e-10
                   and len(d["E"]) <= 6 and len(d["P"]) <= 5 and len(d["Wnp1"]) <= 6 and len(d["Wn"]) <= 5
                   and len(d["Wnm1"]) <= 5 and len(d["Wd"]) <= 6)
    return out


# ================================================================================================ jax part
CUR = {"set": None, "MH": None}


def make_mheat_r2(Base, poles):
    S6, C, jnp, np = A4.Z.S6, None, A4.Z.jnp, A4.Z.np
    import e6_core as C
    reals = sorted(p.real for p in poles if p.imag == 0.0)
    ups = [p for p in poles if p.imag > 0.0]
    assert len(reals) + 2 * len(ups) == len(poles), poles
    assert all(any(abs(q - p.conjugate()) < 1e-14 * abs(p) for q in poles) for p in ups), "poles not in conjugate pairs"

    class MHeatR2(Base):
        """Route-2 heat preconditioner: real factors by the 6c factor solve with shift 1/r, complex pairs by ONE complex
        6c solve each (partial fractions).  self.form = 'pf' (production) or 'prod' (smoke only: two sequential complex
        solves per pair); self.rich = True (6c) or False (factor-only, smoke)."""
        form = "pf"
        rich = None

        def __init__(self, ops, un, dt, tau):
            Base.__init__(self, ops, un, dt, tau)
            er = self.er
            self.fr = []
            for r in reals:
                c = np.asarray([1.0, -1.0 / r])
                self.fr.append((jnp.asarray(c), jnp.asarray(C.jacobi_diag(er, c, self.dt)), 1.0 / r))
            self.fp = []
            for p in ups:
                c = np.asarray([1.0 + 0.0j, -1.0 / p])
                cc = np.conj(c)
                A = 1.0 / (1.0 - p / np.conj(p))
                self.fp.append((jnp.asarray(c), jnp.asarray(C.jacobi_diag(er, c, self.dt)), 1.0 / p, A,
                                jnp.asarray(cc), jnp.asarray(C.jacobi_diag(er, cc, self.dt)), 1.0 / np.conj(p)))
            self.n_real = 0
            self.n_cplx = 0
            self.cplx_its = 0
            self.real_its = 0

        def _solve(self, z, c, dS, rec):
            cplx = jnp.iscomplexobj(c)
            rhs = z[4].astype(jnp.complex128) if cplx else z[4]
            y, its, rel = self.kern.cg(self.er.params, c, self.dt, rhs, jnp.zeros_like(rhs), jnp.asarray(self.tau),
                                       jnp.asarray(C.INNER_MAXIT), dS, jnp.asarray(True))
            its = int(its)
            rec.append([its, S6.f_(rel)])
            if cplx:
                self.n_cplx += 1
                self.cplx_its += its
                z = z.astype(jnp.complex128)
            else:
                self.n_real += 1
                self.real_its += its
            return z.at[4].set(self.er.D * y)

        def _F(self, w, s):
            """(I - s dt L_exact) w on the energy row; complex w -> L Re w + i L Im w (two exact JVPs)."""
            if jnp.iscomplexobj(w):
                self.n_Lx += 2
                Lw4 = self.ops_._jG(self.un_, jnp.real(w))[4] + 1j * self.ops_._jG(self.un_, jnp.imag(w))[4]
            else:
                self.n_Lx += 1
                Lw4 = self.ops_._jG(self.un_, w)[4]
            return w.at[4].set(w[4] - s * self.dt * Lw4)

        def _fac(self, z, c, dS, s, rec):
            rich = self.rich if self.rich is not None else (self.arm[1] == "richardson")
            w0 = self._solve(z, c, dS, rec)
            if not rich:
                return w0
            return w0 + self._solve(z - self._F(w0, s), c, dS, rec)

        def apply(self, v, tau=None):
            z = v
            rec = []
            for c, dS, s in self.fr:
                z = self._fac(z, c, dS, s, rec)
            for c, dS, s, A, cc, dSc, sc in self.fp:
                if self.form == "pf":
                    y = self._fac(z, c, dS, s, rec)
                    z = z.at[4].set(2.0 * jnp.real(A * y[4]))
                else:
                    y = self._fac(z, c, dS, s, rec)
                    y = self._fac(y, cc, dSc, sc, rec)
                    z = z.at[4].set(jnp.real(y[4]))
            self.log.append(rec)
            return z
    MHeatR2.arm = getattr(Base, "arm", None)
    return MHeatR2


def install_set(s):
    """Swap the weight set in memory (production code path) and wrap the 6c preconditioner install."""
    import e8_formulas as FMm
    import e10_prec
    R = F.R
    W8 = R.W8
    assert FMm.W is W8, "e8_formulas reads another weights module"
    d, poles = load_set(s)
    tc = taylor_checks(d)
    assert tc["pass"], tc
    old = {k: getattr(W8, k) for k in ("ECO", "PCO", "WNP1", "WN", "WNM1", "WD")}
    W8.ECO = tuple(float(x) for x in d["E"])
    W8.PCO = tuple(float(x) for x in d["P"])
    W8.WNP1 = tuple(float(x) for x in d["Wnp1"])
    W8.WN = tuple(float(x) for x in d["Wn"])
    W8.WNM1 = tuple(float(x) for x in d["Wnm1"])
    W8.WD = tuple(float(x) for x in d["Wd"])
    assert R.W8.ECO == W8.ECO and FMm.W.PCO == W8.PCO
    orig_install = e10_prec.install

    def install_R2(prec):
        out = orig_install(prec)
        R.MHeat = make_mheat_r2(R.MHeat, poles)
        CUR["MH"] = R.MHeat
        return out
    e10_prec.install = install_R2
    CUR["set"] = s
    return {"set": s, "taylor_checks": tc, "poles": d["poles"], "old_E": list(old["ECO"]), "new_E": list(W8.ECO),
            "design": d.get("design")}


def run_smoke_prec(cx, s):
    import e10_prec
    jnp = Z.jnp
    info = install_set(s)
    arm = e10_prec.install("l6c")
    MH = F.R.MHeat
    assert MH is CUR["MH"], "Route-2 MHeat not installed"
    u0 = cx.S.u
    h = cx.S.h_rk3
    dt = 20 * h
    R = F.R
    L = R.Lop(cx.ops, u0, "exact")
    w = Z.S6.Norm(u0).w
    nrm = lambda a: float(jnp.sqrt(jnp.sum((a * w) ** 2)))
    v = cx.ops._f(u0) - L(u0)
    out = {"status": "ok", "set_info": info, "arm": list(arm), "dt": dt}
    mh = MH(cx.ops, u0, dt, 1e-12)
    res = {}
    for form in ("pf", "prod"):
        mh.form, mh.rich = form, False
        t0 = time.perf_counter()
        res[form] = mh.apply(v)
        res[form + "_wall"] = time.perf_counter() - t0
    out["pf_vs_prod_rel"] = nrm(res["pf"] - res["prod"]) / nrm(res["pf"])
    out["walls_factor_only_tau1e-12"] = {"pf": res["pf_wall"], "prod": res["prod_wall"]}
    z4 = res["pf"][4]
    Bz = mh.kern.B(mh.er.params, jnp.asarray(F.R.W8.ECO), dt, z4)
    out["E_of_Xk_times_Minv_minus_I_rel"] = float(jnp.linalg.norm(Bz - v[4]) / jnp.linalg.norm(v[4]))
    out["energy_row_note"] = "B(c, z4) = sum_k E_k (dt L_kappa,EE)^k z4 vs v4 (frozen-kappa operator, factor-only, tau 1e-12)"
    mh2 = MH(cx.ops, u0, dt, 1e-3)
    mh2.form, mh2.rich = "pf", None
    t0 = time.perf_counter()
    z = mh2.apply(v)
    out["prod_6c"] = {"wall_s": time.perf_counter() - t0, "log": mh2.log, "n_real": mh2.n_real, "n_cplx": mh2.n_cplx,
                      "n_Lx": mh2.n_Lx, "finite": bool(jnp.all(jnp.isfinite(z)))}
    out["verdict"] = "pass" if (out["pf_vs_prod_rel"] <= 1e-9 and out["E_of_Xk_times_Minv_minus_I_rel"] <= 1e-8
                                and out["prod_6c"]["finite"]) else "fail"
    return out


def run_smoke_step(cx, M, s, eid):
    info = install_set(s)
    row = F.march15(cx, CASE, M, eid, 2, probe=True, arm="gt")
    st = (row.get("steps") or [{}])[0]
    out = {"M": M, "smoke": True, "status": "ok", "set_info": info}
    out["step"] = {k: st.get(k) for k in ("stop_fired", "passes", "inner_its_per_pass", "G0", "G_final_over_G0",
                                          "failed", "fail_reason", "n_f", "n_L", "n_Lk", "wall_s", "guard_refusals",
                                          "guard_c", "items", "finite")}
    out["mheat_counts"] = mh_counts()
    ok = (st.get("finite") is True and st.get("stop_fired") in ("E1", "S0_rel1e-6", "S0_floor_passes")
          and st.get("guard_c") == 1e-3 and st.get("items") == [1] and not st.get("failed"))
    out["verdict"] = "pass" if ok else "fail"
    return out


CAP = {"cur": None, "acc": {"n_real_solves": 0, "n_cplx_solves": 0, "real_cg_its": 0, "cplx_cg_its": 0,
                             "exact_L_jvps_in_prec": 0, "n_prec_objects": 0}}


def _fold(m):
    a = CAP["acc"]
    a["n_real_solves"] += getattr(m, "n_real", 0)       # production MHeatX (no Route-2 counters) counts as 0 here
    a["n_cplx_solves"] += getattr(m, "n_cplx", 0)
    a["real_cg_its"] += getattr(m, "real_its", 0)
    a["cplx_cg_its"] += getattr(m, "cplx_its", 0)
    a["exact_L_jvps_in_prec"] += getattr(m, "n_Lx", 0)
    a["n_prec_objects"] += 1


def mh_counts():
    """Preconditioner counters summed over every step's MHeat object (only the latest object is kept alive)."""
    if CAP["cur"] is not None:
        _fold(CAP["cur"])
        CAP["cur"] = None
    return dict(CAP["acc"])


def _capture():
    import e10_prec
    inner = e10_prec.install

    def cap_install(prec):
        out = inner(prec)
        MH = F.R.MHeat
        oi = MH.__init__

        def init(self, *a, **k):
            oi(self, *a, **k)
            if CAP["cur"] is not None:
                _fold(CAP["cur"])
            CAP["cur"] = self
        MH.__init__ = init
        return out
    e10_prec.install = cap_install


def run_cell(cx, M, s):
    eid = "O1|%s|x%d|%s" % (CASE, M, s)
    info = install_set(s)
    row = Z.run_new(cx, CASE, M, "gt", eid)
    if row is None:
        return None
    row["set_info"] = info
    row["dt"] = M * cx.S.h_rk3
    row["M"] = M
    row["mheat_counts"] = mh_counts()
    row["arm_desc_O1"] = ("E26 'gt' with the weight set %s (production E-multiplied Horner form) and the Route-2 "
                          "preconditioner (real 6c factors + one complex 6c solve per pole pair)" % s)
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    s = p[-1]
    if not eid.startswith("SMOKE") and smoke_state(s) != "pass":
        print("== %s refused: no SMOKE_PASS for %s" % (eid, s), flush=True)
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
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800]})
        return
    if p[0] == "SMOKE" and p[1] == "PREC":
        row = Z.guarded(run_smoke_prec, cx, s)
    elif p[0] == "SMOKE":
        _capture()
        row = Z.guarded(run_smoke_step, cx, int(p[2][1:]), s, eid)
    elif p[0] == "O1":
        _capture()
        row = Z.guarded(run_cell, cx, int(p[2][1:]), s)
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return
    row["guard"] = dict(GD.GUARD)
    write(eid, row)
    if p[0] == "SMOKE":
        if row.get("verdict") != "pass":
            open(os.path.join(RES_O1, "SMOKE_FAIL__%s" % s), "w").write("%s %s %s\n" % (A4._now(), eid, row.get("status")))
        else:
            ids = ["SMOKE|PREC|%s" % s, "SMOKE|STEP|x20|%s" % s]
            if all(done(e) for e in ids) and all((json.load(open(epath(e)))["row"].get("verdict") == "pass") for e in ids):
                open(os.path.join(RES_O1, "SMOKE_PASS__%s" % s), "w").write("%s\n" % A4._now())


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(remaining())
    elif "--check-sets" in a:
        for s in set_names():
            d, _ = load_set(s)
            print(s, json.dumps(taylor_checks(d)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
