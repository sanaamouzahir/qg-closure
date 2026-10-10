"""E27 Part B' (lane O2, spec/E27_PartBprime_spec.md): why exact phi-weights reach order 3.34, not >= 3.8, on the
Taylor-Green cell.  ONE change per arm against the A4 configuration (E26 arm 'gt', linear reconstruction weights).

Entry ids (fields joined by '|'):
  DERIV|<case>                         time-derivative norms d^k u/dt^k (k = 1..4) along the RK3 h/4 trajectory, split by
                                       wavenumber band; + RK3 at h/8 vs the h/4 reference (reference convergence)
  CELL|<case>|c<c0>|x<M>|<arm>|<var>   scheme march from the reference state at t0 + c0 h_RK3 (c0 = 0: from u0, exactly A4)
                                       to the common end time; arm = rat | kex (e27_gpu.install_arm);
                                       var = base | dconv | kt12 | Lpred | Lmid | Lref1  (Lx imply dconv, see below)
Variants (each ONE change, labelled diagnostic):
  base   : the scheme as frozen (A4 'rat' / 'kex')
  dconv  : stop rule only: accept when the Newton update has reached round-off, |d_k| <= 1e-12 (scheme norm), or has
           stalled (|d_k| <= 1e-9 and |d_k| >= 0.5 |d_{k-1}|); pass cap 15; E1 / 1e-6 / floor clauses never decide
  Lpred  : dconv + L (exact heat Jacobian incl. kappa') rebuilt at the SBDF2 predictor u^P: the history N_n, N_{n-1},
           the right side, the residual, the slope and the chord use it; the preconditioner stays at u_n
  Lmid   : as Lpred with L at (u_n + u^P)/2
  Lref1  : as Lpred with L at the reference state u_ref(t_{n+1}) (oracle; needs a reference file at t_{n+1})
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python o2_gpu.py --entries GROUP | --next GROUP | --remaining GROUP | --entry ID
"""
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
RES = os.environ.get("O2_RES") or os.path.join(E27, "results", "O2")
os.environ["E27_RES"] = RES                         # e27_gpu module paths -> O2 (nothing written into A4)
sys.path.insert(0, HERE)
import e27_gpu as B  # noqa: E402  (pure python at import; imports e26_gpu as Z, e27_krylov as K)

Z, K, F, X, GD = B.Z, B.K, B.F, B.X, B.GD
ENT = os.path.join(RES, "entries")
LOGS = os.path.join(E27, "logs")
POOL = "/orcd/pool/005/sanaamz/E27/O2"
for _k, _v in (("RES", RES), ("ENT", ENT), ("CKPT", os.path.join(POOL, "ckpt")), ("STEPS", os.path.join(RES, "steps")),
               ("SLICES", os.path.join(RES, "slices")), ("REFDIR", Z.REFDIR)):
    setattr(Z, _k, _v)
Z.REFDIR = "/orcd/pool/005/sanaamz/E26/ref"          # E26's own references (TGVL_64); TGVL_128 -> E17 (Z.ref_file)
Z.bind()
B.RES, B.ENT = RES, ENT

END = {"TGVL_128": 400, "TGVL_64": 200, "H1_128": 9000, "Q1a_128": 2700}
DEV = {"TGVL_128": 100, "TGVL_64": 40}
VAR_DESC = {
    "base": "the scheme as frozen (A4 arm)",
    "dconv": "DIAGNOSTIC stop: accept at |d_k| <= 1e-12 or a stalled |d_k| <= 1e-9 (update noise floor); cap 15",
    "kt12": "DIAGNOSTIC: exact-weight Krylov tolerance 1e-12 instead of 1e-10 (every phi combination)",
    "dconv+eps01": "DIAGNOSTIC: dconv + every FD epsilon x0.1 (slope and Krylov products: 1e-8)",
    "dconv+eps10": "DIAGNOSTIC: dconv + every FD epsilon x10 (1e-6)",
    "Lpred": "DIAGNOSTIC: dconv + L rebuilt at the SBDF2 predictor u^P (history, right side, residual, chord)",
    "Lmid": "DIAGNOSTIC: dconv + L rebuilt at (u_n + u^P)/2",
    "Lref1": "DIAGNOSTIC (oracle): dconv + L rebuilt at the reference state u_ref(t_{n+1})",
}
GROUPS = {
    # Re-planned 2026-10-09 ~21:30 after the coordinator's message: O1's polynomial-exact set with the RUNNING E
    # ("pe" = results/O1/sets/pe_run.json, production Horner form) matches the exact phi-weights (order 3.64 vs 3.34),
    # so the remaining arms run on "pe" (no Krylov cost).  Entries already recorded under the old plan are kept.
    # stage 1 (128^3): derivative profile + reference check; developed start (rat done; pe)
    "S1": (["DERIV|TGVL_128"]
           + ["CELL|TGVL_128|c100|x%d|rat|base" % M for M in (20, 10)]
           + ["CELL|TGVL_128|c100|x%d|pe|base" % M for M in (20, 10, 5)]),
    # (c) converged solve from t0 (pe at 20/10/5 + pe base at 5 for the 5->10 order; rat at the small M floor)
    "S1C": (["CELL|TGVL_128|c0|x%d|pe|dconv" % M for M in (20, 10, 5)]
            + ["CELL|TGVL_128|c0|x5|pe|base"]),
    # deferred 2026-10-09 ~22:00 (gate on the GPUs first): rat converged solve at the small-M floor
    "S1R": (["CELL|TGVL_128|c0|x%d|rat|dconv" % M for M in (5, 2)]),
    # (f) resolution: 64^3 from t0 (pe and rat) and from the developed start (pe)
    "S64": (["DERIV|TGVL_64"]
            + ["CELL|TGVL_64|c0|x%d|%s|base" % (M, a) for a in ("pe", "rat") for M in (20, 10, 5)]
            + ["CELL|TGVL_64|c40|x%d|pe|base" % M for M in (20, 10, 5)]),
    # wiring smoke on 64^3 (done)
    "SMK": ["DERIV|TGVL_64", "CELL|TGVL_64|c40|x20|rat|Lpred", "CELL|TGVL_64|c40|x20|kex|dconv"],
    # (d) L placement on pe, developed start + converged solve (re-pointed 2026-10-10 ~03:30: the clean setting)
    # FD-slope floor test (2026-10-09 ~22:30): developed start, pe, converged solve; eps x10 / x0.1 (every FD epsilon)
    "S5": (["CELL|TGVL_128|c100|x%d|pe|dconv" % M for M in (5, 10, 20, 2)]
           + ["CELL|TGVL_128|c100|x%d|pe|dconv+%s" % (M, v) for v in ("eps01", "eps10") for M in (5, 10)]),
    # kept-space drift (coordinator 2026-10-09 ~23:00, high priority): instrument first, then the one-change arms
    # kept-space / FD-product study (coordinator 2026-10-09 ~23:00, revised ~23:30): instrument = drift + FD accuracy
    # along recycled vs random directions; arms carry (production) vs reset every solve; tight (+reset)
    "SD": (["CELL|H1_128|c0|x1000|rat|drift+fdacc", "CELL|H1_128|c0|x1000|rat|drift+fdacc2",
            "CELL|Q1a_128|c0|x300|rat|drift+fdacc2",
            "CELL|TGVL_128|c0|x20|pe|drift+fdacc2", "CELL|TGVL_128|c0|x10|pe|drift+fdacc2",
            "CELL|H1_128|c0|x1000|rat|drift+reset", "CELL|Q1a_128|c0|x300|rat|drift+reset",
            "CELL|TGVL_128|c0|x20|pe|drift+reset", "CELL|TGVL_128|c0|x10|pe|drift+reset",
            "CELL|H1_128|c0|x1000|rat|drift+contin", "CELL|Q1a_128|c0|x300|rat|drift+contin",
            "CELL|TGVL_128|c0|x20|pe|drift+contin", "CELL|TGVL_128|c0|x10|pe|drift+contin",
            "CELL|H1_128|c0|x1000|pe|drift+fdacc2", "CELL|Q1a_128|c0|x300|pe|drift+fdacc2",
            "CELL|TGVL_128|c0|x20|pe|tight+reset+drift", "CELL|TGVL_128|c0|x20|pe|tight+drift",
            "CELL|H1_128|c0|x1000|rat|tight+reset+drift"]),
    # trimmed 2026-10-10 ~01:45 EDT (verdict reached: Lmid = L(u_n) to 4 digits at 5/10/20x, Lpred at 10x; gate first)
    # quartic N data with Ndot_n (1D: 22-87x more accurate, ~5th order): 3D exact-weight check, developed start,
    # converged solve, Krylov tol 1e-12; matched comparator = exact cubic weights (kex) in the same setting
    # S6 EMPTIED 2026-10-10 04:25 EDT (coordinator): the full quartic (theta = 1) is unstable (rho 1.75 at |zN| = 1000 on
    # the imaginary axis, 1.73 on the negative real axis, zL = 0); a 3D slot is spent only on a stable damped variant
    "S6": [],
    # stable blend theta = 0.7 (rho <= 1 over the left half-plane to |zN| = 1000; 1D: 3.6-10x below the cubic, orders
    # 3.7-3.9): 3D check vs the exact cubic cells already recorded (kex dconv+kt12 at 10/20x)
    "S7": ["CELL|TGVL_128|c100|x%d|k5t07|dconv+kt12" % M for M in (10, 20, 5)],
    # conditional reset (coordinator 2026-10-10 ~02:00 EDT): reset only after a no-progress pass; same cells as SD
    "SD2": (["CELL|H1_128|c0|x1000|rat|drift+creset", "CELL|Q1a_128|c0|x300|rat|drift+creset",
             "CELL|TGVL_128|c0|x20|pe|drift+creset", "CELL|TGVL_128|c0|x10|pe|drift+creset"]),
    "S2": (["CELL|TGVL_128|c100|x%d|pe|Lmid" % M for M in (10, 5, 20)] + ["CELL|TGVL_128|c100|x10|pe|Lpred",
            "CELL|TGVL_128|c100|x10|pe|Lref1"]),
}
MAX_ATTEMPTS = 3


def mtag(eid):
    return eid.replace("|", "__")


def epath(eid):
    return os.path.join(ENT, mtag(eid) + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def next_entry(g):
    y = os.path.join(RES, "YIELD")                       # lines = SLURM job ids that must stop after their entry
    if os.path.exists(y) and os.environ.get("SLURM_JOB_ID", "") in open(y).read().split():
        return ""
    return next((e for e in GROUPS[g] if not done(e)), "")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_O2.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (B._now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


Z.log = log
B.log = log


def write(eid, row):
    prov = B.provenance()
    prov["o2_gpu.py"] = Z.sha_file(os.path.abspath(__file__))
    for extra in ("o1_gpu.py", os.path.join("..", "results", "O1", "sets", "pe_run.json")):
        q = os.path.join(HERE, extra)
        if os.path.exists(q):
            prov[os.path.basename(q)] = Z.sha_file(q)
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.environ.get("SLURMD_NODENAME"), "partition": os.environ.get("SLURM_JOB_PARTITION"),
           "finished_utc": B._now(), "code_sha256": prov}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


# ================================================================================================ jax part
OFF = {"c0": 0, "case": None, "M": None, "J": None}


def bands(v, w):
    """Fractions of |v w|^2 in |k|_inf <= N/16, <= N/4, > N/4 (index wavenumbers on the N^3 grid), and the norm."""
    import jax.numpy as jnp
    a = v * w
    N = a.shape[1]
    A = jnp.abs(jnp.fft.fftn(a, axes=(1, 2, 3))) ** 2
    k = jnp.abs(jnp.fft.fftfreq(N) * N)
    km = jnp.maximum(jnp.maximum(k[:, None, None], k[None, :, None]), k[None, None, :])
    tot = float(jnp.sum(A))
    lo = float(jnp.sum(A * (km <= N / 16)[None]))
    mi = float(jnp.sum(A * ((km > N / 16) & (km <= N / 4))[None]))
    hi = float(jnp.sum(A * (km > N / 4)[None]))
    per_field = [float(jnp.sum(A[i])) / tot if tot > 0 else None for i in range(a.shape[0])]
    return {"norm": float(jnp.sqrt(jnp.sum(a * a))), "low": lo / tot if tot > 0 else None,
            "mid": mi / tot if tot > 0 else None, "high": hi / tot if tot > 0 else None, "per_field": per_field,
            "sum_check": (lo + mi + hi) / tot if tot > 0 else None}


def ref_state(case, c):
    import numpy as np
    import jax.numpy as jnp
    a = np.load(Z.ref_file(case, c))
    assert a.dtype == np.float64
    return jnp.asarray(a)


def run_deriv(cx, case):
    """a1 + (e).  u(t) on the RK3 h/4 trajectory: marched from u0 for t <= 40 h (bitwise the reference recipe), loaded
    from the reference for t >= 100 h; D_k = forward difference of order k of u(t), u(t + d), ..., u(t + 4d), d = h/4,
    divided by d^k (d^k u/dt^k + O(d)).  Consistency: |D_1 - f(u)| / |f(u)| recorded (O(d |u''|/|u'|))."""
    import jax.numpy as jnp
    S6 = Z.S6
    h, u0 = cx.S.h_rk3, cx.S.u
    d = h / 4.0
    rk3 = Z.rk3_counted(cx)
    Z.S6.sync(rk3(u0, d))
    ts = [0, 1, 2, 5, 10, 20, 40, 100, 200, END[case]] if case == "TGVL_128" else [0, 1, 2, 5, 10, 20, 40, 100, END[case]]
    rows = []
    t_w = time.perf_counter()
    u, tcur = u0, 0
    for t in ts:
        if t <= 40:
            for _ in range(4 * (t - tcur)):
                u = rk3(u, d)
            tcur = t
            ut = S6.sync(u)
        else:
            ut = ref_state(case, t)
        seq = [ut]
        v = ut
        for _ in range(4):
            v = rk3(v, d)
            seq.append(v)
        nrm = S6.Norm(ut)
        w = nrm.w
        r = {"t_over_h": t, "u_norm_check": nrm(ut)}
        diffs = list(seq)
        for kk in range(1, 5):
            diffs = [diffs[i + 1] - diffs[i] for i in range(len(diffs) - 1)]
            Dk = diffs[0] / d ** kk
            b = bands(Dk, w)
            r["D%d" % kk] = b
        fu = cx.ops._f(ut)
        D1 = (seq[1] - seq[0]) / d
        r["D1_vs_f_rel"] = nrm(D1 - fu) / nrm(fu)
        if t > 0:
            try:
                r["ref_vs_march_rel"] = None if t > 40 else nrm(ut - ref_state(case, t)) / max(nrm(ut), 1e-300)
            except FileNotFoundError:
                r["ref_vs_march_rel"] = "no reference file"
        rows.append(Z._py(r))
        log("DERIV %s t=%d |D1..4| = %s high = %s" % (case, t, ["%.3e" % r["D%d" % k]["norm"] for k in range(1, 5)],
                                                      ["%.3f" % r["D%d" % k]["high"] for k in range(1, 5)]))
    out = {"status": "ok", "case": case, "h_rk3": h, "t0": cx.S.t, "delta": d, "rows": rows,
           "wall_deriv_s": time.perf_counter() - t_w}
    # (e) reference convergence: RK3 at h/8 from u0 against the h/4 reference
    t1 = time.perf_counter()
    u = u0
    chk = []
    tc = 0
    for c in ([40, END[case]]):
        for _ in range(8 * (c - tc)):
            u = rk3(u, h / 8.0)
        tc = c
        u = S6.sync(u)
        uref = ref_state(case, c)
        diff = Z.nrm_err(u, uref)
        chk.append({"c": c, "h8_minus_h4": diff, "h4_err_est": diff * 8.0 / 7.0})
    out["ref_check"] = {"rows": chk, "wall_s": time.perf_counter() - t1, "rk3_steps": 8 * END[case],
                        "rule": "|u_h8 - u_h4| = (1 - 1/8) e_h4 for order 3"}
    return out


def make_dconv_rule(base):
    class DconvRule(base):
        DTOL = 1e-12
        STALL = 1e-9                                   # kex: the Krylov tol 1e-10 floors |d| at ~1e-10 (smoke)

        def update(self, g):
            st0, kind0, thr = super().update(g)
            ds = self.st._e1_d
            ok = False
            if math.isfinite(g) and ds:
                dk = ds[-1]
                if dk <= self.DTOL:
                    ok = True
                elif len(ds) >= 2 and dk <= self.STALL and dk >= 0.5 * ds[-2]:
                    ok = True
            kind = "S0_dconv_diag" if ok else None
            rec = self.log[-1]
            rec["clause_base"] = kind0
            rec["clause"] = kind
            return ok, kind, thr
    DconvRule.__name__ = "DconvRule"
    return DconvRule


def install_dconv():
    F.E1Rule = make_dconv_rule(F.E1Rule)                  # subclass of the GUARDED rule (E26 asserts the guard wiring)
    F.CONVERGED = tuple(F.CONVERGED) + ("S0_dconv_diag",)
    F.P.NEW = dict(F.P.NEW, outer_cap=15)


PE = {}
LST = {"mode": None, "n_build": 0, "build_s": 0.0}


def install_lplace(mode):
    """L rebuilt after the predictor (StepR computes u^P with L_n, then F8 / residual / chord read the new L)."""
    R = F.R
    FMm = R.FM
    LST["mode"] = mode
    orig_pred = R.S8.pred_exactL_pc

    def pred(ops, un, un1, Nn, Nn1, dt, *a, **k):
        out = orig_pred(ops, un, un1, Nn, Nn1, dt, *a, **k)
        st = F.CUR["st"]
        uP = out[0]
        t1 = time.perf_counter()
        if mode == "Lpred":
            up = uP
        elif mode == "Lmid":
            up = 0.5 * (un + uP)
        elif mode == "Lref1":
            up = uP if OFF["J"] is None else ref_state(OFF["case"], OFF["c0"] + OFF["J"] * OFF["M"])
        else:
            raise ValueError(mode)
        LP = R.Lop(ops, up, "exact")
        st._LP = LP
        st.L = LP
        st.Ld = R.Lop(ops, up, "exact")
        LST["n_build"] += 2
        LST["build_s"] += time.perf_counter() - t1
        return out
    R.S8.pred_exactL_pc = pred
    orig_F8 = FMm.F8

    def F8w(L, dt, un, Nn, Nn1):
        st = F.CUR["st"]
        LP = getattr(st, "_LP", None)
        if LP is None:
            return orig_F8(L, dt, un, Nn, Nn1)
        h = st.h
        return orig_F8(LP, dt, un, h["fn"] - LP(h["un"]), h["fn1"] - LP(h["un1"]))
    FMm.F8 = F8w


def fd_accuracy(st, kept, w, seed):
    """FD chord-product accuracy along recycled vs random directions (coordinator 2026-10-09 ~23:30, E28 T3 reconciled).
    For <= 4 kept directions U_i (oldest, two middle, newest) and 2 random directions (both in the solve's scaled space,
    mapped to physical v = z / w): the production one-sided product J v = (f(u_n + e v) - f_n)/e,
    e = EPS_C (1 + |u_n|) / |v|, and central products (f(u_n + e v) - f(u_n - e v))/(2e) at EPS_C x {1, 10}, all against
    a 4th-order central reference at EPS 1e-5 (and its self-check at 1e-4).  Every f here is a diagnostic call (fdiag:
    own counter, never the solve path).  Returns relative errors |Jv - Jv_ref| / |Jv_ref|."""
    import numpy as np
    import jax.numpy as jnp
    R = F.R
    un, fn, unl2 = st.un, st.fn, st.unl2
    fd = st.fdiag
    nrm = lambda a: float(R.l2(a))

    def e_of(v, c):
        return c * (1.0 + unl2) / nrm(v)

    def central(v, c):
        e = e_of(v, c)
        return (fd(un + e * v) - fd(un - e * v)) / (2.0 * e)

    def ref4(v, c):
        e = e_of(v, c)
        return (-fd(un + 2 * e * v) + 8 * fd(un + e * v) - 8 * fd(un - e * v) + fd(un - 2 * e * v)) / (12.0 * e)

    n = kept.n
    idx = sorted(set([0, n // 3, (2 * n) // 3, n - 1]))
    rs = np.random.RandomState(4321 + seed)
    dirs = [("kept%d" % i, kept.U[i] / w) for i in idx]
    for k in range(2):
        z = jnp.asarray(rs.randn(*kept.U[0].shape))
        z = z / nrm(z)
        dirs.append(("rand%d" % k, z / w))
    out = []
    c0 = float(F.R.S8.EPS_C)
    for name, v in dirs:
        if GSTATE.get("fdacc") == 2:
            # fdacc2 (2026-10-10): the eps 1e-5 / 1e-4 reference was itself O(1)-inconsistent on the strong heater
            # (too large a perturbation for this nonlinearity) -> reference = 4th-order central at EPS_C (1e-7),
            # self-check against 4th-order central at 10 EPS_C; one-sided and central at EPS_C and EPS_C / 10
            r7 = ref4(v, c0)
            r6 = ref4(v, 10 * c0)
            rn = max(nrm(r7), 1e-300)
            one = (fd(un + e_of(v, c0) * v) - fn) / e_of(v, c0)
            one01 = (fd(un + e_of(v, 0.1 * c0) * v) - fn) / e_of(v, 0.1 * c0)
            out.append({"dir": name, "one_sided": nrm(one - r7) / rn, "one_sided_c01": nrm(one01 - r7) / rn,
                        "central_c": nrm(central(v, c0) - r7) / rn, "central_c01": nrm(central(v, 0.1 * c0) - r7) / rn,
                        "ref_selfcheck": nrm(r6 - r7) / rn, "pert_rel": e_of(v, c0) * nrm(v) / max(unl2, 1e-300),
                        "ref": "ref4 at EPS_C; self-check ref4 at 10 EPS_C"})
            continue
        r5 = ref4(v, 1e-5)
        r4 = ref4(v, 1e-4)
        rn = max(nrm(r5), 1e-300)
        one = (fd(un + e_of(v, c0) * v) - fn) / e_of(v, c0)
        out.append({"dir": name, "one_sided": nrm(one - r5) / rn, "central_c": nrm(central(v, c0) - r5) / rn,
                    "central_10c": nrm(central(v, 10 * c0) - r5) / rn, "ref_selfcheck": nrm(r4 - r5) / rn,
                    "pert_rel": e_of(v, c0) * nrm(v) / max(unl2, 1e-300)})
    return out


GSTATE = {"mode": "carry", "instrument": False, "recomp_f": 0, "fdacc": False}


def install_gcro(mode, instrument):
    """Kept-space drift study (coordinator 2026-10-09, E28 T3 lead).  mode: carry (production) | reset (kept space
    emptied at the start of every solve) | recomp (C = A U recomputed with the production operator at the start of every
    solve, then C re-orthonormalised by MGS with the same transform on U).  instrument: after every solve (= pass), log
    |A U_i - C_i| / |C_i| for <= 12 kept vectors (oldest .. newest) and one random combination, and the TRUE linear
    residual |b - A delta| / |b| beside GCRO's estimate; A here = the diagnostic operator (fdiag f calls, Ld, own
    counters) -> the solve path is unchanged; its time is added to st.t_diag (excluded from the step wall)."""
    import numpy as np
    import jax.numpy as jnp
    R = F.R
    Base = R.GCRO
    GSTATE.update(mode=mode, instrument=instrument)

    class GCRO2(Base):
        def solve(self, b, kept):
            st = F.CUR["st"]
            pre = {"kept_in": kept.n}
            if mode == "creset" and kept.n:
                # coordinator 2026-10-10: reset ONLY when the last pass made no progress, |G_k| > 0.9 |G_{k-1}|
                rule = getattr(st, "_e1_rule", None)
                h = list(getattr(rule, "hist", []) or [])
                pre["G_hist_len"] = len(h)
                if len(h) >= 2 and h[-1] > 0.9 * h[-2]:
                    for fn in ("U", "C", "H1", "H2"):
                        getattr(kept, fn).clear()
                    pre["creset_fired"] = True
                    GSTATE["creset_fired"] = GSTATE.get("creset_fired", 0) + 1
            if mode == "reset" and kept.n:
                for fn in ("U", "C", "H1", "H2"):
                    getattr(kept, fn).clear()
            elif mode == "recomp" and kept.n:
                n0 = st.nf
                Cn = [self.As(u)[0] for u in kept.U]
                Un = list(kept.U)
                keepU, keepC = [], []
                for l_ in range(len(Cn)):
                    for i in range(len(keepC)):
                        sc = -float(jnp.vdot(keepC[i], Cn[l_]))
                        Cn[l_] = Cn[l_] + sc * keepC[i]
                        Un[l_] = Un[l_] + sc * keepU[i]
                    nn = float(R.l2(Cn[l_]))
                    if np.isfinite(nn) and nn > 1e-10:
                        keepC.append(Cn[l_] / nn)
                        keepU.append(Un[l_] / nn)
                kept.U[:] = keepU
                kept.C[:] = keepC
                kept.H1.clear()
                kept.H2.clear()
                pre["recomp_f"] = st.nf - n0
                GSTATE["recomp_f"] += st.nf - n0
            out = Base.solve(self, b, kept)
            if mode == "contin" and out[4].get("status") == "ok":
                # one change: on a FALSE convergence claim (true |b - A delta| > 1.5 tau |b|, production operator,
                # counted f) continue the solve from the true residual (<= 3 restarts of the claim test)
                delta, r, dh1, dh2, rec = out
                bn = float(R.l2(b))
                ncont, hist = 0, []
                while ncont < 3:
                    rt = b - self.As(delta)[0]
                    tr = float(R.l2(rt)) / bn if bn > 0 else 0.0
                    hist.append(tr)
                    if tr <= 1.5 * self.tol:
                        break
                    d2, r2, _a, _b, rec2 = Base.solve(self, rt, kept)
                    delta = delta + d2
                    rec["new"] += rec2.get("new", 0)
                    rec["cycles"] += rec2.get("cycles", 0)
                    ncont += 1
                    r = r2
                rec["contin_true_rel_hist"] = hist
                rec["contin_n"] = ncont
                GSTATE["contin_solves"] = GSTATE.get("contin_solves", 0) + ncont
                out = (delta, r, dh1, dh2, rec)
            if instrument and st is not None:
                t1 = time.perf_counter()
                w = st.norm.w
                Ad = lambda z: st.Aparts(z / w, diag=True)[0] * w
                delta, rec = out[0], out[4]
                bn = float(R.l2(b))
                d = dict(pre, kept_after=kept.n, est_rel=rec.get("final_rel"), status=rec.get("status"),
                         new=rec.get("new"))
                d["true_lin_rel"] = float(R.l2(b - Ad(delta))) / bn if bn > 0 else None
                d["tau"] = self.tol
                d["cycles"] = rec.get("cycles")
                d["claim"] = rec.get("status") == "ok"
                d["false_claim"] = bool(d["claim"] and d["true_lin_rel"] is not None
                                        and d["true_lin_rel"] > 1.5 * self.tol)
                d["contin_n"] = rec.get("contin_n")
                n = kept.n
                if n:
                    idx = sorted(set([int(round(x)) for x in np.linspace(0, n - 1, min(n, 12))]))
                    dr = []
                    for i in idx:
                        ci = kept.C[i]
                        dr.append(float(R.l2(Ad(kept.U[i]) - ci)) / max(float(R.l2(ci)), 1e-300))
                    d["drift_idx"] = idx
                    d["drift"] = dr
                    d["drift_max"] = max(dr)
                    y = np.random.RandomState(1234 + len(getattr(st, "_o2drift", []))).randn(n)
                    Uy = R.lincomb(list(y), kept.U)
                    Cy = R.lincomb(list(y), kept.C)
                    d["drift_comb"] = float(R.l2(Ad(Uy) - Cy)) / max(float(R.l2(Cy)), 1e-300)
                if n and GSTATE.get("fdacc"):
                    d["fdacc"] = fd_accuracy(st, kept, w, len(getattr(st, "_o2drift", [])))
                if not hasattr(st, "_o2drift"):
                    st._o2drift = []
                st._o2drift.append(d)
                st.t_diag += time.perf_counter() - t1
            return out
    R.GCRO = GCRO2


def install_tight():
    """DIAGNOSTIC (as E26 'tight'): accept ONLY at |G| <= 1e-10 |G0|; tau_in 1e-8; pass cap 30.  Subclass of the
    guarded rule (E26 asserts its wiring); E1 / 1e-6 / floor clauses never decide."""
    base = F.E1Rule

    class TightRule(base):
        def update(self, g):
            st0, kind0, thr = super().update(g)
            ok = math.isfinite(g) and g <= 1e-10 * self.g0
            kind = "S0_tight_diag" if ok else None
            self.log[-1]["clause_base"] = kind0
            self.log[-1]["clause"] = kind
            return ok, kind, thr
    F.E1Rule = TightRule
    F.CONVERGED = tuple(F.CONVERGED) + ("S0_tight_diag",)
    F.P.NEW = dict(F.P.NEW, outer_cap=30)
    oc = F.arm_conf
    F.arm_conf = lambda case, arm: dict(oc(case, arm), tau_in=1e-8)


def run_cell(cx, case, c0, M, arm, var):
    eid = "CELL|%s|c%d|x%d|%s|%s" % (case, c0, M, arm, var)
    import jax.numpy as jnp
    S6 = Z.S6
    if "kt12" in var.split("+"):
        assert arm in ("kex", "k5", "k5t07")
        _pc = K.phi_comb
        K.phi_comb = lambda *a, **k: _pc(*a, **dict(k, tol=min(k.get("tol", 1e-12), 1e-12)))
        K.TOL = 1e-12
    if arm in ("k5", "k5t07"):
        import o2_krylov5 as K5                           # quartic N data (Ndot_n added), exact weights by Krylov
        K5.THETA["t"] = 0.7 if arm == "k5t07" else 1.0   # k5t07: the stable blend 0.7 quartic + 0.3 cubic
        K.make_exact_forms = lambda *a_, **k_: K5.make_forms_h5(lambda: F.CUR["st"], B.scale_now)
        B.install_arm("kex")
        B.MODE["arm"] = arm
    elif arm == "pe":
        import o1_gpu as O1                               # O1's install_set: weight swap + preconditioner (read-only)
        O1.A4.log = log
        PE["info"] = O1.install_set("pe_run")
        B.MODE["arm"] = "pe"
    else:
        B.install_arm(arm)
    parts = var.split("+")                                # composable diagnostics, e.g. "dconv+eps01"
    GSTATE["fdacc"] = 2 if "fdacc2" in parts else ("fdacc" in parts)
    if any(q in parts for q in ("drift", "reset", "recomp", "contin", "creset")):
        install_gcro("reset" if "reset" in parts else ("recomp" if "recomp" in parts else
                     ("contin" if "contin" in parts else ("creset" if "creset" in parts else "carry"))), "drift" in parts)
    if any(q in ("dconv",) or q.startswith("L") for q in parts):
        install_dconv()
    for q in parts:
        if q.startswith("L"):
            install_lplace(q)
        elif q in ("eps10", "eps01"):
            import e8_step
            e = {"eps10": 1e-6, "eps01": 1e-8}[q]
            e8_step.EPS_C = e
            F.R.S8.EPS_C = e                              # StepR's shim namespace (as E26 run_diag)
            assert F.S8.EPS_C == e and F.R.S8.EPS_C == e, (F.S8.EPS_C, F.R.S8.EPS_C)
        elif q == "tight":
            install_tight()
        elif q not in ("base", "kt12", "dconv", "drift", "reset", "recomp", "fdacc", "fdacc2", "contin", "creset"):
            raise ValueError(var)
    K.STATS.update(calls=0, L=0, substeps=0, m_max=0, est_max_rel=0.0, breakdowns=0)
    end = END[case]
    assert (end - c0) % M == 0, (end, c0, M)
    nint = (end - c0) // M
    C = set(Z.checkpoints(case))
    js = sorted(j for j in range(1, nint + 1) if c0 + j * M in C)
    OFF.update(c0=c0, case=case, M=M, J=None)
    orig_load = Z.load_ref
    F.load_ref = lambda cs, tag, c, shape: orig_load(cs, tag, c + c0, shape)
    if c0 > 0:
        cx.S.u = ref_state(case, c0)
    band_rows = {}
    base_run_step = F.run_step

    def run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_):
        OFF["J"] = j
        out = base_run_step(cls, cap, cx_, hist, dt, cfg, vcfg, mem, e_hist, j, M_, arm_)
        u = out[0]
        if getattr(out[6], "_o2drift", None) is not None:
            out[5]["o2_drift"] = out[6]._o2drift
        if j in js and Z.F.finite(u):
            uref = ref_state(case, c0 + j * M)
            b = bands(u - uref, S6.Norm(uref).w)
            band_rows[c0 + j * M] = b
        return out
    F.run_step = run_step
    t1 = time.perf_counter()
    row = F.march15(cx, case, M, eid, nint, err=set(js), arm=Z.CASES[case]["arm"])
    F.run_step = base_run_step
    if row is None:
        return None
    ss = row.get("steps") or []
    st = row.get("start") or {}
    errs = {}
    if st.get("err") is not None:
        errs[c0 + M] = st["err"]
    for s in ss:
        if s.get("err") is not None:
            errs[c0 + int(s["j"]) * M] = s["err"]
    cl = {}
    for s in ss:
        cl[s.get("stop_fired")] = cl.get(s.get("stop_fired"), 0) + 1
    tot = {"steps_done": len(ss), "steps_planned": nint - 1,
           "f_raw_steps": sum(int(s.get("n_f") or 0) for s in ss),
           "f_raw_start": int(st.get("f_calls_rk3") or 0) + int(st.get("f_calls_hist") or 0),
           "wall_steps_s": sum(float(s.get("wall_s") or 0.0) for s in ss),
           "wall_start_s": float(st.get("wall_rk3_s") or 0.0) + float(st.get("wall_hist_s") or 0.0),
           "passes": sum(int(s.get("passes") or 0) for s in ss),
           "inner_its": sum(sum(x or 0 for x in (s.get("inner_its_per_pass") or [])) for s in ss),
           "n_L_exact": sum(int(s.get("n_L") or 0) for s in ss), "n_L_frozen": sum(int(s.get("n_Lk") or 0) for s in ss),
           "clauses": cl, "failed": any(s.get("failed") for s in ss),
           "max_d_last": max([(s.get("d_per_pass") or [0])[-1] for s in ss], default=None)}
    tot["f_raw_total"] = tot["f_raw_steps"] + tot["f_raw_start"]
    tot["wall_total_s"] = tot["wall_steps_s"] + tot["wall_start_s"]
    slim = []
    for s in ss:
        slim.append({k: s.get(k) for k in ("j", "c", "stop_fired", "passes", "G0", "G_final_over_G0", "d_per_pass",
                                           "err", "n_f", "n_f_diag", "wall_s", "failed", "fail_reason", "e_raw_final",
                                           "floor_over_G0", "o2_drift", "inner_its_per_pass")})
    out = {"status": row.get("status"), "case": case, "c0": c0, "M": M, "arm": arm, "var": var,
           "arm_desc": B.ARM_DESC.get(arm, {"pe": "O1 polynomial-exact set pe_run (running E), production form",
                                         "k5": "QUARTIC N data (N_{n-1}, N_n, Ndot_n, N_{n+1}, Ndot_{n+1}), exact phi-weights by Krylov, unmultiplied form; Ndot_n central FD (2 f)"}.get(arm, arm)), "pe_set": PE.get("info"), "var_desc": VAR_DESC.get(var, var), "eps_c": float(F.S8.EPS_C), "dt": M * cx.S.h_rk3, "h_rk3": cx.S.h_rk3,
           "t_start": cx.S.t + c0 * cx.S.h_rk3, "end_over_h": end, "n_intervals": nint, "errs": errs,
           "err_end": errs.get(end), "bands": band_rows, "totals": tot, "steps": slim,
           "krylov_stats": dict(K.STATS), "lplace": dict(LST), "gcro": dict(GSTATE), "outer_cap": F.P.NEW.get("outer_cap"),
           "entry_wall_s": time.perf_counter() - t1, "dx": [float(x) for x in cx.ops.sc.dx], "t_f_ms": cx.t_f}
    return out


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return
    p = eid.split("|")
    case = p[1]
    n = B.attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    Z._imports(False)
    Z.ORIG.setdefault("E1Rule", F.E1Rule)
    GD.install(F, Z.CASES[case]["fam"])
    assert GD.GUARD["c"] == 1e-3 and GD.GUARD["theta_clause"] is False, GD.GUARD
    log("start %s (job %s, %s)" % (eid, os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME")))
    try:
        cx = Z.make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return
    if p[0] == "DERIV":
        row = Z.guarded(run_deriv, cx, case)
    elif p[0] == "CELL":
        row = Z.guarded(run_cell, cx, case, int(p[2][1:]), int(p[3][1:]), p[4], p[5])
    else:
        raise ValueError(eid)
    if row is None:
        B.attempts_bump(eid, -1)
        return
    row["guard"] = dict(GD.GUARD)
    write(eid, row)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(mtag(e) for e in GROUPS[a[a.index("--entries") + 1]]))
    elif "--next" in a:
        print(mtag(next_entry(a[a.index("--next") + 1])))
    elif "--remaining" in a:
        print(sum(0 if done(e) else 1 for e in GROUPS[a[a.index("--remaining") + 1]]))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert any(eid in G for G in GROUPS.values()), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
