"""nnj.py -- the 3-D NN1 + NN2 job (26 Oct 2026; orders scratchpad ORDERS_3D_NN1_NN2_JOB_20261026.md, plans
PLAN_3D_NN1_20261026.md / PLAN_3D_NN2_20261026.md).  ONE ORCD GPU job, stages (each writes its outputs and a status marker
status/<stage>.<ok|failed>.json; a failed stage is logged and the next runs with whatever exists):

  data     --case C   per (case, step size): the step history from the stored RK3 reference states (u_{n-2}, u_{n-1}, u_n at
                      spacing dt = M h_RK3, M integer), the rational predictor u_R, the quintic u_Q, the step's fixed point
                      u* = Phi_{L(u*)}(u*) to |u - Phi(u)|_w <= 1e-12 (1 + |u|_w) (Picard, then Newton-Krylov), then
                      NN1 sample  (inputs, target (u* - u_R)/s)  and
                      NN2 records (sampled design u = u* - e: chains from the predictor error and an error library; target
                      c* = u* - Phi(u) = the Newton-type correction; on a subset also the linearised Newton increment)
  inloop   --case C   the scheme (g7 rules) with the offline NN2 in the loop on a TRAIN case: every pass of every accepted
                      step recorded, paired with the step's u* (tight solve); records for the in-loop retrain
  prices   --case C   the measured GPU price of every net forward and feature build on this node (appended to a copy of
                      the case's 64^3 price table); the 1-D arithmetic price beside it
  apriori  --case C   the a-priori first-pass checks on val / test samples (one Phi per sample: |d_0(u^0)| / |d_0(u_R)| for
                      NN1; |d(u_k + D_k)| / |d(Phi(u_k))| for NN2)
  eval     --case C   the arms in the 3-D scheme with the 1-D g7 rules (+ the 3-D first-step allowance) on a test case, per
                      dt: base, +NN1, +NN2 (in-loop net), +NN1+NN2, +NN2 Newton-increment target (offline), +NN2 exact
                      target (offline); RK3 and ARK3.  Every pass of every step logged.
  table / paths
Training is ml3d/nn12_train.py (called by the slurm file).  Step sizes are reported as absolute dt (case time units).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import traceback

DETFLAG = "--xla_gpu_deterministic_ops=true"
assert "jax" not in sys.modules
if DETFLAG not in os.environ.get("XLA_FLAGS", "").split():
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

CODE = os.path.dirname(os.path.abspath(__file__))
JOB = os.path.dirname(CODE)
S5 = os.path.dirname(JOB)
ROOT = os.path.dirname(os.path.dirname(S5))
for _d in (ROOT, os.path.join(S5, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import s5_run as S5R  # noqa: E402  (e31ctx before jax)

CAMPAIGN = "nn1_nn2_job_20261026"
SPLIT = {"KHm_64": "train", "SLABprm_64": "train", "HOT_64": "train", "TGVm_64": "val",
         "KHr_64": "test", "TGVL_64": "test", "H1_64": "test", "Q1a_64": "test"}
VARIANTS = {"KHm_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Kelvin-Helmholtz 64^3 (E31 variant KHm)"},
            "TGVm_64": {"M": [10, 5], "cend": 200, "start": "half2", "name": "Taylor-Green 64^3 (E31 variant TGVm)"}}
for _k, _v in VARIANTS.items():
    S5R.CASES.setdefault(_k, _v)
# laptop wiring tests only (never set on ORCD): NNJ_WIRING = {"split": {"TGV16": "train"}, "eval_m": {...}, "cend": {...}}
_WIR = json.loads(os.environ.get("NNJ_WIRING", "{}"))
WORDS = {"KHm_64": "Kelvin–Helmholtz variant", "SLABprm_64": "slab with pressure", "HOT_64": "hot conduction bump",
         "TGVm_64": "Taylor–Green variant", "KHr_64": "Kelvin–Helmholtz", "TGVL_64": "Taylor–Green",
         "H1_64": "strong heater", "Q1a_64": "weak heater"}
REF_MAX = {"TGV16": 24, "KHm_64": 1200, "TGVm_64": 1200, "SLABprm_64": 400, "KHr_64": 400, "TGVL_64": 600, "HOT_64": 93000,
           "H1_64": 3393, "Q1a_64": 1010}
DATA_CFL = (0.25, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0)          # data rungs: target acoustic CFL (dt = M h_RK3, M integer)
HOT_M = (50, 100, 200, 400)                               # hot bump: references every 50 h_RK3; conduction-limited
HEATER_M = {"H1_64": (28, 56, 113, 226, 300), "Q1a_64": (17, 34, 67, 134, 200)}
ANCHORS = {"train": 10, "val": 6, "test": 4}
INLOOP_CFL = (0.5, 0.9, 1.2, 1.5)
INLOOP_STEPS = 12
EVAL_M = {"KHr_64": [2.5, 5, 10, 15, 20, 25, 30, 40], "TGVL_64": [2.5, 5, 10, 20, 25, 30, 40, 50],
          "H1_64": [28.25, 56.5, 113, 170, 226, 300, 400], "Q1a_64": [16.75, 33.5, 67, 100, 134, 200]}
EVAL_CEND = {"KHr_64": 400, "TGVL_64": 400, "H1_64": 3393, "Q1a_64": 1010}
RK3_M = {"KHr_64": [0.5, 1, 1.5, 2], "TGVL_64": [0.5, 1, 1.5, 2], "H1_64": [1, 2, 3], "Q1a_64": [1, 2, 3]}
ARK3_M = {"KHr_64": [5, 10], "TGVL_64": [5, 10], "H1_64": [28.25, 56.5, 113, 226], "Q1a_64": [16.75, 33.5, 67]}
ARMS = ("base", "nn2", "nn1nn2", "nn1", "nn2newton", "nn2offline")
ARM_NETS = {"base": (None, None), "nn1": ("nn1", None), "nn2": (None, "nn2_inloop"), "nn1nn2": ("nn1", "nn2_inloop"),
            "nn2newton": (None, "nn2_offline_newton"), "nn2offline": (None, "nn2_offline_exact")}
ARM_WORDS = {"base": "three-step scheme, 1-D rules, no net",
             "nn1": "+ learned starting iterate",
             "nn2": "+ learned pass correction (exact target, in-loop round)",
             "nn1nn2": "+ learned starting iterate + learned pass correction",
             "nn2newton": "+ learned pass correction (linearised Newton-increment target, offline)",
             "nn2offline": "+ learned pass correction (exact target, offline)",
             "rk3": "RK3", "ark3": "ARK3"}
SPLIT.update(_WIR.get("split", {}))
EVAL_M.update(_WIR.get("eval_m", {}))
EVAL_CEND.update(_WIR.get("cend", {}))
RK3_M.update(_WIR.get("rk3_m", {}))
ARK3_M.update(_WIR.get("ark3_m", {}))
ANCHORS.update(_WIR.get("anchors", {}))
if "data_cfl" in _WIR:
    DATA_CFL = tuple(_WIR["data_cfl"])
if "inloop_cfl" in _WIR:
    INLOOP_CFL = tuple(_WIR["inloop_cfl"])
if "inloop_steps" in _WIR:
    INLOOP_STEPS = int(_WIR["inloop_steps"])
NEWTON_PER_STEP = 2
FP_TOL = 1e-12


def say(msg):
    print("[nnj %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    S5R.write_json_atomic(p, obj)


def tag(x):
    return ("%.4g" % float(x)).replace(".", "p").replace("-", "m").replace("+", "")


def status(out, stage, ok, info=None):
    d = os.path.join(out, "status")
    os.makedirs(d, exist_ok=True)
    for s_ in ("ok", "failed"):
        p = os.path.join(d, "%s.%s.json" % (stage, s_))
        if os.path.exists(p):
            os.remove(p)
    wjson(os.path.join(d, "%s.%s.json" % (stage, "ok" if ok else "failed")),
          dict(info or {}, stage=stage, time=time.strftime("%Y-%m-%d %H:%M:%S"), job=os.environ.get("SLURM_JOB_ID")))


_CASE = {}


def case_of(name, cend=None):
    if name not in _CASE:
        if _CASE:
            raise RuntimeError("one case per process: have %s, asked %s" % (list(_CASE), name))
        case = S5R.Case(name)
        if cend:
            case.spec = dict(case.spec, cend=float(cend))
        _CASE[name] = case
    return _CASE[name]


def fields_of(case):
    from ml3d.fields3d import Fields
    if not hasattr(case, "_fields"):
        case._fields = Fields.from_context(case.cx, case.prob.w)
    return case._fields


def scheme(case, **kw):
    from integrators.scheme import rhem3 as R3
    o = dict(R3.RULES_G7)
    o["warm_start"] = "on"
    o.update(kw.pop("opts", {}))
    return R3.RHEM3(case.prob, fields=fields_of(case), **kw, **o)


def np_(a):
    import numpy as np
    return np.asarray(a)


def acfl(case, u, dt):
    return float(case.smax(u)) * float(dt) / min(case.dx)


def xnum(case, u, dt):
    """diffusion number h max kappa sum_d 4/dx_d^2 (uncounted, record only)"""
    import jax.numpy as jnp
    from ml3d.features3d import sigma_sum
    return float(dt) * float(jnp.max(fields_of(case).kappa(u))) * sigma_sum(case.dx)


# ------------------------------------------------------------------------------------------------ data
def data_rungs(case):
    """integer M per data rung (dt = M h_RK3); the target CFL list, the hot bump's 50-multiples, the heaters' list"""
    name = case.name
    if name == "HOT_64":
        return [(m, None) for m in HOT_M]
    if name in HEATER_M:
        return [(m, None) for m in HEATER_M[name]]
    smax = float(case.smax(case.u0))
    out, seen = [], set()
    for c in DATA_CFL:
        m = max(1, int(round(c * min(case.dx) / (smax * case.h))))
        if m not in seen:
            seen.add(m)
            out.append((m, c))
    return out


def ref_ok(case, c):
    if not hasattr(case, "R31"):                             # laptop 16^3 wiring: the in-process RK3 reference
        return int(c) in getattr(case, "refs", {})
    try:
        return case.R31.ref_path(case.name, int(c)) is not None and os.path.exists(case.R31.ref_path(case.name, int(c)))
    except Exception:                                        # noqa: BLE001
        return False


def anchors(case, M, K):
    """K anchors c0 (u_{n-2} at c0, u_{n-1} at c0 + M, u_n at c0 + 2M), all three reference files present, spread evenly"""
    cmax = REF_MAX[case.name]
    step = 50 if case.name == "HOT_64" else 1
    cands = [c for c in range(0, cmax - 2 * M + 1, step) if ref_ok(case, c) and ref_ok(case, c + M) and ref_ok(case, c + 2 * M)]
    if not cands:
        return []
    if len(cands) <= K:
        return cands
    idx = [int(round(i * (len(cands) - 1) / (K - 1))) for i in range(K)] if K > 1 else [len(cands) // 2]
    return sorted(set(cands[i] for i in idx))


def history(case, sch, c0, M):
    import jax.numpy as jnp
    uq, um, un = (jnp.asarray(case.ref_state(c)) for c in (c0, c0 + M, c0 + 2 * M))
    h = M * case.h
    tq, tm, tn = (case.t0 + c * case.h for c in (c0, c0 + M, c0 + 2 * M))
    fq, fm, fn = sch.f(uq, tq), sch.f(um, tm), sch.f(un, tn)
    Jfn = sch.jvp(un, fn, tn) + sch.ft(un, tn)
    return {"u": un, "um": um, "uq": uq, "f": fn, "fm": fm, "fq": fq, "Jf": Jfn, "t": tn}, h


def lowpass(e, frac=0.125):
    import jax.numpy as jnp
    N = e.shape[-1]
    k = jnp.fft.fftfreq(N) * N
    kz = jnp.fft.rfftfreq(N) * N
    KX, KY, KZ = jnp.meshgrid(k, k, kz, indexing="ij")
    m = (jnp.sqrt(KX ** 2 + KY ** 2 + KZ ** 2) < frac * N).astype(e.dtype)
    F = jnp.fft.rfftn(e, axes=(1, 2, 3))
    return jnp.fft.irfftn(F * m, s=e.shape[1:], axes=(1, 2, 3))


def random_like(e, w, seed):
    """a random smooth field (1/(1+|k|) spectrum) with the per-field weighted norm of e"""
    import numpy as np
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    N = e.shape[-1]
    k = np.fft.fftfreq(N) * N
    kz = np.fft.rfftfreq(N) * N
    KX, KY, KZ = np.meshgrid(k, k, kz, indexing="ij")
    filt = 1.0 / (1.0 + np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2))
    out = []
    en = np.asarray(e)
    for f in range(e.shape[0]):
        z = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((N, N, N))) * filt, s=(N, N, N))
        tgt = float(np.sqrt(np.sum(en[f] ** 2)))
        nz = float(np.sqrt(np.sum(z ** 2)))
        out.append(z * (tgt / nz if nz > 0 else 0.0))
    return jnp.asarray(np.stack(out))


def save_npz(path, **arrs):
    import numpy as np
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def write_nn2_record(path, sch, case, S, h, u, d, d_prev, q_in, ustar, xN, meta, keep_u):
    import numpy as np
    from ml3d import nn12
    fl = fields_of(case)
    x, craw, s = nn12.nn2_raw(d, d_prev, u, S["u"], fl.kappa(u), fl.g, h, case.dx, q_in)
    cstar = ustar - u - d
    w = case.prob.w
    ws, g, Ee, Ec = nn12.shell_weights(u - ustar, cstar, w)
    arr = dict(x=np.asarray(x, np.float32), craw=np.asarray(craw, np.float64), s=np.asarray(s, np.float64),
               q=np.float64(min(1.0, max(float(q_in), 1e-3))), y_exact=np.asarray(nn12.nn2_target(cstar, s), np.float32),
               ws=ws, den_exact=np.float64(np.sum(ws * Ec)), w=np.asarray(w, np.float64).reshape(5, 1, 1, 1))
    if xN is not None:
        cN = xN - d
        EN = np.asarray(nn12.shell_energy(np.asarray(cN), np.asarray(w), np))
        arr.update(y_newton=np.asarray(nn12.nn2_target(cN, s), np.float32), den_newton=np.float64(np.sum(ws * EN)))
        meta["newton_vs_exact"] = float(case.prob.norm(cN - cstar)) / max(float(case.prob.norm(cstar)), 1e-300)
    if keep_u:
        arr.update(u=np.asarray(u, np.float64))
    meta.update(e=float(case.prob.norm(u - ustar)), d_norm=float(case.prob.norm(d)), c_norm=float(case.prob.norm(cstar)),
                q_unc=float(q_in), g_s=[float(v) for v in g],
                picard_next_ratio=float(case.prob.norm(cstar)) / max(float(case.prob.norm(u - ustar)), 1e-300))
    arr["meta"] = np.array(json.dumps(meta))
    save_npz(path, **arr)
    return meta


def stage_data(a):
    import numpy as np
    import jax.numpy as jnp
    from ml3d import nn12
    case = case_of(a.case)
    split = SPLIT[a.case]
    sch = scheme(case)
    fl = fields_of(case)
    pool = a.pool
    rows_p = os.path.join(a.out, "json", "data", "steps_%s.jsonl" % a.case)
    os.makedirs(os.path.dirname(rows_p), exist_ok=True)
    done = set()
    if os.path.exists(rows_p):
        for ln in open(rows_p):
            try:
                r = json.loads(ln)
                done.add((r["M"], r["c0"]))
            except Exception:                                # noqa: BLE001
                pass
    n_ok = n_fail = 0
    rng = np.random.default_rng(abs(hash(a.case)) % (2 ** 31))
    kinds = ("scale", "lowpass", "highpass", "random")
    t_stage = time.time()
    rungs = data_rungs(case)
    say("data %s (%s): rungs M = %s (dt = %s)" % (a.case, split, [m for m, _ in rungs], ["%.4g" % (m * case.h) for m, _ in rungs]))
    plan = []
    for M, cfl_t in rungs:
        A = anchors(case, M, ANCHORS[split])
        say("  dt %.4g (M %d, target CFL %s): %d anchors %s" % (M * case.h, M, cfl_t, len(A), A))
        plan.append((M, cfl_t, A))
    order = []                                               # anchor-major: every rung gets its first anchors first,
    for i in range(max([len(A) for _, _, A in plan] or [0])):  # so a time limit cuts anchors, never whole rungs
        for M, cfl_t, A in plan:
            if i < len(A):
                order.append((M, cfl_t, i, A[i]))
    if True:
        for M, cfl_t, si, c0 in order:
            if (M, c0) in done:
                continue
            if a.time_limit and time.time() - t_stage > a.time_limit:
                say("time limit reached: stopping the data stage of %s (resumable)" % a.case)
                return 3
            t1 = time.time()
            row = {"case": a.case, "split": split, "M": M, "c0": c0, "dt": M * case.h, "target_cfl": cfl_t}
            try:
                S, h = history(case, sch, c0, M)
                uR, uQ = sch.rational_predictor(S, h)
                ustar, info = sch.fixed_point(S, h, uR, tol=FP_TOL)
                hist = info["hist"]
                q1 = (hist[1][1] / hist[0][1]) if len(hist) > 1 and hist[0][0] == "picard" and hist[1][0] == "picard" \
                    and hist[0][1] > 0 else 1.0
                row.update(acoustic_cfl=acfl(case, S["u"], h), diffusion_number=xnum(case, S["u"], h),
                           fp_converged=info["converged"], fp_res=info["res"], fp_its=info["its"],
                           fp_newton=info["n_newton"], fp_reason=info.get("reason"), q_picard_1=float(q1),
                           eR=float(case.prob.norm(uR - ustar)), eQ=float(case.prob.norm(uQ - ustar)),
                           ustar_norm=float(case.prob.norm(ustar)), d0_R=hist[0][1] * (1.0 + float(case.prob.norm(uR))),
                           fp_hist=[list(hh) for hh in hist][:80])
                if not info["converged"] or not bool(jnp.all(jnp.isfinite(ustar))):
                    row["status"] = "skipped: fixed point not converged (%s)" % info.get("reason")
                    n_fail += 1
                else:
                    sub = os.path.join(pool, "nn1", split, a.case, "dt%s" % tag(h))
                    x, craw, s = nn12.nn1_raw(uR, uQ, S["uq"], S["um"], S["u"], S["fq"], S["fm"], S["f"], h,
                                              fl.kappa(S["u"]), fl.speed(S["u"]), case.dx, case.prob.w, min(1.0, q1))
                    m1 = dict(case=a.case, split=split, M=M, c0=c0, dt=h, h=h, cfl=row["acoustic_cfl"],
                              x_max=row["diffusion_number"], eR=row["eR"], eQ=row["eQ"], fp_res=info["res"])
                    arr = dict(x=np.asarray(x, np.float32), craw=np.asarray(craw, np.float64), s=np.asarray(s),
                               y=np.asarray(nn12.nn1_target(ustar, uR, s), np.float64),
                               w=np.asarray(case.prob.w, np.float64).reshape(5, 1, 1, 1), meta=np.array(json.dumps(m1)))
                    save_npz(os.path.join(sub, "s_%06d.npz" % c0), **arr)
                    # NN2 records: chain A from the predictor error (3 points), chain B from the library (2 points)
                    eP = uR - ustar
                    kind_b = kinds[si % len(kinds)]
                    if kind_b == "scale":
                        eB = float(10 ** rng.uniform(-0.7, 0.5)) * eP
                    elif kind_b == "lowpass":
                        eB = lowpass(eP)
                    elif kind_b == "highpass":
                        eB = eP - lowpass(eP)
                    else:
                        eB = random_like(eP, case.prob.w, int(rng.integers(1 << 30)))
                    nrec, nnewt = 0, 0
                    sub2 = os.path.join(pool, "nn2", split, a.case, "dt%s" % tag(h))
                    for ci, (kind, e0, L) in enumerate((("pred", eP, 3), (kind_b, eB, 2))):
                        e = e0
                        u = ustar + e
                        for _ in range(6):                       # an admissible start (halve the error if needed)
                            if case.prob.admissible(u):
                                break
                            e = 0.5 * e
                            u = ustar + e
                        d_prev, D_prev = None, None
                        for j in range(L):
                            d, fu, dd = sch.phi_increment(S, h, u)
                            if j == 0:
                                q_in = min(1.0, q1)
                            else:
                                q_in = float(case.prob.norm(d - d_prev + D_prev)) / max(float(case.prob.norm(D_prev)), 1e-300)
                            xN = None
                            if nnewt < NEWTON_PER_STEP and ci == 0:
                                xN, _, gi = sch.newton_increment(S, h, u)
                                nnewt += 1
                            cstar = ustar - u - d
                            rho = float(rng.uniform(0.0, 1.25))
                            meta = dict(case=a.case, split=split, M=M, c0=c0, dt=h, kind=kind, chain=ci, j=j, rho_next=rho,
                                        cfl=row["acoustic_cfl"], x_max=row["diffusion_number"])
                            if xN is not None:
                                meta["newton_gmres"] = {k_: gi.get(k_) for k_ in ("its", "rel", "status")}
                            write_nn2_record(os.path.join(sub2, "r_%06d_%d_%d.npz" % (c0, ci, j)), sch, case, S, h, u, d,
                                             d_prev, q_in, ustar, xN, meta, keep_u=(split != "train"))
                            nrec += 1
                            D = d + rho * cstar
                            d_prev, D_prev = d, D
                            u = u + D
                            if not case.prob.admissible(u):
                                break
                    row.update(status="ok", nn2_records=nrec, newton_targets=nnewt)
                    n_ok += 1
            except Exception as ex:                          # noqa: BLE001
                row.update(status="error:%s" % type(ex).__name__, error=str(ex)[:600], traceback=traceback.format_exc()[-2500:])
                n_fail += 1
            case.prob.take()
            row["wall_s"] = time.time() - t1
            with open(rows_p, "a") as fh:
                fh.write(json.dumps(S5R.jsonable(row)) + "\n")
            say("  %s dt %.4g c0 %d: %s  CFL %.3g  fixed point res %.2g its %s (Newton %s)  |uR-u*| %.3g  %.1f s" % (
                a.case, M * case.h, c0, row.get("status"), row.get("acoustic_cfl", float("nan")), row.get("fp_res", float("nan")),
                row.get("fp_its"), row.get("fp_newton"), row.get("eR", float("nan")), row["wall_s"]))
    say("data %s: %d ok, %d failed/skipped" % (a.case, n_ok, n_fail))
    return 0 if n_ok > 0 else 1


# ------------------------------------------------------------------------------------------------ nets
def load_nets(models, names):
    from ml3d import models3d as M3D
    out = {}
    for n in names:
        if n and n not in out:
            d = os.path.join(models, n)
            if os.path.exists(os.path.join(d, "manifest.json")) and M3D.load_manifest(d).get("complete"):
                out[n] = M3D.load_net(d)
    return out


def arm_ready(arm, nets):
    p, c = ARM_NETS[arm]
    return (p is None or p in nets) and (c is None or c in nets)


# ------------------------------------------------------------------------------------------------ one scheme run
_DIAG = {}


def compact_step(r):
    """the per-step record kept in the cell JSON (floats only)"""
    g = r.get("g7") or {}
    atts = []
    for at in g.get("attempts") or []:
        atts.append({"attempt": at.get("attempt"), "reason": at.get("reason"), "e_prev": at.get("e_prev"),
                     "thr": at.get("thr"), "passes": at.get("passes")})
    return {"t": r.get("t"), "dt": r.get("dt"), "kind": r.get("kind"), "npass": r.get("npass"), "stop": r.get("stop"),
            "substep_fallback": r.get("substep_fallback"), "fallback_reason": r.get("fallback_reason"),
            "attempt_reason": r.get("attempt_reason"), "attempt_rates": r.get("attempt_rates"),
            "e_est": r.get("e_est"), "e_prev_used": r.get("e_prev_used"), "predictor": r.get("predictor"),
            "retry": g.get("retry"), "start_kind": g.get("start_kind"), "attempts": atts, "wall_s": r.get("wall_s"),
            "n_retry": r.get("n_retry"), "n_predfb": r.get("n_predfb")}


def run_arm(case, M, arm, nets, obs=None):
    from integrators.scheme import march3 as M3
    p_, c_ = ARM_NETS[arm]
    kw, opts = {}, {}
    if p_:
        kw["pred_net"] = nets[p_]
        opts["pred"] = "nn1"
    if c_:
        kw["pass_net"] = nets[c_]
    sch = scheme(case, opts=opts, **kw)
    prob = case.prob
    nint, dt, Meff = S5R.rung(case, M, 3)
    t_end = case.t0 + nint * dt
    steps, starts, solves = [], [], []
    cold = obs is not None

    def on_step(S, rec, u_prev):
        sv = prob.take()
        rec["_solves"] = {"n": len(sv), "its": sum(int(x.get("vcycles") or 0) for x in sv),
                          "rel_max": max([float(x["rel_true"]) for x in sv if x.get("rel_true") is not None] or [0.0])}
        if cold:
            rec["_acfl"] = acfl(case, S["u"], dt)
            rec["_xnum"] = xnum(case, S["u"], dt)
            obs(S["t"], S["u"])
        steps.append(rec)

    def on_start(S, recs):
        prob.take()
        starts.append(S5R._start_summary(recs))
        if obs is not None:
            obs(S["t"], S["u"])

    t1 = time.perf_counter()
    res = M3.march(sch, case.u0, case.t0, dt, t_end, start="ramp1d", on_step=on_step, on_start=on_start,
                   on_fail=lambda ex, info: prob.take())
    S5R._block(res["u"])
    wall = time.perf_counter() - t1
    three = [r for r in steps if str(r.get("kind", "")).startswith("three_step")]
    cs = [compact_step(r) for r in three]
    for c, r in zip(cs, three):
        c["solves"] = r.get("_solves")
        c["acoustic_cfl"] = r.get("_acfl")
        c["diffusion_number"] = r.get("_xnum")
    nsub = int(sch.cnt.d.get("n_subfb", 0))
    out = {"status": res["status"], "halvings": len(res["halvings"]), "t_end": res["t"], "dt_final": res["dt_final"],
           "n_three_step": len(three), "starts": starts, "passes_per_step": [r.get("npass") for r in three],
           "stops": [r.get("stop") for r in three], "e_est": [r.get("e_est") for r in three],
           "counters": dict(sch.cnt.d), "ledger": sch.led.totals_by_key(), "ledger_by_comp": sch.led.totals_by_comp(),
           "nsubfb": nsub, "nsteps": len(steps), "rejected_regime": S5R.rejected_regime(nsub, len(steps)),
           "fail_reason": res.get("fail_reason"), "arm": arm, "nets": {"pred": p_, "pass": c_},
           "scheme_options": {k: (v if not callable(v) else "callable") for k, v in sorted(sch.o.items())},
           "steps_log": cs}
    if cold:
        _DIAG[(arm, case.name, float(M))] = cs
    return res["u"], res["t"], wall, out


# ------------------------------------------------------------------------------------------------ in-loop records
def stage_inloop(a):
    import numpy as np
    case = case_of(a.case)
    nets = load_nets(a.models, ["nn2_offline_exact"])
    if "nn2_offline_exact" not in nets:
        say("inloop %s: no offline NN2 net: nothing to do" % a.case)
        return 1
    rows_p = os.path.join(a.out, "json", "inloop", "inloop_%s.jsonl" % a.case)
    os.makedirs(os.path.dirname(rows_p), exist_ok=True)
    smax = float(case.smax(case.u0))
    Ms = sorted(set(max(1, int(round(c * min(case.dx) / (smax * case.h)))) for c in INLOOP_CFL)) \
        if a.case != "HOT_64" else [100, 400]
    t_stage = time.time()
    nrec_tot = 0
    for M in Ms:
        dt = M * case.h
        mark = os.path.join(a.pool, "nn2", "inloop", a.case, "dt%s" % tag(dt), "DONE")
        if os.path.exists(mark):
            continue
        if a.time_limit and time.time() - t_stage > a.time_limit:
            return 3
        cnt = {"n": 0, "steps": 0}

        def cb(ctx):
            sch_, S, h = ctx["scheme"], ctx["S"], ctx["h"]
            us, info = sch_.fixed_point(S, h, ctx["u"], tol=FP_TOL)
            cnt["steps"] += 1
            if not info["converged"]:
                return
            vecs = ctx["vecs"]
            pick = vecs if len(vecs) <= 4 else [vecs[int(round(i * (len(vecs) - 1) / 3))] for i in range(4)]
            for v in pick:
                meta = dict(case=a.case, split="inloop", M=M, dt=h, kind="inloop", k=v["k"], net=v["net"],
                            t=float(S["t"]), fp_res=info["res"])
                write_nn2_record(os.path.join(a.pool, "nn2", "inloop", a.case, "dt%s" % tag(h),
                                              "r_%08.4f_%02d.npz" % (float(S["t"]), v["k"])),
                                 sch_, case, S, h, v["u"], v["d"], v["d_prev"], v["q"] if v["k"] > 0 else max(min(1.0, v["q"]), 1e-3),
                                 us, None, meta, keep_u=False)
                cnt["n"] += 1

        from integrators.scheme import march3 as M3
        sch = scheme(case, pass_net=nets["nn2_offline_exact"], opts={"inloop_record": cb})
        t1 = time.time()
        try:
            res = M3.march(sch, case.u0, case.t0, dt, case.t0 + (3 + INLOOP_STEPS) * dt, start="ramp1d",
                           on_step=lambda S, r, u: case.prob.take(), on_start=lambda S, r: case.prob.take(),
                           on_fail=lambda ex, info: case.prob.take())
            st_ = res["status"]
        except Exception as ex:                              # noqa: BLE001
            st_ = "error:%s: %s" % (type(ex).__name__, str(ex)[:300])
        row = {"case": a.case, "M": M, "dt": dt, "status": st_, "records": cnt["n"], "steps_recorded": cnt["steps"],
               "counters": dict(sch.cnt.d), "wall_s": time.time() - t1}
        with open(rows_p, "a") as fh:
            fh.write(json.dumps(S5R.jsonable(row)) + "\n")
        os.makedirs(os.path.dirname(mark), exist_ok=True)
        open(mark, "w").write(json.dumps(row, default=str))
        nrec_tot += cnt["n"]
        say("inloop %s dt %.4g: %s, %d records from %d steps, %.0f s" % (a.case, dt, st_, cnt["n"], cnt["steps"], row["wall_s"]))
    return 0


# ------------------------------------------------------------------------------------------------ prices
def _time_call(fn, rounds=3, n=11):
    import jax
    jax.block_until_ready(fn())
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            t1 = time.perf_counter()
            jax.block_until_ready(fn())
            ts.append(time.perf_counter() - t1)
        ts.sort()
        meds.append(ts[len(ts) // 2])
    meds_s = sorted(meds)
    return meds_s[len(meds_s) // 2], meds


def price_table_src(case):
    import jax
    from integrators.tools import ledger3d as LG
    gpu = "gpu:" + str(jax.devices()[0].device_kind)
    src = LG.price_table_path(os.environ.get("NNJ_PRICES_SRC") or os.path.join(S5, "prices", "step_profile_20261022"),
                              case.name, 64, gpu)
    dst = os.path.join(a_out_global[0], "prices", case.name, os.path.basename(src))
    return src, dst, gpu


a_out_global = [None]


def stage_prices(a):
    import csv
    import shutil
    import jax.numpy as jnp
    from ml3d import nn12
    a_out_global[0] = a.out
    case = case_of(a.case)
    src, dst, gpu = price_table_src(case)
    if not os.path.exists(src):
        say("prices %s: no price table for this GPU (%s): costs will be wall only" % (a.case, src))
        return 1
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    nets = load_nets(a.models, ["nn1", "nn2_inloop", "nn2_offline_exact", "nn2_offline_newton"])
    sch = scheme(case)
    fl = fields_of(case)
    u = case.u0
    h = 10 * case.h
    f = sch.f(u, case.t0)
    S = {"u": u, "um": u - h * f, "uq": u - 2 * h * f, "f": f, "fm": f, "fq": f, "Jf": sch.jvp(u, f, case.t0), "t": case.t0}
    uR, uQ = sch.rational_predictor(S, h)
    d, _, _ = sch.phi_increment(S, h, uR)
    kap, spd = fl.kappa(u), fl.speed(u)
    rows = []
    axpy = None
    for r in csv.DictReader(open(dst)):
        if r["key"].startswith("axpy[n="):
            axpy = float(r["median_s"]) / float(r["key"].split("=")[1].rstrip("]"))
    x1 = nn12.nn1_channels(uR, uQ, S["uq"], S["um"], u, S["fq"], S["fm"], f, h, kap, spd, case.dx, case.prob.w)
    x2 = nn12.nn2_channels(d, d, uR, u, kap, fl.g, h, case.dx, 0.5)
    feats = {"feat[nn1_channels]": lambda: nn12.nn1_channels(uR, uQ, S["uq"], S["um"], u, S["fq"], S["fm"], f, h, kap, spd,
                                                             case.dx, case.prob.w)[0],
             "feat[nn2_channels]": lambda: nn12.nn2_channels(d, d, uR, u, kap, fl.g, h, case.dx, 0.5)[0]}
    for k, fn in feats.items():
        med, meds = _time_call(fn)
        rows.append({"key": k, "median_s": med, "round_medians_s": ";".join("%.6g" % m for m in meds), "note": "feature build (EXCLUDED from the cost, reported apart)"})
    arith = {}
    for name, net in nets.items():
        x, c, _ = x1 if name == "nn1" else x2
        med, meds = _time_call(lambda: net.infer(x, c))
        ap = nn12.arith_price(net.meta, int(u[0].size), axpy) if axpy else None
        arith[name] = {"measured_s": med, "arith_s": ap, "macs_per_point": net.meta.get("macs_per_point"), "b_axpy": axpy}
        rows.append({"key": "nn[%s]" % name, "median_s": med, "round_medians_s": ";".join("%.6g" % m for m in meds),
                     "note": "measured GPU forward; 1-D arithmetic price %s s" % ap})
    have = {r["key"] for r in csv.DictReader(open(dst))}
    with open(dst, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["key", "median_s", "round_medians_s", "n_timings", "gpu", "case", "N", "dt", "detail", "note"])
        for r in rows:
            if r["key"] not in have:
                wr.writerow(dict(r, n_timings=33, gpu=gpu, case=case.name, N=64, dt="", detail="appended by nnj prices (%s)" % CAMPAIGN))
    wjson(os.path.join(a.out, "json", "prices", "net_prices_%s.json" % a.case), {"rows": rows, "arith": arith, "table": dst})
    say("prices %s: %s" % (a.case, json.dumps(arith, default=str)))
    return 0


def price_cell(row, case_name, out):
    """Cmeas with the feature builds (feat[...], kappa, speed) EXCLUDED and reported apart; the nets at their measured GPU
    price; C_arith = the same with the nets at the 1-D arithmetic price"""
    import csv
    from integrators.tools import ledger3d as LG
    tabs = glob.glob(os.path.join(out, "prices", case_name, "*.csv"))
    if not tabs or not row.get("ledger"):
        return {"cost_status": "no price table / no ledger"}
    pr = LG.load_prices(tabs[0])
    led = dict(row["ledger"])
    excl = {k: n for k, n in led.items() if k.startswith("feat[") or k in ("kappa", "speed")}
    main = {k: n for k, n in led.items() if k not in excl}
    try:
        c = LG.price_run(main, pr)
        ce = LG.price_run(excl, dict(pr, f=pr["f"])) if excl else {"Cmeas": 0.0, "T_model": 0.0}
    except ValueError as ex:
        return {"cost_status": "refused: %s" % ex}
    out_ = {"Cmeas": c["Cmeas"], "T_model_s": c["T_model"], "C_features_excluded": ce["Cmeas"],
            "T_features_excluded_s": ce["T_model"], "cost_status": "ok", "price_table": tabs[0]}
    pj = os.path.join(out, "json", "prices", "net_prices_%s.json" % case_name)
    arith = json.load(open(pj))["arith"] if os.path.exists(pj) else {}
    dT = 0.0
    for k, n in main.items():
        if k.startswith("nn["):
            nm = k[3:-1]
            if nm in arith and arith[nm].get("arith_s") is not None:
                dT += n * (arith[nm]["arith_s"] - pr[k])
    out_["C_arith"] = (c["T_model"] + dT) / pr["f"]
    out_["C_nets_measured"] = sum(n * pr[k] for k, n in main.items() if k.startswith("nn[")) / pr["f"]
    return out_


# ------------------------------------------------------------------------------------------------ evaluation
def stage_eval(a):
    case = case_of(a.case, EVAL_CEND.get(a.case))
    cend = int(round(float(case.spec["cend"])))
    if case.ref_state(cend) is None:
        raise RuntimeError("no reference at T = t0 + %d h_RK3 for %s" % (cend, a.case))
    err_all = case.err
    case.err = lambda c, u: err_all(c, u) if int(round(c)) == cend else None
    nets = load_nets(a.models, ["nn1", "nn2_inloop", "nn2_offline_exact", "nn2_offline_newton"])
    say("eval %s: nets available %s" % (a.case, sorted(nets)))
    a_out_global[0] = a.out
    arms = [x for x in (a.arms.split(",") if a.arms else ARMS)]
    plan = []                                                # comparators first (cheap), then arm by arm, rung by rung
    if not a.arms or "rk3" in arms:
        plan += [("rk3", float(m)) for m in RK3_M[a.case]]
    if not a.arms or "ark3" in arms:
        plan += [("ark3", float(m)) for m in ARK3_M[a.case]]
    for arm in arms:
        if arm in ("rk3", "ark3"):
            continue
        for M in (a.Ms.split(",") if a.Ms else EVAL_M[a.case]):
            plan.append((arm, float(M)))
    t_stage = time.time()
    rc = 0
    for arm, M in plan:
        final = os.path.join(a.out, "json", "cells", arm, "%s_M%s.json" % (a.case, tag(M)))
        if os.path.exists(final):
            continue
        if arm not in ("rk3", "ark3") and not arm_ready(arm, nets):
            wjson(final.replace(".json", ".skipped.json"), {"arm": arm, "case": a.case, "M": M,
                                                              "status": "skipped: its net(s) were not trained"})
            continue
        if a.time_limit and time.time() - t_stage > a.time_limit:
            say("eval %s: time limit reached (resumable)" % a.case)
            return 3
        try:
            if arm in ("rk3", "ark3"):
                sname = arm
            else:
                sname = "rhem3_nnj_" + arm
                S5R.RUNNERS[sname] = (lambda arm_: (lambda c_, M_, obs=None: run_arm(c_, M_, arm_, nets, obs=obs)))(arm)
            row = S5R.cell(case, sname, M, int(a.repeats))
            if arm not in ("rk3", "ark3"):
                cold = _DIAG.pop((arm, case.name, float(M)), None)
                if cold and row.get("steps_log"):
                    for c_, k_ in zip(row["steps_log"], cold):
                        c_["acoustic_cfl"], c_["diffusion_number"] = k_.get("acoustic_cfl"), k_.get("diffusion_number")
            row.update(price_cell(row, a.case, a.out))
            row["wall_per_h_unit_s"] = row["wall_s"] / float(case.spec["cend"]) if row.get("wall_s") else None
        except Exception as ex:                              # noqa: BLE001
            row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:2000], "traceback": traceback.format_exc()[-5000:]}
            rc = 1
        row.update(case=a.case, arm=arm, arm_words=ARM_WORDS[arm], M=M, campaign=CAMPAIGN,
                   job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
                   solve_tol=os.environ.get("S5_SOLVE_TOL", "1e-10"))
        bad = str(row.get("status", "")).startswith("error")
        wjson(final.replace(".json", ".error.json") if bad else final, row)
        say("eval %s %s dt %.4g: %s  error at T %s  Cmeas %s  wall %s s  passes/step %s  sub-step fallbacks %s" % (
            a.case, arm, M * case.h, row.get("status"), row.get("err_T"), row.get("Cmeas"), row.get("wall_s"),
            _mean(row.get("passes_per_step")), row.get("nsubfb")))
    return rc


def _mean(v):
    v = [float(x) for x in (v or []) if x is not None]
    return round(sum(v) / len(v), 2) if v else None


# ------------------------------------------------------------------------------------------------ a-priori (one Phi each)
def stage_apriori(a):
    """val / test samples of this case: NN1 first-pass ratio |d_0(u^0)|_w / |d_0(u_R)|_w; NN2 post-pass residual ratio
    |d(u_k + D_k)|_w / |d(u_k + d_k)|_w (the Krylov-guess failure metric).  One extra Phi per sample."""
    import numpy as np
    import jax.numpy as jnp
    from ml3d import nn12
    case = case_of(a.case)
    split = SPLIT[a.case]
    if split == "train":
        return 0
    sch = scheme(case)
    fl = fields_of(case)
    nets = load_nets(a.models, ["nn1", "nn2_inloop", "nn2_offline_exact", "nn2_offline_newton"])
    rows = []
    for p in sorted(glob.glob(os.path.join(a.pool, "nn1", split, a.case, "*", "s_*.npz")))[: a.limit]:
        z = np.load(p)
        m = json.loads(str(z["meta"]))
        if "nn1" not in nets:
            break
        S, h = history(case, sch, m["c0"], m["M"])
        uR, uQ = sch.rational_predictor(S, h)
        net = nets["nn1"]
        x, c, s = nn12.nn1_channels(uR, uQ, S["uq"], S["um"], S["u"], S["fq"], S["fm"], S["f"], h, fl.kappa(S["u"]),
                                    fl.speed(S["u"]), case.dx, case.prob.w, crate_p=float(z["craw"][3]),
                                    consts=net.meta.get("consts"))
        y = net.infer(x, c)
        u0 = uR + s[:, None, None, None] * y
        d0, _, _ = sch.phi_increment(S, h, u0)
        dR, _, _ = sch.phi_increment(S, h, uR)
        ustar = uR + s[:, None, None, None] * jnp.asarray(z["y"])
        rows.append({"net": "nn1", "case": a.case, "dt": h, "c0": m["c0"],
                     "rho": float(case.prob.norm(u0 - ustar)) / max(float(case.prob.norm(uR - ustar)), 1e-300),
                     "first_pass_ratio": float(case.prob.norm(d0)) / max(float(case.prob.norm(dR)), 1e-300)})
        case.prob.take()
    for name in ("nn2_inloop", "nn2_offline_exact", "nn2_offline_newton"):
        if name not in nets:
            continue
        net = nets[name]
        for p in sorted(glob.glob(os.path.join(a.pool, "nn2", split, a.case, "*", "r_*.npz")))[: a.limit]:
            z = np.load(p)
            if "u" not in z.files:
                continue
            m = json.loads(str(z["meta"]))
            if m.get("j", 0) > 0:
                continue                                     # pass-0-like records only (no d_prev needed)
            S, h = history(case, sch, m["c0"], m["M"])
            u = jnp.asarray(z["u"])
            d, _, _ = sch.phi_increment(S, h, u)
            x, c, s = nn12.nn2_channels(d, None, u, S["u"], fl.kappa(u), fl.g, h, case.dx, m["q_unc"], consts=net.meta.get("consts"))
            corr = s[:, None, None, None] * net.infer(x, c)
            dD, _, _ = sch.phi_increment(S, h, u + d + corr)
            dP, _, _ = sch.phi_increment(S, h, u + d)
            rows.append({"net": name, "case": a.case, "dt": h, "c0": m["c0"], "kind": m.get("kind"),
                         "post_pass_residual_ratio": float(case.prob.norm(dD)) / max(float(case.prob.norm(dP)), 1e-300),
                         "eps": float(case.prob.norm(corr - (jnp.asarray(z["y_exact"]) * s[:, None, None, None]))) /
                         max(float(case.prob.norm(jnp.asarray(z["y_exact"]) * s[:, None, None, None])), 1e-300)})
            case.prob.take()
    wjson(os.path.join(a.out, "json", "apriori_phi", "apriori_phi_%s.json" % a.case), {"rows": rows})
    say("apriori %s: %d rows" % (a.case, len(rows)))
    return 0


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("data", "inloop", "prices", "apriori", "eval"):
        c = sp.add_parser(name)
        c.add_argument("--out", required=True)
        c.add_argument("--pool", default=None)
        c.add_argument("--models", default=None)
        c.add_argument("--case", required=True, choices=sorted(SPLIT) + ["TGV16", "SLAB16"])
        c.add_argument("--time-limit", type=float, default=None)
        c.add_argument("--repeats", default=1)
        c.add_argument("--arms", default=None)
        c.add_argument("--Ms", default=None)
        c.add_argument("--limit", type=int, default=24)
    a = ap.parse_args()
    fn = {"data": stage_data, "inloop": stage_inloop, "prices": stage_prices, "apriori": stage_apriori,
          "eval": stage_eval}[a.cmd]
    try:
        rc = fn(a)
    except Exception as ex:                                  # noqa: BLE001
        traceback.print_exc()
        rc = 1
        status(a.out, "%s_%s" % (a.cmd, a.case), False, {"error": "%s: %s" % (type(ex).__name__, str(ex)[:1500])})
        sys.exit(rc)
    status(a.out, "%s_%s" % (a.cmd, a.case), rc == 0, {"rc": rc})
    sys.exit(rc)


if __name__ == "__main__":
    main()
