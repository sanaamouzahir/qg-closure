"""E31 lane K (spec/E31_spec.md v2, ORDERS.md v2): K-family references and comparators with WENO5-Z in f.

Cases (spec section 1): BLOBcm_64 = shocked cloud, largest-Mach state, 64^3, h_RK3 = 1.47e-4; B2_64 = blast 64^3,
h_RK3 = 4.33e-3; window K = 400 h_RK3 for both.

Reconstruction (spec section 1, Table 1 row 'reconstruction' K = WENO5-Z): the lane states' OWN setup is WENO5-Z
(JAX-Fluids WENO5Z, Borges 2008: alpha_k = d_k (1 + tau5/(beta_k + eps)), exponent 1, eps = spatial_stencil_eps = 1e-30
in float64).  E26/E30 replaced it in memory by UPWIND5 (linear weights) through e26_gpu._imports, which sets
e6_state.State = LinState for EVERY context of the process -- so the E30 K-family rows (REF/RK3/RK3H/SPL/SPLF of B2_64
and BLOBcm_64) are LINEAR-weight rows (recon flag UPWIND5 in every entry) and cannot be reused (ORDERS J2).
The WENO5-Z switch here = weno5z_switch(): after e26_gpu._imports, e6_state.State is restored to the stock class
(e26_gpu.ORIG['State']); the stock Ctx then asserts f(u0) = the stored lane f_C (rel <= 1e-12) and recon_info_wz()
asserts the live stencil class is WENO5Z with eps = 1e-30 and positivity limiters on.

Entries (one fresh python process per entry; skip-if-done; atomic JSON under results/K/entries):
  REF|<c>          RK3 at h/4 over the window; states saved at EVERY integer multiple of h_RK3 (c = 0..400) -> oracle
                   starts for every ladder M, t_s = 100 and t_s - M (ORDERS J2/J3)
  RK3|<c>|x<M>     RK3 at M h_RK3, M in {1, 1.25, 1.5, 2, 3}; n = floor(K/M) steps; unstable = non-finite or
                   err > 10 x |u_ref| (scheme norm of the reference state); x1 also saves its states at the error points
  RK3H|<c>         RK3 at h/2 to the window end (reference check); saves its states at the error points
  RK3E|<c>         RK3 at h/8 (blast both arms; cloud WENO5-Z arm per spec v2.3 4.6(c)): errors of h, h/2, h/4 vs h/8
  SPL|<c>|x<M>     corrected split (E23/E26 verbatim) at M h_RK3 on the case ladder
  SPLF|<c>         the split at its own largest stable step
  ONE|<c>|x<M>|rk3 one-step comparator from the reference state at t_s = t0 + 100 h_RK3: RK3, M substeps of h_RK3
  ONE|<c>|x<M>|spl                                                    : the split, ONE Strang step of M h_RK3
Imports jax only inside --entry (Slurm GPU jobs only, NEVER the ORCD login node).
    python k_comp.py --entries | --next | --remaining | --entry ID
"""
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E31)
E26C = os.path.join(EXP, "E26_linear_weights_fair", "code")
RES = os.environ.get("E31K_RES") or os.path.join(E31, "results", "K")
ENT = os.path.join(RES, "entries")
LOGS = os.path.join(E31, "logs")
POOL = "/orcd/pool/005/sanaamz/E31/K"
DETFLAG = "--xla_gpu_deterministic_ops=true"
# NO import-time side effects (incident 2026-10-13, lane DS: importing this module used to rebind e26_gpu.checkpoints,
# paths and log for every importer).  Lane K's own driver calls setup_driver(); importers of weno5z_switch() /
# recon_info_wz() get only those two functions' effects.
Z = sys.modules.get("e26_gpu")                       # read-only: the importer's e26_gpu if already loaded (the runner
F, X = (Z.F, Z.X) if Z is not None else (None, None)  # asserts KC.Z is its Z); nothing is rebound at import
K = 400
MAX_ATTEMPTS = 4
RK3_LADDER = [1, 1.25, 1.5, 2, 3]
CASES = {
    "BLOBcm_64": {"state": "BLOBcm", "grid": 64, "kind": "flow", "arm": "b", "fam": "BLOBcm",
                  "name": "shocked cloud 64^3 (Mach-2 shock, cold blobs; largest-Mach state)",
                  "t0": 0.15003715857914204, "h": 0.0001473334741341253, "ladder": [1, 2, 5, 10, 20, 50, 75, 100]},
    "B2_64": {"state": "B2", "grid": 64, "kind": "flow", "arm": "b", "fam": "B2", "name": "shocked blast 64^3",
              "t0": 0.5020680670647895, "h": 0.004333687743690049, "ladder": [1, 2, 5, 10, 20]},
}
# Amendment 1 (Sanaa 2026-10-12): every test ALSO with linear upwind-5 weights (E26 LinState) -> case keys <case>_lin
for _c in list(CASES):
    CASES[_c]["recon"], CASES[_c]["base"] = "WENO5Z", _c
    CASES[_c + "_lin"] = dict(CASES[_c], recon="UPWIND5", base=_c, name=CASES[_c]["name"] + " [linear upwind-5]")
    CASES[_c]["name"] += " [WENO5-Z]"
ORDER = ["BLOBcm_64", "B2_64", "BLOBcm_64_lin", "B2_64_lin"]
TS = 100                                            # t_s = t0 + 100 h_RK3 (one-step cells)


def mt(M):
    return ("%g" % M).replace(".", "p")


def mof(s):
    return float(s[1:].replace("p", "."))


def ref_points(case):
    return list(range(0, K + 1))                    # every integer multiple of h_RK3 (every ladder multiple included)


def err_points(case):
    """Error points of every comparator: multiples of 10, ladder M, T_M, t_s +- M, the window end."""
    L = CASES[case]["ladder"]
    C = set(range(10, K + 1, 10)) | set(L) | {(K // M) * M for M in L} | {TS + M for M in L} | {TS - M for M in L if M < TS}
    C |= {TS, K}
    return sorted(c for c in C if 0 < c <= K)


def Z_checkpoints(case):                            # the module function E26's run_split / run_splitfree read
    return err_points(case)




def rk3_rungs(c):
    """RK3 ladder + ONE bisection rung where the bracket ratio exceeds 1.25 (spec 1; same rule as lane DS)."""
    R = list(RK3_LADDER)
    st = {M: (load_row("RK3|%s|x%s" % (c, mt(M))) or {}).get("status") for M in R}
    for lo, hi, mid in ((1.5, 2, 1.75), (2, 3, 2.5)):
        if st[lo] == "ok" and st[hi] not in (None, "ok"):
            R.append(mid)
    return R


def case_entries(c, every=False):
    R = sorted(set(RK3_LADDER) | {1.75, 2.5}) if every else rk3_rungs(c)
    E = ["REF|%s" % c] + ["RK3|%s|x%s" % (c, mt(M)) for M in R] + ["RK3H|%s" % c]
    if CASES[c]["base"] == "B2_64" or c == "BLOBcm_64":   # blast both arms; cloud WENO5-Z arm: spec v2.3 4.6(c)
        E.append("RK3E|%s" % c)
    E += ["SPL|%s|x%s" % (c, mt(M)) for M in CASES[c]["ladder"]] + ["SPLF|%s" % c]
    E += ["ONE|%s|x%s|%s" % (c, mt(M), k) for M in CASES[c]["ladder"] for k in ("rk3", "spl")]
    return E


def entries():
    sel = [c for c in os.environ.get("E31K_CASES", "").split(":") if c]
    return [e for c in ORDER if (not sel or c in sel) for e in case_entries(c)]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_K.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


def setup_driver():
    """Lane K driver ONLY (k_comp.py --entries/--next/--remaining/--entry): bind e26_gpu to lane K's paths, cases,
    error points and log.  Never called on import."""
    global Z, F, X
    if getattr(Z, "_k_driver_bound", False):
        return Z
    os.environ["E26_RES"] = RES                     # e26_gpu module paths -> lane K (set before its import)
    if E26C not in sys.path:
        sys.path.insert(0, E26C)
    import e26_gpu as Zm
    Z, F, X = Zm, Zm.F, Zm.X
    for c, v in CASES.items():
        Z.CASES[c] = dict(v, K=K, lock=[], cbase=[10], ref="own", group="K")
    for k, v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
                 ("LOGS", LOGS), ("POOL", POOL), ("REFDIR", os.path.join(POOL, "ref")), ("CKPT", os.path.join(POOL, "ckpt"))):
        setattr(Z, k, v)
    Z.bind()
    Z.checkpoints = Z_checkpoints
    Z.log = F.log = log
    Z._k_driver_bound = True
    return Z


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def load_row(eid):
    try:
        return json.load(open(epath(eid)))["row"]
    except Exception:
        return None


def prereqs(eid):
    p = eid.split("|")
    if p[0] == "REF":
        return []
    pre = ["REF|%s" % p[1]]
    if p[0] == "RK3E":
        pre += ["RK3|%s|x1" % p[1], "RK3H|%s" % p[1]]
    return pre


def next_entry():
    """First unrecorded entry whose prerequisites are recorded; a case whose REF is not ok is skipped entirely (no
    not_run rows are burnt through), and so is a case with a recorded code error (error*/OOM)."""
    bad = set()
    for e in entries():
        c = e.split("|")[1]
        st = (load_row(e) or {}).get("status") if done(e) else None
        if st is not None and (str(st).startswith("error") or st == "OOM" or (e.startswith("REF|") and st != "ok")):
            bad.add(c)
    for e in entries():
        if e.split("|")[1] in bad:
            continue
        if done(e):
            continue
        if all(done(q) for q in prereqs(e)):
            return e
    return ""


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def write(eid, row):
    prov = {os.path.relpath(p, EXP): sha_file(p) for p in (os.path.abspath(__file__), os.path.join(E26C, "e26_gpu.py"))}
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME"),
           "gpu": GPU.get("kind"), "restart_count": os.environ.get("SLURM_RESTART_COUNT"), "finished_utc": _now(),
           "code_sha256": prov, "xla_flags": os.environ.get("XLA_FLAGS", "")}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


GPU = {}


# ================================================================================================ WENO5-Z switch
def weno5z_switch():
    """Call AFTER e26_gpu._imports(...): every context built afterwards uses the lane state's own setup (WENO5-Z)."""
    import e6_state as ST
    Zm = sys.modules.get("e26_gpu")
    assert Zm is not None and "State" in Zm.ORIG, "e26_gpu._imports must run first"
    ST.State = Zm.ORIG["State"]
    return ST.State


def recon_info_wz(cx):
    RC = cx.ops.RC
    from e2_wrapper import positivity_readback
    parsed = RC.im.numerical_setup.conservatives.convective_fluxes.godunov.reconstruction_stencil
    live = RC.ss.convective_flux_solver.reconstruction_stencil
    info = {"state_class": type(cx.S).__qualname__, "parsed_class": getattr(parsed, "__name__", str(parsed)),
            "live_class": type(live).__name__, "live_module": type(live).__module__,
            "live_dr": [float(x) for x in live._dr], "live_eps": float(live.eps),
            "lane_limiters": cx.S.lane_limiters, "positivity_readback": positivity_readback(RC),
            "f_vs_stored_f_C_lane": cx.unit.get("f_vs_stored_f_C_lane"), "jvp_rule": cx.ops.jvp_rule}
    assert info["state_class"] != "LinState", info
    assert info["live_class"] == "WENO5Z" and info["parsed_class"] == "WENO5Z", info
    assert info["live_module"].endswith("weno5_z"), info
    assert info["live_eps"] == 1e-30, info
    assert info["lane_limiters"] == "on" and info["positivity_readback"], info
    fr = float(info["f_vs_stored_f_C_lane"])
    assert fr == fr and fr <= 1e-12, ("f(u0) vs stored WENO5-Z lane f", fr)
    info["flag"] = {"class": "WENO5Z", "exponent": 1, "eps": info["live_eps"], "dr": info["live_dr"], "limiters": "on"}
    return info


def make_ctx(case):
    cs = CASES[case]
    cx = Z.WK.Ctx(cs["state"], cs["grid"])
    jnp = Z.jnp
    assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", case, cx.S.h_rk3, cs["h"])
    assert abs(cx.S.t - cs["t0"]) <= 1e-12 * max(1.0, abs(cs["t0"])), ("t0", case, cx.S.t, cs["t0"])
    assert cx.S.u.dtype == jnp.float64
    if cs["recon"] == "WENO5Z":
        cx.recon_info = recon_info_wz(cx)
    else:
        cx.recon_info = Z.recon_info(cx)            # E26: live UPWIND5 d = (0.1, 0.6, 0.3), setup WENO5-Z, limiters on
        cx.recon_info["flag"] = dict(cx.recon_info["flag"], exponent=None, eps=None)
    assert cx.recon_info["flag"]["class"] == cs["recon"], (case, cx.recon_info["flag"], cs["recon"])
    X.CX = cx
    return cx


def common(cx, case):
    out = Z.common(cx, case)
    out["case_def"] = dict(CASES[case], K=K)
    out["window"] = "%d h_RK3" % K
    return out


# ================================================================================================ helpers (jax)
def ref_file(case, c):
    return os.path.join(Z.REFDIR, case, "h4_%06d.npy" % c)


def load_ref(case, c, shape):
    return Z.load_ref(case, "h4", c, shape)


def save_state(d, name, u):
    np = Z.np
    os.makedirs(d, exist_ok=True)
    a = np.asarray(u)
    assert a.dtype == np.float64
    p = os.path.join(d, name)
    tmp = p + ".tmp.%d.npy" % os.getpid()
    np.save(tmp, a)
    os.replace(tmp, p)


def errs_vs_ref(u, uref):
    N = Z.S6.Norm(uref)
    return N(u - uref), N(uref)


def acoustic_cfl(cx, u, dt):
    """(c + |u|)_max dt / dx_min, |u| the speed (2-norm); also the split's convention c + max_i |u_i|."""
    jnp = Z.jnp
    g, R_ = cx.gas
    rho, vel, p, _ = Z.WK._prims(u, g, R_)
    c = jnp.sqrt(g * p / rho)
    dxm = min(cx.ops.sc.dx)
    a2 = float(jnp.max(c + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    a1 = float(jnp.max(c + jnp.max(jnp.abs(vel), axis=0)))
    return {"cfl_speed": a2 * dt / dxm, "cfl_split_convention": a1 * dt / dxm}


# ================================================================================================ entries (jax)
def run_ref(cx, case):
    """RK3 at h/4 from u0 to K h_RK3; states at every integer multiple of h_RK3 (c = 0 is u0 itself)."""
    eid = "REF|%s" % case
    S6, jnp, np = Z.S6, Z.jnp, Z.np
    h, u0 = cx.S.h_rk3, cx.S.u
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, h / 4.0)
    S6.sync(rk3(u0, h / 4.0))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h / 4.0))
    d = os.path.join(Z.REFDIR, case)
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, prev, rows, cum = jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], float(meta["cum"])
        log("%s resumed at c = %d" % (eid, prev))
    else:
        u, prev, rows, cum = u0, 0, [], 0.0
        save_state(d, "h4_%06d.npy" % 0, u0)
    for c in ref_points(case)[1:]:
        if c <= prev:
            continue
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"prev": prev, "rows": Z._py(rows), "cum": cum})
            return None
        t1 = time.perf_counter()
        for _ in range(4 * (c - prev)):
            u = rk3(u, h / 4.0)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        cum += w
        fin = F.finite(u)
        r = {"c": c, "wall_s": w, "finite": fin}
        if fin:
            save_state(d, "h4_%06d.npy" % c, u)
            if c % 10 == 0:
                r["phys"] = X.phys3(u)
                r["acoustic_cfl_at_h"] = acoustic_cfl(cx, u, h)
        rows.append(r)
        prev = c
        if not fin:
            return dict(common(cx, case), status="nonfinite", rows=rows, tag="h4")
        if c % 50 == 0:
            log("REF %s c %d wall_cum %.1f s" % (case, c, cum))
    man = {"h4_%06d" % c: sha_file(ref_file(case, c)) for c in (0, TS, K)}
    return dict(common(cx, case), status="ok", tag="h4", dt=h / 4.0, n_steps=4 * K, points=ref_points(case), rows=rows,
                wall_total_s=cum, f_calls_total=4 * K * per["fC"], f_calls_per_rk3_step_traced=per["fC"],
                f_calls_per_rk3_step_runtime=ver["fC"], ref_dir=d, sha256_sample=man,
                method="SSP-RK3 at h_RK3/4, counted WENO5-Z f (positivity limiters on); states at every integer c")


def run_rk3m(cx, case, M, save=False, eid=None):
    """RK3 at M h_RK3 (n = floor(K/M) steps) vs the h/4 reference at the error points it lands on."""
    S6, jnp = Z.S6, Z.jnp
    h, u0 = cx.S.h_rk3, cx.S.u
    dt = M * h
    n = int(math.floor(K / M + 1e-12))
    P = set(err_points(case))
    stops = {}
    for j in range(1, n + 1):
        c = j * M
        ci = int(round(c))
        if abs(c - ci) <= 1e-9 and ci in P:
            stops[j] = ci
    stops[n] = int(round(n * M)) if abs(n * M - round(n * M)) <= 1e-9 else None
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, dt)
    S6.sync(rk3(u0, dt))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, dt))
    sd = os.path.join(POOL, "states", eid.replace("|", "__")) if save else None
    u, prev, rows, cum, status, fail = u0, 0, [], 0.0, "ok", None
    for j in sorted(stops):
        t1 = time.perf_counter()
        for _ in range(j - prev):
            u = rk3(u, dt)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        cum += w
        fin = F.finite(u)
        c = stops[j]
        r = {"j": j, "t_over_h": j * M, "c": c, "wall_s": w, "wall_cum_s": cum, "f_calls_cum": j * per["fC"],
             "finite": fin}
        if fin and c is not None:
            e, nr = errs_vs_ref(u, load_ref(case, c, u.shape))
            r.update(err=e, ref_norm=nr, err_over_ref_norm=e / nr)
            if save:
                save_state(sd, "c_%06d.npy" % c, u)
            if e > 10.0 * nr:
                status, fail = "unstable", {"j": j, "c": c, "clause": "err > 10 |u_ref|", "err": e, "ref_norm": nr}
        rows.append(r)
        prev = j
        if not fin:
            status, fail = "nonfinite", {"j": j, "c": c, "clause": "non-finite"}
        if status != "ok":
            break
    cfl = acoustic_cfl(cx, u0, dt)
    return dict(common(cx, case), status=status, M=M, dt=dt, n_steps=n, T_over_h=n * M, rows=rows,
                errs={r["c"]: r["err"] for r in rows if "err" in r}, fail=fail, acoustic_cfl_at_t0=cfl,
                f_calls_total=prev * per["fC"], wall_total_s=cum, f_calls_per_rk3_step_traced=per["fC"],
                f_calls_per_rk3_step_runtime=ver["fC"], completed=status == "ok" and prev == n, states_dir=sd,
                method="SSP-RK3 at M h_RK3, counted WENO5-Z f; unstable = non-finite or err > 10 x |u_ref| (scheme norm)")


def run_rk3h(cx, case):
    row = run_rk3m(cx, case, 0.5, save=True, eid="RK3H|%s" % case)
    row["method"] = "SSP-RK3 at h_RK3/2 (reference check), counted WENO5-Z f; states saved at the error points"
    return row


def run_rk3e(cx, case):
    """RK3 at h/8 to the window end; errors of RK3 h, h/2 (saved states) and h/4 (the reference) against it."""
    S6, jnp, np = Z.S6, Z.jnp, Z.np
    h, u0 = cx.S.h_rk3, cx.S.u
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, h / 8.0)
    S6.sync(rk3(u0, h / 8.0))
    d1 = os.path.join(POOL, "states", "RK3__%s__x1" % case)
    d2 = os.path.join(POOL, "states", "RK3H__%s" % case)
    P = err_points(case)
    u, prev, rows, cum, status = u0, 0, [], 0.0, "ok"
    for c in P:
        t1 = time.perf_counter()
        for _ in range(8 * (c - prev)):
            u = rk3(u, h / 8.0)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        cum += w
        prev = c
        fin = F.finite(u)
        r = {"c": c, "wall_s": w, "finite": fin}
        if fin:
            N = S6.Norm(u)
            r["e8_h4"] = N(load_ref(case, c, u.shape) - u)
            for k, dd in (("e8_h", d1), ("e8_h2", d2)):
                p = os.path.join(dd, "c_%06d.npy" % c)
                if os.path.exists(p):
                    r[k] = N(jnp.asarray(np.load(p)) - u)
            if r.get("e8_h2") and r.get("e8_h4"):
                R8 = r["e8_h2"] / r["e8_h4"]
                r["R8"] = R8
                r["p8"] = math.log2(R8 - 1.0) if R8 > 1.0 else None
        rows.append(r)
        if not fin:
            status = "nonfinite"
            break
    return dict(common(cx, case), status=status, dt=h / 8.0, n_steps=8 * prev, rows=rows, wall_total_s=cum,
                f_calls_total=8 * prev * per["fC"],
                rule="against h/8: R8 = e8(h/2)/e8(h/4) = 2^p + 1 for order p; robustness-only if p8 <= 0.5",
                method="SSP-RK3 at h_RK3/8, counted WENO5-Z f")


def run_one(cx, case, M, kind):
    """One-step comparator from the reference state at t_s = t0 + 100 h_RK3 to t_s + M h_RK3 (spec 4.4 C3)."""
    S6, jnp = Z.S6, Z.jnp
    h = cx.S.h_rk3
    us = load_ref(case, TS, cx.S.u.shape)
    uend = load_ref(case, TS + M, us.shape)
    dt = M * h
    out = dict(common(cx, case), M=M, dt=dt, t_s_over_h=TS, kind=kind, ref_points=[TS, TS + M])
    if kind == "rk3":
        rk3 = Z.rk3_counted(cx)
        per, _ = X.per_call_counts(rk3, us, h)
        S6.sync(rk3(us, h))
        t1 = time.perf_counter()
        u = us
        for _ in range(M):
            u = rk3(u, h)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        out.update(n_substeps=M, f_calls=M * per["fC"], wall_s=w,
                   method="RK3, M substeps of h_RK3 from the reference state at t_s")
    else:
        Z.split_setup(cx)
        SP = Z.SP
        d0 = SP["dt_ac"](us)
        out["dt_max_at_ts_over_h"] = d0 / h
        if dt > d0:
            out.update(status="not_run:step_exceeds_split_max", acoustic_cfl_at_ts=acoustic_cfl(cx, us, dt))
            return out
        Z.F.split_substep(SP["rk3f"], SP["cond"], us, 0.1 * h)
        SP["cg_its"].clear()
        SP["kev"][0] = 0
        t1 = time.perf_counter()
        u = Z.F.split_substep(SP["rk3f"], SP["cond"], us, dt)
        u = S6.sync(u)
        w = time.perf_counter() - t1
        raw = Z.split_raw(1, list(SP["cg_its"]), SP["kev"][0])
        out.update(Z.split_common(cx, case))
        out.update(M=M, dt=dt, kind=kind, n_substeps=1, raw=raw, f_calls=raw["f_calls"], fheat_calls=raw["fheat_calls"],
                   wall_s=w, method="corrected split: ONE Strang step of M h_RK3 from the reference state at t_s")
    fin = F.finite(u)
    out["finite"] = fin
    if fin:
        e, nr = errs_vs_ref(u, uend)
        out.update(err=e, ref_norm=nr)
    out["acoustic_cfl_at_ts"] = acoustic_cfl(cx, us, dt)
    out["status"] = "ok" if fin else "nonfinite"
    return out


def run_split(cx, case, M):
    row = Z.run_split(cx, case, M)
    if row is not None:
        row["acoustic_cfl_at_t0"] = acoustic_cfl(cx, cx.S.u, M * cx.S.h_rk3)
        row["method"] = row.get("method", "").replace("LINEAR reconstruction weights", "WENO5-Z reconstruction")
        row["completed"] = row.get("completed")
    return row


def run_splitfree(cx, case):
    row = Z.run_splitfree(cx, case)
    if row is not None:
        row["method"] = row.get("method", "").replace("LINEAR reconstruction weights", "WENO5-Z reconstruction")
    return row


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return 0
    p = eid.split("|")
    kind, case = p[0], p[1]
    for q in prereqs(eid):
        st = (load_row(q) or {}).get("status")
        if q.startswith("REF") and st != "ok":
            write(eid, {"status": "not_run:prerequisite_%s_%s" % (q, st)})
            return 0
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    Z._imports(False)
    import jax
    assert DETFLAG in os.environ.get("XLA_FLAGS", "")
    d0 = jax.devices()[0]
    if d0.platform != "gpu":
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX (%s): nothing recorded" % d0, flush=True)
        return 3
    GPU["kind"] = d0.device_kind
    if CASES[case]["recon"] == "WENO5Z":
        weno5z_switch()
    log("start %s (job %s, %s, %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"),
                                                       os.environ.get("SLURM_JOB_PARTITION"),
                                                       os.environ.get("SLURMD_NODENAME"), GPU["kind"],
                                                       os.environ.get("XLA_FLAGS")))
    try:
        cx = make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return 0
    if kind == "REF":
        row = Z.guarded(run_ref, cx, case)
    elif kind == "RK3":
        M = mof(p[2])
        row = Z.guarded(run_rk3m, cx, case, M, M == 1, eid)
    elif kind == "RK3H":
        row = Z.guarded(run_rk3h, cx, case)
    elif kind == "RK3E":
        row = Z.guarded(run_rk3e, cx, case)
    elif kind == "SPL":
        row = Z.guarded(run_split, cx, case, int(mof(p[2])))
    elif kind == "SPLF":
        row = Z.guarded(run_splitfree, cx, case)
    elif kind == "ONE":
        row = Z.guarded(run_one, cx, case, int(mof(p[2])), p[3])
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return 0
    row["recon"] = cx.recon_info["flag"]
    row["recon_info"] = cx.recon_info
    row["reconstruction"] = CASES[case]["recon"]
    assert row["recon"]["class"] == CASES[case]["recon"], (eid, row["recon"])
    write(eid, row)
    return 0


def main():
    setup_driver()
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in [e for c in ORDER for e in case_entries(c, every=True)], eid
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
