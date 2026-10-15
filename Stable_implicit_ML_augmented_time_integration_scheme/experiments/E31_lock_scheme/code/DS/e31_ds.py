"""E31 lane DS (spec/E31_spec.md sections 1 and 3; ORDERS.md J2/J3): references and comparators for the S family.

Cases (spec section 1; window K = order window, KX = extended / ceiling window):
  TGV128   Taylor-Green 128^3            h 1.02e-4  K 400  KX 1200   states every 10 h (+ ladder M, 100 +- M)
  TGV64    Taylor-Green 64^3             h 4.08e-4  K 200  KX 600    states every h
  TGVm_64  Taylor-Green P3 64^3          h 2.73e-4  K 400  KX 1200   states every h
  KHr_64   Kelvin-Helmholtz lowest stiff h 3.83e-4  K 400  KX 400    states every h
  KHm_64   Kelvin-Helmholtz largest Mach h 1.13e-4  K 400  KX 1200   states every h
  SLABprm_64 slab with pressure          h 1.23e-3  K 400  KX 400    states every h; + RK3 at h/8 (REF8)
Entries (one fresh python process per entry; the f is E26's linear-weight (upwind-5) f, positivity limiters on, the
deterministic XLA flag set before jax is imported, float64, no clipping):
  SMOKE|<c>          context + 2 RK3 steps + 1 split substep (wiring only)
  REF|<c>            RK3 at h/4 over KX, states saved (resumes from the last saved state after a preemption)
  REF8|<c>           RK3 at h/8 over KX (slab only), states every 10 h; error of the h/4 reference against it
  RK3H|<c>           RK3 at h/2 over KX (reference check)
  RK3L|<c>|x<M>      RK3 ladder M in {1, 1.25, 1.5, 2, 3} (+ one bisection rung) over KX; floor(KX/M) steps
  SPL|<c>|x<M>       corrected split at the case ladder (E26 run_split, E19 arm ii conduction) over KX
  SPLF|<c>|K<n>      corrected split at its own largest stable step to n h (n = K and KX)
  ONE|<c>            one-step comparator cells from t_s = t0 + 100 h: RK3 (M substeps of h), split (one Strang step)
E26's code is imported read-only (e26_gpu: rk3 counted f, run_split, run_splitfree, split_setup).
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e31_ds.py --entries | --next | --remaining
    python e31_ds.py --entry ID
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
RES = os.environ.get("E31DS_RES") or os.path.join(E31, "results", "DS")
ENT = os.path.join(RES, "entries")
LOGS = os.path.join(E31, "logs")
POOL = "/orcd/pool/005/sanaamz/E31/DS"
REFDIR = os.path.join(POOL, "ref")
DETFLAG = "--xla_gpu_deterministic_ops=true"
MAX_ATTEMPTS = 4
TS = 100                                                   # t_s = t0 + 100 h_RK3 (spec 4.4 C3)
RK3_LADDER = [1, 1.25, 1.5, 2, 3]
UNSTABLE_FACTOR = 10.0                                     # error above 10 x the reference norm = instability (spec 1)
if E26C not in sys.path:
    sys.path.insert(0, E26C)
import e26_gpu as Z  # noqa: E402  (pure python at import)

F, X = Z.F, Z.X
Z_CHECKPOINTS_E26 = Z.checkpoints                         # k_comp replaces Z.checkpoints at import: restored in make_ctx_wz

CASES = {
    "TGV128": dict(state="TGVr", grid=128, fam="TGVr", t0=1.2000250241207746, h=1.019992646953953e-04, K=400, KX=1200,
                   ladder=[2, 5, 10, 20, 40, 80, 120, 150, 200, 300], name="Taylor-Green 128^3", every=10),
    "TGV64": dict(state="TGVr", grid=64, fam="TGVr", t0=1.200002502511097, h=4.0801502738578e-04, K=200, KX=600,
                  ladder=[2, 5, 10, 20, 40, 80, 120], name="Taylor-Green 64^3", every=1),
    "TGVm_64": dict(state="TGVm", grid=64, fam="TGVm", t0=0.3001465470681463, h=0.0002730562676330205, K=400, KX=1200,
                    ladder=[1, 2, 5, 10, 20, 50, 100, 150, 200], name="Taylor-Green P3 64^3 (largest Mach)", every=1),
    "KHr_64": dict(state="KHr", grid=64, fam="KHr", t0=1.6003562338377446, h=0.0003834593551573516, K=400, KX=400,
                   ladder=[1, 2, 5, 10, 20, 50, 75, 100], name="Kelvin-Helmholtz 64^3 (lowest stiffness)", every=1),
    "KHm_64": dict(state="KHm", grid=64, fam="KHm", t0=0.3000022232441948, h=0.00011266830175945046, K=400, KX=1200,
                   ladder=[1, 2, 5, 10, 20, 50, 100, 150, 200], name="Kelvin-Helmholtz 64^3 (largest Mach)", every=1),
    "SLABprm_64": dict(state="SLABprm", grid=64, fam="SLABprm", t0=0.7204285517947614, h=0.001229579318116269, K=400,
                       KX=400, ladder=[1, 2, 3, 5, 10, 20, 50], name="slab with pressure 64^3", every=1, h8=True),
}
# Amendment 1 (ORDERS.md, Sanaa 2026-10-12): both Kelvin-Helmholtz states also with WENO5-Z (the lane states' own setup),
# selected ONLY through lane K's helpers (code/K/k_comp.py weno5z_switch(), recon_info_wz()); own references + comparators
for _c in ("KHr_64", "KHm_64"):
    CASES[_c + "_wz"] = dict(CASES[_c], name=CASES[_c]["name"] + " [WENO5-Z]", recon="WENO5Z",
                             h8=True, h8_with_h2=True)   # h/8 attempt: KHr_64_wz check gave p = 0.45 (R ~ 2 from 100 h on)
# E36 v1 §2.1 (2026-10-13): the slab with WENO5-Z (references, RK3 ladder, split ladder + own max, one-step cells,
# oracle states); h/8 with h/2 alongside from the start (the linear slab's check gave p <= 0.5)
CASES["SLABprm_64_wz"] = dict(CASES["SLABprm_64"], name=CASES["SLABprm_64"]["name"] + " [WENO5-Z]", recon="WENO5Z",
                              h8=True, h8_with_h2=True)
# E31 CDX (cloud spatial-resolution check, Sanaa 2026-10-14): the shocked cloud at 128^3 at the 64^3 cloud's time
# (state BLOBcm64t_128, code/CDX/cdx_state.py), window 1762 h = BLOBcm_64's 400 h in physical time.  References ONLY
# (refs_only: REF h/4, T0, REF8 h/8 with h/2 alongside, RK3H h/2, RK3L x1), both reconstructions; states every 20 h
# (128^3: 84 MB each).  NOT in ORDER: selected only by E31DS_CASES=BLOBcm_128:BLOBcm_128_wz (separate job), so the DS
# chain's entry list is unchanged.
CDX_DIR = os.path.join(E31, "code", "CDX")
if CDX_DIR not in sys.path:
    sys.path.insert(0, CDX_DIR)
import cdx_state as CDX  # noqa: E402  (pure python)
CASES["BLOBcm_128"] = dict(state=CDX.STATE, grid=CDX.GRID, fam="BLOBcm", t0=CDX.T0_128, h=CDX.H_128, K=CDX.K128,
                           KX=CDX.K128, ladder=[1, 2, 5, 10, 62, 75], every=20, every8=20, h8=True, h8_with_h2=True,
                           refs_only=True, name="shocked cloud 128^3 at the 64^3 cloud time (CDX)")
CASES["BLOBcm_128_wz"] = dict(CASES["BLOBcm_128"], name=CASES["BLOBcm_128"]["name"] + " [WENO5-Z]", recon="WENO5Z")
# E31 DXA (spatial-convergence checks, Sanaa 2026-10-14; code/DXA/dxa_state.py): KHr_128 (E4 KHr at 128, window 1646 h
# = KHr_64's 400 h), B2_128 (E2 B2 at 128, window 1715 h = B2_64's 400 h; WENO5-Z arm B2_128_wz optional).  References
# ONLY (refs_only: REF h/4, T0, REF8 h/8 with h/2 alongside, RK3H h/2, RK3L x1), states every 20 h.  NOT in ORDER:
# selected only by E31DS_CASES (e.g. KHr_128:B2_128), so the DS chain's entry list is unchanged.
DXA_DIR = os.path.join(E31, "code", "DXA")
if DXA_DIR not in sys.path:
    sys.path.insert(0, DXA_DIR)
import dxa_state as DXA  # noqa: E402  (pure python)
for _c, _v in DXA.DS_ADD.items():
    assert _c not in CASES, _c
    CASES[_c] = dict(_v)
for _c in CASES:
    CASES[_c].setdefault("recon", "UPWIND5")
ORDER = ["KHr_64", "TGV64", "SLABprm_64", "TGVm_64", "KHm_64", "TGV128", "KHr_64_wz", "KHm_64_wz", "SLABprm_64_wz"]
ORDER_SELECTED_ONLY = ["BLOBcm_128", "BLOBcm_128_wz"] + DXA.DS_SELECTED   # run only when named in E31DS_CASES
KC_DIR = os.path.join(E31, "code", "K")

for _c, _v in CASES.items():                               # E26's case table (bind() builds F.PLAN from it)
    Z.CASES[_c] = {"state": _v["state"], "grid": _v["grid"], "kind": "flow", "arm": "gt", "fam": _v["fam"],
                   "name": _v["name"], "K": _v["KX"], "ladder": list(_v["ladder"]), "lock": [], "cbase": [10],
                   "t0": _v["t0"], "h": _v["h"], "ref": "own", "group": "DS"}


def bind_paths():
    for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps")),
                   ("SLICES", os.path.join(RES, "slices")), ("LOGS", LOGS), ("POOL", POOL), ("REFDIR", REFDIR),
                   ("CKPT", os.path.join(POOL, "ckpt"))):
        setattr(Z, _k, _v)
    Z.bind()


bind_paths()


# ------------------------------------------------------------------------------------------------ point sets (no jax)
def tm(K, M):
    """End (in h) of floor(K/M) steps of size M h."""
    return int(K // M) * M


def save_pts(c):
    """Reference states: every multiple of h (64^3) / every 10 h (128^3) over KX, plus the ladder values, the
    non-divisor window ends of both windows, t_s +- M (one-step cells, J3)."""
    cs = CASES[c]
    K, KX = cs["K"], cs["KX"]
    P = set(range(cs["every"], KX + 1, cs["every"]))
    for M in cs["ladder"]:
        P |= {M, tm(K, M), tm(KX, M)}
        if TS - M >= 0:
            P.add(TS - M)
        if TS + M <= KX:
            P.add(TS + M)
    P |= {TS, K, KX}
    P.discard(0)
    return sorted(int(p) for p in P)


def err_pts(c):
    """Points at which marched comparators are measured: multiples of 10 h, ladder values, both window ends and the
    non-divisor window ends (all of them are saved reference states)."""
    cs = CASES[c]
    K, KX = cs["K"], cs["KX"]
    P = set(range(10, KX + 1, 10)) | {K, KX}
    for M in cs["ladder"]:
        P |= {M, tm(K, M), tm(KX, M)}
    P &= set(save_pts(c))
    return sorted(P)


def rk3_rungs(c):
    """RK3 ladder + one bisection rung where the bracket ratio exceeds 1.25 (spec 1)."""
    R = list(RK3_LADDER)
    st = {M: rung_status(c, M) for M in R}
    for lo, hi, mid in ((1.5, 2, 1.75), (2, 3, 2.5)):
        if st[lo] == "ok" and st[hi] not in (None, "ok"):
            R.append(mid)
    return R


def mt(M):
    return ("%g" % M).replace(".", "p")


def case_entries(c):
    cs = CASES[c]
    if cs.get("refs_only"):                                # CDX: references only (h/4, t0 file, h/8 + h/2, h/2, h)
        return ["REF|%s" % c, "T0|%s" % c, "REF8|%s" % c, "RK3H|%s" % c, "RK3L|%s|x1" % c]
    E = ["REF|%s" % c, "T0|%s" % c] + (["REF8|%s" % c] if cs.get("h8") else []) + ["RK3H|%s" % c]
    E += ["RK3L|%s|x%s" % (c, mt(M)) for M in rk3_rungs(c)]
    E += ["SPL|%s|x%s" % (c, mt(M)) for M in cs["ladder"]]
    E += ["SPLF|%s|K%d" % (c, K) for K in sorted({cs["K"], cs["KX"]})]
    E.append("ONE|%s" % c)
    return E


def entries():
    sel = [x for x in os.environ.get("E31DS_CASES", "").split(":") if x]
    out = ["SMOKE|KHr_64"]
    for c in ORDER + [x for x in ORDER_SELECTED_ONLY if x in sel]:
        if not sel or c in sel:
            if c in ("KHr_64_wz", "SLABprm_64_wz"):        # WENO5-Z arms gated by their own smoke (f identity)
                out.append("SMOKE|%s" % c)
            out += case_entries(c)
    return out


def all_valid():
    out = set(["SMOKE|%s" % c for c in CASES])
    for c in CASES:
        out |= set(case_entries(c))
        out |= set("RK3L|%s|x%s" % (c, mt(M)) for M in (1.75, 2.5))
    return out


# ------------------------------------------------------------------------------------------------ bookkeeping (no jax)
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_DS.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


Z.log = F.log = log


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def status(eid):
    try:
        return str(json.load(open(epath(eid)))["row"].get("status"))
    except Exception:
        return None


def rung_status(c, M):
    e = "RK3L|%s|x%s" % (c, mt(M))
    return status(e) if done(e) else None


def _claim_path(eid):
    return os.path.join(RES, "claims", eid.replace("|", "__") + ".claim")


def claimed_by_other(eid):
    """True when another RUNNING Slurm job holds the entry's claim (two DS jobs may run at once: the preemptable chain
    and a mit_normal_gpu job; claims keep an entry from running twice).  A claim of a job no longer running is stale."""
    p = _claim_path(eid)
    if not os.path.exists(p):
        return False
    try:
        jid = open(p).read().split()[0]
    except Exception:
        return False
    if jid == os.environ.get("SLURM_JOB_ID"):
        return False
    import subprocess
    try:
        st = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%T"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return True
    return "RUNNING" in st


def claim(eid):
    p = _claim_path(eid)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if claimed_by_other(eid):
        return False
    tmp = p + ".tmp.%d" % os.getpid()
    open(tmp, "w").write("%s %s %s" % (os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"), _now()) + chr(10))
    os.replace(tmp, p)
    return True


def next_entry():
    for e in entries():
        if done(e) or claimed_by_other(e):
            continue
        if e.startswith("SMOKE"):
            return e
        if status("SMOKE|KHr_64") != "ok":
            return ""
        cw = e.split("|")[1]
        if cw.endswith("_wz") and status("SMOKE|%s" % ("SLABprm_64_wz" if cw == "SLABprm_64_wz" else "KHr_64_wz")) != "ok":
            continue
        return e
    return ""


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def write(eid, row):
    prov = {os.path.basename(p): sha_file(p) for p in (os.path.abspath(__file__), os.path.join(E26C, "e26_gpu.py"),
                                                       os.path.join(KC_DIR, "k_comp.py")) if os.path.exists(p)}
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


# ================================================================================================ jax part
def ref_path(c, tag, k):
    return os.path.join(REFDIR, c, "%s_%06d.npy" % (tag, k))


def save_state(c, tag, k, u):
    a = Z.np.asarray(u)
    assert a.dtype == Z.np.float64
    p = ref_path(c, tag, k)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d.npy" % os.getpid()
    Z.np.save(tmp, a)
    os.replace(tmp, p)


def load_state(c, tag, k, shape):
    a = Z.np.load(ref_path(c, tag, k))
    assert a.dtype == Z.np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return Z.jnp.asarray(a)


def ref_norm(uref):
    """|u_ref| in the scheme norm with u_ref's own scales (the 'reference norm' of the instability clause)."""
    return float(Z.S6.Norm(uref)(uref))


def acoustic_cfl(cx, u, dt):
    g, R_ = cx.gas
    rho, vel, p, _ = Z.WK._prims(u, g, R_)
    cmax = float(Z.jnp.max(Z.jnp.sqrt(g * p / rho) + Z.jnp.max(Z.jnp.abs(vel), axis=0)))
    return cmax * dt / min(cx.ops.sc.dx)


def common(cx, c):
    out = Z.common(cx, c)
    cs = CASES[c]
    out.update(K=cs["K"], KX=cs["KX"], ladder=cs["ladder"], deterministic_flag=DETFLAG in os.environ.get("XLA_FLAGS", ""),
               t_fheat_over_t_f=cx.unit["t_fG_ms"] / cx.t_f)
    return out


def rk3_fn(cx, dt):
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, cx.S.u, dt)
    Z.S6.sync(rk3(cx.S.u, dt))                            # compile + warm-up, excluded from walls
    return rk3, per


def run_ref(cx, c, tag="h4", div=4, pts=None):
    """RK3 at h/div over KX from u0; states saved at pts.  Preemption-safe: resumes from the latest saved state (the
    RK3 state is the whole state, so the continued march is the same trajectory; deterministic flag on)."""
    cs = CASES[c]
    h, u0 = cx.S.h_rk3, cx.S.u
    pts = pts or save_pts(c)
    rk3, per = rk3_fn(cx, h / div)
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, h / div))
    prev, u, resumed = 0, u0, None
    if tag == "h4" and not os.path.exists(ref_path(c, "h4", 0)):
        save_state(c, "h4", 0, u0)                        # the state at t0 (oracle starts, Sanaa 2026-10-12)
    have = [k for k in pts if os.path.exists(ref_path(c, tag, k))]
    if have:
        prev = max(have)
        u = load_state(c, tag, prev, u0.shape)
        resumed = prev
        log("%s %s resumed at %d h" % (tag, c, prev))
    segs, wall, rows = [], 0.0, []
    with_h2 = tag == "h8" and CASES[c].get("h8_with_h2")
    if with_h2:                                           # RK3 at h/2 marched alongside: e(h/2 vs h/8) at every point
        assert resumed is None, "h8 with h/2 alongside does not resume"
        rk3b, _ = rk3_fn(cx, h / 2)
        u2 = u0
    for k in pts:
        if k <= prev:
            continue
        if F.guard_hit():
            return None
        t1 = time.perf_counter()
        for _ in range(div * (k - prev)):
            u = rk3(u, h / div)
        u = Z.S6.sync(u)
        w = time.perf_counter() - t1
        if with_h2:
            for _ in range(2 * (k - prev)):
                u2 = rk3b(u2, h / 2)
            u2 = Z.S6.sync(u2)
        wall += w
        fin = F.finite(u)
        if not fin:
            rows.append({"c": k, "finite": False})
            return dict(common(cx, c), status="nonfinite", tag=tag, rows=rows, resumed_from=resumed)
        save_state(c, tag, k, u)
        r = {"c": k, "wall_s": w}
        if tag == "h8" and os.path.exists(ref_path(c, "h4", k)):
            uh4 = load_state(c, "h4", k, u.shape)
            r["err_h4_vs_h8"] = Z.nrm_err(uh4, u)
        if with_h2 and F.finite(u2):
            r["err_h2_vs_h8"] = Z.nrm_err(u2, u)
        if k in err_pts(c) or tag == "h8":
            r["phys"] = X.phys3(u)
        rows.append(r)
        prev = k
    return dict(common(cx, c), status="ok", tag=tag, dt=h / div, n_steps=div * pts[-1], points=pts, rows=rows,
                wall_total_s=wall, resumed_from=resumed, f_calls_per_step_traced=per["fC"],
                f_calls_per_step_runtime=ver["fC"], f_calls_total=div * pts[-1] * per["fC"],
                ref_dir=os.path.join(REFDIR, c), file_pattern="%s_%%06d.npy (index = multiple of h_RK3 from t0)" % tag,
                method="SSP-RK3 at h_RK3/%d with E26's counted linear-weight f (positivity limiters on)" % div)


def march_rk3(cx, c, M, extra_ref=None):
    """RK3 at M h over floor(KX/M) steps; errors at err_pts reached exactly; instability = non-finite or error above
    10 x the reference norm.  Walls device-synced per segment; compile excluded; error evaluation excluded."""
    cs = CASES[c]
    h, u = cx.S.h_rk3, cx.S.u
    dt = M * h
    n = int(cs["KX"] // M)
    E = set(err_pts(c))
    rk3, per = rk3_fn(cx, dt)
    hit = {}
    for j in range(1, n + 1):
        cj = j * M
        if abs(cj - round(cj)) < 1e-9 and int(round(cj)) in E:
            hit[j] = int(round(cj))
    if n not in hit:
        hit[n] = None                                     # end of the march (may be a non-saved time)
    rows, wall, prev, st = [], 0.0, 0, "ok"
    cfl0 = acoustic_cfl(cx, u, dt)
    cflmax = cfl0
    for j in sorted(hit):
        t1 = time.perf_counter()
        for _ in range(j - prev):
            u = rk3(u, dt)
        u = Z.S6.sync(u)
        w = time.perf_counter() - t1
        wall += w
        prev = j
        k = hit[j]
        fin = F.finite(u)
        r = {"j": j, "c": k if k is not None else j * M, "wall_cum_s": wall, "f_calls_cum": j * per["fC"], "finite": fin}
        if fin:
            cf = acoustic_cfl(cx, u, dt)
            cflmax = max(cflmax, cf)
            r["acoustic_cfl"] = cf
        if fin and k is not None:
            uref = load_state(c, "h4", k, u.shape)
            r["err"] = Z.nrm_err(u, uref)
            r["ref_norm"] = ref_norm(uref)
            if extra_ref and os.path.exists(ref_path(c, extra_ref, k)):
                r["err_vs_" + extra_ref] = Z.nrm_err(u, load_state(c, extra_ref, k, u.shape))
            if not (r["err"] <= UNSTABLE_FACTOR * r["ref_norm"]):
                st = "unstable:err_above_10x_ref_norm"
        rows.append(r)
        if not fin:
            st = "nonfinite"
        if st != "ok":
            break
    return dict(common(cx, c), status=st, M=M, dt=dt, n_steps_planned=n, n_steps_done=prev, end_c=n * M,
                completed=(st == "ok" and prev == n), rows=rows, errs={r["c"]: r["err"] for r in rows if "err" in r},
                wall_total_s=wall, f_calls_total=prev * per["fC"], f_calls_per_step=per["fC"],
                acoustic_cfl_t0=cfl0, acoustic_cfl_max=cflmax,
                method="SSP-RK3 at %g h_RK3 with E26's counted linear-weight f" % M)


def run_split(cx, c, M):
    row = Z.run_split(cx, c, M)
    if row is None:
        return None
    row.update({k: v for k, v in common(cx, c).items() if k not in row})
    row["acoustic_cfl_t0"] = acoustic_cfl(cx, cx.S.u, M * cx.S.h_rk3)
    row["end_c"] = Z.nint_of(c, M) * M
    return row


def run_splitfree(cx, c, Kend):
    orig = Z.checkpoints
    Z.checkpoints = lambda case: [k for k in err_pts(case) if k <= Kend]
    try:
        row = Z.run_splitfree(cx, c)
    finally:
        Z.checkpoints = orig
    if row is None:
        return None
    row.update({k: v for k, v in common(cx, c).items() if k not in row})
    row["Kend"] = Kend
    rs = row.get("rows") or []
    row["acoustic_cfl_of_own_step"] = 0.9
    row["dt_over_h_min"] = min([r["dt_over_h"] for r in rs], default=None)
    row["dt_over_h_max"] = max([r["dt_over_h"] for r in rs], default=None)
    return row


def run_one(cx, c):
    """One-step comparator cells from u(t_s) (saved h/4 state at 100 h): RK3 with M substeps of h, and the split with
    ONE Strang step of M h (refused when M h exceeds the split's acoustic step at u(t_s)), each to t_s + M h, against
    the saved h/4 state there."""
    cs = CASES[c]
    h = cx.S.h_rk3
    us = load_state(c, "h4", TS, cx.S.u.shape)
    rk3, per = rk3_fn(cx, h)
    Z.split_setup(cx)
    SP = Z.SP
    cells = []
    for M in cs["ladder"]:
        if TS + M > cs["KX"] or not os.path.exists(ref_path(c, "h4", TS + M)):
            cells.append({"M": M, "status": "not_run:no_reference_state_at_ts_plus_M"})
            continue
        uref = load_state(c, "h4", TS + M, us.shape)
        cell = {"M": M, "dt": M * h, "history_available_for_ours": os.path.exists(ref_path(c, "h4", TS - M))
                or TS - M == 0}
        t1 = time.perf_counter()
        u = us
        for _ in range(M):
            u = rk3(u, h)
        u = Z.S6.sync(u)
        w = time.perf_counter() - t1
        cell["rk3"] = {"substeps": M, "wall_s": w, "f_calls": M * per["fC"], "finite": F.finite(u),
                       "err": Z.nrm_err(u, uref) if F.finite(u) else None}
        dac = SP["dt_ac"](us)
        if M * h > dac * (1.0 + 1e-12):
            cell["split"] = {"status": "not_run:one_strang_step_exceeds_split_max", "dt_max_over_h": dac / h,
                             "acoustic_cfl_needed": 0.9 * M * h / dac}
        else:
            i0, k0 = len(SP["cg_its"]), SP["kev"][0]
            t1 = time.perf_counter()
            u2 = F.split_substep(SP["rk3f"], SP["cond"], us, M * h)
            w2 = time.perf_counter() - t1
            raw = Z.split_raw(1, SP["cg_its"][i0:], SP["kev"][0] - k0)
            cell["split"] = {"status": "ok", "wall_s": w2, "raw": raw, "finite": F.finite(u2),
                             "err": Z.nrm_err(u2, uref) if F.finite(u2) else None, "dt_max_over_h": dac / h,
                             "acoustic_cfl": 0.9 * M * h / dac}
        cell["ref_norm"] = ref_norm(uref)
        cells.append(Z._py(cell))
        log("ONE %s M %s rk3 %s split %s" % (c, M, cell["rk3"].get("err"), cell["split"].get("err")))
    return dict(Z.split_common(cx, c), K=cs["K"], KX=cs["KX"], status="ok", t_s_over_h=TS, cells=cells,
                deterministic_flag=DETFLAG in os.environ.get("XLA_FLAGS", ""),
                t_fheat_over_t_f=cx.unit["t_fG_ms"] / cx.t_f)


def make_ctx_wz(c):
    """WENO5-Z context through lane K's helpers ONLY: weno5z_switch() restores the stock State (lane setup = WENO5-Z),
    recon_info_wz() asserts the live stencil (WENO5Z, eps 1e-30, limiters on) and f(u0) = the stored lane f_C to 1e-12
    (i.e. the stored KH lane f IS the WENO5-Z f).  k_comp's import-time path binding is undone (bind_paths)."""
    if KC_DIR not in sys.path:
        sys.path.insert(0, KC_DIR)
    import k_comp as KC
    bind_paths()
    Z.log = F.log = log
    Z.checkpoints = Z_CHECKPOINTS_E26                     # incident 2026-10-12: k_comp's import patched it (KeyError)
    KC.weno5z_switch()
    cs = CASES[c]
    cx = Z.WK.Ctx(cs["state"], cs["grid"])
    assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", c, cx.S.h_rk3, cs["h"])
    assert abs(cx.S.t - cs["t0"]) <= 1e-12 * max(1.0, abs(cs["t0"])), ("t0", c, cx.S.t, cs["t0"])
    assert cx.S.u.dtype == Z.jnp.float64
    cx.recon_info = KC.recon_info_wz(cx)
    X.CX = cx
    return cx


def run_t0(cx, c):
    """State at t0 in the reference folder (h4_000000.npy): written if absent (references started before the t0 rule),
    else compared bitwise with the context's u0.  Also lists the saved times and checks every ladder rung M (and t_s +- M)
    is present (oracle starts for every cell)."""
    u0 = cx.S.u
    p = ref_path(c, "h4", 0)
    if os.path.exists(p):
        a = Z.np.load(p)
        act, same = "present", bool(a.tobytes() == Z.np.asarray(u0).tobytes())
    else:
        save_state(c, "h4", 0, u0)
        act, same = "written", True
    have = sorted(int(f[3:9]) for f in os.listdir(os.path.join(REFDIR, c)) if f.startswith("h4_") and f.endswith(".npy")
                  and ".tmp" not in f)
    cs = CASES[c]
    need = sorted({0} | {M for M in cs["ladder"] if M <= cs["KX"]} | {TS} | {TS + M for M in cs["ladder"] if TS + M <= cs["KX"]}
                  | {TS - M for M in cs["ladder"] if TS - M >= 0})
    miss = [k for k in need if k not in have]
    return dict(common(cx, c), status="ok" if (same and not miss) else "mismatch", t0_file=act, t0_bitwise_equal_u0=same,
                n_saved=len(have), saved_first=have[:12], saved_last=have[-3:], required=need, missing=miss)


def run_smoke(cx, c):
    h, u0 = cx.S.h_rk3, cx.S.u
    rk3, per = rk3_fn(cx, h)
    u = Z.S6.sync(rk3(rk3(u0, h), h))
    Z.split_setup(cx)
    u2 = F.split_substep(Z.SP["rk3f"], Z.SP["cond"], u0, 0.5 * h)
    ok = F.finite(u) and F.finite(u2)
    return dict(common(cx, c), status="ok" if ok else "fail", rk3_finite=F.finite(u), split_finite=F.finite(u2),
                f_per_rk3_step=per["fC"], acoustic_cfl_at_h=acoustic_cfl(cx, u0, h))


def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return 0
    p = eid.split("|")
    kind, c = p[0], p[1]
    if kind not in ("SMOKE", "REF"):
        st = status("REF|%s" % c)
        if st != "ok":
            print("== %s: REF|%s not ok (%s): not run" % (eid, c, st), flush=True)
            return 0
    assert "jax" not in sys.modules, "jax imported before the deterministic flag was set"
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    if not claim(eid):
        print("== %s is claimed by another running job: not run" % eid, flush=True)
        return 4
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    Z._imports(False)
    import jax
    d0 = jax.devices()[0]
    if d0.platform != "gpu":
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX (%s): nothing recorded" % d0, flush=True)
        return 3
    GPU["kind"] = d0.device_kind
    import e6_state as ST
    ST.STATES.setdefault("SLABprm", {"source": "e4", "limiters": "on", "heater": False})
    CDX.register_e6(ST)                                   # ('BLOBcm64t', 128) -> E31 pool; other states unchanged
    log("start %s (job %s, %s, %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"),
        os.environ.get("SLURM_JOB_PARTITION"), os.environ.get("SLURMD_NODENAME"), GPU["kind"], os.environ.get("XLA_FLAGS")))
    try:
        if CASES[c]["recon"] == "WENO5Z":
            cx = make_ctx_wz(c)
        else:
            cx = Z.make_ctx(c)
            assert cx.recon_info["flag"]["class"] == "UPWIND5", cx.recon_info
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return 0
    if kind == "SMOKE":
        row = Z.guarded(run_smoke, cx, c)
    elif kind == "REF":
        row = Z.guarded(run_ref, cx, c)
    elif kind == "T0":
        row = Z.guarded(run_t0, cx, c)
    elif kind == "REF8":
        e8 = CASES[c].get("every8", 10)                    # CDX 128^3: every 20 h (default 10, unchanged)
        pts = sorted(set(range(e8, CASES[c]["KX"] + 1, e8)) | {CASES[c]["K"], CASES[c]["KX"], TS})
        row = Z.guarded(run_ref, cx, c, "h8", 8, pts)
    elif kind == "RK3H":
        row = Z.guarded(march_rk3, cx, c, 0.5, "h8" if CASES[c].get("h8") else None)
    elif kind == "RK3L":
        row = Z.guarded(march_rk3, cx, c, float(p[2][1:].replace("p", ".")), "h8" if CASES[c].get("h8") else None)
    elif kind == "SPL":
        row = Z.guarded(run_split, cx, c, int(p[2][1:]))
    elif kind == "SPLF":
        row = Z.guarded(run_splitfree, cx, c, int(p[2][1:]))
    elif kind == "ONE":
        row = Z.guarded(run_one, cx, c)
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return 0
    row["case_def"] = dict(CASES[c])
    row["reconstruction"] = CASES[c]["recon"]
    row["recon_flag"] = cx.recon_info["flag"]
    write(eid, row)
    return 0


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in all_valid(), eid
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
