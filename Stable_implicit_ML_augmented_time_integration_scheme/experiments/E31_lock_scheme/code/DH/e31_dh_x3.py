"""VERSIONED COPY e31_dh_x3.py (X3 lane, 2026-10-15): e31_dh.py@9b056f55 (X3 split hooks; unchanged through dcd2674c) +
(a) E31DH_X3=1 -> the entry list is code/DH/extra_queue_x3.txt ONLY (the X3 split cells; no other DH entry is run by
this chain, and no other DH chain ever sees these ids), (b) the per-step / per-substep operator-count record
(rows[j].x3_perstep) on X3 split cells, (c) SPL|<case>|x<M>|pslog (the Jacobi arm, logged).  Deployed under its own
name so the live DH chains reading e31_dh.py never see a swapped runner (dh_job_x3.slurm runs this file).

E31 lane DH (spec v2 sections 1 and 3; ORDERS v2 J2/J3): references and comparators for the H family --
strong heater 128^3 (H1_128), weak heater 128^3 (Q1a_128), hot conduction bump 64^3 (HOT_64).

The right-hand side, RK3 and the corrected split are E26's code (experiments/E26_linear_weights_fair/code/e26_gpu.py,
imported READ-ONLY; linear upwind-5 weights, positivity limiters on, kappa = 0.216 T^3, float64, no clipping).  E26's
references are NOT reused (ORDERS J2): they ran without the deterministic flag and do not cover the extended windows.
Every entry here runs with XLA_FLAGS --xla_gpu_deterministic_ops=true, set before jax is imported.
Units: h = Delta t_RK3 of the case (hot bump: Delta t_cond); every time index c means t0 + c h.

Entries (one fresh python process per entry, skip-if-done, resumable after preemption):
  REF|<case>          RK3 at h/4 to the longest window end; states saved at every checkpoint (ref/<case>/h4_%06d.npy)
                      -- resumes from the last saved state (states are the checkpoints)
  REF8|H1_128         RK3 at h/8 to 13500 h, states at every checkpoint (h8_%06d.npy)
  RK3|<case>|x<M>     RK3 at M h, M in {1, 1.25, 1.5, 2, 3}, to the longest window end: errors vs h/4 at every checkpoint
                      on the M grid; instability = non-finite or error > 10 x the reference norm; M = 1 also saves its
                      states at the check points (h1_), i.e. it is the h run of the reference check
  RK3H|<case>         RK3 at h/2 to the same end, states at the check points (h2_)
  REFCHK|<case>       R = e(h)/e(h/2) vs h/4, p = log2(R - 1), e_ref = e(h/2)/(2^p - 1) at every check point
  REFCHK8|H1_128      the same with the h/8 run as reference (h, h/2, h/4 vs h/8), consistency of the two estimates
  SPL|<case>|x<M>     corrected split (E26 / E19 arm ii: Strang, SDIRK2 conduction with kappa per stage, RK3 on
                      f - f_heat at acoustic CFL 0.9) at dt = M h to the longest window end; cumulative f, f_heat, wall
  SPLF|<case>         the split at its own largest step (acoustic CFL 0.9 every step; E26 run_splitfree)
  ONE|<case>|<meth>   one-step comparator cells from the reference state at t_s = t0 + 100 h, to t_s + M h, for every
                      ladder M: meth = rk3 (M substeps of h), rk3h (2M substeps of h/2), split (one Strang step)
  REFADD|<case>|c<idx>[|h8]  one extra reference state at t0 + idx h (rung added later, e.g. a bisection rung of any
                      scheme): short resume from the nearest saved state below it (rule logged in LOG.md)
Extra cells (bisection rungs, REFADD states): code/DH/extra_queue.txt, one entry id per line.
Smoke (wiring): E31DH_SMOKE=1 -> tiny windows on Q1a_128 and HOT_64, results/DH_smoke, separate state dir.
Imports jax only inside --entry -> Slurm GPU jobs only, NEVER the ORCD login node.
    python e31_dh.py --entries | --next | --remaining | --entry ID
"""
import os
import sys

assert "jax" not in sys.modules, "jax imported before the deterministic flag"
DETFLAG = "--xla_gpu_deterministic_ops=true"
if DETFLAG not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from fractions import Fraction  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.dirname(E31)
E26C = os.path.join(EXP, "E26_linear_weights_fair", "code")
if E26C not in sys.path:
    sys.path.insert(0, E26C)
import e26_gpu as Z  # noqa: E402  (pure python at import)

F, X = Z.F, Z.X
SMOKE = os.environ.get("E31DH_SMOKE", "") == "1"      # wiring smoke: tiny windows, separate result / state dirs
RES = os.path.join(E31, "results", "DH_smoke" if SMOKE else "DH")
ENT = os.path.join(RES, "entries")
LOGS = os.path.join(E31, "logs", "DH")
POOL = "/orcd/pool/005/sanaamz/E31"
REFDIR = os.path.join(POOL, "smoke_ref_DH" if SMOKE else "ref")
CKPT = os.path.join(POOL, "DH", "ckpt_smoke" if SMOKE else "ckpt")
for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
               ("LOGS", LOGS), ("POOL", os.path.join(POOL, "DH")), ("REFDIR", REFDIR), ("CKPT", CKPT)):
    setattr(Z, _k, _v)
Z.bind()
MAX_ATTEMPTS = 10                     # preemption requeues bump the counter too (mit_preemptable)
CK_EVERY_S = 600.0                    # periodic checkpoint of the timed marches (preemption without warning)

# ------------------------------------------------------------------------------------------- cases (spec section 1)
DH = {
    "H1_128": {"K": 9000, "Kext": 13500, "ladder": [10, 20, 50, 90, 450, 1000, 1500, 2250, 3000],
               "cbase": [450, 1000, 1500, 2250], "ncheck": 900, "ts": 100},
    "Q1a_128": {"K": 2700, "Kext": 4050, "ladder": [10, 20, 50, 90, 300, 400, 540, 675, 900],
                "cbase": [90, 100, 300, 450], "ncheck": 270, "ts": 100},
    "HOT_64": {"nint": 31, "ladder": [50, 100, 200, 500, 1000, 2000, 3000], "ts": 100, "hot": True},
}
ORDER = ["Q1a_128", "HOT_64", "H1_128"]
if SMOKE:
    DH = {"Q1a_128": {"K": 20, "Kext": 40, "ladder": [10, 20], "cbase": [10], "ncheck": 20, "ts": 20},
          "HOT_64": {"nint": 3, "ladder": [50, 100], "ts": 100, "hot": True}}
    ORDER = ["Q1a_128", "HOT_64"]
# E36 v1 section 2.1 (batch 1): the weak heater with WENO5-Z in f -- same windows, ladders and saved times as the linear
# arm; reconstruction selected ONLY through lane K's helpers (code/K/k_comp.py weno5z_switch / recon_info_wz)
WZ = "Q1a_128_wz"
DH[WZ] = dict(DH["Q1a_128"], recon="WENO5Z", base="Q1a_128")
RK3_LADDER = [1, 1.25, 1.5, 2, 3]
Z.CASES[WZ] = dict(Z.CASES["Q1a_128"], name=Z.CASES["Q1a_128"]["name"] + " [WENO5-Z]")
# E31 DXA (spatial-convergence checks, Sanaa 2026-10-14; code/DXA/dxa_state.py): H1_64, Q1a_64 (coarse twins of the
# 128^3 heaters; no 256^3 run exists) and HOT_128 (the bump at 128^3, unit dt_cond_64 / 4).  References ONLY (REF h/4,
# RK3 h, RK3H h/2, REFCHK, REF8 h/8, REFCHK8); extra checkpoints = the dx-diagnostic comparison times ("extra").
# NOT in ORDER: selected only by E31DH_CASES (e.g. H1_64:Q1a_64:HOT_128); the default entry list is unchanged.
DXA_DIR = os.path.join(os.path.dirname(HERE), "DXA")
if DXA_DIR not in sys.path:
    sys.path.insert(0, DXA_DIR)
import dxa_state as DXA  # noqa: E402  (pure python)
DXA.register_cases(Z)
if not SMOKE:
    for _c, _d in DXA.DH_ADD.items():
        assert _c not in DH, _c
        DH[_c] = dict(_d)
DXA_SEL = [x for x in os.environ.get("E31DH_CASES", "").split(":") if x]
assert all(c in DXA.DH_ADD for c in DXA_SEL), DXA_SEL
for _c, _d in DH.items():
    Z.CASES[_c]["ladder"] = list(_d["ladder"])
    if not _d.get("hot"):
        Z.CASES[_c]["K"] = _d["Kext"]
KC_DIR = os.path.join(os.path.dirname(HERE), "K")


def wz_entries():
    """E36 batch 1, weak heater WENO5-Z: identity/smoke gate first, then reference + check (h/8 only if p <= 0.5),
    split ladder + own max, RK3 ladder, one-step cells."""
    c = WZ
    E = ["SMOKEWZ|%s" % c, "REF|%s" % c, "RK3|%s|x1" % c, "RK3H|%s" % c, "REFCHK|%s" % c, "REF8|%s" % c,
         "REFCHK8|%s" % c]
    E += ["SPL|%s|x%s" % (c, mt(M)) for M in DH[c]["ladder"]] + ["SPLF|%s" % c]
    E += ["RK3|%s|x%s" % (c, mt(M)) for M in RK3_LADDER[1:]]
    E += ["ONE|%s|%s" % (c, m) for m in ("rk3", "rk3h", "split")]
    return E


def mt(M):
    return ("%g" % M).replace(".", "p")


def pm(s):
    return float(s.replace("p", "."))


def kmax(case):
    d = DH[case]
    return d["nint"] * max(d["ladder"]) if d.get("hot") else d["Kext"]


def ends(case):
    """Window ends T_M of every ladder M (both windows on the heaters; 31 M on the hot bump)."""
    d = DH[case]
    if d.get("hot"):
        return {d["nint"] * M for M in d["ladder"]}
    return {(K // M) * M for M in d["ladder"] for K in (d["K"], d["Kext"])}


def onestep_pts(case):
    d = DH[case]
    ts = d["ts"]
    return {ts} | {ts - M for M in d["ladder"] if ts - M >= 0} | {ts + M for M in d["ladder"]}


def checkpoints(case):
    """Reference states saved: every ladder value (oracle start t0 + M h), every window end, the cbase multiples
    (heaters, E26 convention) / every interval end j M (hot bump, E26 convention), t_s, t_s - M, t_s + M, and 0 (u0)."""
    d = DH[case]
    K = kmax(case)
    C = set(d["ladder"]) | ends(case) | onestep_pts(case) | {K, 0} | set(d.get("extra", ()))   # extra: DXA cases only
    if d.get("hot"):
        C |= {j * M for M in d["ladder"] for j in range(1, d["nint"] + 1)}
    else:
        for b in d["cbase"]:
            C |= set(range(b, K + 1, b))
    return sorted(c for c in C if 0 <= c <= K)


def check_pts(case):
    """Sparse set where the h and h/2 runs save their states (reference check)."""
    d = DH[case]
    K = kmax(case)
    C = ends(case) | {K}
    if d.get("hot"):
        C |= set(d["ladder"]) | {10 * M for M in d["ladder"]}
    else:
        C |= set(range(d["ncheck"], K + 1, d["ncheck"])) | {d["K"]}
    return sorted(c for c in C if 0 < c <= K)


def grid_pts(case, M, pts):
    fr = Fraction(M).limit_denominator(64)
    return [c for c in pts if c > 0 and (Fraction(c) / fr).denominator == 1]


Z.checkpoints = checkpoints                 # Z.run_splitfree reads it (window end = max checkpoint = kmax)


# ------------------------------------------------------------------------------------------- entries (no jax)
def case_entries(c):
    E = ["RK3|%s|x1" % c, "RK3H|%s" % c, "REFCHK|%s" % c] + ["RK3|%s|x%s" % (c, mt(M)) for M in RK3_LADDER[1:]]
    E += ["SPL|%s|x%s" % (c, mt(M)) for M in DH[c]["ladder"]] + ["SPLF|%s" % c]
    E += ["ONE|%s|%s" % (c, m) for m in ("rk3", "rk3h", "split")]
    return E


def dxa_entries():
    """DXA refs-only entries of the cases named in E31DH_CASES (reference ladder h, h/2, h/4, h/8 and both checks)."""
    E = []
    for c in DXA_SEL:
        E += ["REF|%s" % c, "RK3|%s|x1" % c, "RK3H|%s" % c, "REFCHK|%s" % c, "REF8|%s" % c, "REFCHK8|%s" % c]
    return E


def extra_entries():
    p = os.path.join(HERE, "extra_queue.txt")
    return [x.strip() for x in open(p) if x.strip() and not x.startswith("#")] if os.path.exists(p) else []


X3Q = os.environ.get("E31DH_X3", "") == "1"


def x3_entries():
    p = os.path.join(HERE, "extra_queue_x3.txt")
    return [x.split("#")[0].strip() for x in open(p) if x.split("#")[0].strip()] if os.path.exists(p) else []


def entries():
    if X3Q:                                    # X3 chain (E31DH_X3=1): the X3 split cells only (versioned copy)
        return x3_entries()
    if DXA_SEL:                                # DXA chain (E31DH_CASES set): its refs-only entries, nothing else
        return dxa_entries()
    E = ["REF|%s" % c for c in ORDER]
    E += [e for e in extra_entries() if e.startswith("REFADD|") and "|h8" not in e]     # oracle states first
    for c in ORDER:
        E += case_entries(c)
    E += ["REF8|Q1a_128", "REFCHK8|Q1a_128"] if SMOKE else ["REF8|H1_128", "REFCHK8|H1_128"]
    E += [e for e in extra_entries() if e not in E]
    return E + [e for e in wz_entries() if e not in E]


def prereqs(eid):
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind == "SMOKEWZ":
        return ["REF|%s" % DH[case]["base"]]
    if case.endswith("_wz"):
        if kind == "REF":
            return ["SMOKEWZ|%s" % case]
        if kind == "REF8":
            return ["SMOKEWZ|%s" % case, "REFCHK|%s" % case]
        return ["SMOKEWZ|%s" % case] + prereqs_base(eid)
    return prereqs_base(eid)


def prereqs_base(eid):
    p = eid.split("|")
    kind, case = p[0], p[1]
    if kind in ("REF", "REF8"):
        return []
    if kind == "REFADD":                       # REFADD|<case>|c<idx>[|h8]
        return ["REF8|%s" % case] if p[-1] == "h8" else ["REF|%s" % case]
    if kind == "REFCHK":
        return ["REF|%s" % case, "RK3|%s|x1" % case, "RK3H|%s" % case]
    if kind == "REFCHK8":
        return ["REF|%s" % case, "REF8|%s" % case, "RK3|%s|x1" % case, "RK3H|%s" % case]
    return ["REF|%s" % case]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress_DH.log"), "a") as fh:
        fh.write("%s [%s] %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), msg))
    print(msg, flush=True)


Z.log = log


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def status(eid):
    try:
        return str(json.load(open(epath(eid)))["row"].get("status"))
    except Exception:
        return "error:unreadable"


def _claim_path(eid):
    return os.path.join(RES, "claims", eid.replace("|", "__") + ".claim")


def claimed_by_other(eid):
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
    open(tmp, "w").write("%s %s %s\n" % (os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURMD_NODENAME"), _now()))
    os.replace(tmp, p)
    return True


def chain_entries():
    """Chain A (preemptable, default): entries() order.  Chain B (DH_CHAIN=B, mit_normal_gpu, coordinator 2026-10-12
    ~21:30): the h/8 reference first (independent of h/4), then weak heater and hot bump comparators, then the strong
    heater comparators; the same entry set, so skip-if-done + live-job claims keep every entry to one run."""
    E = entries()
    ch = os.environ.get("DH_CHAIN", "A")
    if ch == "E36":
        return wz_entries()
    E = [e for e in E if e not in wz_entries()]
    if ch == "A":
        return E
    # chains B / C (coordinator 2026-10-13 ~02:00): reference checks first (RK3 h, h/2, REFCHK per case), then the split
    # ladders + own max, then the RK3 ladders and the one-step cells; chain B starts with the h/8 reference
    key = {"Q1a_128": 0, "HOT_64": 1, "H1_128": 2}

    def tier(e):
        k = e.split("|")[0]
        if k in ("RK3H", "REFCHK") or e.endswith("|x1"):
            return 0
        if k in ("SPL", "SPLF"):
            return 1
        if k in ("REF8", "REFCHK8"):
            return 0.5        # h/8 extension (weak heater, declared deviation) right after the h, h/2 checks
        return 2
    first = ["REF8|H1_128"] if ch == "B" else []
    rest = [e for e in E if e not in first and not e.startswith("REF|") and not e.startswith("REFADD|")]
    adds = [e for e in E if e.startswith("REFADD|")]
    return adds + first + sorted(rest, key=lambda e: (tier(e), key.get(e.split("|")[1], 3)))


def prereqs_pending(eid):
    """True while a prerequisite is not yet recorded (the entry waits; it is not marked not_run)."""
    return any(not done(q) for q in prereqs(eid))


def next_entry():
    for e in chain_entries():
        if not done(e) and not prereqs_pending(e) and not claimed_by_other(e):
            return e
    return ""


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


GPU = {}


def write(eid, row):
    prov = {os.path.basename(p): sha_file(p) for p in (os.path.abspath(__file__), os.path.join(E26C, "e26_gpu.py"))}
    rec = {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
           "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME"),
           "gpu": GPU.get("kind"), "restart_count": os.environ.get("SLURM_RESTART_COUNT"), "finished_utc": _now(),
           "code_sha256": prov, "xla_flags": os.environ.get("XLA_FLAGS", ""), "lane": "DH"}
    Z.atomic_json(epath(eid), rec)
    log("recorded %s status=%s" % (eid, row.get("status")))


def attempts_bump(eid, d):
    p = os.path.join(RES, "attempts", eid.replace("|", "__") + ".n")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    n = (int(open(p).read().strip() or 0) if os.path.exists(p) else 0) + d
    open(p, "w").write("%d\n" % n)
    return n


# ================================================================================================ jax part
def refpath(case, tag, c):
    return os.path.join(REFDIR, case, "%s_%06d.npy" % (tag, c))


def save_state(case, tag, c, u):
    a = Z.np.asarray(u)
    assert a.dtype == Z.np.float64, a.dtype
    p = refpath(case, tag, c)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d.npy" % os.getpid()
    Z.np.save(tmp, a)
    os.replace(tmp, p)


def load_state(case, tag, c, shape):
    a = Z.np.load(refpath(case, tag, c))
    assert a.dtype == Z.np.float64 and a.shape == tuple(shape), (a.dtype, a.shape)
    return Z.jnp.asarray(a)


def cmax_of(cx, u):
    g, R_ = cx.gas
    rho, vel, p, _ = Z.WK._prims(u, g, R_)
    jnp = Z.jnp
    return float(jnp.max(jnp.sqrt(g * p / rho) + jnp.max(jnp.abs(vel), axis=0)))


def cfl_ac(cx, u, dt):
    return cmax_of(cx, u) * dt / float(min(cx.ops.sc.dx))


def errs_vs(u, uref):
    """(error in the scheme norm, the reference's own norm in the same norm)."""
    nrm = Z.S6.Norm(uref)
    return nrm(u - uref), nrm(uref)


# ------------------------------------------------------------------------------------------------ references
def run_refmarch(cx, case, sub, tag):
    """RK3 at h/sub from u0 to kmax, the state saved at every checkpoint with a sidecar row; resumes from the latest
    saved state (bitwise: float64 state, deterministic reductions)."""
    h, u0 = cx.S.h_rk3, cx.S.u
    pts = checkpoints(case)
    dt = h / sub
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, dt)
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, dt))
    if not os.path.exists(refpath(case, tag, 0)):
        save_state(case, tag, 0, u0)
    prev, u = 0, u0
    for c in pts[::-1]:
        if c > 0 and os.path.exists(refpath(case, tag, c)) and os.path.exists(refpath(case, tag, c) + ".json"):
            prev, u = c, load_state(case, tag, c, u0.shape)
            log("%s|%s resumed at c = %d" % (tag, case, c))
            break
    for c in pts:
        if c <= prev:
            continue
        if F.guard_hit():
            return None
        t1 = time.perf_counter()
        for _ in range(sub * (c - prev)):
            u = rk3(u, dt)
        u = Z.S6.sync(u)
        w = time.perf_counter() - t1
        fin = F.finite(u)
        r = {"c": c, "wall_s": w, "finite": fin, "rk3_steps": sub * (c - prev)}
        if not fin:
            return dict(Z.common(cx, case), status="nonfinite", tag=tag, last_valid_c=prev, rows=[r])
        save_state(case, tag, c, u)
        r["phys"] = X.phys3(u)
        r["cfl_ac"] = cfl_ac(cx, u, dt)
        Z.atomic_json(refpath(case, tag, c) + ".json", r)
        prev = c
    rows = [json.load(open(refpath(case, tag, c) + ".json")) for c in pts if c > 0]
    return dict(Z.common(cx, case), status="ok", tag=tag, dt=dt, dt_over_h=1.0 / sub, n_steps=sub * pts[-1],
                points=pts, rows=rows, ref_dir=os.path.join(REFDIR, case), file_pattern="%s_%%06d.npy" % tag,
                f_calls_per_rk3_step_traced=per["fC"], f_calls_per_rk3_step_runtime=ver["fC"],
                method="SSP-RK3 at h_RK3/%d, counted linear-weight f (positivity limiters on), deterministic flag" % sub)


def run_refadd(cx, case, c, tag="h4"):
    """Add one reference state at t0 + c h (a bisection rung added later, coordinator rule 2026-10-12): resume RK3 at
    h/sub from the nearest saved state c' < c of the same reference and march sub (c - c') steps.  Bitwise the state the
    continuous march would have produced (float64 state, deterministic reductions, same jitted step)."""
    sub = {"h4": 4, "h8": 8}[tag]
    h, u0 = cx.S.h_rk3, cx.S.u
    d = os.path.join(REFDIR, case)
    have = sorted(int(f[3:9]) for f in os.listdir(d) if f.startswith(tag + "_") and f.endswith(".npy") and ".tmp" not in f)
    if c in have:
        return dict(Z.common(cx, case), status="ok", note="already saved", c=c, tag=tag)
    c0 = max(x for x in have if x < c)
    u = load_state(case, tag, c0, u0.shape)
    rk3 = Z.rk3_counted(cx)
    t1 = time.perf_counter()
    for _ in range(sub * (c - c0)):
        u = rk3(u, h / sub)
    u = Z.S6.sync(u)
    fin = F.finite(u)
    r = {"c": c, "from_c": c0, "rk3_steps": sub * (c - c0), "wall_s": time.perf_counter() - t1, "finite": fin}
    if fin:
        save_state(case, tag, c, u)
        r["phys"] = X.phys3(u)
        Z.atomic_json(refpath(case, tag, c) + ".json", r)
    return dict(Z.common(cx, case), status="ok" if fin else "nonfinite", tag=tag, **r)


# ------------------------------------------------------------------------------------------------ RK3 marches
def run_rk3m(cx, case, M, eid, save_tag=None):
    """RK3 at dt = M h from u0 to kmax (timed, device-synced, compile excluded), errors vs h/4 at every checkpoint on
    the M grid.  Instability: non-finite, or error > 10 x the reference norm.  Periodic checkpoints."""
    h, u0 = cx.S.h_rk3, cx.S.u
    dt = M * h
    fr = Fraction(M).limit_denominator(64)
    allp = sorted(set(checkpoints(case)) | (set(check_pts(case)) if save_tag else set()))
    pts = grid_pts(case, M, allp)
    K = kmax(case)
    save = set(check_pts(case)) if save_tag else set()
    rk3 = Z.rk3_counted(cx)
    per, _ = X.per_call_counts(rk3, u0, dt)
    Z.S6.sync(rk3(u0, dt))
    ver = X.verify_runtime_counts(cx, X.build_rk3, (u0, dt))
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, prev, rows, ncall, cum = (Z.jnp.asarray(arrs["u"]), int(meta["prev"]), meta["rows"], int(meta["ncall"]),
                                     float(meta["cum"]))
        log("%s resumed at c = %d" % (eid, prev))
    else:
        u, prev, rows, ncall, cum = u0, 0, [], 0, 0.0
    status, tck = "ok", time.time()
    for c in pts:
        if c <= prev:
            continue
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"prev": prev, "rows": Z._py(rows), "ncall": ncall, "cum": cum})
            return None
        n = int(Fraction(c - prev) / fr)
        assert Fraction(n) * fr == Fraction(c - prev), (c, prev, M)
        t1 = time.perf_counter()
        for _ in range(n):
            u = rk3(u, dt)
        u = Z.S6.sync(u)
        w = time.perf_counter() - t1
        ncall += n
        cum += w
        fin = F.finite(u)
        r = {"c": c, "n_steps": n, "steps_cum": ncall, "wall_s": w, "wall_cum_s": cum,
             "f_calls_cum": ncall * per["fC"], "finite": fin}
        if fin:
            if c in save:
                save_state(case, save_tag, c, u)
            if os.path.exists(refpath(case, "h4", c)):
                e, rn = errs_vs(u, load_state(case, "h4", c, u.shape))
                r.update(err=e, ref_norm=rn, unstable_10x=bool(e > 10.0 * rn))
            r["cfl_ac"] = cfl_ac(cx, u, dt)
            r["phys"] = X.phys3(u)
        rows.append(Z._py(r))
        prev = c
        if not fin:
            status = "nonfinite"
            break
        if r.get("unstable_10x"):
            status = "unstable_err_gt_10x_ref_norm"
            break
        if time.time() - tck > CK_EVERY_S:
            F.ck_save(eid, {"u": u}, {"prev": prev, "rows": Z._py(rows), "ncall": ncall, "cum": cum})
            tck = time.time()
    last_ok = max([r["c"] for r in rows if r.get("finite") and not r.get("unstable_10x")], default=0)
    return dict(Z.common(cx, case), status=status, M=M, dt=dt, window_end=K, steps_to_end=int(Fraction(K) / fr),
                completed=status == "ok" and prev == K, last_valid_c=last_ok, rows=rows,
                errs={r["c"]: r["err"] for r in rows if "err" in r},
                f_calls_per_rk3_step_traced=per["fC"], f_calls_per_rk3_step_runtime=ver["fC"],
                wall_per_rk3_step_s=cum / max(ncall, 1), saved_tag=save_tag,
                method="SSP-RK3 at %g h_RK3, counted linear-weight f, deterministic flag" % M)


# ------------------------------------------------------------------------------------------------ reference check
def _p_eref(e1, e2):
    R = e1 / e2 if e2 > 0 else float("nan")
    p = math.log2(R - 1.0) if R > 1.0 else float("nan")
    eref = e2 / (2.0 ** p - 1.0) if (p == p and p > 0) else None
    return R, p, eref


def run_refchk(cx, case, with8=False):
    shape = cx.S.u.shape
    rows = []
    for c in check_pts(case):
        r = {"c": c}
        u4 = load_state(case, "h4", c, shape)
        try:
            u1 = load_state(case, "h1", c, shape)
            u2 = load_state(case, "h2", c, shape)
        except FileNotFoundError:
            r["missing"] = True
            rows.append(r)
            continue
        e1, rn = errs_vs(u1, u4)
        e2, _ = errs_vs(u2, u4)
        R, p, eref = _p_eref(e1, e2)
        r.update(e_h=e1, e_h2=e2, ref_norm=rn, R=R, p=p, e_ref=eref, p_le_half=bool(not (p == p) or p <= 0.5))
        if with8:
            u8 = load_state(case, "h8", c, shape)
            a1, rn8 = errs_vs(u1, u8)
            a2, _ = errs_vs(u2, u8)
            a4, _ = errs_vs(u4, u8)
            R8, p8, _ = _p_eref(a2, a4)               # e(h/2)/e(h/4) vs h/8 = 2^p + 1
            Rup = a1 / a2 if a2 > 0 else float("nan")  # e(h)/e(h/2) vs h/8 = 2^p (1 - 8^-p)/(1 - 4^-p)
            eref8 = a4 / (2.0 ** p8 - 1.0) if (p8 == p8 and p8 > 0) else None
            eref4 = a4 * 2.0 ** p8 / (2.0 ** p8 - 1.0) if (p8 == p8 and p8 > 0) else None
            r.update(e_h_vs8=a1, e_h2_vs8=a2, e_h4_vs8=a4, R8=R8, p8=p8, e_ref_h8=eref8,
                     e_ref_h4_from_h8=eref4, R_h_h2_vs8=Rup,
                     consistency={"e_h4_vs8_over_eref_h4": (a4 / eref) if eref else None,
                                  "note": "e(h/4 vs h/8) should be ~ (1 - 2^-p) x the true h/4 error"})
        rows.append(Z._py(r))
    return dict(Z.common(cx, case), status="ok", rows=rows, with_h8=with8,
                rule="R = e(h)/e(h/2) both vs h/4, p = log2(R - 1), e_ref = e(h/2)/(2^p - 1); p <= 0.5 flagged")


# ------------------------------------------------------------------------------------------------ corrected split
def run_split_dh(cx, case, M, eid):
    """E26 run_split (subdivision loop verbatim) on the longest window, cumulative counts, periodic checkpoints."""
    Z.split_setup(cx)
    SP = Z.SP
    rk3f, cond, dt_ac, cg_its, pic, kev, t_k = (SP[k] for k in ("rk3f", "cond", "dt_ac", "cg_its", "pic", "kev", "t_k"))
    h, u0 = cx.S.h_rk3, cx.S.u
    T_int = M * h
    d = DH[case]
    nint = d["nint"] if d.get("hot") else kmax(case) // M
    Cset = set(checkpoints(case))
    d0 = dt_ac(u0)
    ratio = F.SPLIT_PER.get("tfG_over_tf")
    if T_int > d0 * (1.0 + 1e-12):
        return dict(Z.split_common(cx, case), status="not_run:ladder_step_exceeds_split_max", M=M,
                    dt_max_at_t0_over_h=d0 / h, cfl_ac_at_t0=0.9 * T_int / d0)
    F.split_substep(rk3f, cond, u0, 0.1 * h)
    cg_its.clear()
    pic.clear()
    kev[0] = 0
    X3m = sys.modules.get("x3_heatpc")               # X3 per-step record (versioned copy): only on X3 split cells
    x3log = X3m is not None and X3m.PERSTEP["on"]
    if x3log:
        X3m.split_take(None)                          # discard the warm-up substeps (split_setup / the 0.1 h substep)
    arrs, meta = F.ck_load(eid)
    if arrs is not None:
        u, j0, rows = Z.jnp.asarray(arrs["u"]), int(meta["next_j"]), meta["rows"]
        log("%s resumed at j = %d" % (eid, j0))
    else:
        u, j0, rows = u0, 1, []
    status, tck = "ok", time.time()
    cum = {k: (rows[-1]["cum"][k] if rows else 0.0) for k in ("f_calls", "fheat_calls", "wall_s", "cg_its")}
    for j in range(j0, nint + 1):
        if F.guard_hit():
            F.ck_save(eid, {"u": u}, {"next_j": j, "rows": Z._py(rows)})
            return None
        i0, p0, k0 = len(cg_its), len(pic), kev[0]
        t1 = time.perf_counter()
        dmax0 = dt_ac(u)
        if not math.isfinite(dmax0):                  # finite u, non-physical state (rho <= 0 or p < 0): a failure
            rows.append(Z._py({"j": j, "c": j * M, "finite": True, "nonphysical": True, "dt_ac": dmax0,
                               "phys": X.phys3(u)}))
            status = "nonphysical_state(rho<=0 or p<0)"
            break
        x = T_int / dmax0
        n = max(1, int(math.ceil(x - 1e-12)))
        n0, nsub, t_done, regrid = n, 0, 0.0, 0
        while nsub < n:
            dmax = dmax0 if nsub == 0 else dt_ac(u)
            if not math.isfinite(dmax):
                break
            sub = (T_int - t_done) / (n - nsub)
            if sub > dmax * (1.0 + 1e-12):
                n = nsub + int(math.ceil((T_int - t_done) / dmax - 1e-12))
                sub = (T_int - t_done) / (n - nsub)
                regrid += 1
            u = F.split_substep(rk3f, cond, u, sub)
            t_done += sub
            nsub += 1
            if not F.finite(u):
                break
        wall = time.perf_counter() - t1
        cgl = cg_its[i0:]
        nk = kev[0] - k0
        c = j * M
        fin = F.finite(u) and nsub == n
        raw = Z.split_raw(nsub, cgl, nk)
        x3ps = X3m.split_take(cgl, nsub, M, h) if x3log else None
        for k in ("f_calls", "fheat_calls", "cg_its"):
            cum[k] += raw[k]
        cum["wall_s"] += wall
        r = {"j": j, "c": c, "x": x, "cfl_ac_interval": 0.9 * x, "n_substeps": nsub, "n_substeps_planned": n0,
             "regrid": regrid, "wall_s": wall, "raw": raw, "fcount_equiv_e26": F.split_fcount(nsub, cgl) + nk * t_k,
             "finite": fin, "picard": pic[p0:], "cum": dict(cum, f_equiv_by_wall_ratio=cum["f_calls"] +
                                                              cum["fheat_calls"] * ratio)}
        if x3ps is not None:
            r["x3_perstep"] = x3ps
        if fin and c in Cset and os.path.exists(refpath(case, "h4", c)):
            e, rn = errs_vs(u, load_state(case, "h4", c, u.shape))
            r.update(err=e, ref_norm=rn, unstable_10x=bool(e > 10.0 * rn))
            r["phys"] = X.phys3(u)
        rows.append(Z._py(r))
        if not fin:
            status = "nonfinite" if not F.finite(u) else "nonphysical_state(rho<=0 or p<0)"
            break
        if time.time() - tck > CK_EVERY_S:
            F.ck_save(eid, {"u": u}, {"next_j": j + 1, "rows": Z._py(rows)})
            tck = time.time()
    tot = {k: sum(r["raw"][k] for r in rows if "raw" in r) for k in ("f_calls", "fheat_calls", "cg_solves", "cg_its",
                                                                     "Lk_apps", "kappa_evals")}
    last_ok = max([r["c"] for r in rows if r.get("finite") and not r.get("nonphysical")], default=0)
    return dict(Z.split_common(cx, case), status=status, M=M, dt=T_int, n_intervals=nint, T_M_over_h=nint * M,
                dt_max_at_t0_over_h=d0 / h, cfl_ac_at_t0=0.9 * T_int / d0, rows=rows,
                errs={r["c"]: r["err"] for r in rows if "err" in r}, last_valid_c=last_ok,
                totals=dict(tot, wall_total_s=sum(r.get("wall_s", 0.0) for r in rows),
                            fcount_equiv_e26=sum(r.get("fcount_equiv_e26", 0.0) for r in rows),
                            f_equiv_by_wall_ratio=tot["f_calls"] + tot["fheat_calls"] * ratio,
                            substeps=sum(r.get("n_substeps", 0) for r in rows)),
                t_fheat_over_t_f=ratio, any_subdivided=any(r.get("n_substeps", 0) > 1 for r in rows),
                completed=status == "ok" and len(rows) == nint)


# ------------------------------------------------------------------------------------------------ one-step cells
def run_one(cx, case, meth):
    """From the reference state at t_s = t0 + ts h to t_s + M h for every ladder M; error vs the h/4 reference state
    there (the h/4 march passes through t_s, so it IS RK3 at h/4 from u_ref(t_s) over the interval)."""
    h, shape = cx.S.h_rk3, cx.S.u.shape
    ts = DH[case]["ts"]
    us = load_state(case, "h4", ts, shape)
    rows = []
    if meth in ("rk3", "rk3h"):
        sub = 1 if meth == "rk3" else 2
        rk3 = Z.rk3_counted(cx)
        per, _ = X.per_call_counts(rk3, us, h / sub)
        Z.S6.sync(rk3(us, h / sub))
        for M in DH[case]["ladder"]:
            u = us
            t1 = time.perf_counter()
            for _ in range(sub * M):
                u = rk3(u, h / sub)
            u = Z.S6.sync(u)
            w = time.perf_counter() - t1
            r = {"M": M, "n_substeps": sub * M, "wall_s": w, "f_calls": sub * M * per["fC"], "finite": F.finite(u)}
            if r["finite"]:
                e, rn = errs_vs(u, load_state(case, "h4", ts + M, shape))
                r.update(err=e, ref_norm=rn)
            rows.append(Z._py(r))
        extra = {"f_calls_per_rk3_step_traced": per["fC"]}
    else:
        Z.split_setup(cx)
        SP = Z.SP
        rk3f, cond, dt_ac, cg_its, kev = SP["rk3f"], SP["cond"], SP["dt_ac"], SP["cg_its"], SP["kev"]
        ratio = F.SPLIT_PER.get("tfG_over_tf")
        dmax = dt_ac(us)
        for M in DH[case]["ladder"]:
            r = {"M": M, "dt_max_over_h": dmax / h, "cfl_ac": 0.9 * M * h / dmax}
            if M * h > dmax * (1.0 + 1e-12):
                r["status"] = "not_run:step_exceeds_split_max"
                rows.append(Z._py(r))
                continue
            Z.S6.sync(F.split_substep(rk3f, cond, us, M * h))           # warm-up (compile excluded)
            i0, k0 = len(cg_its), kev[0]
            t1 = time.perf_counter()
            u = F.split_substep(rk3f, cond, us, M * h)
            w = time.perf_counter() - t1
            raw = Z.split_raw(1, cg_its[i0:], kev[0] - k0)
            r.update(status="ok", wall_s=w, raw=raw, f_equiv_by_wall_ratio=raw["f_calls"] + raw["fheat_calls"] * ratio,
                     finite=F.finite(u))
            if r["finite"]:
                e, rn = errs_vs(u, load_state(case, "h4", ts + M, shape))
                r.update(err=e, ref_norm=rn)
            rows.append(Z._py(r))
        extra = {"t_fheat_over_t_f": ratio}
    common = Z.split_common(cx, case) if meth == "split" else Z.common(cx, case)
    return dict(common, status="ok", method_one=meth, t_s_over_h=ts, rows=rows,
                errs={r["M"]: r["err"] for r in rows if "err" in r}, **extra)


# ------------------------------------------------------------------------------------------------ WENO5-Z arm (E36)
def _kc():
    if KC_DIR not in sys.path:
        sys.path.insert(0, KC_DIR)
    import k_comp as KC
    assert KC.Z is Z, "k_comp must see this process's e26_gpu"
    assert Z.checkpoints is checkpoints, "k_comp import must not rebind e26_gpu.checkpoints"
    return KC


def make_ctx_wz(case):
    """WENO5-Z context through lane K's helpers only.  weno5z_switch() restores the stock State, i.e. the lane state's
    own setup; recon_info_wz() asserts the live stencil is WENO5Z (exponent 1, eps 1e-30), limiters on, and f(u0) equals
    the STORED lane f to 1e-12 -- so the stored weak-heater lane f is the WENO5-Z f (the case was built with WENO5-Z;
    E26's linear arm recorded f_lin vs stored f = 0.1885)."""
    KC = _kc()
    KC.weno5z_switch()
    cs = Z.CASES[case]
    cx = Z.WK.Ctx(cs["state"], cs["grid"])
    assert abs(cx.S.h_rk3 / cs["h"] - 1.0) <= 1e-12, ("h_RK3", case, cx.S.h_rk3, cs["h"])
    assert abs(cx.S.t - cs["t0"]) <= 1e-12 * max(1.0, abs(cs["t0"])), ("t0", case, cx.S.t, cs["t0"])
    assert cx.S.u.dtype == Z.jnp.float64
    cx.recon_info = KC.recon_info_wz(cx)
    X.CX = cx
    return cx


def run_smoke_wz(case):
    """Identity + wiring gate of the WENO5-Z arm (one process, no file of the linear arm written):
    (1) linear path unchanged: 40 RK3 steps at h/4 with the linear-weight f from u0 reproduce the linear reference state
        h4_000010 bitwise; (2) WENO5-Z context through lane K's helpers (recon_info_wz: live WENO5Z, eps 1e-30, limiters
        on, f(u0) = stored lane f to 1e-12); (3) f_WZ(u0) vs f_lin(u0) relative L2 (expected ~0.19 as E26 recorded);
    (4) one RK3 step at h and one corrected-split step at 10 h with WENO5-Z: finite; f counts per RK3 step = 3."""
    base = DH[case]["base"]
    out = {"case": case}
    cxl = Z.make_ctx(base)
    h, u0 = cxl.S.h_rk3, cxl.S.u
    rk3l = Z.rk3_counted(cxl)
    u = u0
    for _ in range(40):
        u = rk3l(u, h / 4.0)
    a = Z.np.asarray(Z.S6.sync(u))
    b = Z.np.load(refpath(base, "h4", 10))
    out["linear_identity"] = {"what": "40 RK3 steps at h/4, linear f, vs %s h4_000010" % base,
                              "bitwise_equal": bool(a.tobytes() == b.tobytes()),
                              "max_abs_diff": float(Z.np.max(Z.np.abs(a - b)))}
    fl = Z.np.asarray(Z.S6.sync(cxl.ops._f(u0)))
    out["linear_recon"] = cxl.recon_info["flag"]
    del cxl, rk3l
    cx = make_ctx_wz(case)
    out["wz_recon_info"] = cx.recon_info
    fw = Z.np.asarray(Z.S6.sync(cx.ops._f(cx.S.u)))
    out["u0_same"] = bool(Z.np.asarray(cx.S.u).tobytes() == Z.np.asarray(u0).tobytes())
    out["f_wz_vs_f_lin_rel_l2"] = float(Z.np.linalg.norm(fw - fl) / max(float(Z.np.linalg.norm(fw)), 1e-300))
    rk3 = Z.rk3_counted(cx)
    per, u1 = X.per_call_counts(rk3, cx.S.u, h)
    out["rk3_step_finite"] = F.finite(u1)
    out["f_calls_per_rk3_step"] = per["fC"]
    Z.split_setup(cx)
    u2 = F.split_substep(Z.SP["rk3f"], Z.SP["cond"], cx.S.u, 10 * h)
    out["split_step_finite"] = F.finite(u2)
    out["t_fheat_over_t_f"] = F.SPLIT_PER.get("tfG_over_tf")
    ok = (out["linear_identity"]["bitwise_equal"] and out["u0_same"] and out["rk3_step_finite"]
          and out["split_step_finite"] and per["fC"] == 3 and out["f_wz_vs_f_lin_rel_l2"] > 1e-8)
    out.update(Z.common(cx, case))
    out["status"] = "ok" if ok else "fail"
    return out


# ------------------------------------------------------------------------------------------------ dispatch
def run_entry(eid):
    if done(eid):
        print("already recorded: %s" % eid)
        return 0
    p = eid.split("|")
    kind, case = p[0], p[1]
    for q in prereqs(eid):
        st = status(q) if done(q) else None
        if st != "ok":
            write(eid, {"status": "not_run:prerequisite_%s_%s" % (q, st)})
            return 0
    assert DETFLAG in os.environ.get("XLA_FLAGS", ""), os.environ.get("XLA_FLAGS")
    if not claim(eid):
        print("== %s is claimed by another live job: not run" % eid, flush=True)
        return 4
    n = attempts_bump(eid, +1)
    if n > MAX_ATTEMPTS:
        write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return 0
    hot = bool(DH[case].get("hot"))
    Z._imports(hot)
    DXA.patch_make_ctx(Z)                      # HOT_128 context only; every other case calls E26's make_ctx unchanged
    import jax
    d0 = jax.devices()[0]
    if d0.platform != "gpu":
        attempts_bump(eid, -1)
        print("== no GPU visible to JAX (%s): nothing recorded" % d0, flush=True)
        return 3
    GPU["kind"] = d0.device_kind
    log("start %s (job %s, %s, %s, %s) XLA_FLAGS=%r" % (eid, os.environ.get("SLURM_JOB_ID"),
                                                       os.environ.get("SLURM_JOB_PARTITION"),
                                                       os.environ.get("SLURMD_NODENAME"), GPU["kind"],
                                                       os.environ.get("XLA_FLAGS")))
    if kind == "SMOKEWZ":
        row = Z.guarded(run_smoke_wz, case)
        row = row if row is not None else {"status": "error:none"}
        row["deterministic_flag"] = DETFLAG in os.environ.get("XLA_FLAGS", "")
        write(eid, row)
        return 0
    if kind == "REF8" and case.endswith("_wz"):
        rc = (json.load(open(epath("REFCHK|%s" % case)))["row"].get("rows") or [])
        last = [r for r in rc if not r.get("missing")]
        pend = last[-1].get("p") if last else None
        if not (pend is None or pend != pend or pend <= 0.5):
            write(eid, {"status": "not_run:p_gt_half_at_window_end", "p_end": pend})
            return 0
    try:
        cx = make_ctx_wz(case) if case.endswith("_wz") else Z.make_ctx(case)
    except Exception as ex:
        write(eid, {"status": "error:context:%s" % type(ex).__name__, "error": str(ex)[:800],
                    "traceback": traceback.format_exc()[-3000:]})
        return 0
    x3_info = None
    if kind == "SPL" and len(p) == 4:                 # X3 item 1: SPL|<case>|x<M>|mgpc / |chebpc (split's PCG only)
        sys.path.append(os.path.join(HERE, "..", "..", "..", "X3_numerics_lane", "code", "item1_heatpc"))
        import x3_heatpc as X3
        x3_info = X3.install_split(Z, p[3])
    if kind == "REF":
        row = Z.guarded(run_refmarch, cx, case, 4, "h4")
    elif kind == "REF8":
        row = Z.guarded(run_refmarch, cx, case, 8, "h8")
    elif kind == "REFADD":
        row = Z.guarded(run_refadd, cx, case, int(p[2][1:]), "h8" if p[-1] == "h8" else "h4")
    elif kind == "RK3":
        M = pm(p[2][1:])
        row = Z.guarded(run_rk3m, cx, case, M, eid, "h1" if M == 1 else None)
    elif kind == "RK3H":
        row = Z.guarded(run_rk3m, cx, case, 0.5, eid, "h2")
    elif kind == "REFCHK":
        row = Z.guarded(run_refchk, cx, case, False)
    elif kind == "REFCHK8":
        row = Z.guarded(run_refchk, cx, case, True)
    elif kind == "SPL":
        row = Z.guarded(run_split_dh, cx, case, int(p[2][1:]), eid)
    elif kind == "SPLF":
        row = Z.guarded(Z.run_splitfree, cx, case)
    elif kind == "ONE":
        row = Z.guarded(run_one, cx, case, p[2])
    else:
        raise ValueError(eid)
    if row is None:
        attempts_bump(eid, -1)
        return 0
    row["case_def"] = dict(DH[case], h=Z.CASES[case]["h"], t0=Z.CASES[case]["t0"], name=Z.CASES[case]["name"])
    if x3_info is not None:
        row["x3"] = x3_info
    row["deterministic_flag"] = DETFLAG in os.environ.get("XLA_FLAGS", "")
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
    elif "--checkpoints" in a:
        for c in ORDER:
            print(c, "full", len(checkpoints(c)), checkpoints(c))
            print(c, "check", len(check_pts(c)), check_pts(c))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        sys.exit(run_entry(eid))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
