"""rcs.py -- the low-q Taylor-Green (TGC_64) re-timing job ("recost"; Sanaa approved 12 Nov; decisions ../LOG.md).

THE JOB (Sanaa's correction, 12 Nov): a COMPONENT PRICE TABLE -- commands stage, imports, table, ledgers, treport (and
the optional xcheck, off by default); CPU preflight: tsmoke.  See the section COMPONENT TABLE below:
  table    5 sample states (start, W/4, W/2, 3W/4 by an untimed RK3 integration under the case's f, and T = the restored
           reference); on each, every component timed many times (synchronised, interleaved rounds) at each scheme's
           own dt and shift; shifted solves cold and warm-started at the run tolerances with the overhead a, the
           per-iteration price b and the warm-guess residual c fitted apart; every price / f (same state, same session)
  treport  the component table (mean, spread within a state, spread across states), the solve fits, the stored ledgers
           repriced as sum(count x f-eq), the equal-error table at 1e-8, 3e-8, 1e-7 in both norms, old | new
  xcheck   OPTIONAL: HERMES 30 steps at the N 339 dt from the mid-window state, plain wall vs the table's prediction
The first design (timed full runs: prices / run / report / smoke below) is kept as code but is NOT run by the job.

Why: the in-job L40S price table of lean job 1 (ljc.prices) timed COLD, CONVERGED shifted solves (14-17 GMRES iterations)
at ONE dt (0.0389, the middle of the coarse ladder) on the production flux.  The runs it prices use the smooth flux, warm-
started INEXACT solves (HERMES: tolerances 1e-10 .. 3e-8) and their own dt.  This job measures, ALONE on one L40S, one
process at a time:
  prices   the price table again, at the start state the runs use (smooth flux + smooth positivity, the warmed start),
           every non-solve key by the prices3d protocol; the shifted solve at EACH scheme's own dt and shift, cold and
           warm-started, at tolerances 1e-12 (S5_SOLVE_TOL) .. 3e-8, and the per-solve overhead fitted SEPARATELY from
           the per-iteration price (least squares t = a + b k [+ c warm], k = GMRES iterations); fresh-L set-ups apart;
           the observers (per-step probe, CFL, error on the grid) priced too.
  run      one rung per scheme with per-key in-run timers (the schemes' own ledger3d.SyncTimer hooks, enabled; RK3 / RK4
           are ONE fused jitted step: timed per step), every shifted solve recorded (wall, iterations, tolerance, warm,
           fresh set-up), the observers timed apart, compile time inside the timed wall recorded (jax.monitoring).  The
           run path is the production one: ltj job 1 (ljc case, smooth flux, smooth positivity, per-step probe, guard,
           last field) -> sfc -> foc -> hfa.one_run -> s5_run.cell, wrapped in-process, NOTHING edited; the schemes:
             hermes  rhem3 preset g10s (hfa arm g10s_plain: the stop-fix rule), N 339
             rk3     s5_run.run_rk3, N 29123          rk4   foc.run_rk4, N 26266
             ark3    ARK3 cold (s5_run.run_ark3), N 2420    ark3w  ARK3 warm-started (hfa.ark3_warm_class), N 2420
             ark4    foc.run_ark4 cold, N 1689
           A short untimed warm-up of the SAME runner at the SAME dt precedes each timed run (compiles outside the wall).
  ledgers  every stored TGC_64 row (lean job 1 run_ltj1t: g10_plain, RK3, RK4, ARK3, ARK4; g10_stop_fix run_g1s: g10s)
           -> one json of ledgers + errors (both norms), so the equal-error table can be recomputed.
  report   per scheme: in-run seconds / count per key against the old and the new table; fair unit prices (in-run);
           wall / priced (old, new, fair); the equal-error table at 1e-8, 3e-8, 1e-7 in both norms under the three price
           sets.  No bookkeeping in the ops-only HERMES column (norms of the rate / stop tests, admissible), start excluded
           there, warm-start residuals re-priced (old: one L_apply + axpy, as the audit; fair: the fitted c).
Commands
  python -B rcs.py stage   --out OUT --work W --case-root CR --src-out1 LEAN_OUT1 --src-pool LEAN_POOL     (no jax)
  <jax py> -B rcs.py imports                                    every real module of the job imported (abort fast)
  <jax py> -B rcs.py prices --out OUT --work W [--reps R]       the price table (GPU)
  <jax py> -B rcs.py run    --out OUT --work W --scheme S [--N n] [--old-out1 O1 --old-outg OG]   one timed rung (GPU)
  python -B rcs.py ledgers --out OUT --old-out1 O1 --old-outg OG                                      (no jax)
  python -B rcs.py report  --out OUT [--old-price CSV]                                                (no jax)
  <jax py> -B rcs.py smoke  --out O --work W [--schemes hermes,ark3]   CPU preflight on the TGV16 toy (real modules)
Env: LTJ_CASE_ROOT (ljc setup records), FOC_LASTFIELD / LTJ_MON / LTJ_DUMP (outputs), S5_SOLVE_TOL etc. as ltj_body.sh.
Memory (one process at a time): XLA_PYTHON_CLIENT_PREALLOCATE=false, XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 -- set here
before any import (shim: ltj_body.sh unsets the fraction; this job does not source it) and re-asserted before jax starts.
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time

MEM_FRACTION = "0.95"


def env_shim():
    """the memory environment of this job (one process on the card at a time); returns what was there before"""
    old = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = MEM_FRACTION
    return old


ENV_AT_START = env_shim()

# ---- no /orcd/pool reads (13 Nov: three steps blocked at 0 CPU on pool reads; overnight jobs read no pool paths).
# RCS_NO_POOL=1: every open / listdir / scandir of a path under POOL_PREFIX (symlinks resolved) raises at once and is
# logged, so a pool read fails fast with its path instead of blocking.  The stage (which reads the pool sources ONCE
# and localizes them) runs without it.
POOL_PREFIX = "/orcd/pool/"
POOL_HITS = []


def _pool_hook(event, args):
    if event not in ("open", "os.listdir", "os.scandir") or not args:
        return
    pth = args[0]
    if isinstance(pth, bytes):
        pth = pth.decode("utf-8", "replace")
    if not isinstance(pth, str) or not pth:
        return
    if pth.startswith(POOL_PREFIX) or (not pth.startswith(("/proc", "/sys", "/dev")) and
                                       os.path.realpath(pth).startswith(POOL_PREFIX)):
        POOL_HITS.append(pth)
        raise RuntimeError("RCS_NO_POOL: %s of a /orcd/pool path: %s" % (event, pth))


if os.environ.get("RCS_NO_POOL") == "1":
    import sys as _sys
    _sys.addaudithook(_pool_hook)

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
LTJ_CODE = os.path.join(S5, "lean_two_jobs", "code")
CAMP = "halves_fullT_vs_ark3_3d"                        # hfa.CAMPAIGN (the row folders of every lean job)
CASE = "TGC_64"
WIN = 29130                                             # the case's window (h_RK3), checked against the registry
RHEM3_SHA = "929b91d57d75c7687cc45cbd11f36300fd7c8b6a25b847ea79520b4112afb048"
SCHEMES = {
    "hermes": dict(N=339, runner="arm", arm="g10s_plain", comparator=None, variant=None,
                   words="HERMES: rhem3 preset g10s (the stop-fix rule), plain Picard + halves (hfa arm g10s_plain)"),
    "ark3": dict(N=2420, runner="ark3", comparator="ark3", variant="cold", words="ARK3 cold (s5_run.run_ark3)"),
    "ark3w": dict(N=2420, runner="ark3", comparator="ark3", variant="warm",
                  words="ARK3 warm-started stage solves (hfa.ark3_warm_class)"),
    "ark4": dict(N=1689, runner="ark4", comparator="ark4", variant="cold", words="ARK4 cold (foc.run_ark4)"),
    "rk3": dict(N=29123, runner="rk3", comparator="rk3", variant="cold", words="RK3 (s5_run.run_rk3, fused jitted step)"),
    "rk4": dict(N=26266, runner="rk4", comparator="rk4", variant="cold", words="RK4 (foc.run_rk4, fused jitted step)"),
}
ORDER = ("hermes", "ark3", "ark3w", "ark4", "rk3", "rk4")
WARMUP_STEPS = {"hermes": 4, "ark3": 2, "ark3w": 3, "ark4": 2, "rk3": 2, "rk4": 2}
# the price families: (scheme dt from N, shift, kind) -- the shifts are read from the scheme modules at run time
FAMILIES = (("hermes_r", "hermes", "G1", "r"), ("hermes_c", "hermes", "G2", "c"), ("ark3_r", "ark3", "A3G", "r"),
            ("ark4_r", "ark4", "A4G", "r"))
TABLE_OF = {"hermes": (("hermes_r", "joint"), ("hermes_c", "joint")), "ark3": (("ark3_r", "cold"),),
            "ark3w": (("ark3_r", "joint"),), "ark4": (("ark4_r", "cold"),), "rk3": (), "rk4": ()}
# warm-started schemes: the joint fit (cold + warm points; c = the guess's residual); cold schemes: the cold fit
TOLS = (1e-12, 1e-11, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8)
SOLVE_REPS = 5
SETUP_REPS = 5
INFO = ("vcycle_r", "vcycle_c", "vcycle_pair_r", "vcycle_pair_c", "warm_resid_r", "warm_resid_c")
ALIAS = {"f_fd": "f", "f_fd_base": "f", "fdnorm[n=1310720]": "norm[n=1310720]"}
BOOKKEEPING = ("admissible", "norm[n=1310720]")          # rate / stop-test norms and the admissibility test (ops-only)
TARGETS = (1e-8, 3e-8, 1e-7)
NORMS = (("err_T_rel_l2", "relative l2"), ("err_T_scheme_norm", "scheme norm"))
HERMES_GOOD = (929, 663, 474, 339, 242, 173)             # the audit's interpolation rungs (no fallback-only rungs)
OLD_ROWS = {"hermes": ("g", "runs/g10s_plain__T29130/TGC_64_N%04d.json"),
            "ark3": ("1", "ark3/TGC_64__T29130/N%05d.json"), "ark3w": None,
            "ark4": ("1", "cmp/ark4/TGC_64__T29130/N%05d.json"), "rk3": ("1", "cmp/rk3/TGC_64__T29130/N%05d.json"),
            "rk4": ("1", "cmp/rk4/TGC_64__T29130/N%05d.json")}


class Refused(Exception):
    pass


def say(msg):
    print("[rcs %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = "%s.tmp.%d" % (p, os.getpid())
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=repr)
        fh.write("\n")
    os.replace(tmp, p)


def rjson(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def rroot(out):
    return os.path.join(out, "json", "rcs")


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


# ------------------------------------------------------------------------------------------------ pure numerics
def lstsq_fit(ts, ks, ws=None):
    """least squares t = a + b k (+ c w when ws is given and varies): dict(a, b, c, r2, n, rel_resid_med, rule).
    Pure python (normal equations, 2x2 or 3x3).  Degenerate k spread: a = 0, b = median t / k (said so)."""
    n = len(ts)
    out = dict(n=n, a=None, b=None, c=None, r2=None, rel_resid_med=None, rule="")
    if n == 0:
        out["rule"] = "no points"
        return out
    use_w = ws is not None and len(set(ws)) > 1
    cols = [[1.0] * n, [float(k) for k in ks]] + ([[float(w) for w in ws]] if use_w else [])
    m = len(cols)
    A = [[sum(cols[i][r] * cols[j][r] for r in range(n)) for j in range(m)] for i in range(m)]
    y = [sum(cols[i][r] * ts[r] for r in range(n)) for i in range(m)]
    sol = _solve(A, y)
    mk = sum(ks) / n
    if sol is None or len(set(ks)) < 2 or sum((k - mk) ** 2 for k in ks) == 0:
        pos = [t / k for t, k in zip(ts, ks) if k > 0]
        out.update(a=0.0, b=median(pos) if pos else None, rule="no iteration spread: a = 0, b = median t / k")
        return out
    a, b = sol[0], sol[1]
    c = sol[2] if use_w else None
    fit = [a + b * k + ((c * w) if use_w else 0.0) for k, w in zip(ks, ws if use_w else [0] * n)]
    mt = sum(ts) / n
    sst = sum((t - mt) ** 2 for t in ts)
    sse = sum((t - f) ** 2 for t, f in zip(ts, fit))
    out.update(a=a, b=b, c=c, r2=(1.0 - sse / sst) if sst > 0 else None,
               rel_resid_med=median([abs(t - f) / t for t, f in zip(ts, fit) if t > 0]),
               rule="least squares t = a + b k%s over %d solves" % (" + c warm" if use_w else "", n))
    return out


def _solve(A, y):
    """Gauss elimination with partial pivoting (tiny systems); None when singular"""
    m = len(y)
    M = [list(r) + [y[i]] for i, r in enumerate(A)]
    for i in range(m):
        p = max(range(i, m), key=lambda r: abs(M[r][i]))
        if abs(M[p][i]) < 1e-300:
            return None
        M[i], M[p] = M[p], M[i]
        for r in range(m):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [x - f * z for x, z in zip(M[r], M[i])]
    return [M[i][m] / M[i][i] for i in range(m)]


def priced(ledger, prices, warm_resid=None, ops_only=False):
    """T_model = sum_k n_k pi_k (s) over the ledger.  INFO keys never priced; aliases f_fd(_base) -> f, fdnorm -> norm.
    warm_resid {kind: price}: the warm-start residual applications (counted in gmres_it_<kind> AND in warm_resid_<kind>)
    re-priced: gmres_it count minus warm_resid count at the iteration price, warm_resid count at warm_resid[kind].
    A key with its own price is priced at it; else through ALIAS (the old table has no f_fd / fdnorm rows).
    ops_only: the bookkeeping keys (BOOKKEEPING) dropped.  Returns (seconds, sorted missing keys)."""
    tot, miss = 0.0, set()
    L = dict(ledger or {})
    for kind, pw in (warm_resid or {}).items():
        nw = int(L.get("warm_resid_" + kind, 0) or 0)
        if nw and ("gmres_it_" + kind) in L and pw is not None:
            L["gmres_it_" + kind] = L["gmres_it_" + kind] - nw
            tot += nw * pw
    for k, v in L.items():
        if k in INFO or (ops_only and ALIAS.get(k, k) in BOOKKEEPING):
            continue
        kk = k if prices.get(k) is not None else ALIAS.get(k, k)
        if kk not in prices or prices[kk] is None:
            miss.add(k)
            continue
        tot += float(v) * float(prices[kk])
    return tot, sorted(miss)


def loglin(x1, y1, x2, y2, x):
    f = math.log(x / x1) / math.log(x2 / x1)
    return math.exp(math.log(y1) + f * math.log(y2 / y1))


def eq_hermes(rows, t, key, cost):
    """HERMES at error t: log-log interpolation in error between the bracketing rungs of HERMES_GOOD (the audit's rule);
    cost(row) -> seconds.  None when t is not bracketed."""
    pts = sorted([(float(r[key]), int(r["N"]), r) for r in rows if int(r["N"]) in HERMES_GOOD and fin(r.get(key))
                  and r.get(key) > 0])
    for (e1, n1, r1), (e2, n2, r2) in zip(pts, pts[1:]):
        if e1 <= t <= e2:
            return dict(N=loglin(e1, n1, e2, n2, t), cost=loglin(e1, cost(r1), e2, cost(r2), t),
                        how="interpolated (rungs %d / %d)" % (n2, n1))
    return None


def eq_comp(scheme, rows, t, key, cost):
    """a comparator at error t (the audit's eq2 rule): RK3 / RK4 = the smallest measured N meeting t (MEASURED when
    N - 1 misses, else a bracket); ARK3 / ARK4 = MEASURED pair, else log-log interpolation / extrapolation in error"""
    rs = sorted([r for r in rows if fin(r.get(key)) and r.get(key) > 0 and r.get("completed")], key=lambda r: r["N"])
    byN = {int(r["N"]): r for r in rs}
    meet = [r for r in rs if r[key] <= t]
    explicit = scheme in ("rk3", "rk4")
    if not meet:
        if explicit or len(rs) < 2:
            return None
        lad = sorted(rs, key=lambda r: r[key])
        a = lad[0]
        bs = [r for r in lad if r["N"] < a["N"] / 1.1]
        if not bs:
            return None
        b = bs[0]
        p = math.log(b[key] / a[key]) / math.log(a["N"] / b["N"])
        return dict(N=loglin(a[key], a["N"], b[key], b["N"], t), cost=loglin(a[key], cost(a), b[key], cost(b), t),
                    how="EXTRAPOLATED (order %.2f from runs %d / %d)" % (p, a["N"], b["N"]))
    ch = meet[0]
    m1 = byN.get(int(ch["N"]) - 1)
    if explicit:
        lower = [r for r in rs if r["N"] < ch["N"]]
        how = "MEASURED" if (m1 and m1[key] > t) else "bracket (%s, %d]" % (
            max(int(r["N"]) for r in lower) if lower else "-", ch["N"])
        return dict(N=ch["N"], cost=cost(ch), how=how)
    if m1 and m1[key] > t:
        return dict(N=ch["N"], cost=cost(ch), how="MEASURED")
    lad = sorted(rs, key=lambda r: r[key])
    for a, b in zip(lad, lad[1:]):
        if a[key] <= t <= b[key]:
            return dict(N=loglin(a[key], a["N"], b[key], b["N"], t), cost=loglin(a[key], cost(a), b[key], cost(b), t),
                        how="INTERPOLATED (runs %d / %d)" % (a["N"], b["N"]))
    a, b = lad[-2], lad[-1]
    p = math.log(b[key] / a[key]) / math.log(a["N"] / b["N"])
    return dict(N=loglin(a[key], a["N"], b[key], b["N"], t), cost=loglin(a[key], cost(a), b[key], cost(b), t),
                how="EXTRAPOLATED (order %.2f from runs %d / %d)" % (p, a["N"], b["N"]))


def solve_stats(recs):
    """the in-run shifted solves of one run, grouped by (kind, warm, tolerance given): count, iterations, wall, the
    fit t = a + b k (+ c r0) on the solve time NET of its fresh set-up (r0 = 1 when a guess was tried: one operator
    application for its residual, whether the guess was kept or not), and the set-ups apart"""
    groups = {}
    for r in recs:
        g = (r.get("g"), "warm" if r.get("warm") else "cold", "tol" if r.get("tol") is not None else "default")
        groups.setdefault(g, []).append(r)
    out = {}
    for (kind, w, tl), rs in sorted(groups.items()):
        ts = [float(r["wall_s"]) - float(r.get("rcs_setup_s") or 0.0) for r in rs]
        ks = [int(r.get("vcycles") or 0) for r in rs]
        ws = [int(r.get("nA_r0") or 0) for r in rs] if w == "warm" else None   # the guess's residual application
        fit = lstsq_fit(ts, ks, ws)
        su = [float(r["rcs_setup_s"]) for r in rs if r.get("rcs_fresh")]
        tols = [float(r["tol"]) for r in rs if r.get("tol") is not None]
        out["%s|%s|%s" % (kind, w, tl)] = dict(
            n=len(rs), its_total=sum(ks), its_mean=sum(ks) / len(ks), its_min=min(ks), its_max=max(ks),
            wall_total_s=sum(float(r["wall_s"]) for r in rs), solve_net_mean_s=sum(ts) / len(ts),
            fit=fit, n_fresh_setup=len(su), setup_mean_s=(sum(su) / len(su)) if su else None,
            n_warm_used=sum(1 for r in rs if r.get("warm_used")), n_resid=sum(int(r.get("nA_r0") or 0) for r in rs),
            tol_min=min(tols) if tols else None, tol_max=max(tols) if tols else None,
            tol_hist={("%.0e" % t): n for t, n in _hist([float("%.1g" % x) for x in tols]).items()} if tols else None)
    return out


def compile_seconds(comp):
    """the backend compile seconds of the jax.monitoring events (one event per compile); the sum of every compile-like
    event when no backend event was seen"""
    be = [v[1] for k, v in comp.items() if "backend_compile" in k]
    return sum(be) if be else sum(v[1] for v in comp.values())


def _hist(xs):
    h = {}
    for x in xs:
        h[x] = h.get(x, 0) + 1
    return dict(sorted(h.items()))


# ------------------------------------------------------------------------------------------------ stage (no jax)
def stage(a):
    """this job's roots from lean job 1 (read-only sources; idempotent; never overwrites).
    The lean reference GRID (work/run_ltj1t/reference/TGC_64, 292 h4 files) is no longer on the pool (the folder was
    emptied 12 Nov 01:54); the start state (reference_start) is there.  The error at T needs only the state at T, and
    lean job 1's RK3 run at h_RK3/4 (N = 4 W) IS the reference's own computation (its stored error at T is exactly 0.0 in
    both norms): its stored last field is written as WORK/reference/TGC_64/h4_<W>.npy and its sha256 compared with the
    record's h4_<W> entry (equal = the reference file restored bit for bit).  OUT gets a DERIVED copy of the reference
    record: grid {0, W} only (the start file and the restored T file), files_written = the restored file, every change
    listed under rcs_derived.  The TGC_64 setup records are copied to the case root."""
    import numpy as np
    src_j = os.path.join(a.src_out1, "json", CAMP, "reference", "%s.json" % CASE)
    dst_j = os.path.join(a.out, "json", CAMP, "reference", "%s.json" % CASE)
    if not os.path.isfile(src_j):
        raise Refused("no reference record %s" % src_j)
    rec = rjson(src_j)
    W = int(rec["window"])
    fw = rec.get("files_written_sha256") or {}
    want = fw.get(str(W)) or fw.get(W) or {}
    row_p = os.path.join(a.src_out1, "json", CAMP, "cmp", "rk3", "%s__T%d" % (CASE, W), "N%05d.json" % (4 * W))
    if not os.path.isfile(row_p):
        raise Refused("no RK3 h/4 run %s" % row_p)
    r4 = rjson(row_p)
    lf = r4.get("last_field") or {}
    if not (r4.get("completed") and r4.get("err_T_rel_l2") == 0.0 and r4.get("err_T_scheme_norm") == 0.0
            and lf.get("saved") and os.path.isfile(lf.get("path") or "")):
        raise Refused("the RK3 h/4 run %s is not the reference at T (errors %r / %r, last field %s)" % (
            row_p, r4.get("err_T_rel_l2"), r4.get("err_T_scheme_norm"), lf.get("path")))
    items = []
    lf_sha = sha_file(lf["path"])
    dst_T = os.path.join(a.work, "reference", CASE, "h4_%06d.npy" % W)
    if not os.path.exists(dst_T):
        z = np.load(lf["path"])
        u = np.ascontiguousarray(z["u"])
        if u.dtype != np.float64 or u.ndim != 4:
            raise Refused("last field %s: dtype %s, shape %s" % (lf["path"], u.dtype, u.shape))
        os.makedirs(os.path.dirname(dst_T), exist_ok=True)
        tmp = dst_T[:-4] + ".tmp.%d.npy" % os.getpid()
        np.save(tmp, u)
        os.replace(tmp, dst_T)
        items.append(dict(kind="restore", src=lf["path"], dst=dst_T, status="new"))
    else:
        items.append(dict(kind="restore", src=lf["path"], dst=dst_T, status="exists"))
    t_sha = sha_file(dst_T)
    bit = bool(want.get("sha256")) and t_sha == want["sha256"]
    if not bit:
        say("WARN (record only): the restored h4_%06d.npy sha %s is not the record's %s (npy header?); the state is the "
            "RK3 h/4 run's last field (error 0.0 against the reference at T)" % (W, t_sha[:12], str(want.get("sha256"))[:12]))
    der = json.loads(json.dumps(rec))
    der["grid"] = [c for c in rec["grid"] if int(c) in (0, W)]
    der["files_written_sha256"] = {str(W): dict(path=dst_T, sha256=t_sha)}
    der = localize(der, a.local, items) if getattr(a, "local", None) else der
    der["rcs_derived"] = dict(
        source_record=src_j, source_record_sha256=sha_file(src_j), grid_was=len(rec["grid"]), grid_now=der["grid"],
        T_file=dst_T, T_file_sha256=t_sha, T_file_from=lf["path"], T_file_from_sha256=lf_sha,
        T_file_from_sha256_recorded=lf.get("sha256"), T_run=row_p, T_run_errors=[r4.get("err_T_rel_l2"),
                                                                                  r4.get("err_T_scheme_norm")],
        record_sha256_of_T_file=want.get("sha256"), bit_identical_to_the_reference_file=bit,
        files_written_was=want.get("path"),
        rule="the lean reference grid is gone from the pool (12 Nov); errors are measured at T only (and c 0)")
    blob = json.dumps(der, indent=1, default=repr) + "\n"
    if os.path.exists(dst_j):
        if open(dst_j, encoding="utf-8").read() != blob:
            raise Refused("%s exists and differs from the derived record" % dst_j)
        items.append(dict(kind="derived", src=src_j, dst=dst_j, status="exists"))
    else:
        os.makedirs(os.path.dirname(dst_j), exist_ok=True)
        tmp = "%s.tmp.%d" % (dst_j, os.getpid())
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(blob)
        os.replace(tmp, dst_j)
        items.append(dict(kind="derived", src=src_j, dst=dst_j, status="new"))
    cs = os.path.join(a.src_pool, "cases", "run_ltj1t", CASE)
    if not os.path.isdir(cs):
        raise Refused("no lean setup folder %s" % cs)
    for root, _ds, fs in os.walk(cs):
        for f in sorted(fs):
            if ".tmp" in f:
                continue
            sp = os.path.join(root, f)
            items.append(_copy(sp, os.path.join(a.case_root, CASE, os.path.relpath(sp, cs))))
    if getattr(a, "local", None):                       # the job's case root: the copies with every pool path localized
        loc_root = a.case_root.rstrip("/\\") + "_local"
        for root, _ds, fs in os.walk(os.path.join(a.case_root, CASE)):
            for f in sorted(fs):
                sp = os.path.join(root, f)
                dp = os.path.join(loc_root, os.path.relpath(sp, a.case_root))
                os.makedirs(os.path.dirname(dp), exist_ok=True)
                if f.endswith(".json"):
                    blob_ = json.dumps(localize(rjson(sp), a.local, items), indent=1, default=repr) + "\n"
                    tmp_ = "%s.tmp.%d" % (dp, os.getpid())
                    with open(tmp_, "w", encoding="utf-8", newline="\n") as fh:
                        fh.write(blob_)
                    os.replace(tmp_, dp)
                elif not (os.path.exists(dp) and sha_file(dp) == sha_file(sp)):
                    shutil.copyfile(sp, dp + ".tmp")
                    os.replace(dp + ".tmp", dp)
        if getattr(a, "old_price", None):
            items.append(dict(kind="old_price", src=a.old_price, dst=_local_file(a.old_price, a.local, items), status="copied"))
        left = sorted(set(x for k_, v_ in der.items() if k_ != "rcs_derived" for x in _strings(v_)
                           if x.startswith(POOL_PREFIX) and os.path.exists(x)))   # rcs_derived = provenance only
        if left:
            raise Refused("pool paths left in the derived record: %s" % left[:5])
    st = der.get("start") or {}
    miss = [p_ for p_ in (st.get("path"), der.get("base_dir")) if p_ and not os.path.exists(p_)]
    if miss:
        raise Refused("the reference start is missing: %s" % miss)
    wjson(os.path.join(rroot(a.out), "stage", "STAGE_%s.json" % (os.environ.get("SLURM_JOB_ID") or "nojob")),
          dict(utc=utc(), items=items, sources=dict(out1=a.src_out1, pool=a.src_pool), T_restored_bit_identical=bit,
               rule="read-only sources; copies tmp + rename, never overwritten (sha-compared when present)"))
    say("stage: %d items (%d new); T file restored bit for bit: %s" % (
        len(items), sum(1 for x in items if x.get("status") == "new"), bit))
    return 0


LOCAL_DIR_MAX = 300 << 20                              # a referenced pool DIRECTORY is copied when at most 300 MB


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


def _local_path(pth, local):
    return os.path.join(local, pth[len(POOL_PREFIX):])


def _local_file(src, local, items):
    """src (a pool file) copied byte for byte to local/<path below /orcd/pool/>, sha256 checked; the copy's path"""
    dst = _local_path(src, local)
    h = sha_file(src)
    if os.path.exists(dst):
        if sha_file(dst) != h:
            raise Refused("%s exists and differs from %s" % (dst, src))
        items.append(dict(kind="local", src=src, dst=dst, status="exists", sha256=h))
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = "%s.tmp.%d" % (dst, os.getpid())
    shutil.copyfile(src, tmp)
    if sha_file(tmp) != h:
        raise Refused("copy of %s does not match its sha256" % src)
    os.replace(tmp, dst)
    items.append(dict(kind="local", src=src, dst=dst, status="new", sha256=h, size=os.path.getsize(dst)))
    return dst


def localize(o, local, items):
    """every string of o naming an EXISTING /orcd/pool file (or a directory of at most LOCAL_DIR_MAX) replaced by its
    scratch copy (made here, sha256 checked); strings naming nothing that exists (provenance of deleted files) are kept"""
    if isinstance(o, dict):
        return {k: localize(v, local, items) for k, v in o.items()}
    if isinstance(o, list):
        return [localize(v, local, items) for v in o]
    if isinstance(o, str) and o.startswith(POOL_PREFIX):
        if os.path.isfile(o):
            return _local_file(o, local, items)
        if os.path.isdir(o):
            fs = [os.path.join(r_, f_) for r_, _d, ff in os.walk(o) for f_ in ff if ".tmp" not in f_]
            if sum(os.path.getsize(f_) for f_ in fs) <= LOCAL_DIR_MAX:
                for f_ in fs:
                    _local_file(f_, local, items)
                os.makedirs(_local_path(o, local), exist_ok=True)
                return _local_path(o, local)
            items.append(dict(kind="local_dir_skipped", src=o, note="larger than LOCAL_DIR_MAX"))
    return o


def wirecheck(a):
    """CPU check of the REAL case under RCS_NO_POOL=1: ljc wiring, smooth flux, the derived reference record, one f,
    the T state, one RK3 step -- every file the job's table process opens before timing; a pool open raises"""
    if os.environ.get("RCS_NO_POOL") != "1":
        raise Refused("wirecheck needs RCS_NO_POOL=1")
    L = _stack(True)
    import nnj  # noqa: F401  (FIRST: no jax before it)
    L.S.patch(a.out)
    from integrators.tools import ledger3d as LG
    from integrators.baseline import rk3 as RK
    import jax
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE, window=None, toy_base=None, grid_every=None)
    case, rf, _r, _l = L.F._wire(ns)
    LG.block(case.prob.f(case.u0, 0.0))
    uT = rf.state(int(case.spec["cend"]))
    st = RK.make_rk3(case.prob._f, jit=jax.jit)
    LG.block(st(case.u0, float(case.h)))
    say("wirecheck: TGC_64 built (window %s, h %r), f and one RK3 step finite, T state %s; pool opens: %d" % (
        case.spec["cend"], case.h, uT is not None, len(POOL_HITS)))
    return 0 if (uT is not None and not POOL_HITS) else 1


def _copy(src, dst):
    if os.path.exists(dst):
        if sha_file(src) != sha_file(dst):
            raise Refused("%s exists and differs from %s" % (dst, src))
        return dict(kind="copy", src=src, dst=dst, status="exists")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = "%s.tmp.%d" % (dst, os.getpid())
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dict(kind="copy", src=src, dst=dst, status="new", size=os.path.getsize(dst), sha256=sha_file(dst))


# ------------------------------------------------------------------------------------------------ jax side: wiring
def _stack(real):
    """ltj's import chain (the stamped tree first on sys.path); real: ltj job 1 wired (ljc case, smooth flux, smooth
    positivity, probe) -- the production path of the lean job; else (smoke) the hfa toy path"""
    if LTJ_CODE not in sys.path:
        sys.path.insert(0, LTJ_CODE)
    import ltj as L
    L.STATE["cmd"] = "rcs"
    if real:
        L.wire("1")
    return L


def _jax_env_check():
    """the memory env re-asserted before jax starts a backend (an import may have touched it); returns the record"""
    seen = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    env_shim()
    return dict(at_process_start=ENV_AT_START, after_imports=seen,
                now={k: os.environ.get(k) for k in seen}, reasserted=seen != {k: os.environ.get(k) for k in seen})


class Probe:
    """the in-run timers of one process: TIMER (ledger3d.SyncTimer, enabled) for the scheme primitives; OBS for the
    observers; CAP for the shifted-solve records; SET for the fresh set-ups; COMP for compile seconds"""

    def __init__(self, LG):
        self.LG = LG
        self.timer = LG.SyncTimer(True)
        self.obs = {}
        self.cap, self.cap_on = [], False
        self.sc = {"depth": 0, "setup_s": 0.0, "fresh": False, "n_setup": 0, "t_setup": 0.0}
        self.comp = {}
        self.odepth = 0

    def reset(self):
        self.timer.t.clear()
        self.timer.n.clear()
        self.obs.clear()
        self.cap[:] = []
        self.sc.update(n_setup=0, t_setup=0.0)
        self.comp.clear()

    def tob(self, key, fn, *a, **k):
        """an observer call timed; one inside another observer (the reference load inside the error) is kept under
        its own '(nested)' key and never added to the observer total"""
        if self.odepth:
            key += " (nested)"
        self.odepth += 1
        t1 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            self.odepth -= 1
            o = self.obs.setdefault(key, [0, 0.0])
            o[0] += 1
            o[1] += time.perf_counter() - t1


_PROBE = [None]


def get_probe(LG):
    """ONE Probe per process: the class-level hooks close over it (the CPU smoke runs several schemes in one process)"""
    if _PROBE[0] is None:
        _PROBE[0] = Probe(LG)
    _PROBE[0].reset()
    _PROBE[0].cap_on = False
    return _PROBE[0]


def install_probe(P, case, L, H, NJ, JH):
    """every hook in-process (class / module attributes of THIS process only; no file changed)"""
    LG = P.LG
    # shifted solves: the record of each outermost solve gets its fresh set-up time (L3D._setup on a new key)
    if not getattr(JH.L3D, "_rcs", False):
        o_setup = JH.L3D._setup

        def setup_t(self, g, dt):
            if (complex(g), float(dt)) in self.dS:
                return o_setup(self, g, dt)
            t1 = time.perf_counter()
            out = o_setup(self, g, dt)
            LG.block(out)
            d = time.perf_counter() - t1
            P.sc["setup_s"] += d
            P.sc["fresh"] = True
            P.sc["n_setup"] += 1
            P.sc["t_setup"] += d
            return out

        def wrap(fn, name):
            def w(self, *a_, **k_):
                outer = P.sc["depth"] == 0
                if outer:
                    P.sc["setup_s"], P.sc["fresh"] = 0.0, False
                P.sc["depth"] += 1
                try:
                    out = fn(self, *a_, **k_)
                finally:
                    P.sc["depth"] -= 1
                if outer:
                    ss = getattr(self.p, "solves", None)
                    if ss:
                        ss[-1]["rcs_setup_s"] = P.sc["setup_s"]
                        ss[-1]["rcs_fresh"] = P.sc["fresh"]
                        ss[-1]["rcs_fn"] = name
                return out
            return w
        JH.L3D._setup = setup_t
        for nm in ("solve", "solve_x0", "solve_tx"):
            if hasattr(JH.L3D, nm):
                setattr(JH.L3D, nm, wrap(getattr(JH.L3D, nm), nm))
        JH.L3D._rcs = True
    # the per-run solve records: prob.take() returns them to the runners; a copy is kept while P.cap_on
    pr = case.prob
    if not getattr(pr, "_rcs_take", False):
        o_take = pr.take

        def take():
            s = o_take()
            if P.cap_on:
                P.cap.extend(s)
            return s
        pr.take = take
        pr._rcs_take = True
    # observers: the per-step probe (ltj Monitor), the error on the grid (hfa Ref), the CFL of every observed state
    if not getattr(L.Monitor, "_rcs", False):
        o_obs = L.Monitor.observe
        L.Monitor.observe = lambda self, t, u, extra=None: P.tob("monitor_probe", o_obs, self, t, u, extra)
        L.Monitor._rcs = True
    if not getattr(H.Ref, "_rcs", False):
        o_err, o_state = H.Ref.err, H.Ref.state
        H.Ref.err = lambda self, c, u: P.tob("err_eval", o_err, self, c, u)
        H.Ref.state = lambda self, c: P.tob("ref_state_load", o_state, self, c)
        H.Ref._rcs = True
    if not getattr(NJ.acfl, "_rcs", False):
        o_acfl = NJ.acfl

        def acfl(case_, u, dt):
            return P.tob("acfl_obs", o_acfl, case_, u, dt)
        acfl._rcs = True
        NJ.acfl = acfl
    # compile seconds (record only): jax.monitoring duration events with 'compile' in the name
    try:
        import jax.monitoring as jm

        def lis(event, duration, **_k):
            if "compil" in str(event):
                c = P.comp.setdefault(str(event), [0, 0.0])
                c[0] += 1
                c[1] += float(duration)
        jm.register_event_duration_secs_listener(lis)
        return "jax.monitoring listener installed"
    except Exception as ex:                              # noqa: BLE001  record only
        return "no compile listener (%s: %s)" % (type(ex).__name__, ex)


def install_scheme_timers(P, scheme, case, NJ, H):
    """the schemes' own SyncTimer hooks, enabled; RK3 / RK4: the fused jitted step timed per step"""
    import jax
    if scheme == "hermes":
        if not getattr(NJ.scheme, "_rcs", False):
            o = NJ.scheme

            def scheme_t(case_, **kw):
                sch = o(case_, **kw)
                sch.timer = P.timer                     # rhem3.RHEM3: self.timer = SyncTimer(timing); swapped, enabled
                return sch
            scheme_t._rcs = True
            NJ.scheme = scheme_t
    elif scheme in ("ark3", "ark3w"):
        from integrators.baseline import ark3 as A3m
        if not getattr(A3m.ARK3, "_rcs", False):
            base = A3m.ARK3

            class ARK3T(base):
                _rcs = True

                def __init__(self, prob, ledger=None, timer=None):
                    base.__init__(self, prob, ledger=ledger, timer=P.timer)
            A3m.ARK3 = ARK3T                            # BEFORE foc._ark3_runner (warm / capture subclass this one)
    elif scheme == "ark4":
        from integrators.baseline import ark4 as A4m
        if not getattr(A4m.ARK4, "_rcs", False):
            base4 = A4m.ARK4

            class ARK4T(base4):
                _rcs = True

                def __init__(self, prob, ledger=None, timer=None):
                    base4.__init__(self, prob, ledger=ledger, timer=P.timer)
            A4m.ARK4 = ARK4T
    elif scheme == "rk3":
        from integrators.baseline import rk3 as RK
        s0 = RK.make_rk3(case.prob._f, jit=jax.jit)     # s5_run.run_rk3's own step (one per process)
        case._rk3_step = lambda u, dt: P.timer.time("step[rk3]", s0, u, dt)
    elif scheme == "rk4":
        from integrators.baseline import rk4 as RK4
        s0 = RK4.make_rk4(case.prob._f, jit=jax.jit)    # foc.run_rk4's own step
        case._rk4_step = lambda u, dt: P.timer.time("step[rk4]", s0, u, dt)


def make_runner(scheme, case, H, F, NJ, mon, rf):
    """(runner name, aid) with S5R.RUNNERS[name] registered exactly as hfa.arms / foc.retime register theirs"""
    S5R = NJ.S5R
    spec = SCHEMES[scheme]
    if spec["runner"] == "arm":
        aspec = H.ARMS[spec["arm"]]
        aid = H.arm_id(spec["arm"], "")
        W = int(case.spec["cend"])
        if W != H.WINDOW:
            aid = "%s__T%d" % (aid, W)
        H._CUR.update(refgen=H.make_refgen(case, rf), case=case, rf=rf)
        H.wire_scheme()
        H._CUR["substep_net"] = aspec["substep_net"]
        H._CUR["arm_opts"] = dict(aspec.get("opts") or {})
        key = "hfa_" + aid
        NJ.ARM_NETS[key] = (None, None)
        NJ.ARM_WORDS[key] = aspec["words"]
        S5R.RUNNERS["rhem3_" + key] = H.watched(case, lambda c_, M_, obs=None: NJ.run_arm(c_, M_, key, {}, obs=obs), mon)
        return "rhem3_" + key, aid
    variant = spec["variant"]
    if spec["runner"] == "ark3":
        run = F._ark3_runner(variant)
    elif spec["runner"] == "rk3":
        run = S5R.RUNNERS["rk3"]
    elif spec["runner"] == "rk4":
        run = F.run_rk4
    else:
        run = F.run_ark4
    name = "rcs_" + scheme
    S5R.RUNNERS[name] = H.watched(case, run, mon)
    return name, F.sub(spec["comparator"], variant)


def row_path(out, scheme, aid, N, win):
    spec = SCHEMES[scheme]
    if spec["runner"] == "arm":
        return os.path.join(out, "json", CAMP, "runs", aid, "%s_N%04d.json" % (CASE_OF[0], int(N)))
    if spec["comparator"] == "ark3":
        sub = "%s__T%d" % (CASE_OF[0], int(win)) + ("__warm" if spec["variant"] == "warm" else "")
        return os.path.join(out, "json", CAMP, "ark3", sub, "N%05d.json" % int(N))
    return os.path.join(out, "json", CAMP, "cmp", aid, "%s__T%d" % (CASE_OF[0], int(win)), "N%05d.json" % int(N))


CASE_OF = [CASE]                                        # the case of this process (TGV16 in the CPU smoke)


def old_row(scheme, N, out1, outg):
    o = OLD_ROWS.get(scheme)
    if not o:
        return None, None
    root = outg if o[0] == "g" else out1
    if not root:
        return None, None
    p = os.path.join(root, "json", CAMP, o[1] % int(N))
    if not os.path.exists(p):
        return p, None
    d = rjson(p)
    keep = ("N", "Nt", "dt", "status", "completed", "err_T_rel_l2", "err_T_scheme_norm", "wall_single_s", "wall_cold_s",
            "wall_condition", "node", "job", "code_commit", "ledger", "last_field")
    return p, {k: d.get(k) for k in keep}


def compare_fields(p_new, p_old):
    """this run's state at T against the stored run's (np.savez_compressed key u): bit identity, max |diff|, rel l2"""
    if not (p_new and p_old and os.path.exists(p_new) and os.path.exists(p_old)):
        return dict(compared=False, new=p_new, old=p_old)
    import numpy as np
    a_ = np.load(p_new)["u"]
    b_ = np.load(p_old)["u"]
    if a_.shape != b_.shape:
        return dict(compared=True, same_shape=False)
    d = a_ - b_
    nb = float(np.sqrt(np.sum(b_ * b_)))
    return dict(compared=True, bit_identical=bool(np.array_equal(a_, b_)), max_abs_diff=float(np.max(np.abs(d))),
                rel_l2_diff=float(np.sqrt(np.sum(d * d))) / nb if nb > 0 else None, new=p_new, old=p_old)


def warmup(scheme, case, NJ, name, M, P):
    """the SAME runner at the SAME dt for a few steps, untimed and unobserved (compiles outside the timed wall); the
    timers / records it produced are reset; a failure is recorded, never fatal"""
    H_ = NJ
    spec0 = case.spec
    n = WARMUP_STEPS[scheme]
    t1 = time.perf_counter()
    err = None
    try:
        case.spec = dict(spec0, cend=float(n) * float(M))
        H_.S5R.RUNNERS[name](case, M)
    except Exception as ex:                              # noqa: BLE001  record only
        err = "%s: %s" % (type(ex).__name__, str(ex)[:300])
    finally:
        case.spec = spec0
    case.prob.take()
    P.reset()
    return dict(steps=n, wall_s=time.perf_counter() - t1, error=err)


def run(a, real=True):
    """one timed rung of one scheme (the production path), its timers, solve records and observers -> rcs/runs/<s>.json"""
    scheme = a.scheme
    if scheme not in SCHEMES:
        raise Refused("--scheme %s is not one of %s" % (scheme, list(SCHEMES)))
    N = int(a.N or SCHEMES[scheme]["N"])
    rp = os.path.join(rroot(a.out), "runs", "%s.json" % scheme)
    if os.path.exists(rp) and rjson(rp).get("complete"):
        say("run %s: %s exists (complete): skipped" % (scheme, rp))
        return 0
    envrec = _jax_env_check()
    L = _stack(real)
    import nnj as NJ                                    # FIRST (no jax before it)
    S, F, H = L.S, L.F, L.H
    if real:
        S.patch(a.out)                                  # ltj.patch_x -> sfc -> foc -> lowq wrappers (+ probe, last field)
    from integrators.tools import ledger3d as LG
    from integrators.rhs import jaxfluids_heat as JH
    import jax
    P = get_probe(LG)
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE_OF[0], window=None, toy_base=None, grid_every=None)
    if real:
        case, rf, rrec, rel = F._wire(ns)
        if int(case.spec["cend"]) != WIN:
            raise Refused("%s window %s, expected %d" % (CASE, case.spec["cend"], WIN))
    else:
        ns.window = str(a.window)
        case, rf, rrec, rel = H.wire_case(ns, CASE_OF[0])
    hooks = install_probe(P, case, L, H, NJ, JH)
    install_scheme_timers(P, scheme, case, NJ, H)
    mon = H.new_mon()
    name, aid = make_runner(scheme, case, H, F, NJ, mon, rf)
    M = float(case.spec["cend"]) / N
    win = int(case.spec["cend"])
    path = row_path(a.out, scheme, aid, N, win)
    # pre-compile the observers on the start state (outside the wall): probe, CFL, the error at c 0
    pre = {}
    for k_, fn in (("probe", lambda: case.ltj_probe(case.u0) if getattr(case, "ltj_probe", None) else None),
                   ("acfl", lambda: NJ.acfl(case, case.u0, M * case.h)), ("err0", lambda: rf.err(0, case.u0))):
        try:
            t1 = time.perf_counter()
            LG.block(fn())
            pre[k_] = time.perf_counter() - t1
        except Exception as ex:                          # noqa: BLE001  record only
            pre[k_] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
    wu = warmup(scheme, case, NJ, name, M, P)
    say("run %s N %d: warm-up %d steps %.1f s (%s)" % (scheme, N, wu["steps"], wu["wall_s"], wu["error"] or "ok"))
    extra = dict(case=CASE_OF[0], arm=SCHEMES[scheme].get("arm") or SCHEMES[scheme]["comparator"],
                 arm_id=aid if scheme == "hermes" else None,
                 comparator=SCHEMES[scheme]["comparator"], variant=SCHEMES[scheme]["variant"], M=M, N=N, campaign=CAMP,
                 code_commit=H.code_commit(), window_h_rk3=win, job=os.environ.get("SLURM_JOB_ID"),
                 node=os.environ.get("SLURMD_NODENAME"), device=H.C.device(), solve_tol=os.environ.get("S5_SOLVE_TOL"),
                 path="rcs.py run: the runner inside s5_run.cell (repeats 0) through hfa.one_run (+ the ltj / sfc / foc "
                      "wrappers); in-run timers ON (one host sync per timed primitive)",
                 reference=dict(base_dir=rrec.get("base_dir"), c_base=rrec.get("c_base"),
                                own_error_at_T=rrec.get("own_error_at_T"), record_sha256=rrec.get("_record_sha256")),
                 recost=True)
    if SCHEMES[scheme]["comparator"] == "ark3":
        extra["ark3_variant"] = SCHEMES[scheme]["variant"]
    if scheme == "hermes":                              # hfa.arms' own extra keys of an arm row
        asp = H.ARMS[SCHEMES[scheme]["arm"]]
        eo = H.expected_options(asp)
        extra.update(arm_words=asp["words"], net=None, substep_net=asp["substep_net"],
                     fallback_schedule=eo.get("fallback_schedule"), warm_start=eo.get("warm_start"),
                     arm_options=dict(asp.get("opts") or {}), reference_key=rrec.get("_reference_key"))
    if scheme == "hermes":
        H._CUR["steps"] = []
        H._CUR["start_err"] = None
    P.reset()
    P.cap_on = True
    t0 = time.perf_counter()
    row, kind = H.one_run(case, name, M, N, mon, rel, extra)
    wall_proc = time.perf_counter() - t0
    case.prob.take()                                    # the records not yet taken by the runner
    P.cap_on = False
    if scheme == "hermes":
        row["steps_detail"] = H._CUR.get("steps") or []
        H._CUR["steps"] = None
        sch_ = H._CUR.get("sch")
        row["start_errors"] = H._CUR.get("start_err")
        if sch_ is not None and hasattr(sch_, "floor_knobs"):
            row["floor_knobs"] = dict(sch_.floor_knobs)
    try:
        row["ledger_check"] = F.ledger_check(SCHEMES[scheme]["comparator"], row) if SCHEMES[scheme]["comparator"] \
            else None
    except Exception as ex:                              # noqa: BLE001  record only
        row["ledger_check"] = "unavailable: %s" % ex
    row["wall_condition"] = os.environ.get("FOC_WALL_CONDITION") or "alone (rcs recost job)"
    H.wjson(path, row)
    so = row.get("scheme_options") or {}
    opt_check = None
    if scheme == "hermes":
        from integrators.scheme import rhem3 as R3
        want = dict(R3.PRESETS["g10s"])
        bad = {k: so.get(k) for k, v in want.items() if so.get(k) != v}
        opt_check = dict(preset=so.get("preset"), switches_not_effective=bad, ok=(so.get("preset") == "g10s" and not bad))
    tm = P.timer.summary()
    obs = {k: dict(n=v[0], total_s=v[1]) for k, v in P.obs.items()}
    old_p, old = old_row(scheme, N, getattr(a, "old_out1", None), getattr(a, "old_outg", None))
    lf_cmp = compare_fields((row.get("last_field") or {}).get("path"), ((old or {}).get("last_field") or {}).get("path"))
    rec = dict(
        scheme=scheme, words=SCHEMES[scheme]["words"], case=CASE_OF[0], N=N, M=M, dt=row.get("dt"), window=win,
        kind=kind, complete=(kind == "completed"), row_path=path, utc=utc(), job=os.environ.get("SLURM_JOB_ID"),
        node=os.environ.get("SLURMD_NODENAME"), device=H.C.device(), env=envrec, hooks=hooks, precompile=pre, warmup=wu,
        status=row.get("status"), completed=row.get("completed"), Nt=row.get("Nt"),
        err_T_rel_l2=row.get("err_T_rel_l2"), err_T_scheme_norm=row.get("err_T_scheme_norm"),
        wall_single_s=row.get("wall_single_s"), wall_process_s=wall_proc, ledger=row.get("ledger"),
        ledger_by_comp=row.get("ledger_by_comp"), counters=row.get("counters"), timers=tm, observers=obs,
        observers_total_s=sum(v[1] for k, v in P.obs.items() if "(nested)" not in k),
        timed_total_s=sum(v["total_s"] for v in tm.values()),
        compile_in_wall=dict((k, dict(n=v[0], s=v[1])) for k, v in P.comp.items()),
        compile_in_wall_s=compile_seconds(P.comp),
        setups=dict(n=P.sc["n_setup"], total_s=P.sc["t_setup"]), solves=solve_stats(P.cap), n_solve_records=len(P.cap),
        option_check=opt_check, old_row_path=old_p, old_row=old, last_field_vs_old=lf_cmp,
        same_errors_as_old=(bool(old) and repr(old.get("err_T_rel_l2")) == repr(row.get("err_T_rel_l2"))
                            and repr(old.get("err_T_scheme_norm")) == repr(row.get("err_T_scheme_norm"))),
        rule="timers: ledger3d.SyncTimer (block on every timed primitive's output); solves: per record wall_s from the "
             "adapter (net of a fresh set-up), fits t = a + b k (+ c warm); observers: the per-step probe, the error on "
             "the grid, the CFL of every observed state -- all inside wall_single_s")
    try:
        import jax as _j
        ms = _j.local_devices()[0].memory_stats() or {}
        rec["jax_peak_mib"] = int(ms.get("peak_bytes_in_use", 0)) // (1 << 20)
        rec["jax_bytes_limit_mib"] = int(ms.get("bytes_limit", 0)) // (1 << 20)
    except Exception:                                    # noqa: BLE001
        pass
    wjson(rp, rec)
    say("run %s N %d: %s, rel l2 %s, scheme %s, wall %.1f s (timed %.1f, observers %.1f, compile %.1f); old %s / %s" % (
        scheme, N, kind, rec["err_T_rel_l2"], rec["err_T_scheme_norm"], rec["wall_single_s"] or float("nan"),
        rec["timed_total_s"], rec["observers_total_s"], rec["compile_in_wall_s"],
        (old or {}).get("err_T_rel_l2"), (old or {}).get("wall_single_s")))
    return 0 if kind == "completed" else 1


# ------------------------------------------------------------------------------------------------ prices
def prices(a, real=True):
    """the price table at the runs' start state and their own dt (see the module doc); rcs/prices/TGC_64.json + one
    prices3d-format csv per scheme"""
    pj = os.path.join(rroot(a.out), "prices", "%s.json" % CASE_OF[0])
    if os.path.exists(pj) and rjson(pj).get("complete"):
        say("prices: %s exists" % pj)
        return 0
    envrec = _jax_env_check()
    L = _stack(real)
    import nnj as NJ
    S, F, H = L.S, L.F, L.H
    if real:
        S.patch(a.out)
    from integrators.tools import ledger3d as LG, prices3d as PZ
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import ark3 as A3m, ark4 as A4m
    import jax.numpy as jnp
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE_OF[0], window=None, toy_base=None, grid_every=None)
    if real:
        case, rf, rrec, rel = F._wire(ns)
    else:
        ns.window = str(a.window)
        case, rf, rrec, rel = H.wire_case(ns, CASE_OF[0])
    prob, u0 = case.prob, case.u0
    W = float(case.spec["cend"])
    dts = {s: W * case.h / float(SCHEMES[s]["N"] if real else a.toy_N.get(s, 2)) for s in ("hermes", "ark3", "ark4")}
    t0 = time.perf_counter()
    keys, _ = PZ.price_keys(prob, u0, dts["hermes"])
    if getattr(case, "ltj_probe", None) is not None:
        keys["monitor_probe"] = lambda: case.ltj_probe(u0)
    keys["acfl_obs"] = lambda: NJ.acfl(case, u0, dts["hermes"])
    keys["err_eval"] = lambda: rf.err(0, u0)
    raw = {}
    meas = PZ.measure(keys, raw)
    shifts = {"G1": float(R3.G1), "G2": complex(R3.G2), "A3G": float(A3m.G), "A4G": float(A4m.G)}
    fams = {}
    for fam, sch, gname, kind in FAMILIES:
        fams[fam] = solve_family(prob, u0, shifts[gname], dts[sch], kind, LG, jnp, reps=int(a.reps or SOLVE_REPS))
        fams[fam].update(scheme=sch, shift_name=gname, shift=repr(shifts[gname]))
        say("prices %s: dt %.4g, cold fit a %.3g s b %.3g s, joint fit a %.3g s b %.3g s c %s, set-up %.3g s" % (
            fam, dts[sch], fams[fam]["fit_cold"]["a"] or 0, fams[fam]["fit_cold"]["b"] or 0,
            fams[fam]["fit_joint"]["a"] or 0, fams[fam]["fit_joint"]["b"] or 0, fams[fam]["fit_joint"]["c"],
            fams[fam]["setup_s"]))
    base = {k: float(m) for k, (m, _rr) in meas.items()}
    tables = {}
    for s, parts in TABLE_OF.items():
        t = dict(base)
        for fam, mode in parts:
            k = fams[fam]["kind"]
            fit = fams[fam]["fit_" + mode]
            t["solve_" + k] = fit["a"]
            t["gmres_it_" + k] = fit["b"]
            t["solve_setup_" + k] = fams[fam]["setup_s"]
            t["warm_resid_price_" + k] = fit.get("c")
        tables[s] = t
    gpu = PZ.gpu_model()
    for s, t in tables.items():
        _write_csv(os.path.join(a.out, "prices", "rcs", "%s__%s.csv" % (CASE_OF[0], s)), t, gpu, case, dts.get(
            s.rstrip("w"), dts["hermes"]), s)
    rec = dict(complete=True, case=CASE_OF[0], gpu=gpu, utc=utc(), job=os.environ.get("SLURM_JOB_ID"),
               node=os.environ.get("SLURMD_NODENAME"), env=envrec, dts=dts, keys=base,
               keys_raw={k: dict(rounds=[float(x) for x in rr]) for k, (_m, rr) in meas.items()},
               keys_spread={k: {kk: vv for kk, vv in v.items() if kk != "raw_s"} for k, v in raw.items()},
               families=fams, tables=tables, measure_wall_s=time.perf_counter() - t0,
               state=dict(t0=float(case.t0), rule="the runs' start state (smooth flux + smooth positivity, the warmed "
                                                   "start of the sfc reference record)"),
               protocol=dict(nonsolve="prices3d.measure: one warm call, %d rounds x %d synchronised calls, median of "
                                      "the round medians" % (PZ.ROUNDS, PZ.N_UNIT),
                             solves="per family: v = f(u0); cold (no guess) and warm (guess = the energy row of the "
                                    "solve for f(u0 + dt f(u0)/2) at the same tolerance) at tolerances %s, %d timed "
                                    "reps each after one untimed call; fit t = a + b k per mode; the set-up of "
                                    "a new L apart (%d fresh L); the joint fit (both modes, + c nA_r0) prices the "
                                    "warm-started schemes" % (list(TOLS), SOLVE_REPS, SETUP_REPS)))
    wjson(pj, rec)
    say("prices: %s (%.0f s)" % (pj, rec["measure_wall_s"]))
    return 0


def solve_family(prob, u0, g, dt, kind, LG, jnp, reps=SOLVE_REPS, tols=TOLS):
    """the shifted solve (I - g dt L) w = v at (g, dt): cold and warm points over TOLS, the fits, the fresh set-up"""
    f0 = prob.f(u0, 0.0)
    LG.block(f0)
    L = prob.Lmake(u0)
    up = u0 + (0.5 * dt) * f0
    vp = prob.f(up, 0.0)
    if not bool(jnp.all(jnp.isfinite(vp))):
        vp = 1.01 * f0
        guess_rule = "f(u0) x 1.01 (f(u0 + dt f/2) not finite)"
    else:
        guess_rule = "the energy row of the solve for v' = f(u0 + dt f(u0)/2)"
    prob.take()
    pts = []
    for mode in ("cold", "warm"):
        for tol in tols:
            x0 = None
            if mode == "warm":
                yp, _ = L.solve_tx(g, vp, dt, tol, None, warm=False)
                LG.block(yp)
                x0 = yp[4]
            w, its = L.solve_tx(g, f0, dt, tol, x0, warm=(mode == "warm"))    # untimed (compile / set-up)
            LG.block(w)
            prob.take()
            ts, recs = [], []
            for _ in range(int(reps)):
                t1 = time.perf_counter()
                w, its = L.solve_tx(g, f0, dt, tol, x0, warm=(mode == "warm"))
                LG.block(w)
                ts.append(time.perf_counter() - t1)
                recs.extend(prob.take())
            r0 = recs[-1] if recs else {}
            pts.append(dict(mode=mode, tol=tol, its=int(its), t_med_s=median(ts), raw_s=ts, rel_true=r0.get("rel_true"),
                            warm_used=bool(r0.get("warm_used")), nA_r0=int(r0.get("nA_r0") or 0),
                            r0_rel=r0.get("r0_rel")))
    fit_c = lstsq_fit([p["t_med_s"] for p in pts if p["mode"] == "cold"], [p["its"] for p in pts if p["mode"] == "cold"])
    pw = [p for p in pts if p["mode"] == "warm"]
    fit_w = lstsq_fit([p["t_med_s"] for p in pw], [p["its"] for p in pw])    # a includes the guess's residual
    fit_j = lstsq_fit([p["t_med_s"] for p in pts], [p["its"] for p in pts], [p["nA_r0"] for p in pts])
    fit_j["note"] = "cold and warm points together: c = the guess's residual application (nA_r0)"
    st = []
    for i in range(SETUP_REPS + 1):
        Lf = prob.Lmake(u0)
        t1 = time.perf_counter()
        LG.block(Lf._setup(g, float(dt)))
        if i:
            st.append(time.perf_counter() - t1)
    prob.take()
    return dict(kind=kind, dt=dt, points=pts, fit_cold=fit_c, fit_warm=fit_w, fit_joint=fit_j, setup_s=median(st),
                setup_raw_s=st,
                guess_rule=guess_rule)


def _write_csv(path, table, gpu, case, dt, scheme):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    cols = ["key", "median_s", "round_medians_s", "n_timings", "gpu", "case", "N", "dt", "detail", "note"]
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for k in sorted(table):
            v = table[k]
            w.writerow(dict(key=k, median_s="" if v is None else repr(float(v)), round_medians_s="", n_timings="",
                            gpu=gpu, case=case.name, N=64, dt=repr(float(dt)), detail="",
                            note="rcs recost table for %s (smooth-flux start state; solves at the scheme's dt)" % scheme))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ imports (abort fast)
def imports(a):
    """every real module of the job imported in the job's own order (ltj chain, then the jax side and the outside-tree
    modules the case build reads), the stamped tree checked; no device work"""
    envrec = _jax_env_check()
    L = _stack(real=False)
    import nnj as NJ
    F, H = L.F, L.H
    import ljc
    import spos
    import jax
    say("imports: nnj %s, ljc %s, spos %s, sfc %s, jax %s (x64 not yet set)" % (
        NJ.__file__, ljc.__file__, spos.__file__, L.S.__file__, jax.__version__))
    mods = ["integrators.scheme.rhem3", "integrators.scheme.march3", "integrators.baseline.ark3",
            "integrators.baseline.ark4", "integrators.baseline.rk3", "integrators.baseline.rk4",
            "integrators.rhs.jaxfluids_heat", "integrators.tools.ledger3d", "integrators.tools.prices3d",
            "ml3d.fields3d", "ctx16", "kcache", "e31ctx"]
    import importlib
    bad = []
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as ex:                          # noqa: BLE001
            bad.append("%s: %s: %s" % (m, type(ex).__name__, ex))
    try:
        import ctx16
        ctx16._paths()
        for m in ("e6_core", "e6_scheme", "e2_wrapper", "e17_gpu"):
            importlib.import_module(m)
        from integrators.rhs import jaxfluids_heat as JH
        x3d = os.path.join(JH.experiments_dir(), "X3_numerics_lane", "code", "item1_heatpc")
        if x3d not in sys.path:
            sys.path.append(x3d)
        importlib.import_module("x3_heatpc")
    except Exception as ex:                              # noqa: BLE001
        bad.append("outside-tree modules: %s: %s" % (type(ex).__name__, ex))
    from integrators.scheme import rhem3 as R3
    sha = sha_file(R3.__file__)
    if sha != RHEM3_SHA:
        bad.append("rhem3.py sha %s is not %s" % (sha[:8], RHEM3_SHA[:8]))
    if "g10s" not in R3.PRESETS:
        bad.append("rhem3 has no preset g10s")
    n, out_ = L.tree_check()
    if out_:
        bad.append("integrators / ml3d modules outside the stamped tree: %s" % out_[:3])
    for nm in ("one_run", "wire_case", "watched", "make_refgen", "wire_scheme", "ark3_warm_class", "arm_id", "Ref"):
        if not hasattr(H, nm):
            bad.append("hfa has no %s" % nm)
    for nm in ("_ark3_runner", "run_rk4", "run_ark4", "_wire", "ledger_check", "sub"):
        if not hasattr(F, nm):
            bad.append("foc has no %s" % nm)
    say("imports: %d integrators / ml3d modules from the stamped tree; rhem3 %s; env %s" % (n, sha[:8], envrec["now"]))
    for b in bad:
        say("imports: FAIL %s" % b)
    say("imports: %s" % ("OK" if not bad else "FAILED"))
    return 0 if not bad else 1


# ------------------------------------------------------------------------------------------------ smoke (CPU, toy)
def smoke(a):
    """CPU preflight on the TGV16 toy (ltj's armsmoke case): the real import chain incl. ljc's TGC_64 wiring (job 1,
    the staged setup records), hfa's real ref stage (toy base), then THIS file's run path (timers, solve records,
    observers, warm-up, row) for the asked schemes at N 3 (HERMES: s5_run.rung's minimum) / 2, and the price path"""
    L = _stack(real=True)                               # ljc wires TGC_64 from the staged records (a real check)
    import nnj as NJ
    H = L.H
    W = L.SMOKE_W
    CASE_OF[0] = L.SMOKE_CASE
    NJ.case_of(L.SMOKE_CASE, W)
    sj = os.environ.pop("SLURM_JOB_ID", None)            # hfa's toy switches are refused inside Slurm (dry run only)
    ok = []
    try:
        if not os.path.exists(H.ref_json(a.out, L.SMOKE_CASE)):
            rc = H.main(["ref", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--toy-base", "2",
                         "--window", str(W), "--grid-every", "2"])
            ok.append(("hfa ref (toy) rc 0", rc == 0))
    finally:
        if sj is not None:
            os.environ["SLURM_JOB_ID"] = sj
    ok.append(("ljc wired TGC_64 from %s (window %s)" % (os.environ.get("LTJ_CASE_ROOT"), L.F.win_of(CASE)
                                                         if CASE in L.F.ALL else None),
               CASE in L.F.ALL and L.F.win_of(CASE) == WIN))
    for s in a.schemes.split(","):
        ns = argparse.Namespace(out=a.out, work=a.work, scheme=s, N=(3 if s == "hermes" else 2), window=W,
                                old_out1=None, old_outg=None)
        WARMUP_STEPS[s] = 3 if s == "hermes" else 1
        try:
            rc = run(ns, real=False)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            rc = "%s: %s" % (type(ex).__name__, ex)
        rp = os.path.join(rroot(a.out), "runs", "%s.json" % s)
        r = rjson(rp) if os.path.exists(rp) else {}
        tk = sorted((r.get("timers") or {}).keys())
        ok.append(("%s: run rc %r, row %s, completed %r, Nt %r" % (s, rc, r.get("kind"), r.get("completed"), r.get("Nt")),
                   rc == 0 and r.get("completed") is True))
        want = {"hermes": ("f", "solve_r", "solve_c", "L_form[3d]"), "ark3": ("f", "solve_r", "L_apply"),
                "ark3w": ("f", "solve_r"), "ark4": ("f", "solve_r"), "rk3": ("step[rk3]",), "rk4": ("step[rk4]",)}[s]
        ok.append(("%s: timer keys %s" % (s, tk), all(k in tk for k in want)))
        if s not in ("rk3", "rk4"):
            ok.append(("%s: %d solve records, groups %s" % (s, r.get("n_solve_records") or 0, sorted(r.get("solves") or {})),
                       (r.get("n_solve_records") or 0) > 0))
        ok.append(("%s: ledger keys %s" % (s, sorted(r.get("ledger") or {})), bool(r.get("ledger"))))
        if s == "hermes":
            ok.append(("hermes: preset g10s effective %s" % (r.get("option_check"),),
                       bool((r.get("option_check") or {}).get("ok"))))
        ok.append(("%s: observers %s" % (s, sorted(r.get("observers") or {})), "err_eval" in (r.get("observers") or {})))
    if a.prices:
        try:
            pa = argparse.Namespace(out=a.out, work=a.work, reps=2, window=W,
                                    toy_N={"hermes": 3, "ark3": 2, "ark4": 2})
            rc = prices(pa, real=False)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            rc = "%s: %s" % (type(ex).__name__, ex)
        pj = os.path.join(rroot(a.out), "prices", "%s.json" % L.SMOKE_CASE)
        p = rjson(pj) if os.path.exists(pj) else {}
        ok.append(("prices (toy): rc %r, families %s" % (rc, sorted(p.get("families") or {})),
                   rc == 0 and len(p.get("families") or {}) == len(FAMILIES)))
    n, bad = L.tree_check()
    ok.append(("all %d integrators / ml3d modules from the stamped tree (outside: %s)" % (n, bad[:3]), n > 0 and not bad))
    for k, v in ok:
        say("smoke: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


# ------------------------------------------------------------------------------------------------ ledgers (no jax)
def ledgers(a):
    """every stored TGC_64 row of the lean jobs -> rcs/ledgers_TGC_64.json (scheme, N, completed, errors, ledger,
    the HERMES start component, wall, wall condition)"""
    lp = os.path.join(rroot(a.out), "ledgers_%s.json" % CASE)
    if os.path.exists(lp):
        say("ledgers: %s exists" % lp)
        return 0
    j1 = os.path.join(a.old_out1, "json", CAMP)
    jg = os.path.join(a.old_outg, "json", CAMP)
    src = {"hermes_g10s": os.path.join(jg, "runs", "g10s_plain__T29130", "TGC_64_N*.json"),
           "hermes_g10": os.path.join(j1, "runs", "g10_plain__T29130", "TGC_64_N*.json"),
           "rk3": os.path.join(j1, "cmp", "rk3", "TGC_64__T29130", "N*.json"),
           "rk4": os.path.join(j1, "cmp", "rk4", "TGC_64__T29130", "N*.json"),
           "ark3": os.path.join(j1, "ark3", "TGC_64__T29130", "N*.json"),
           "ark4": os.path.join(j1, "cmp", "ark4", "TGC_64__T29130", "N*.json")}
    rows = []
    for s, pat in src.items():
        for p in sorted(glob.glob(pat)):
            if p.endswith((".error.json", ".attempts.json")) or "stability" in p:
                continue
            d = rjson(p)
            byc = d.get("ledger_by_comp") or {}
            rows.append(dict(scheme=s, N=int(d.get("N") or d.get("Nt") or 0), Nt=d.get("Nt"), dt=d.get("dt"),
                             status=d.get("status"), completed=bool(d.get("completed")),
                             err_T_rel_l2=d.get("err_T_rel_l2"), err_T_scheme_norm=d.get("err_T_scheme_norm"),
                             ledger=d.get("ledger") or {}, ledger_start=byc.get("start") or {},
                             wall_single_s=d.get("wall_single_s") or d.get("wall_cold_s"),
                             wall_condition=d.get("wall_condition"), job=d.get("job"), node=d.get("node"),
                             path=p, sha256=sha_file(p)))
        say("ledgers: %s %d rows" % (s, sum(1 for r in rows if r["scheme"] == s)))
    wjson(lp, dict(case=CASE, utc=utc(), sources=src, rows=rows))
    return 0


# ------------------------------------------------------------------------------------------------ report (no jax)
def _old_table(path):
    import csv
    t = {}
    if path and os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                t.setdefault(r["key"], float(r["median_s"]))
    return t


def fair_prices(rr, new):
    """the in-run unit prices of one run: timed key means; GMRES a / b / c and the set-up from the run's own solves;
    every key not timed in the run falls back to the new table (listed)"""
    t = dict(new)
    src = {k: "new table" for k in t}
    for k, v in (rr.get("timers") or {}).items():
        kk = k if not k.startswith("solve_") else None
        if kk and v.get("n"):
            t[kk] = v["mean_s"]
            src[kk] = "in-run (%d calls)" % v["n"]
    wr = {}
    best = {}                                            # per kind: the group with the most solves sets the price
    for gk, st in (rr.get("solves") or {}).items():
        kind = gk.split("|")[0]
        if (st.get("fit") or {}).get("b") is not None and st["n"] > best.get(kind, ("", 0))[1]:
            best[kind] = (gk, st["n"])
    for kind, (gk, _n) in sorted(best.items()):
        st = rr["solves"][gk]
        fit = st["fit"]
        t["solve_" + kind] = fit.get("a")
        t["gmres_it_" + kind] = fit.get("b")
        src["solve_" + kind] = src["gmres_it_" + kind] = "in-run fit %s (%d solves)" % (gk, st["n"])
        if fit.get("c") is not None:
            wr[kind] = fit["c"]
        if st.get("setup_mean_s") is not None:
            t["solve_setup_" + kind] = st["setup_mean_s"]
            src["solve_setup_" + kind] = "in-run fresh set-ups (%d)" % st["n_fresh_setup"]
    step = None                                          # RK3 / RK4: ONE fused jitted step (its components are not apart)
    for k, v in (rr.get("timers") or {}).items():
        if k.startswith("step[") and v.get("n"):
            step = v["mean_s"]
    return t, src, wr, step


def report(a):
    """md/RECOST_TGC_64.md + rcs/report.json from the price table, the runs and the stored ledgers"""
    R = rroot(a.out)
    pj = os.path.join(R, "prices", "%s.json" % CASE)
    P = rjson(pj) if os.path.exists(pj) else {}
    old = _old_table(a.old_price)
    runs = {}
    for s in ORDER:
        p = os.path.join(R, "runs", "%s.json" % s)
        if os.path.exists(p):
            runs[s] = rjson(p)
    lp = os.path.join(R, "ledgers_%s.json" % CASE)
    LR = rjson(lp)["rows"] if os.path.exists(lp) else []
    md = ["# Low-q Taylor-Green re-timing (recost) -- %s" % utc(), ""]
    md += ["Case: low-q Taylor-Green, 64^3, window 29130 h_RK3 (T - t0 = 0.816). One L40S, one process at a time.", ""]
    rep = dict(utc=utc(), prices_present=bool(P), runs=sorted(runs), old_price=a.old_price)
    tabs = (P.get("tables") or {})
    # ---- 1. per-key in-run seconds / count vs the table prices
    md += ["## 1. Per key: in-run seconds per call against the table prices", "",
           "| scheme | key | calls timed | in-run s/call | new table s | old table s | in-run / new | in-run / old |",
           "|---|---|---|---|---|---|---|---|"]
    per_key = []
    for s, rr in runs.items():
        new = tabs.get(s) or {}
        for k, v in sorted((rr.get("timers") or {}).items()):
            if k.startswith("solve_"):
                kind = k.split("_")[1]
                its = (rr.get("ledger") or {}).get("gmres_it_" + kind, 0)
                ns_ = (rr.get("ledger") or {}).get(k, 0) or v["n"]
                nset = (rr.get("ledger") or {}).get("solve_setup_" + kind, 0)

                def per_solve(t):
                    if t.get("gmres_it_" + kind) is None:
                        return None
                    return ((t.get(k) or 0.0) + t["gmres_it_" + kind] * its / ns_ +
                            (t.get("solve_setup_" + kind) or 0.0) * nset / ns_)
                pn, po = per_solve(new), per_solve(old)
                lab = "%s (whole solve; priced = overhead + its x iteration + set-ups, per solve)" % k
            elif k.startswith("step["):
                n_ = (rr.get("ledger") or {})
                st_ = max(1, int(rr.get("Nt") or 1))

                def per_step(t):
                    try:
                        return sum(float(c) * t[ALIAS.get(kk, kk)] for kk, c in n_.items() if kk not in INFO) / st_
                    except KeyError:
                        return None
                pn, po = per_step(new), per_step(old)
                lab = "%s (one fused step; priced = the step's counted components)" % k
            else:
                pn, po = new.get(ALIAS.get(k, k)), old.get(ALIAS.get(k, k))
                lab = k
            m = v["mean_s"]
            per_key.append(dict(scheme=s, key=k, n=v["n"], in_run_s=m, new_s=pn, old_s=po))
            md.append("| %s | %s | %d | %.4g | %s | %s | %s | %s |" % (
                s, lab, v["n"], m, _g(pn), _g(po), _r(m, pn), _r(m, po)))
        for k, v in sorted((rr.get("observers") or {}).items()):
            md.append("| %s | observer %s | %d | %.4g | %s | | | |" % (s, k, v["n"], v["total_s"] / max(1, v["n"]),
                                                                       _g((tabs.get(s) or {}).get(k))))
    rep["per_key"] = per_key
    # ---- 2. GMRES: in-run fits vs the price fits
    md += ["", "## 2. Shifted solves: per-solve overhead a and per-iteration price b", "",
           "| source | scheme / family | group | solves | its/solve | a (s) | b (s/it) | c warm resid (s) | fit R^2 | set-up (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for fam, fd in (P.get("families") or {}).items():
        for mode in ("cold", "warm", "joint"):
            ft = fd.get("fit_" + mode) or {}
            pts = [p for p in fd["points"] if p["mode"] == mode or mode == "joint"]
            md.append("| price table (dt %.4g) | %s | %s, tol %g..%g | %d pts | %.1f..%d | %s | %s | %s | %s | %s |" % (
                fd["dt"], fam, mode, min(TOLS), max(TOLS), len(pts), min(p["its"] for p in pts),
                max(p["its"] for p in pts), _g(ft.get("a")), _g(ft.get("b")), _g(ft.get("c")), _g(ft.get("r2")),
                _g(fd.get("setup_s"))))
    for s, rr in runs.items():
        for gk, st in sorted((rr.get("solves") or {}).items()):
            ft = st.get("fit") or {}
            md.append("| in-run | %s | %s | %d | %.2f | %s | %s | %s | %s | %s |" % (
                s, gk, st["n"], st["its_mean"], _g(ft.get("a")), _g(ft.get("b")), _g(ft.get("c")), _g(ft.get("r2")),
                _g(st.get("setup_mean_s"))))
    if old:
        md.append("| old table (cold, converged, dt 0.0389) | all | r / c | | 14-17 | %s / %s | %s / %s | | | %s / %s |" % (
            _g(old.get("solve_r")), _g(old.get("solve_c")), _g(old.get("gmres_it_r")), _g(old.get("gmres_it_c")),
            _g(old.get("solve_setup_r")), _g(old.get("solve_setup_c"))))
    # ---- 3. fair unit prices + wall / priced
    md += ["", "## 3. Wall against priced cost, per scheme (this job's runs)", "",
           "Wall = the run's own measured wall (timers on: one host sync per timed primitive). Observers = per-step probe "
           "+ CFL + error on the grid (inside the wall, never a cost). Priced = ledger x prices (INFO keys never "
           "priced; f_fd -> f, fdnorm -> norm).", "",
           "| scheme | N | rel l2 / scheme | same errors / final state as the stored run | wall s | observers s | compile in wall s | "
           "priced old s | priced new s | priced fair s | wall/old | wall/new | wall/fair | (wall-obs)/fair | stored wall s (condition) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fairs = {}
    for s, rr in runs.items():
        new = tabs.get(s) or {}
        fair, src, wr, step = fair_prices(rr, new)
        fairs[s] = dict(prices=fair, source=src, warm_resid=wr, step_mean_s=step)
        led = rr.get("ledger") or {}
        po, _mo = priced(led, old)
        pn, _mn = priced(led, new, warm_resid={k: new.get("warm_resid_price_" + k) for k in ("r", "c")
                                               if new.get("warm_resid_price_" + k) is not None})
        pf, mf = priced(led, fair, warm_resid=wr)
        if step is not None:                             # RK: fair = the measured fused steps
            pf, mf = step * int(rr.get("Nt") or rr["N"]), []
        w = rr.get("wall_single_s")
        ob = rr.get("observers_total_s") or 0.0
        o_ = rr.get("old_row") or {}
        md.append("| %s | %d | %s / %s | %s | %s | %.1f | %.1f | %s | %s | %s | %s | %s | %s | %s | %s (%s) |" % (
            s, rr["N"], _e(rr.get("err_T_rel_l2")), _e(rr.get("err_T_scheme_norm")), _same(rr),
            _g(w), ob, rr.get("compile_in_wall_s") or 0.0, _g(po), _g(pn), _g(pf), _r(w, po), _r(w, pn), _r(w, pf),
            _r((w or 0) - ob, pf), _g(o_.get("wall_single_s")), (o_.get("wall_condition") or "-")[:40]))
        fairs[s]["missing"] = mf
    rep["fair"] = fairs
    md += ["", "## 4. Fair unit prices (in-run; untimed keys fall back to the new table)", "",
           "| key | " + " | ".join(runs) + " | new table (hermes dt) | old table |", "|---|" + "---|" * (len(runs) + 2)]
    keys_ = sorted(set(k for f in fairs.values() for k in f["prices"]) | set(old))
    for k in keys_:
        if k.startswith("warm_resid_price_"):
            continue
        md.append("| %s | %s | %s | %s |" % (k, " | ".join(_g(fairs[s]["prices"].get(k)) + (
            "" if fairs[s]["source"].get(k, "").startswith("in-run") else "*") for s in runs),
            _g((tabs.get("hermes") or {}).get(k)), _g(old.get(k))))
    md.append("")
    md.append("(* = not timed in that run: the new table's price)")
    # ---- 5. equal-error table
    if LR:
        md += ["", "## 5. Equal-error cost (stored ladders, three price sets)", "",
               "HERMES = the stop-fix ladder (g10s), interpolated log-log in error between rungs %s. Comparators cold. "
               "Cost = T_model (s) = ledger x prices; HERMES 'ops' = start excluded, bookkeeping (%s) dropped, warm "
               "residuals re-priced (old: L_apply + axpy, as the audit; new / fair: the fitted residual price c). "
               "Ratio = HERMES / comparator (below 1: HERMES cheaper)." % (list(HERMES_GOOD), ", ".join(BOOKKEEPING)),
               ""]
        eq = equal_error(LR, old, tabs, fairs)
        rep["equal_error"] = eq
        for key, nm in NORMS:
            md += ["### %s" % nm, "",
                   "| target | prices | HERMES N, cost all / ops (s) | RK3 N, cost | RK4 N, cost | ARK3 N, cost | ARK4 N, cost | "
                   "ratio all: RK3 / RK4 / ARK3 / ARK4 | ratio ops: RK3 / RK4 / ARK3 / ARK4 |", "|---|---|---|---|---|---|---|---|---|"]
            for t in TARGETS:
                for ps in ("old", "new", "fair"):
                    c = eq[key]["%g" % t][ps]
                    h = c["hermes"]
                    hs = ("~%.0f, %.1f / %.1f" % (h["N"], h["cost"], h["cost_ops"])) if h else "not bracketed"
                    cs = []
                    for sc in ("rk3", "rk4", "ark3", "ark4"):
                        x = c[sc]
                        cs.append(("%s, %.1f (%s)" % (("%d" % x["N"]) if isinstance(x["N"], int) else "~%.0f" % x["N"],
                                                       x["cost"], x["how"].split(" (")[0])) if x else "not reached")
                    ra = " / ".join(_r(h["cost"], c[sc]["cost"]) if (h and c[sc]) else "-" for sc in ("rk3", "rk4", "ark3", "ark4"))
                    ro = " / ".join(_r(h["cost_ops"], c[sc]["cost"]) if (h and c[sc]) else "-" for sc in ("rk3", "rk4", "ark3", "ark4"))
                    md.append("| %.0e | %s | %s | %s | %s | %s |" % (t, ps, hs, " | ".join(cs), ra, ro))
            md.append("")
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    mp = os.path.join(a.out, "md", "RECOST_%s.md" % CASE)
    with open(mp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    wjson(os.path.join(R, "report.json"), rep)
    say("report: %s (%d runs, prices %s, %d stored rows)" % (mp, len(runs), bool(P), len(LR)))
    return 0


def equal_error(LR, old, tabs, fairs):
    """{norm: {target: {price set: {hermes: .., rk3: .., ...}}}}; each scheme's ladder priced with that scheme's table
    (new: the table at the scheme's own dt; fair: the scheme's in-run prices; old: the one in-job table)"""
    by = {}
    for r in LR:
        by.setdefault(r["scheme"], []).append(r)
    old_wr = {k: (old.get("L_apply", 0.0) + old.get("axpy[n=1310720]", 0.0)) for k in ("r", "c")} if old else {}
    sets = {"old": {s: (old, old_wr) for s in ("hermes", "rk3", "rk4", "ark3", "ark4")}}
    for nm, src in (("new", lambda s: tabs.get(s) or {}), ("fair", lambda s: (fairs.get(s) or {}).get("prices") or {})):
        d = {}
        for s in ("hermes", "rk3", "rk4", "ark3", "ark4"):
            t = src(s)
            if nm == "new":
                wr = {k: t.get("warm_resid_price_" + k) for k in ("r", "c") if t.get("warm_resid_price_" + k) is not None}
            else:
                wr = (fairs.get(s) or {}).get("warm_resid") or {}
            d[s] = (t, wr)
        sets[nm] = d
    out = {}
    for key, _nm in NORMS:
        out[key] = {}
        for t in TARGETS:
            out[key]["%g" % t] = {}
            for ps, d in sets.items():
                cell = {}
                pt, wr = d["hermes"]
                hrows = [dict(r, cost=priced(r["ledger"], pt)[0],
                              cost_ops=priced(r["ledger"], pt, warm_resid=wr, ops_only=True)[0]
                              - priced(r["ledger_start"], pt, warm_resid=wr, ops_only=True)[0])
                         for r in by.get("hermes_g10s", []) if r.get("completed")] if pt else []
                h = eq_hermes(hrows, t, key, lambda r: r["cost"]) if hrows else None
                if h:
                    h["cost_ops"] = eq_hermes(hrows, t, key, lambda r: r["cost_ops"])["cost"]
                cell["hermes"] = h
                for sc in ("rk3", "rk4", "ark3", "ark4"):
                    pt_, wr_ = d[sc]
                    rows = by.get(sc, [])
                    stp = (fairs.get(sc) or {}).get("step_mean_s") if ps == "fair" else None
                    if stp is not None:                  # RK fair: N fused steps at the measured step
                        cf = (lambda r, stp=stp: stp * int(r["N"]))
                    else:
                        cf = (lambda r, pt_=pt_, wr_=wr_: priced(r["ledger"], pt_, warm_resid=wr_)[0])
                    cell[sc] = eq_comp(sc, rows, t, key, cf) if (rows and (pt_ or stp is not None)) else None
                out[key]["%g" % t][ps] = cell
    return out


def _same(rr):
    lf = rr.get("last_field_vs_old") or {}
    st = ("bit-identical" if lf.get("bit_identical") else ("rel diff %.2g" % lf["rel_l2_diff"])
          if fin(lf.get("rel_l2_diff")) else "not compared") if lf else "not compared"
    return "%s / %s" % (rr.get("same_errors_as_old"), st)


def _g(x):
    return "-" if x is None else ("%.4g" % x if isinstance(x, (int, float)) else str(x))


def _e(x):
    return "-" if not fin(x) else "%.3e" % x


def _r(x, y):
    return "-" if not (fin(x) and fin(y) and y) else "%.3f" % (x / y)


# ================================================================================================ COMPONENT TABLE
# Sanaa's correction (12 Nov): the job is a COMPONENT PRICE TABLE, not timed full runs.  Every component the schemes use,
# timed many times (synchronised) on several sample states across the window, at each scheme's own dt and shift; every
# price also in f-equivalents (price / the f price of the same session on the same state); the stored ledgers repriced
# as sum(count x f-eq price); the equal-error table redone (old table and new side by side).  The full timed runs are
# dropped; one short optional in-run cross-check (HERMES N 339 dt, a short mid-window segment) stays behind a flag.
GEN_N = 26000                    # RK3 steps over the window for the sample states: dt = W h / 26000 = 1.12 h_RK3 (the
GEN_AT = (0.25, 0.5, 0.75)       # stored RK3 ladder is stable down to N 24122 = 1.21 h); untimed; states at W/4, W/2, 3W/4
REP_N, REP_ROUNDS = 20, 3        # per state and key: 3 interleaved rounds of 20 synchronised calls (one warm call first)
STEP_REP_N = 10                  # RK3 / RK4 fused steps: 3 rounds of 10
FAM_TOLS = {"hermes": (1e-12, 1e-10, 3e-10, 1e-9, 3e-9, 1e-8, 3e-8),     # HERMES: the start / tight solves + the inexact band
            "ark3": (1e-12, 1e-11, 1e-10, 1e-9), "ark4": (1e-12, 1e-11, 1e-10, 1e-9)}   # ARK: 1e-12 + spread for the fit
TFAMILIES = (("hermes_r", "hermes", "G1", "r"), ("hermes_c", "hermes", "G2", "c"), ("ark3_r", "ark3", "A3G", "r"),
             ("ark4_r", "ark4", "A4G", "r"))
TSCHEME = {"hermes": (("hermes_r", "joint"), ("hermes_c", "joint")), "ark3": (("ark3_r", "cold"),),
           "ark3w": (("ark3_r", "joint"),), "ark4": (("ark4_r", "cold"),), "rk3": (), "rk4": ()}
XCHECK_STEPS = 30                # the optional in-run cross-check: HERMES at the N 339 dt, 30 steps from the mid state


def stats(ts):
    """mean, sd, median, min, max, n, cv of a list of timings"""
    n = len(ts)
    if not n:
        return dict(n=0, mean=None, sd=None, median=None, min=None, max=None, cv=None)
    m = sum(ts) / n
    sd = math.sqrt(sum((t - m) ** 2 for t in ts) / (n - 1)) if n > 1 else 0.0
    return dict(n=n, mean=m, sd=sd, median=median(ts), min=min(ts), max=max(ts), cv=(sd / m) if m else None)


def across(vals):
    """the spread of per-state values: mean, sd, min, max, cv"""
    v = [x for x in vals if fin(x)]
    s = stats(v)
    return dict(mean=s["mean"], sd=s["sd"], min=s["min"], max=s["max"], cv=s["cv"], n_states=len(v))


def aggregate(per_state):
    """per_state: [{state, keys: {k: stats}, fams: {fam: {fit_cold, fit_joint, setup_s}}}] ->
    {keys: {k: {s (across), feq (across), cv_within_median}}, fams: {fam: {mode: {a, b, c (s and f-eq, across)}}}}"""
    out = {"keys": {}, "fams": {}}
    keys = sorted(set(k for st in per_state for k in st["keys"]))
    for k in keys:
        s_ = [st["keys"][k]["mean"] for st in per_state if k in st["keys"]]
        fq = [st["keys"][k]["mean"] / st["keys"]["f"]["mean"] for st in per_state
              if k in st["keys"] and st["keys"].get("f", {}).get("mean")]
        cvw = [st["keys"][k]["cv"] for st in per_state if k in st["keys"] and fin(st["keys"][k].get("cv"))]
        out["keys"][k] = dict(s=across(s_), feq=across(fq), cv_within_median=median(cvw),
                              n_per_state=[st["keys"][k]["n"] for st in per_state if k in st["keys"]])
    fams = sorted(set(f for st in per_state for f in st.get("fams", {})))
    for fam in fams:
        out["fams"][fam] = {}
        for mode in ("cold", "joint", "warm"):
            d = {}
            for par in ("a", "b", "c"):
                s_ = [((st["fams"][fam].get("fit_" + mode) or {}).get(par)) for st in per_state if fam in st["fams"]]
                fq = [x / st["keys"]["f"]["mean"] if fin(x) else None for x, st in
                      zip(s_, [st for st in per_state if fam in st["fams"]])]
                d[par] = dict(s=across(s_), feq=across(fq))
            out["fams"][fam][mode] = d
        su = [st["fams"][fam].get("setup_s") for st in per_state if fam in st["fams"]]
        fq = [x / st["keys"]["f"]["mean"] if fin(x) else None for x, st in
              zip(su, [st for st in per_state if fam in st["fams"]])]
        out["fams"][fam]["setup"] = dict(s=across(su), feq=across(fq))
    return out


def feq_tables(agg):
    """the per-scheme f-eq price tables {scheme: {key: f-eq}} from the aggregate (cross-state means): every component key,
    plus the scheme's own shifted-solve keys (solve_<k> = a, gmres_it_<k> = b, warm_resid_<k> = c, solve_setup_<k>)"""
    base = {k: v["feq"]["mean"] for k, v in agg["keys"].items() if fin(v["feq"]["mean"])}
    base.setdefault("f", 1.0)
    out = {}
    for s, parts in TSCHEME.items():
        t = dict(base)
        for fam, mode in parts:
            if fam not in agg["fams"]:
                continue
            k = "c" if fam.endswith("_c") else "r"
            fm = agg["fams"][fam][mode]
            t["solve_" + k] = fm["a"]["feq"]["mean"]
            t["gmres_it_" + k] = fm["b"]["feq"]["mean"]
            if fin(fm["c"]["feq"]["mean"]):              # cold schemes: no guess, no residual key
                t["warm_resid_" + k] = fm["c"]["feq"]["mean"]
            t["solve_setup_" + k] = agg["fams"][fam]["setup"]["feq"]["mean"]
        out[s] = t
    return out


def old_feq(old):
    """the old in-job table in f-equivalents (price / the table's own f)"""
    pf = old.get("f")
    return {k: v / pf for k, v in old.items()} if pf else {}


def cost_feq(row, tab, kind, ops=False, old=False):
    """sum(count x f-eq price) of a stored row.  New tables: the warm-start residual priced at its own key
    (warm_resid_<k>; gmres_it count net of it).  Old table: 'all' prices the residual as a GMRES iteration (the ledger's
    charge); 'ops' = the audit's convention (residual at L_apply + axpy).  ops: start excluded, bookkeeping dropped."""
    if old:
        wr = {k: tab.get("L_apply", 0.0) + tab.get("axpy[n=1310720]", 0.0) for k in ("r", "c")} if ops else None
    else:
        wr = {k: tab["warm_resid_" + k] for k in ("r", "c") if fin(tab.get("warm_resid_" + k))}
    c, miss = priced(row["ledger"], tab, warm_resid=wr, ops_only=ops)
    if ops:
        c -= priced(row.get("ledger_start") or {}, tab, warm_resid=wr, ops_only=True)[0]
    return c, miss


def eq_table(LR, old, new):
    """{norm: {target: {schemeset: {old: .., new: ..}}}} -- HERMES stop-fix / standard (all and ops) and the four
    comparators, each priced with the old table and with its own new f-eq table"""
    by = {}
    for r in LR:
        by.setdefault(r["scheme"], []).append(r)
    oq = old_feq(old)
    out = {}
    for key, _nm in NORMS:
        out[key] = {}
        for t in TARGETS:
            cell = {}
            for arm in ("hermes_g10s", "hermes_g10"):
                rows = [r for r in by.get(arm, []) if r.get("completed")]
                d = {}
                for nm, tab, isold in (("old", oq, True), ("new", new.get("hermes") or {}, False)):
                    if not (rows and tab):
                        d[nm] = None
                        continue
                    rr = [dict(r, _c=cost_feq(r, tab, "hermes", False, isold)[0],
                               _o=cost_feq(r, tab, "hermes", True, isold)[0]) for r in rows]
                    h = eq_hermes(rr, t, key, lambda r: r["_c"])
                    if h:
                        h["cost_ops"] = eq_hermes(rr, t, key, lambda r: r["_o"])["cost"]
                    d[nm] = h
                cell[arm] = d
            for sc in ("rk3", "rk4", "ark3", "ark4"):
                rows = by.get(sc, [])
                d = {}
                for nm, tab, isold in (("old", oq, True), ("new", new.get(sc) or {}, False)):
                    d[nm] = eq_comp(sc, rows, t, key, lambda r, tab=tab, isold=isold: cost_feq(r, tab, sc, False, isold)[0]) \
                        if (rows and tab) else None
                cell[sc] = d
            out[key]["%g" % t] = cell
    return out


def gen_states(case, rf, LG, np, jax, work, n_gen=GEN_N):
    """the sample states: c 0 (the start), W/4, W/2, 3W/4 by an UNTIMED RK3 integration under the case's own f (smooth
    flux + smooth positivity) at dt = W h / n_gen, and T (the restored reference state); saved / reused under
    WORK/samples/<case>/"""
    from integrators.baseline import rk3 as RK
    W = float(case.spec["cend"])
    d = os.path.join(work, "samples", CASE_OF[0])
    os.makedirs(d, exist_ok=True)
    marks = [int(round(fr * n_gen)) for fr in GEN_AT]
    paths = {k: os.path.join(d, "u_k%06d_of_%d.npy" % (k, n_gen)) for k in marks}
    info = dict(n_gen=n_gen, dt_over_h=W / n_gen, rule="RK3 (integrators/baseline/rk3.make_rk3 on prob._f, the "
                "reference's own step) at dt = W h / n_gen from the start state; untimed")
    t1 = time.perf_counter()
    if not all(os.path.exists(p) for p in paths.values()):
        step = RK.make_rk3(case.prob._f, jit=jax.jit)
        dt = W * case.h / n_gen
        u = case.u0
        for k in range(1, max(marks) + 1):
            u = step(u, dt)
            if k in paths:
                a_ = np.asarray(u)
                if not np.all(np.isfinite(a_)):
                    raise Refused("sample state at step %d is not finite" % k)
                tmp = paths[k][:-4] + ".tmp.%d.npy" % os.getpid()
                np.save(tmp, a_)
                os.replace(tmp, paths[k])
    info["gen_wall_s"] = time.perf_counter() - t1
    import jax.numpy as jnp
    states = [("c0", 0.0, case.u0)]
    for k in marks:
        states.append(("c%d" % int(round(k * W / n_gen)), k * W / n_gen, jnp.asarray(np.load(paths[k]))))
    uT = rf.state(int(W))
    if uT is not None:
        states.append(("T", W, uT))
    info["states"] = []
    for nm, c, u in states:
        info["states"].append(dict(name=nm, c=c, finite=bool(np.all(np.isfinite(np.asarray(u)))),
                                   admissible=bool(case.prob.admissible(u)),
                                   path=paths.get(int(round(c * n_gen / W))) if nm.startswith("c") and c else None))
    return states, info


def time_keys(keys, LG, n=REP_N, rounds=REP_ROUNDS):
    """{k: stats}: one warm call each, then `rounds` interleaved rounds of n synchronised calls per key"""
    for fn in keys.values():
        LG.block(fn())
    raw = {k: [] for k in keys}
    for _ in range(rounds):
        for k, fn in keys.items():
            for _i in range(n):
                t1 = time.perf_counter()
                LG.block(fn())
                raw[k].append(time.perf_counter() - t1)
    return {k: stats(v) for k, v in raw.items()}


def state_keys(case, u, NJ, LG, jnp, jax, dts):
    """the component callables at the state u (closures return device arrays / host values)"""
    prob = case.prob
    f0 = prob.f(u, 0.0)
    LG.block(f0)
    L = prob.Lmake(u)
    n = int(u.size)
    nu = prob.norm(u)
    nv = prob.norm(f0)
    eps = 1.4901161193847656e-08 * (1.0 + nu) / nv if nv > 0 else 1e-8
    ue = u + eps * f0
    keys = {
        "f": lambda: prob.f(u, 0.0),
        "f_fd": lambda: prob.f(ue, 0.0),                                # the FD J.f's f call (a perturbed state)
        "jf_fd[composite]": lambda: (prob.f(u + (1.4901161193847656e-08 * (1.0 + prob.norm(u)) / prob.norm(f0)) * f0,
                                            0.0) - f0) * (prob.norm(f0) / (1.4901161193847656e-08 * (1.0 + prob.norm(u)))),
        "jv": lambda: prob.jvp(u, f0),
        "hv": lambda: prob.hvp(u, f0, f0),
        "L_form[3d]": lambda: prob.Lmake(u).uP,
        "L_apply": lambda: L.apply(f0),
        "admissible": lambda: prob.admissible(u),
        LG.vkey("axpy", n): lambda: u + 0.3 * f0,
        LG.vkey("scale", n): lambda: 0.3 * f0,
        LG.vkey("norm", n): lambda: prob.norm(f0),
        LG.vkey("dot", n): lambda: prob.dot(f0, u),
        LG.vkey("vop", n): lambda: jnp.isfinite(f0),
    }
    N = int(round((u.size // u.shape[0]) ** (1.0 / 3.0))) if getattr(u, "ndim", 1) == 4 else None
    if N:
        keys[LG.fft_key(N)] = lambda: jnp.fft.rfftn(u[4])
    return keys, f0


def rk_step_keys(case, u, jax, dts):
    from integrators.baseline import rk3 as RK, rk4 as RK4
    s3 = RK.make_rk3(case.prob._f, jit=jax.jit)
    s4 = RK4.make_rk4(case.prob._f, jit=jax.jit)
    return {"step[rk3]": lambda: s3(u, dts["rk3"]), "step[rk4]": lambda: s4(u, dts["rk4"])}


def table(a, real=True):
    """the component price table (module section COMPONENT TABLE): rcs/table/<case>.json + per-scheme f-eq csv"""
    tj = os.path.join(rroot(a.out), "table", "%s.json" % CASE_OF[0])
    if os.path.exists(tj) and rjson(tj).get("complete"):
        say("table: %s exists" % tj)
        return 0
    envrec = _jax_env_check()
    L = _stack(real)
    import nnj as NJ
    F, H = L.F, L.H
    if real:
        L.S.patch(a.out)
    from integrators.tools import ledger3d as LG, prices3d as PZ
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import ark3 as A3m, ark4 as A4m
    import jax
    import jax.numpy as jnp
    import numpy as np
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE_OF[0], window=None, toy_base=None, grid_every=None)
    if real:
        case, rf, _rrec, _rel = F._wire(ns)
    else:
        ns.window = str(a.window)
        case, rf, _rrec, _rel = H.wire_case(ns, CASE_OF[0])
    W = float(case.spec["cend"])
    Ns = dict((s, SCHEMES[s]["N"]) for s in SCHEMES) if real else dict(a.toy_N)
    dts = {s: W * case.h / float(Ns[s]) for s in Ns}
    t0 = time.perf_counter()
    states, ginfo = gen_states(case, rf, LG, np, jax, a.work, n_gen=int(getattr(a, "n_gen", None) or GEN_N))
    say("table: %d sample states (%s), generated in %.0f s" % (len(states), [s[0] for s in states], ginfo["gen_wall_s"]))
    shifts = {"G1": float(R3.G1), "G2": complex(R3.G2), "A3G": float(A3m.G), "A4G": float(A4m.G)}
    per_state = []
    nrep = int(getattr(a, "rep_n", None) or REP_N)
    for nm, c, u in states:
        ts1 = time.perf_counter()
        keys, _f0 = state_keys(case, u, NJ, LG, jnp, jax, dts)
        res = time_keys(keys, LG, n=nrep)
        res.update(time_keys(rk_step_keys(case, u, jax, dts), LG, n=min(nrep, STEP_REP_N)))
        fams = {}
        for fam, sch, gname, kind in TFAMILIES:
            fams[fam] = solve_family(case.prob, u, shifts[gname], dts[sch], kind, LG, jnp,
                                     reps=int(a.reps or SOLVE_REPS), tols=FAM_TOLS[sch])
            fams[fam].update(scheme=sch, shift_name=gname, shift=repr(shifts[gname]))
        per_state.append(dict(state=nm, c=c, keys=res, fams=fams, wall_s=time.perf_counter() - ts1))
        say("table: state %s (c %.0f): f %.4g s (cv %.2g), L_apply %.3g, gmres_it_r(hermes, joint) %.3g s, %.0f s" % (
            nm, c, res["f"]["mean"], res["f"]["cv"] or 0, res["L_apply"]["mean"],
            fams["hermes_r"]["fit_joint"]["b"] or float("nan"), per_state[-1]["wall_s"]))
    agg = aggregate(per_state)
    tabs = feq_tables(agg)
    gpu = PZ.gpu_model()
    for s, t in tabs.items():
        _write_csv(os.path.join(a.out, "prices", "rcs", "%s__%s__feq.csv" % (CASE_OF[0], s)), t, gpu, case,
                   dts.get(s.rstrip("w"), dts["hermes"]), s + " (f-equivalents)")
    rec = dict(complete=True, case=CASE_OF[0], gpu=gpu, utc=utc(), job=os.environ.get("SLURM_JOB_ID"),
               node=os.environ.get("SLURMD_NODENAME"), env=envrec, dts=dts, N=Ns, samples=ginfo, per_state=per_state,
               aggregate=agg, feq_tables=tabs, wall_s=time.perf_counter() - t0,
               protocol=dict(keys="per state: one warm call, %d interleaved rounds x %d synchronised calls (RK steps %d)"
                                  % (REP_ROUNDS, nrep, min(nrep, STEP_REP_N)),
                             solves="per state and family (scheme dt, shift): cold (no guess) and warm (guess = the "
                                    "energy row of the solve for f(u + dt f/2)) at each tolerance of %s, one untimed + "
                                    "%s timed solves; fits t = a + b k (cold) and t = a + b k + c r0 (joint; c = the "
                                    "warm guess's residual, its own key warm_resid_<k>)" % (
                                        {k: list(v) for k, v in FAM_TOLS.items()}, a.reps or SOLVE_REPS),
                             feq="every price / the f price measured in the same session on the same state; the "
                                 "table value = the mean over states; spreads = sd over repeats (cv within a state) "
                                 "and over states"))
    wjson(tj, rec)
    say("table: %s (%.0f s)" % (tj, rec["wall_s"]))
    return 0


def xcheck(a, real=True):
    """OPTIONAL (off by default): HERMES (g10s) at the N 339 dt for XCHECK_STEPS steps from the mid-window sample state,
    plain wall (no observers) against the table-predicted wall (the ledger x the SAME state's measured seconds)"""
    tj = os.path.join(rroot(a.out), "table", "%s.json" % CASE_OF[0])
    if not os.path.exists(tj):
        raise Refused("xcheck needs the table %s" % tj)
    T = rjson(tj)
    L = _stack(real)
    import nnj as NJ
    F, H = L.F, L.H
    if real:
        L.S.patch(a.out)
    from integrators.tools import ledger3d as LG
    import jax.numpy as jnp
    import numpy as np
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE_OF[0], window=None, toy_base=None, grid_every=None)
    if real:
        case, rf, _rrec, _rel = F._wire(ns)
    else:
        ns.window = str(a.window)
        case, rf, _rrec, _rel = H.wire_case(ns, CASE_OF[0])
    mid = [s for s in T["samples"]["states"] if s.get("path")]
    st = mid[len(mid) // 2]
    u = jnp.asarray(np.load(st["path"]))
    P = get_probe(LG)
    mon = H.new_mon()
    name, _aid = make_runner("hermes", case, H, F, NJ, mon, rf)
    N = int(T["N"]["hermes"])
    M = float(case.spec["cend"]) / N
    u0, t0_, spec0 = case.u0, case.t0, case.spec
    out = {}
    try:
        case.u0, case.t0 = u, case.t0 + float(st["c"]) * case.h
        wu = warmup("hermes", case, NJ, name, M, P)
        case.spec = dict(spec0, cend=float(XCHECK_STEPS) * M)
        _u, _t, wall, info = NJ.S5R.RUNNERS[name](case, M)
        out = dict(wall_s=wall, ledger=info.get("ledger"), status=info.get("status"), nsteps=info.get("nsteps"),
                   warmup=wu)
    finally:
        case.u0, case.t0, case.spec = u0, t0_, spec0
    ps = [p for p in T["per_state"] if p["state"] == st["name"]][0]
    sec = {k: v["mean"] for k, v in ps["keys"].items()}
    for fam, mode in TSCHEME["hermes"]:
        k = "c" if fam.endswith("_c") else "r"
        fm = ps["fams"][fam]["fit_" + mode]
        sec.update({"solve_" + k: fm.get("a"), "gmres_it_" + k: fm.get("b"), "warm_resid_" + k: fm.get("c"),
                    "solve_setup_" + k: ps["fams"][fam]["setup_s"]})
    wr = {k: sec["warm_resid_" + k] for k in ("r", "c") if fin(sec.get("warm_resid_" + k))}
    pred, miss = priced(out.get("ledger") or {}, sec, warm_resid=wr)
    rec = dict(state=st, steps=XCHECK_STEPS, N_dt=N, dt=M * case.h, wall_s=out.get("wall_s"), predicted_s=pred,
               wall_over_predicted=(out["wall_s"] / pred) if (out.get("wall_s") and pred) else None, missing_keys=miss,
               run=out, utc=utc(), rule="plain wall of the runner (no observers, no timers); predicted = ledger x the "
                                        "same state's measured seconds (warm residual at its own price)")
    wjson(os.path.join(rroot(a.out), "xcheck", "%s_hermes.json" % CASE_OF[0]), rec)
    say("xcheck: HERMES %d steps from %s: wall %.2f s, predicted %.2f s, ratio %s" % (
        XCHECK_STEPS, st["name"], out.get("wall_s") or float("nan"), pred, _r(out.get("wall_s"), pred)))
    return 0


def treport(a):
    """md/COMPONENT_TABLE_<case>.md + rcs/treport.json: the component table, the GMRES fits, the equal-error table"""
    R_ = rroot(a.out)
    tj = os.path.join(R_, "table", "%s.json" % CASE)
    T = rjson(tj) if os.path.exists(tj) else {}
    old = _old_table(a.old_price)
    oq = old_feq(old)
    lp = os.path.join(R_, "ledgers_%s.json" % CASE)
    LR = rjson(lp)["rows"] if os.path.exists(lp) else []
    agg = T.get("aggregate") or {"keys": {}, "fams": {}}
    new = T.get("feq_tables") or {}
    md = ["# Low-q Taylor-Green component price table -- %s" % utc(), "",
          "One L40S, one process. Prices in f-equivalents (price / f on the same state, same session); table value = "
          "mean over the sample states. Spread: cv within a state (median over states) and cv across states.", ""]
    if T:
        md += ["## 1. Sample states", "", "| state | c (h_RK3) | finite | admissible |", "|---|---|---|---|"]
        for s in T["samples"]["states"]:
            md.append("| %s | %.0f | %s | %s |" % (s["name"], s["c"], s["finite"], s["admissible"]))
        md += ["", "Generated by an untimed RK3 integration at dt = %.3g h_RK3 (%.0f s)." % (
            T["samples"]["dt_over_h"], T["samples"].get("gen_wall_s") or 0), ""]
        md += ["## 2. Components", "", "| key | f-eq (mean over states) | f-eq min..max | seconds (mean) | cv within state | "
               "cv across states | old f-eq | old s |", "|---|---|---|---|---|---|---|---|"]
        for k, v in sorted(agg["keys"].items()):
            md.append("| %s | %s | %s..%s | %s | %s | %s | %s | %s |" % (
                k, _g(v["feq"]["mean"]), _g(v["feq"]["min"]), _g(v["feq"]["max"]), _g(v["s"]["mean"]),
                _g(v["cv_within_median"]), _g(v["s"]["cv"]), _g(oq.get(k)), _g(old.get(k))))
        md += ["", "## 3. Shifted solves (per family: the scheme's dt and shift)", "",
               "| family | dt | tolerances | fit | a overhead f-eq | b per iteration f-eq | c warm residual f-eq | set-up f-eq | "
               "b seconds (min..max over states) |", "|---|---|---|---|---|---|---|---|---|"]
        for fam, sch, _g_, _k in TFAMILIES:
            if fam not in agg["fams"]:
                continue
            for mode in ("cold", "joint"):
                fm = agg["fams"][fam][mode]
                md.append("| %s | %.4g | %s | %s | %s | %s | %s | %s | %s..%s |" % (
                    fam, T["dts"][sch], ", ".join("%g" % x for x in FAM_TOLS[sch]), mode, _g(fm["a"]["feq"]["mean"]),
                    _g(fm["b"]["feq"]["mean"]), _g(fm["c"]["feq"]["mean"]), _g(agg["fams"][fam]["setup"]["feq"]["mean"]),
                    _g(fm["b"]["s"]["min"]), _g(fm["b"]["s"]["max"])))
        if old:
            md.append("| old table | 0.0389 | 1e-12 (cold, converged) | - | %s / %s | %s / %s | (as an iteration) | %s / %s | |" % (
                _g(oq.get("solve_r")), _g(oq.get("solve_c")), _g(oq.get("gmres_it_r")), _g(oq.get("gmres_it_c")),
                _g(oq.get("solve_setup_r")), _g(oq.get("solve_setup_c"))))
    rep = dict(utc=utc(), table=bool(T), n_rows=len(LR))
    if LR and new:
        eq = eq_table(LR, old, new)
        rep["equal_error"] = eq
        md += ["", "## 4. Equal-error cost in f-equivalents (stored ladders repriced; old table | new table)", "",
               "HERMES interpolated log-log in error between rungs %s; 'ops' = start excluded, bookkeeping (%s) dropped, "
               "warm residual at its own price (old: L_apply + axpy). Ratio = HERMES / comparator." % (
                   list(HERMES_GOOD), ", ".join(BOOKKEEPING)), ""]
        for key, nm in NORMS:
            md += ["### %s" % nm, "", "| target | HERMES stop-fix all / ops: old  new | HERMES standard all / ops: old  new | "
                   "RK3 old  new | RK4 old  new | ARK3 old  new | ARK4 old  new | stop-fix ops ratio vs RK3 / RK4 / ARK3 / "
                   "ARK4: old  new |", "|---|---|---|---|---|---|---|---|"]
            for t in TARGETS:
                c = eq[key]["%g" % t]

                def hs(d):
                    return " │ ".join(("%.0f / %.0f" % (d[x]["cost"], d[x]["cost_ops"])) if d.get(x) else "-"
                                           for x in ("old", "new"))

                def cs(d):
                    return " │ ".join(("N %s: %.0f" % (("%d" % d[x]["N"]) if isinstance(d[x]["N"], int) else
                                                           "~%.0f" % d[x]["N"], d[x]["cost"])) if d.get(x) else "-"
                                           for x in ("old", "new"))

                rat = []
                for x in ("old", "new"):
                    h = c["hermes_g10s"].get(x)
                    rat.append(" / ".join(_r(h["cost_ops"], c[sc][x]["cost"]) if (h and c[sc].get(x)) else "-"
                                          for sc in ("rk3", "rk4", "ark3", "ark4")))
                md.append("| %.0e | %s | %s | %s | %s | %s | %s | %s |" % (
                    t, hs(c["hermes_g10s"]), hs(c["hermes_g10"]), cs(c["rk3"]), cs(c["rk4"]), cs(c["ark3"]),
                    cs(c["ark4"]), " │ ".join(rat)))
            md.append("")
        rows = []
        for r in LR:
            if r["scheme"].startswith("hermes") and r.get("completed"):
                tn = new.get("hermes") or {}
                rows.append(dict(scheme=r["scheme"], N=r["N"], old=cost_feq(r, oq, "hermes", False, True)[0],
                                 old_ops=cost_feq(r, oq, "hermes", True, True)[0],
                                 new=cost_feq(r, tn, "hermes", False, False)[0],
                                 new_ops=cost_feq(r, tn, "hermes", True, False)[0]))
        rep["hermes_rows"] = rows
        md += ["## 5. HERMES rungs repriced (f-eq)", "", "| arm | N | old all | old ops | new all | new ops |",
               "|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (r["scheme"], -r["N"])):
            md.append("| %s | %d | %.0f | %.0f | %.0f | %.0f |" % (
                "stop-fix" if r["scheme"] == "hermes_g10s" else "standard", r["N"], r["old"], r["old_ops"], r["new"],
                r["new_ops"]))
    xp = os.path.join(R_, "xcheck", "%s_hermes.json" % CASE)
    if os.path.exists(xp):
        x = rjson(xp)
        rep["xcheck"] = x
        md += ["", "## 6. In-run cross-check (optional)", "", "HERMES %d steps at the N %d dt from state %s: wall %.2f s, "
               "table-predicted %.2f s, wall / predicted %s." % (x["steps"], x["N_dt"], x["state"]["name"],
                                                                 x["wall_s"] or float("nan"), x.get("predicted_s", x.get("predicted_linear_s")) or float("nan"),
                                                                 _g(x.get("wall_over_predicted", x.get("wall_over_linear"))))]
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    mp = os.path.join(a.out, "md", "COMPONENT_TABLE_%s.md" % CASE)
    with open(mp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    wjson(os.path.join(R_, "treport.json"), rep)
    say("treport: %s (table %s, %d stored rows)" % (mp, bool(T), len(LR)))
    return 0


def tsmoke(a):
    """CPU preflight of the component-table path on the TGV16 toy: the real import chain incl. ljc's TGC_64 wiring, hfa's
    toy ref, then THIS file's table (sample states, every component, every solve family, f-eq tables) with small
    repeats, and the optional cross-check path"""
    L = _stack(real=True)
    import nnj as NJ
    H = L.H
    W = L.SMOKE_W
    CASE_OF[0] = L.SMOKE_CASE
    NJ.case_of(L.SMOKE_CASE, W)
    sj = os.environ.pop("SLURM_JOB_ID", None)
    ok = []
    try:
        if not os.path.exists(H.ref_json(a.out, L.SMOKE_CASE)):
            rc = H.main(["ref", "--out", a.out, "--work", a.work, "--case", L.SMOKE_CASE, "--toy-base", "2",
                         "--window", str(W), "--grid-every", "2"])
            ok.append(("hfa ref (toy) rc 0", rc == 0))
    finally:
        if sj is not None:
            os.environ["SLURM_JOB_ID"] = sj
    ok.append(("ljc wired TGC_64 (window %s)" % (L.F.win_of(CASE) if CASE in L.F.ALL else None),
               CASE in L.F.ALL and L.F.win_of(CASE) == WIN))
    ta = argparse.Namespace(out=a.out, work=a.work, reps=2, window=W, n_gen=8, rep_n=3,
                            toy_N={"hermes": 3, "ark3": 2, "ark3w": 2, "ark4": 2, "rk3": 8, "rk4": 8})
    try:
        rc = table(ta, real=False)
    except Exception as ex:                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        rc = "%s: %s" % (type(ex).__name__, ex)
    tj = os.path.join(rroot(a.out), "table", "%s.json" % L.SMOKE_CASE)
    T = rjson(tj) if os.path.exists(tj) else {}
    ok.append(("table (toy) rc %r" % (rc,), rc == 0 and bool(T)))
    if T:
        ks = set(T["aggregate"]["keys"])
        need = {"f", "f_fd", "L_apply", "L_form[3d]", "admissible", "step[rk3]", "step[rk4]", "jv", "hv"}
        ok.append(("components %s present (missing %s)" % (len(ks), sorted(need - ks)), need <= ks))
        ok.append(("sample states %s" % [s["name"] for s in T["samples"]["states"]], len(T["samples"]["states"]) == 5
                   and all(s["finite"] for s in T["samples"]["states"])))
        ok.append(("f-eq of f = 1", close1(T["aggregate"]["keys"]["f"]["feq"]["mean"])))
        tb = T["feq_tables"]
        ok.append(("hermes table has gmres_it_r/c, warm_resid_r/c, solve_setup_r/c", all(
            fin(tb["hermes"].get(k)) for k in ("gmres_it_r", "gmres_it_c", "warm_resid_r", "warm_resid_c",
                                               "solve_setup_r", "solve_setup_c"))))
        ok.append(("ark3 / ark4 tables have gmres_it_r", fin(tb["ark3"].get("gmres_it_r")) and fin(tb["ark4"].get("gmres_it_r"))))
    try:
        rc = xcheck(argparse.Namespace(out=a.out, work=a.work, window=W), real=False)
    except Exception as ex:                              # noqa: BLE001
        import traceback
        traceback.print_exc()
        rc = "%s: %s" % (type(ex).__name__, ex)
    xp = os.path.join(rroot(a.out), "xcheck", "%s_hermes.json" % L.SMOKE_CASE)
    x = rjson(xp) if os.path.exists(xp) else {}
    ok.append(("xcheck (toy) rc %r, wall %s, predicted %s" % (rc, x.get("wall_s"), x.get("predicted_s")),
               rc == 0 and fin(x.get("wall_s")) and fin(x.get("predicted_s"))))
    n, bad = L.tree_check()
    ok.append(("all %d integrators / ml3d modules from the stamped tree (outside: %s)" % (n, bad[:3]), n > 0 and not bad))
    for k, v in ok:
        say("tsmoke: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


def close1(x):
    return fin(x) and abs(x - 1.0) < 1e-12


# ================================================================================================ V2 (13 Nov): quadratic solve cost,
# the ARK3 in-run cross-check, the f old-vs-new build check.  Additive: the functions above are unchanged.
# The solve time grows faster than linearly in the GMRES iterations k (measured: 30 / 41 / 54.5 / 70 / 94 ms at
# k = 7 / 9 / 11 / 13 / 16 -- the Gram-Schmidt host syncs grow with k), so the straight-line fit t = a + b k has a
# negative intercept.  V2 fits t = a + b k + c2 k^2 (+ w r0 for the warm-started schemes) per state and family, from
# the stored points, and prices a ledger's solves as n (a + b kbar + c2 kbar^2) + n_r0 w with kbar = the ledger's
# iterations (net of the warm residuals) per solve.  The per-solve spread of k is not in the ledgers: the k^2 term is
# then a lower bound by c2 n var(k) (said in the report).
VALIDATION = {"hermes": "VALIDATED (in-run cross-check; quadratic model wall / predicted 1.02)",
              "ark3": "VALIDATED (ARK3 cross-check 28921948: wall / predicted 0.99)", "ark3w": "not cross-checked",
              "ark4": "same solve model as ARK3 (validated through ARK3)",
              "rk3": "fused step measured", "rk4": "fused step measured"}


def quad_fit(points, warm):
    """t = a + b k + c2 k^2 (+ w r0 when warm and r0 varies) by least squares; dict(a, b, c2, w, r2, n)"""
    ts = [float(p["t_med_s"]) for p in points]
    ks = [float(p["its"]) for p in points]
    rs = [float(p.get("nA_r0") or 0) for p in points]
    cols = [[1.0] * len(ts), ks, [k * k for k in ks]]
    use_w = warm and len(set(rs)) > 1
    if use_w:
        cols.append(rs)
    m = len(cols)
    n = len(ts)
    if n < m + 1:
        return dict(a=None, b=None, c2=None, w=None, r2=None, n=n)
    A = [[sum(cols[i][r] * cols[j][r] for r in range(n)) for j in range(m)] for i in range(m)]
    y = [sum(cols[i][r] * ts[r] for r in range(n)) for i in range(m)]
    sol = _solve(A, y)
    if sol is None:
        return dict(a=None, b=None, c2=None, w=None, r2=None, n=n)
    fit = [sum(sol[i] * cols[i][r] for i in range(m)) for r in range(n)]
    mt = sum(ts) / n
    sst = sum((t - mt) ** 2 for t in ts)
    sse = sum((t - f) ** 2 for t, f in zip(ts, fit))
    return dict(a=sol[0], b=sol[1], c2=sol[2], w=(sol[3] if use_w else None), n=n,
                r2=(1 - sse / sst) if sst > 0 else None,
                rel_resid_max=max(abs(t - f) / t for t, f in zip(ts, fit) if t > 0))


def quad_tables(T):
    """per-scheme f-eq tables with the quadratic solve model: the linear table's non-solve keys + q_a_<k>, q_b_<k>,
    q_c2_<k>, q_w_<k> (f-eq, mean over states of the per-state fit / that state's f); plus the per-family fits"""
    lin = T.get("feq_tables") or {}
    fams = {}
    for fam, sch, _g_, kind in TFAMILIES:
        per = []
        for ps in T["per_state"]:
            if fam not in ps["fams"]:
                continue
            f = ps["keys"]["f"]["mean"]
            pts = ps["fams"][fam]["points"]
            fc = quad_fit([p for p in pts if p["mode"] == "cold"], False)
            fj = quad_fit(pts, True)
            per.append(dict(state=ps["state"], f=f, cold=fc, joint=fj))
        out = {}
        for mode in ("cold", "joint"):
            d = {}
            for par in ("a", "b", "c2", "w"):
                vs = [p[mode][par] / p["f"] for p in per if fin(p[mode].get(par))]
                d[par] = across(vs)
            d["r2_min"] = min((p[mode]["r2"] for p in per if fin(p[mode].get("r2"))), default=None)
            d["rel_resid_max"] = max((p[mode].get("rel_resid_max") for p in per if fin(p[mode].get("rel_resid_max"))),
                                     default=None)
            out[mode] = d
        fams[fam] = dict(kind=kind, scheme=sch, per_state=per, **out)
    tabs = {}
    for s, parts in TSCHEME.items():
        t = {k: v for k, v in (lin.get(s) or {}).items() if not k.startswith(("solve_r", "solve_c", "gmres_it_"))
             or k.startswith("solve_setup_")}
        for fam, mode in parts:
            k = fams[fam]["kind"]
            fm = fams[fam][mode]
            t.update({"q_a_" + k: fm["a"]["mean"], "q_b_" + k: fm["b"]["mean"], "q_c2_" + k: fm["c2"]["mean"]})
            if fin(fm["w"]["mean"]):
                t["q_w_" + k] = fm["w"]["mean"]
        tabs[s] = t
    return tabs, fams


def priced_q(ledger, tab, ops_only=False):
    """sum(count x price) with the quadratic solve model: solve_<k> / gmres_it_<k> / warm_resid_<k> priced as
    n (a + b kbar + c2 kbar^2) + n_r0 w (kbar = (gmres_it - warm_resid) / n); every other key as priced()"""
    L = dict(ledger or {})
    extra = 0.0
    for k in ("r", "c"):
        n = int(L.get("solve_" + k, 0) or 0)
        if not n or not fin(tab.get("q_b_" + k)):
            continue
        nw = int(L.get("warm_resid_" + k, 0) or 0)
        K = float(L.get("gmres_it_" + k, 0) or 0) - nw
        kb = K / n
        extra += n * (tab["q_a_" + k] + tab["q_b_" + k] * kb + tab["q_c2_" + k] * kb * kb)
        if nw and fin(tab.get("q_w_" + k)):
            extra += nw * tab["q_w_" + k]
        for key in ("solve_", "gmres_it_"):
            L.pop(key + k, None)
    c, miss = priced(L, tab, ops_only=ops_only)
    return c + extra, miss


def cost_feq_q(row, tab, ops=False):
    c, miss = priced_q(row["ledger"], tab, ops_only=ops)
    if ops:
        c -= priced_q(row.get("ledger_start") or {}, tab, ops_only=True)[0]
    return c, miss


def eq_table_q(LR, qtabs):
    """the equal-error cells under the quadratic solve model (new prices); same rules as eq_table"""
    by = {}
    for r in LR:
        by.setdefault(r["scheme"], []).append(r)
    out = {}
    for key, _nm in NORMS:
        out[key] = {}
        for t in TARGETS:
            cell = {}
            tab = qtabs.get("hermes") or {}
            for arm in ("hermes_g10s", "hermes_g10"):
                rows = [dict(r, _c=cost_feq_q(r, tab)[0], _o=cost_feq_q(r, tab, True)[0])
                        for r in by.get(arm, []) if r.get("completed")]
                h = eq_hermes(rows, t, key, lambda r: r["_c"]) if rows else None
                if h:
                    h["cost_ops"] = eq_hermes(rows, t, key, lambda r: r["_o"])["cost"]
                cell[arm] = h
            for sc in ("rk3", "rk4", "ark3", "ark4"):
                rows = by.get(sc, [])
                tb = qtabs.get(sc) or {}
                cell[sc] = eq_comp(sc, rows, t, key, lambda r, tb=tb: cost_feq_q(r, tb)[0]) if rows else None
            out[key]["%g" % t] = cell
    return out


def xcheck2(a, real=True):
    """the in-run cross-check for --scheme hermes | ark3 | ark4: XCHECK_STEPS steps at the scheme's N dt from the
    mid-window sample state, plain wall (no observers, no timers) against the SAME state's table prediction, with the
    straight-line and the quadratic solve model"""
    scheme = a.scheme or "ark3"
    tj = os.path.join(rroot(a.out), "table", "%s.json" % CASE_OF[0])
    if not os.path.exists(tj):
        raise Refused("xcheck2 needs the table %s" % tj)
    T = rjson(tj)
    L = _stack(real)
    import nnj as NJ
    F, H = L.F, L.H
    if real:
        L.S.patch(a.out)
    from integrators.tools import ledger3d as LG
    import jax.numpy as jnp
    import numpy as np
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE_OF[0], window=None, toy_base=None, grid_every=None)
    if real:
        case, rf, _rrec, _rel = F._wire(ns)
    else:
        ns.window = str(a.window)
        case, rf, _rrec, _rel = H.wire_case(ns, CASE_OF[0])
    mid = [s for s in T["samples"]["states"] if s.get("path")]
    st = mid[len(mid) // 2]
    u = jnp.asarray(np.load(st["path"]))
    P = get_probe(LG)
    mon = H.new_mon()
    name, _aid = make_runner(scheme, case, H, F, NJ, mon, rf)
    N = int(T["N"][scheme])
    M = float(case.spec["cend"]) / N
    u0, t0_, spec0 = case.u0, case.t0, case.spec
    out = {}
    try:
        case.u0, case.t0 = u, case.t0 + float(st["c"]) * case.h
        wu = warmup(scheme, case, NJ, name, M, P)
        case.spec = dict(spec0, cend=float(XCHECK_STEPS) * M)
        _u, _t, wall, info = NJ.S5R.RUNNERS[name](case, M)
        out = dict(wall_s=wall, ledger=info.get("ledger"), status=info.get("status"),
                   nsteps=info.get("nsteps") or info.get("steps"), warmup=wu)
    finally:
        case.u0, case.t0, case.spec = u0, t0_, spec0
    case.prob.take()
    ps = [p for p in T["per_state"] if p["state"] == st["name"]][0]
    sec = {k: v["mean"] for k, v in ps["keys"].items()}
    secq = dict(sec)
    for fam, mode in TSCHEME[scheme]:
        k = "c" if fam.endswith("_c") else "r"
        fm = ps["fams"][fam]["fit_" + mode]
        sec.update({"solve_" + k: fm.get("a"), "gmres_it_" + k: fm.get("b"), "warm_resid_" + k: fm.get("c"),
                    "solve_setup_" + k: ps["fams"][fam]["setup_s"]})
        qf = quad_fit(ps["fams"][fam]["points"] if mode == "joint" else
                      [p for p in ps["fams"][fam]["points"] if p["mode"] == "cold"], mode == "joint")
        secq.update({"q_a_" + k: qf["a"], "q_b_" + k: qf["b"], "q_c2_" + k: qf["c2"],
                     "solve_setup_" + k: ps["fams"][fam]["setup_s"]})
        if fin(qf.get("w")):
            secq["q_w_" + k] = qf["w"]
    wr = {k: sec["warm_resid_" + k] for k in ("r", "c") if fin(sec.get("warm_resid_" + k))}
    led = out.get("ledger") or {}
    pred, miss = priced(led, sec, warm_resid=wr)
    predq, missq = priced_q(led, secq)
    w = out.get("wall_s")
    rec = dict(scheme=scheme, state=st, steps=XCHECK_STEPS, N_dt=N, dt=M * case.h, wall_s=w, predicted_linear_s=pred,
               predicted_quad_s=predq, wall_over_linear=(w / pred) if (w and pred) else None,
               wall_over_quad=(w / predq) if (w and predq) else None, missing_keys=sorted(set(miss) | set(missq)),
               run=out, utc=utc(), rule="plain wall of the runner (no observers, no timers); predicted = the run's "
                                        "ledger x the same state's measured seconds")
    wjson(os.path.join(rroot(a.out), "xcheck", "%s_%s.json" % (CASE_OF[0], scheme)), rec)
    say("xcheck2: %s %d steps from %s: wall %.2f s, predicted linear %.2f s (ratio %s), quadratic %.2f s (ratio %s)" % (
        scheme, XCHECK_STEPS, st["name"], w or float("nan"), pred, _r(w, pred), predq, _r(w, predq)))
    return 0


def fcheck(a):
    """f under the OLD in-job table's build (ljc.build_case: production flux + stock limiters, the setup record's start
    state at t 1.2) and under the runs' build (smooth flux + smooth positivity, the warmed start), timed in ONE process
    by one protocol; the production build is timed FIRST (before any smooth patch) and again after (a global patch
    would show)"""
    reps = int(a.reps or REP_N)
    L = _stack(True)
    import nnj as NJ  # noqa: F401
    import ljc
    from integrators.tools import ledger3d as LG
    cp = ljc.build_case(CASE)
    rs = cp.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    prod_flag = getattr(rs, "_sfc_d", None) is None and getattr(rs, "_sfc_alpha0", None) is None
    u_stock = cp.u0
    res = {}
    res["production_f_at_stock_start"] = time_keys({"f": lambda: cp.prob.f(u_stock, 0.0)}, LG, n=reps)["f"]
    L.S.patch(a.out)
    ns = argparse.Namespace(out=a.out, work=a.work, case=CASE, window=None, toy_base=None, grid_every=None)
    cs, _rf, _r, _l = L.F._wire(ns)
    res["smooth_f_at_warmed_start"] = time_keys({"f": lambda: cs.prob.f(cs.u0, 0.0)}, LG, n=reps)["f"]
    res["smooth_f_at_stock_start"] = time_keys({"f": lambda: cs.prob.f(u_stock, 0.0)}, LG, n=reps)["f"]
    res["production_f_at_warmed_start"] = time_keys({"f": lambda: cp.prob.f(cs.u0, 0.0)}, LG, n=reps)["f"]
    res["production_f_at_stock_start_after_patch"] = time_keys({"f": lambda: cp.prob.f(u_stock, 0.0)}, LG, n=reps)["f"]
    rs2 = cp.cx.ops.RC.ss.convective_flux_solver.riemann_solver
    rec = dict(case=CASE, reps=reps, rounds=REP_ROUNDS, production_case_is_production=prod_flag,
               production_solver_untouched_after_patch=(getattr(rs2, "_sfc_d", None) is None), times=res,
               device=L.H.C.device(), utc=utc(), job=os.environ.get("SLURM_JOB_ID"),
               ratio_production_over_smooth_same_state=(res["production_f_at_stock_start"]["mean"] /
                                                        res["smooth_f_at_stock_start"]["mean"]),
               rule="one process, one protocol (time_keys: warm call, %d interleaved rounds x reps synchronised calls)"
                    % REP_ROUNDS)
    wjson(os.path.join(rroot(a.out), "fcheck", "%s.json" % CASE), rec)
    say("fcheck: production f %.4g s (stock start), smooth f %.4g s (warmed start) / %.4g s (stock start); "
        "production after the patch %.4g s; production / smooth on the same state %.3g" % (
            res["production_f_at_stock_start"]["mean"], res["smooth_f_at_warmed_start"]["mean"],
            res["smooth_f_at_stock_start"]["mean"], res["production_f_at_stock_start_after_patch"]["mean"],
            rec["ratio_production_over_smooth_same_state"]))
    return 0


def tsmoke2(a):
    """CPU preflight of xcheck2 on the TGV16 toy (after tsmoke built the toy table in the same OUT)"""
    L = _stack(real=True)
    import nnj as NJ
    W = L.SMOKE_W
    CASE_OF[0] = L.SMOKE_CASE
    NJ.case_of(L.SMOKE_CASE, W)
    ok = []
    for s in ("ark3",):
        try:
            rc = xcheck2(argparse.Namespace(out=a.out, work=a.work, window=W, scheme=s), real=False)
        except Exception as ex:                          # noqa: BLE001
            import traceback
            traceback.print_exc()
            rc = "%s: %s" % (type(ex).__name__, ex)
        xp = os.path.join(rroot(a.out), "xcheck", "%s_%s.json" % (L.SMOKE_CASE, s))
        x = rjson(xp) if os.path.exists(xp) else {}
        ok.append(("xcheck2 %s (toy) rc %r, wall %s, linear %s, quadratic %s" % (
            s, rc, x.get("wall_s"), x.get("predicted_linear_s"), x.get("predicted_quad_s")),
            rc == 0 and fin(x.get("wall_s")) and fin(x.get("predicted_quad_s"))))
    for k, v in ok:
        say("tsmoke2: %s %s" % ("OK  " if v else "FAIL", k))
    return 0 if all(v for _k, v in ok) else 1


def treport2(a):
    """md/COMPONENT_TABLE_V2_<case>.md: the V1 report (unchanged, written first), then the quadratic solve model, the
    equal-error table straight-line vs quadratic (new prices), the validation labels, the cross-checks, the f check"""
    treport(a)
    R_ = rroot(a.out)
    tj = os.path.join(R_, "table", "%s.json" % CASE)
    T = rjson(tj) if os.path.exists(tj) else {}
    lp = os.path.join(R_, "ledgers_%s.json" % CASE)
    LR = rjson(lp)["rows"] if os.path.exists(lp) else []
    old = _old_table(a.old_price)
    md = ["# Low-q Taylor-Green component price table V2 -- %s" % utc(), "",
          "V1 report (straight-line solve fit): COMPONENT_TABLE_%s.md. V2 adds the quadratic solve model "
          "t = a + b k + c2 k^2 (+ w r0) and the cross-checks." % CASE, "",
          "Prices of the earlier 'exact f-eq' tables built on the OLD in-job table (production flux at the stock "
          "start, f = 11.33 ms) are SUPERSEDED: the runs use the smooth flux + smooth positivity (f = 4.1 ms).", ""]
    rep = dict(utc=utc())
    if T and LR:
        qtabs, qfams = quad_tables(T)
        rep["quad_fams"] = {k: {m: v[m] for m in ("cold", "joint")} for k, v in qfams.items()}
        rep["quad_tables"] = qtabs
        md += ["## 1. Quadratic solve model (f-eq, mean over states; min..max)", "",
               "| family | fit | a | b | c2 | w (warm residual) | R^2 min | max rel residual |", "|---|---|---|---|---|---|---|---|"]
        for fam, v in qfams.items():
            for mode in ("cold", "joint"):
                d = v[mode]
                md.append("| %s | %s | %s (%s..%s) | %s | %s | %s | %s | %s |" % (
                    fam, mode, _g(d["a"]["mean"]), _g(d["a"]["min"]), _g(d["a"]["max"]), _g(d["b"]["mean"]),
                    _g(d["c2"]["mean"]), _g(d["w"]["mean"]), _g(d["r2_min"]), _g(d["rel_resid_max"])))
        eql = eq_table(LR, old, T["feq_tables"])
        eqq = eq_table_q(LR, qtabs)
        rep["eq_linear"], rep["eq_quad"] = eql, eqq
        md += ["", "## 2. Equal-error cost, new prices: straight-line | quadratic solve model (f-eq)", "",
               "Validation: " + "; ".join("%s %s" % (k.upper().replace("HERMES", "HERM"), v) for k, v in VALIDATION.items()
                                          if k in ("hermes", "ark3", "ark4", "rk3")), ""]
        for key, nm in NORMS:
            md += ["### %s" % nm, "", "| target | HERM stop-fix ops | HERM standard ops | RK3 | RK4 | ARK3 | "
                   "ARK4 | HERM stop-fix ops ratio vs RK3 / RK4 / ARK3 / ARK4 |", "|---|---|---|---|---|---|---|---|"]
            for t in TARGETS:
                cl, cq = eql[key]["%g" % t], eqq[key]["%g" % t]

                def two(xl, xq, fld="cost"):
                    return "%s │ %s" % (("%.0f" % xl[fld]) if xl else "-", ("%.0f" % xq[fld]) if xq else "-")
                hl, hq = cl["hermes_g10s"]["new"], cq["hermes_g10s"]
                sl, sq = cl["hermes_g10"]["new"], cq["hermes_g10"]
                rl = " / ".join(_r(hl["cost_ops"], cl[sc]["new"]["cost"]) if (hl and cl[sc]["new"]) else "-"
                                for sc in ("rk3", "rk4", "ark3", "ark4"))
                rq = " / ".join(_r(hq["cost_ops"], cq[sc]["cost"]) if (hq and cq[sc]) else "-"
                                for sc in ("rk3", "rk4", "ark3", "ark4"))
                md.append("| %.0e | %s | %s | %s | %s | %s | %s | %s │ %s |" % (
                    t, two(hl, hq, "cost_ops"), two(sl, sq, "cost_ops"), two(cl["rk3"]["new"], cq["rk3"]),
                    two(cl["rk4"]["new"], cq["rk4"]), two(cl["ark3"]["new"], cq["ark3"]),
                    two(cl["ark4"]["new"], cq["ark4"]), rl, rq))
            md.append("")
        ag = T["aggregate"]["keys"]
        md += ["## 3. RK steps: ledger convention vs measured fused step (f-eq per step)", "",
               "| scheme | ledger convention | measured fused step |", "|---|---|---|",
               "| RK3 | %s (3 f + 5 axpy + 2 scale) | %s |" % (_g(3 + 5 * ag["axpy[n=1310720]"]["feq"]["mean"] + 2 *
                                                             ag["scale[n=1310720]"]["feq"]["mean"]),
                                                          _g(ag["step[rk3]"]["feq"]["mean"])),
               "| RK4 | %s (4 f + 7 axpy) | %s |" % (_g(4 + 7 * ag["axpy[n=1310720]"]["feq"]["mean"]),
                                                    _g(ag["step[rk4]"]["feq"]["mean"])), ""]
    md += ["## 4. In-run cross-checks", "", "| scheme | steps | dt (N) | wall s | predicted linear s | wall/linear | "
           "predicted quadratic s | wall/quadratic |", "|---|---|---|---|---|---|---|---|"]
    for s in ("hermes", "ark3", "ark4"):
        xp = os.path.join(R_, "xcheck", "%s_%s.json" % (CASE, s))
        if not os.path.exists(xp):
            continue
        x = rjson(xp)
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            "HERM" if s == "hermes" else s.upper(), x.get("steps"), x.get("N_dt"), _g(x.get("wall_s")),
            _g(x.get("predicted_linear_s", x.get("predicted_s"))),
            _g(x.get("wall_over_linear", x.get("wall_over_predicted"))), _g(x.get("predicted_quad_s")),
            _g(x.get("wall_over_quad"))))
    fp = os.path.join(R_, "fcheck", "%s.json" % CASE)
    if os.path.exists(fp):
        x = rjson(fp)
        rep["fcheck"] = x
        md += ["", "## 5. f: old in-job table build vs the runs' build (one process, one protocol)", "",
               "| build | state | f mean s | cv |", "|---|---|---|---|"]
        for k, v in x["times"].items():
            md.append("| %s | %s | %s | %s |" % (k.split("_f_at_")[0], k.split("_f_at_")[1], _g(v["mean"]), _g(v["cv"])))
        md.append("")
        md.append("production / smooth on the same state: %s; production case is production: %s; production solver "
                  "untouched after the smooth patch: %s" % (_g(x["ratio_production_over_smooth_same_state"]),
                                                            x["production_case_is_production"],
                                                            x["production_solver_untouched_after_patch"]))
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    mp = os.path.join(a.out, "md", "COMPONENT_TABLE_V2_%s.md" % CASE)
    with open(mp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(md) + "\n")
    wjson(os.path.join(R_, "treport2.json"), rep)
    say("treport2: %s" % mp)
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("stage", "imports", "prices", "run", "ledgers", "report", "smoke", "table",
                                    "xcheck", "treport", "tsmoke", "wirecheck", "xcheck2", "fcheck", "tsmoke2",
                                    "treport2"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case-root", default=None)
    ap.add_argument("--src-out1", default=None)
    ap.add_argument("--src-pool", default=None)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--reps", default=None)
    ap.add_argument("--old-out1", default=None)
    ap.add_argument("--old-outg", default=None)
    ap.add_argument("--old-price", default=None)
    ap.add_argument("--schemes", default="hermes,ark3")
    ap.add_argument("--prices", action="store_true")
    ap.add_argument("--local", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "imports":
            return imports(a)
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "stage":
            if not (a.work and a.case_root and a.src_out1 and a.src_pool):
                raise Refused("stage needs --work --case-root --src-out1 --src-pool")
            return stage(a)
        if a.cmd == "ledgers":
            if not (a.old_out1 and a.old_outg):
                raise Refused("ledgers needs --old-out1 --old-outg")
            return ledgers(a)
        if a.cmd == "report":
            return report(a)
        if a.cmd == "treport":
            return treport(a)
        if a.cmd == "treport2":
            return treport2(a)
        if not a.work:
            raise Refused("%s needs --work" % a.cmd)
        if a.cmd == "prices":
            return prices(a)
        if a.cmd == "run":
            return run(a)
        if a.cmd == "smoke":
            return smoke(a)
        if a.cmd == "table":
            return table(a)
        if a.cmd == "xcheck":
            return xcheck(a)
        if a.cmd == "tsmoke":
            return tsmoke(a)
        if a.cmd == "wirecheck":
            return wirecheck(a)
        if a.cmd == "treport2":
            return treport2(a)
        if a.cmd == "xcheck2":
            return xcheck2(a)
        if a.cmd == "fcheck":
            return fcheck(a)
        if a.cmd == "tsmoke2":
            return tsmoke2(a)
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
