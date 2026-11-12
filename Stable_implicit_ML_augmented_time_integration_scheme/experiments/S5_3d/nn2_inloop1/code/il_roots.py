"""il_roots.py -- in-loop round 1, STAGE 2: the exact roots of the in-loop records (spec INLOOP1 s4 / s7, 12 Nov 2026).

Reads the stage-1 solve files (helper B's il_rec writer; contract scratchpad inloop1/D/STAGE1_LAYOUT_PROPOSAL.txt,
accepted by the lead): one float64 npz per solve, <job>/stage1/runs/<flow>_N<NNN>/solves/s<step>_a<att>_p<piece>.npz
with the history S (full) or u0 (piece), the predictor uP, u_last, u_acc, the stacked net-call iterates rec_u / rec_d /
rec_dprev / rec_c (c AFTER projection) and a '_meta' json (labels, pass log, per-record event scalars).

Per solve, UNCHANGED n2d3 numerics (the root solver of the 2,608 out-of-loop records):
  n2d3_core._step_fn (the solve's own map Psi, L at the iterate, tight solves), psi_continue, newton_exact, newton_start
  (ruling 6: the last useful iterate), solve_target (route + no-polish label rule of 10 Nov), record_arrays,
  record_scalars (format n2v2-record-4, phase 'in', split <base>_loop with the net) -- the same closures as
  n2d3_core.run_step.  The targets' scheme never carries a net (u* = the fixed point of Psi).
Added (record only):
  - per record, per field and total, in the solver measure (|a|^2 = sum (w a)^2, nof_core.FieldOps; identity
    sqrt(sum_fields) == p.norm asserted): e_k = u* - u_k, the plain leftover u* - u_k - d_tight (the trainer's
    target x sd), the applied leftover u* - u_k - D_k (D = d + c), the update d_tight;
  - full solves: est_bound (replay_o4 823d7a68/2749acbc, imported as is) at the root (L at u*) and at every record's
    u_k (L at u_k); when the solve file carries every full-pass iterate (all_u, all_k): the true leftover at every pass;
  - drops: a solve without a root drops ALL its records (counted per record, per cell, with the reason); a record
    whose arrays are non-finite is dropped alone; a solve whose processing raised is counted in 'error' drops.
    Nothing is dropped silently: finish refuses (rc 4) unless every stage-1 solve has a DONE or an error file.
Cell (spec s6) = flow x member x size (dt, dt/2, dt/4, dt/8, ...) x pass (2, 3, >=4) x third.

Commands (env IL_DATA_ROOT = the data root, never hard-coded; <job> = a folder under it):
  <jax py> -B il_roots.py run    --job J [--nproc 6] [--wait-s 0]  wait for <job>/stage1/DONE.json, P worker
                                                                     processes on the one GPU, then finish
  <jax py> -B il_roots.py work   --job J --wid i --nproc P          one worker: solves i, i+P, ... (resumable)
  python   -B il_roots.py finish --job J                            merge drops, counts per cell, stage2/DONE.json LAST
  python   -B il_roots.py list   --job J [--nproc P]                the work split and the expected walls (no jax)
  <jax py> -B il_roots.py casecheck --job J --flow F            build one flow's case + targets' scheme (preflight)
Exit: 0 ok (stage2/DONE.json written; solves that raised are recorded and their records counted as drops, up to
IL_ROOTS_MAX_ERROR_FRAC = 0.05 of the solves); 3 stage 1 not done (timeout); 4 unfinished solves at finish; 5 more
solves raised than that fraction (no DONE; FAILED_errors.json).  'work' returns 1 when a solve raised."""
import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:                                          # the stamped tree FIRST
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "g10p_test", "code"), os.path.join(S5, "code"), os.path.join(S5, "nn2_netonoff", "code"),
           os.path.join(S5, "fullstep_replay_o4"), os.path.join(S5, "nn2_data_v3", "code")):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import numpy as np  # noqa: E402
import n2d3_names as NM  # noqa: E402
import n2d3_core as K  # noqa: E402

FORMAT_IL = "il-roots-1"
STAGE1_SOLVE_GLOB = os.path.join("stage1", "runs", "*", "solves", "*.npz")
S_KEYS = ("u", "um", "uq", "f", "fm", "fq", "Jf")             # + 't' (meta S_t): n2d3_core.HIST_KEYS
ID_TOL = 1.0e-10                                               # sqrt(sum per-field sq) vs p.norm (relative)
# expected target wall per solve (s), MEASURED: n2d3 reduced run (DONE.json walls, 1,176 solves, 6 workers sharing
# one L40S; = wall_cont + wall_newton + wall_polish), median per (flow, N, kind).  Used for the work split and the
# time estimate only.
WALL_S = {("KHr_64", 100, "full"): 31.9, ("KHr_64", 100, "piece"): 12.1, ("KHr_64", 80, "full"): 49.2,
          ("KHr_64", 80, "piece"): 14.7, ("KHr_64", 65, "full"): 75.1, ("KHr_64", 65, "piece"): 16.2,
          ("TGVL_64", 80, "full"): 25.6, ("TGVL_64", 80, "piece"): 0.9, ("TGVL_64", 65, "full"): 35.6,
          ("TGVL_64", 65, "piece"): 3.5, ("TGVL_64", 50, "full"): 61.6, ("TGVL_64", 50, "piece"): 16.5}


def say(msg):
    print("[il_roots %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def data_root():
    v = os.environ.get("IL_DATA_ROOT")
    if not v:
        raise SystemExit("il_roots: IL_DATA_ROOT is not set (the data root is never hard-coded)")
    return v


def job_dir(job):
    return job if os.path.isabs(job) else os.path.join(data_root(), job)


# ------------------------------------------------------------------------------------------------ labels / cells
def size_label(h_over_dt):
    """dt, dt/2, dt/4, ... from h / dt (exact powers of two; anything else is labelled by its value)"""
    r = float(h_over_dt)
    if r <= 0 or not math.isfinite(r):
        return "h/dt=%r" % r
    n = round(-math.log2(r))
    if n >= 0 and abs(r * 2 ** n - 1.0) < 1e-9:
        return "dt" if n == 0 else "dt/%d" % (2 ** n)
    return "h/dt=%.6g" % r


def pass_label(k):
    k = int(k)
    return str(k) if k in (2, 3) else (">=4" if k >= 4 else str(k))


def cell_of(meta, k):
    return dict(flow=meta["flow"], member=meta["member"], size=size_label(meta["h_over_dt"]), pass_=pass_label(k),
                third=int(meta["third"]))


def cell_key(c):
    return "%s|%s|%s|%s|%s" % (c["flow"], c["member"], c["size"], c["pass_"], c["third"])


# ------------------------------------------------------------------------------------------------ stage 1 reader
def solve_files(jd):
    return sorted(glob.glob(os.path.join(jd, STAGE1_SOLVE_GLOB)))


def solve_name(path):
    """<flow>_N<NNN>/<file stem>: the stage-2 folder of the solve"""
    return "%s/%s" % (os.path.basename(os.path.dirname(os.path.dirname(path))),
                      os.path.splitext(os.path.basename(path))[0])


def read_meta(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["_meta"]))


def status_of(ok, reason):
    """n2d3_core.Collector._close's rule, verbatim"""
    return "converged" if ok else ("cut" if reason == "cut" else "capped" if "cap" in str(reason) else "diverged")


def load_solve(path):
    """(s, S, meta): s = the n2d3 Collector's solve dict (host float64 arrays), S = the full step's history or None"""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["_meta"]))
        A = {k: np.array(z[k], dtype=np.float64) for k in z.files if k != "_meta"}
    sha = str(meta.get("net_sha") or "")
    if len(sha) != 64 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError("%s: net_sha %r is not a 64-hex sha256" % (path, sha))
    kind = meta["kind"]
    if kind not in ("full", "piece"):
        raise ValueError("%s: kind %r" % (path, kind))
    S = None
    if kind == "full":
        S = {k: A["S_" + k] for k in S_KEYS}
        S["t"] = float(meta["S_t"])
    recs = meta.get("recs") or []
    n = len(recs)
    if kind == "full" and n:                                   # B: full files keep every pass iterate it_u[k] (row = k)
        rk = [int(x) for x in (meta.get("rec_k") or [r["k"] for r in recs])]
        if [int(r["k"]) for r in recs] != rk:
            raise ValueError("%s: rec_k %s != recs k %s" % (path, rk, [r["k"] for r in recs]))
        A["rec_u"] = A["it_u"][rk]
    for k in ("rec_u", "rec_d", "rec_dprev", "rec_c"):
        if n and (k not in A or A[k].shape[0] != n):
            raise ValueError("%s: %s rows %s != %d records" % (path, k, None if k not in A else A[k].shape[0], n))
    passes = list(meta.get("passes") or [])
    st = status_of(bool(meta["end_ok"]), str(meta.get("end_reason")))
    stop_at = None                                             # the Collector's rec_stopped_at: first q > 1, k >= K_MIN
    for p in passes:
        q = p.get("q")
        if q is not None and int(p["k"]) >= NM.K_MIN and float(q) > 1.0:
            stop_at = int(p["k"])
            break
    keep = []
    for i, r in enumerate(recs):
        rr = dict(k=int(r["k"]), q=float(r["q"]), nd=float(r["nd"]), nu=float(r.get("nu", meta["nu"])),
                  test=r.get("test"), u=A["rec_u"][i], d=A["rec_d"][i], d_prev=A["rec_dprev"][i], solve=0,
                  net={kk: r.get(kk) for kk in K.NET_EVENT_KEYS}, c=A["rec_c"][i], q_sel=float(r["q_phi"]),
                  rho=r.get("rho"), act=r.get("act"), i=i)
        keep.append(rr)
    # ruling 6 (Newton start = the solve's last useful iterate): the last record before the solve's first q > 1
    use = [r for r in keep if stop_at is None or r["k"] < stop_at]
    s = dict(id=int(meta.get("piece_idx", 0)), kind=kind, attempt=meta.get("attempt"),
             depth=(None if kind == "full" else meta.get("depth")), h=float(meta["h"]),
             t0=(None if kind == "full" else meta.get("t0")), t1=meta.get("t1"), nu=float(meta["nu"]),
             passes=passes, keep=keep, useful_seen=len(keep), rec_stopped_at=stop_at, status=st,
             reason=str(meta.get("end_reason")), n_cands=len(keep),
             _u0=(A["S_u"] if kind == "full" else A["u0"]), _uP=A["uP"], _ulast=A.get("u_last"),
             _uacc=(A.get("u_acc") if st == "converged" else None), _uuse=(use[-1]["u"] if use else None),
             k_last_useful=(use[-1]["k"] if use else None), _dprev=None, _lastpair=None,
             _all_u=A.get("it_u"), _all_k=(list(range(A["it_u"].shape[0])) if "it_u" in A else None),
             would_fire=meta.get("would_fire"))
    if s["status"] == "converged" and s["_uacc"] is None:
        raise ValueError("%s: converged solve without u_acc" % path)
    return s, S, meta


# ------------------------------------------------------------------------------------------------ the backend
class Backend:
    """what n2d3_core.run_step gets from n2d3.CaseCtx, per flow: the targets' scheme (G1.make_scheme, no net, preset
    g10p), host / dev, kappa / cfl, gamma, dx, the case's t0 and h_RK3, rhem3 (est_bound).  ORCD only (jax)."""

    def __init__(self):
        import n2d3 as DRV
        self.DRV = DRV
        self.G1, self.H, self.NJ, self.np, self.jax, self.jnp, self.R3 = DRV.jax_side()
        self.cases = {}
        self.featurize = None
        self.newton_fn = None
        self.host = lambda a: np.array(a, dtype=np.float64)
        self.dev = self.jnp.asarray
        self.block = self.jax.block_until_ready

    def case(self, flow):
        if self.cases and flow not in self.cases:
            raise CaseUnavailable("one case per process (nnj.case_of): this worker has %s, asked %s" % (
                list(self.cases), flow))
        if getattr(self, "_case_error", None) is not None:   # never rebuild after a failure (the E31 state_dir
            raise CaseUnavailable(self._case_error)            # patches re-wrap on every attempt -> RecursionError)
        try:
            return self._case(flow)
        except Exception as ex:                                # noqa: BLE001
            self._case_error = "%s: %s" % (type(ex).__name__, str(ex)[:400])
            raise

    def _case(self, flow):
        if flow not in self.cases:
            c = self.NJ.case_of(flow, NM.WINDOW)
            if getattr(c, "sfc", None) is None:
                raise SystemExit("il_roots: %s is not on the smooth flux" % flow)
            self.cases[flow] = (c, self.NJ.fields_of(c))
        return self.cases[flow]

    def tsch(self, meta):
        c, _ = self.case(meta["flow"])
        return self.G1.make_scheme(self.H, self.NJ, c, NM.PRESET)

    def kappa_fn(self, ts, u):
        return ts.kappa(u)

    def cfl_fn(self, meta):
        c, _ = self.case(meta["flow"])
        return lambda u, hh: self.NJ.acfl(c, u, hh)

    def gamma(self, meta):
        return self.case(meta["flow"])[1].g

    def dx(self, meta):
        return tuple(self.case(meta["flow"])[0].dx)

    def t0_h(self, meta):
        c, _ = self.case(meta["flow"])
        return float(c.t0), float(c.h)

    def peak(self):
        try:
            import jaxstats
            return jaxstats.peak_memory()
        except Exception:                                      # noqa: BLE001  record only
            return None


# ------------------------------------------------------------------------------------------------ measure
def field_ops(tsch, host):
    import nof_core as NC
    p = tsch.p
    return NC.FieldOps(p.xp, getattr(getattr(tsch, "prob_raw", None), "w", None), host)


def per_field(fo, p, a, label):
    """per-field norms (solver measure) + total; asserts the identity sqrt(sum_f sq_f) == p.norm(a)"""
    sq = fo.sq(a)
    tot = math.sqrt(max(sum(sq), 0.0))
    ref = float(p.norm(a))
    if not (abs(tot - ref) <= ID_TOL * max(ref, 1e-300) or (ref == 0.0 and tot == 0.0)):
        raise RuntimeError("il_roots: per-field %s: sqrt(sum sq) %.17g != p.norm %.17g (the per-field split is not "
                           "the solver measure)" % (label, tot, ref))
    return [math.sqrt(max(x, 0.0)) for x in sq], ref


def est_fn():
    import replay_o4 as RO
    return RO.est_bound


# ------------------------------------------------------------------------------------------------ one solve
def plan_of(meta, t0_case, h_rk3):
    """the n2d3 plan dict record_scalars reads, from the stage-1 labels (split by n2d3_core.split_of on (flow, N,
    third): a LABEL only, il_train splits by whole step)"""
    M = float(meta["M"]) if meta.get("M") is not None else float(meta["dt"]) / float(h_rk3)
    c_start = (float(meta["t_step"]) - float(t0_case)) / float(h_rk3)
    third = int(meta["third"])
    return dict(case=meta["flow"], N=int(meta["N"]), M=M, step=int(meta["step"]), c_start=c_start, c0=c_start - 2.0 * M,
                third=third, window=K.window_of(c_start), split=K.split_of(meta["flow"], int(meta["N"]), third),
                sid="%s__N%03d__s%05d" % (meta["flow"], int(meta["N"]), int(meta["step"])), priority=meta["member"],
                map_full=None, map_piece=None)


def run_solve(path, out2, be, log=say):
    """ONE stage-1 solve -> <out2>/records/<solve_name>/r_XXX.npz + DONE.json (written last).  Returns the DONE dict."""
    name = solve_name(path)
    d = os.path.join(out2, "records", name)
    if os.path.isdir(d):
        import shutil
        shutil.rmtree(d)                                       # an interrupted earlier attempt of this solve only
    os.makedirs(d)
    W = {}
    t1 = time.perf_counter()
    s, S, meta = load_solve(path)
    W["load_s"] = time.perf_counter() - t1
    host, dev = be.host, be.dev
    t0c, h_rk3 = be.t0_h(meta)
    if meta.get("h_rk3") is not None and abs(float(meta["h_rk3"]) - h_rk3) > 1e-12 * h_rk3:
        raise ValueError("%s: stage-1 h_rk3 %r != the case's %r" % (path, meta["h_rk3"], h_rk3))
    plan = plan_of(meta, t0c, h_rk3)
    sid = plan["sid"]
    netrec = dict(net=meta.get("net_path") or "in-loop net", net_weights_sha256=meta["net_sha"],
                  net_preset=NM.PRESET, v3_net_stop_reads=meta.get("v3_net_stop_reads", "D"))
    t1 = time.perf_counter()
    tsch = be.tsch(meta)
    W["construct_target_s"] = time.perf_counter() - t1
    if getattr(tsch, "pass_net", None) is not None:
        raise RuntimeError("il_roots: the targets' scheme must carry no pass net")
    p = tsch.p
    norm = p.norm
    fo = field_ops(tsch, host)

    def finite(u):
        return bool(p.xp.all(p.xp.isfinite(u)))
    Sd = {k: dev(v) for k, v in S.items() if k != "t"} if S is not None else None
    if Sd is not None:
        Sd["t"] = S["t"]
    # ---- the target: n2d3_core.run_step's closures, unchanged
    t1 = time.perf_counter()
    fn = K._step_fn(tsch, s, Sd, dev)
    start = s["_uacc"] if s["status"] == "converged" else s["_ulast"]
    u_ns, ns_name, ns_k = K.newton_start(s)
    if s["kind"] == "full":
        ctx = dict({k: Sd[k] for k in K.HIST_KEYS}, kind="three", u_pred=dev(u_ns), h=float(s["h"]), u_next=None,
                   start_name=ns_name, start_k=ns_k)
        un_feat = host(S["u"])
    else:
        ctx = dict(kind="one", u0=dev(s["_u0"]), t0=float(s["t0"]), h=float(s["h"]), uP=dev(u_ns),
                   u_acc=(dev(s["_uacc"]) if s["_uacc"] is not None else None), start_name=ns_name, start_k=ns_k)
        un_feat = host(s["_u0"])
    key = "%s/solve%03d" % (sid, s["id"])
    newton_fn = be.newton_fn or K.newton_exact

    def cont(s_):
        return K.psi_continue(fn, dev(start), s_["nu"], norm, finite, keep_best=True)

    def newton(_s):
        return newton_fn(tsch, ctx, key)

    def polish(u_n):
        up, pi = K.psi_continue(fn, dev(u_n), s["nu"], norm, finite, keep_best=True)
        ub = pi.pop("_best_u", None)
        if ub is not None:
            pi["gap_over_nu"] = float(norm(dev(ub) - dev(u_n))) / s["nu"]
        return up, pi

    def gap(a, b):
        return float(norm(dev(a) - dev(b))) / s["nu"]
    try:
        ustar, ti = K.solve_target(s, cont if start is not None else K._no_start, newton, log=log, polish=polish,
                                   gap=gap)
    except Exception as ex:                                    # noqa: BLE001  a root-solver failure = no root (counted)
        ustar, ti = None, dict(ok=False, route=None, dropped_reason="root solver raised %s: %s" % (
            type(ex).__name__, str(ex)[:300]))
    W["target_s"] = time.perf_counter() - t1
    recs, dropped, est = [], [], {}
    t1 = time.perf_counter()
    if ustar is None:
        for r in s["keep"]:
            dropped.append(dict(k=r["k"], i=r["i"], reason=ti.get("dropped_reason") or "no root",
                                cell=cell_of(meta, r["k"])))
    else:
        us = np.asarray(host(ustar), dtype=np.float64)
        us_d = dev(us)
        estb = None
        if s["kind"] == "full":
            estb = est_fn()
            est["star"] = estb(be.R3, tsch, Sd, us_d, us_d, float(s["t1"]), float(s["h"]))
            if s["_all_u"] is not None:                       # every full-pass iterate kept by stage 1 (spec s7)
                est["passes"] = []
                for kk, ua in zip(s["_all_k"], s["_all_u"]):
                    pf, pt = per_field(fo, p, us_d - dev(ua), "all-pass e_k")
                    est["passes"].append(dict(k=int(kk), e_k=pt, e_k_field=pf))
                wf = s.get("would_fire")
                if wf and wf.get("k") is not None:             # spec s7: the true leftover at the would-fire pass
                    hit = [x for x in est["passes"] if x["k"] == int(wf["k"])]
                    est["would_fire"] = dict(wf, e_k=(hit[0]["e_k"] if hit else None),
                                             e_k_field=(hit[0]["e_k_field"] if hit else None))
        for j, r in enumerate(s["keep"]):
            uk = dev(r["u"])
            dtg = host(fn(uk))
            kap = host(be.kappa_fn(tsch, uk)) if be.kappa_fn is not None else None
            arrs, why = K.record_arrays(r, un_feat, us, dtg, kap, be.gamma(meta), s["h"], be.dx(meta), be.featurize)
            if arrs is None:
                dropped.append(dict(k=r["k"], i=r["i"], reason=why, cell=cell_of(meta, r["k"])))
                continue
            ek = float(norm(uk - us_d))
            cf = be.cfl_fn(meta)
            ex = dict(h_rk3=float(h_rk3), t_step=float(meta["t_step"]),
                      cfl=(float(cf(uk, s["h"])) if cf is not None else None),
                      d_tight_vs_rec=float(np.linalg.norm(dtg - r["d"]) / max(np.linalg.norm(r["d"]), 1e-300)),
                      e_k_over_nu=ek / s["nu"], q_exact=float(norm(uk + dev(r["d"]) - us_d)) / max(ek, 1e-300),
                      step_outcome=("attempt ok" if meta.get("attempt_ok") else "attempt failed"), **netrec)
            # ---- record only: true leftovers per field in the solver measure
            Dk = dev(r["d"] + r["c"])
            ef, et = per_field(fo, p, us_d - uk, "e_k")
            lpf, lpt = per_field(fo, p, us_d - uk - dev(dtg), "plain leftover")
            laf, lat = per_field(fo, p, us_d - uk - Dk, "applied leftover")
            upf, upt = per_field(fo, p, dev(dtg), "update")
            ex.update(il_format=FORMAT_IL, il_pass=int(r["k"]), il_member=meta["member"],
                      il_h_over_dt=float(meta["h_over_dt"]), il_size=size_label(meta["h_over_dt"]),
                      q_phi=r["q_sel"], rho=(None if r.get("rho") is None else float(r["rho"])), il_step=int(meta["step"]),
                      il_t=float(meta["t_step"]), il_third=int(meta["third"]), il_flow=meta["flow"], il_N=int(meta["N"]),
                      il_solve_id=meta["solve_id"], il_attempt_ok=bool(meta.get("attempt_ok")), il_run=meta.get("run"),
                      il_attempt=meta.get("attempt"), il_piece_idx=meta.get("piece_idx"), il_act=r.get("act"),
                      il_cell=cell_of(meta, r["k"]), il_cell_key=cell_key(cell_of(meta, r["k"])),
                      il_stage1_file=os.path.basename(path),
                      left_e_k=et, left_e_k_field=ef, left_plain=lpt, left_plain_field=lpf, left_applied=lat,
                      left_applied_field=laf, upd_tight=upt, upd_tight_field=upf,
                      left_plain_over_upd=(lpt / upt if upt > 0 else None), measure="solver norm |a|^2 = sum (w a)^2")
            if estb is not None:
                ex.update(est_k=estb(be.R3, tsch, Sd, uk, uk, float(s["t1"]), float(s["h"])), est_star=est["star"])
            sc = K.record_scalars(plan, s, r, ti, ex, sid, j)
            arrs["_scalars"] = np.array(json.dumps(sc, default=K._jd))
            rn = "r_%03d.npz" % len(recs)
            K.savez_atomic(os.path.join(d, rn), **arrs)
            recs.append(rn)
        K.savez_atomic(os.path.join(d, "solve.npz"), un=np.asarray(un_feat, dtype=np.float64), ustar=us)
    W["records_s"] = time.perf_counter() - t1
    del tsch
    done = dict(format=FORMAT_IL, solve=name, stage1_file=path, meta={k: v for k, v in meta.items()
                                                                       if k not in ("passes", "recs")},
                kind=s["kind"], status=s["status"], n_stage1_records=len(s["keep"]), n_records=len(recs),
                records=recs, dropped=dropped, n_dropped=len(dropped), target=ti, ok=ustar is not None,
                est=est, newton_start=dict(name=ns_name, k=ns_k), walls=W, peak_memory=be.peak(),
                cells={cell_key(cell_of(meta, r["k"])): cell_of(meta, r["k"]) for r in s["keep"]},
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    K.wjson(os.path.join(d, "DONE.json"), done)
    log("%s: %s (%s), records %d, dropped %d, walls %s" % (name, s["kind"], s["status"], len(recs), len(dropped),
                                                           {k: round(v, 1) for k, v in W.items()}))
    return done


# ------------------------------------------------------------------------------------------------ split / workers
def exp_wall(meta):
    return WALL_S.get((meta["flow"], int(meta["N"]), meta["kind"]), 30.0 if meta["kind"] == "full" else 15.0)


def work_split(paths, nproc):
    """longest-first greedy: each solve to the worker with the least expected wall so far; deterministic"""
    items = sorted(((exp_wall(read_meta(p)), p) for p in paths), key=lambda x: (-x[0], x[1]))
    load = [0.0] * int(nproc)
    out = [[] for _ in range(int(nproc))]
    for w, p in items:
        i = min(range(len(load)), key=lambda j: (load[j], j))
        out[i].append(p)
        load[i] += w
    return out, load


def flow_of(path):
    """the flow of a stage-1 solve file from its run folder <flow>_N<NNN> (no file read)"""
    run = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return run.rsplit("_N", 1)[0]


def flow_workers(paths, nproc):
    """FIX 12 Nov (job 28780482): nnj.case_of allows ONE case per process, so a worker serves ONE flow.  Workers per
    flow in proportion to the flow's expected wall, >= 1 per flow with work (so the total may exceed nproc when there
    are more flows than processes).  Returns [(flow, n_workers_of_that_flow)] in flow order."""
    by = {}
    for p in paths:
        by.setdefault(flow_of(p), []).append(exp_wall(read_meta(p)))
    if not by:
        return []
    tot = sum(sum(v) for v in by.values()) or 1.0
    alloc = {f: max(1, int(round(int(nproc) * sum(v) / tot))) for f, v in by.items()}
    while sum(alloc.values()) > max(int(nproc), len(alloc)):  # trim the largest allocation first
        f = max(alloc, key=lambda k: (alloc[k], k))
        alloc[f] -= 1
    return sorted(alloc.items())


def workers_setting(env=None):
    """IL_ROOTS_WORKERS = 'KHr_64:4,TGVL_64:2' (Sanaa 12 Nov): the workers per flow of the FIRST round; unset/empty =
    the default flow_workers split (unchanged).  Returns {flow: n} (n >= 1) or None; a malformed value is refused."""
    v = (os.environ if env is None else env).get("IL_ROOTS_WORKERS", "").strip()
    if not v:
        return None
    out = {}
    for item in v.split(","):
        f, _, n = item.strip().rpartition(":")
        if not f or not n.strip().isdigit() or int(n) < 1:
            raise SystemExit("il_roots: IL_ROOTS_WORKERS=%r: expected 'flow:n,flow:n' with n >= 1" % v)
        out[f.strip()] = int(n)
    return out


def apply_setting(fw, setting):
    """the default split fw with each listed flow's count replaced by the setting (flows without work are ignored;
    unlisted flows keep the default count)"""
    if not setting:
        return fw
    return [(f, int(setting.get(f, n))) for f, n in fw]


def solve_done(out2, path):
    return os.path.exists(os.path.join(out2, "records", solve_name(path), "DONE.json"))


def err_path(out2, path):
    return os.path.join(out2, "errors", solve_name(path).replace("/", "__") + ".error.json")


class CaseUnavailable(RuntimeError):
    """the flow's case cannot be built in this process (a missing input / wiring failure): NOT a per-solve error and
    NOT a drop -- the worker stops; its solves stay without DONE (finish refuses, rc 4)"""


def work(jd, wid, nproc, be=None, log=say, flow=None):
    """one worker: the solves of ONE flow (flow given; the production path) split over nproc workers of that flow,
    wid-th share.  The flow's case is built ONCE before the first solve; if that fails the worker stops with rc 2 and
    writes no per-solve error (FIX 12 Nov, job 28780482: a missing case input was booked as 1,993 solve errors)."""
    out2 = os.path.join(jd, "stage2")
    paths = solve_files(jd)
    if flow is not None:
        paths = [p for p in paths if flow_of(p) == flow]
    mine = work_split(paths, nproc)[0][int(wid)]
    be = be or Backend()
    if flow is not None and hasattr(be, "case") and mine:
        try:
            be.case(flow)
        except BaseException as ex:                            # noqa: BLE001  incl. RecursionError
            K.wjson(os.path.join(out2, "log", "case_failed_%s_w%s.json" % (flow, wid)),
                    dict(flow=flow, error="%s: %s" % (type(ex).__name__, str(ex)[:500]), tb=traceback.format_exc()))
            log("worker %s/%s (%s): the case cannot be built (%s: %s): STOP, no solve touched" % (
                wid, nproc, flow, type(ex).__name__, str(ex)[:300]))
            return 2
    rc, n = 0, 0
    for p in mine:
        if solve_done(out2, p):
            continue
        try:
            run_solve(p, out2, be, log=log)
            n += 1
            if os.path.exists(err_path(out2, p)):
                os.remove(err_path(out2, p))
        except Exception as ex:                                # noqa: BLE001  recorded; its records counted at finish
            rc = 1
            K.wjson(err_path(out2, p), dict(solve=solve_name(p), stage1_file=p, error="%s: %s" % (type(ex).__name__, ex),
                                           tb=traceback.format_exc()))
            log("%s: FAILED %s" % (solve_name(p), ex))
    log("worker %s/%s: %d solves done this pass, rc %d" % (wid, nproc, n, rc))
    return rc


def _add(tab, ck, cell, key, n=1):
    row = tab.setdefault(ck, dict(cell, records=0, dropped=0, stage1_records=0, drop_reasons={}))
    row[key] += n
    return row


def finish(jd, log=say):
    """merge: per-cell counts (stage-1 records, written, dropped by reason), drops.jsonl, stage2/DONE.json LAST.
    rc 4 (no DONE) when a stage-1 solve has neither a DONE nor an error file."""
    out2 = os.path.join(jd, "stage2")
    paths = solve_files(jd)
    tab, drops, missing, errors = {}, [], [], []
    n_rec = n_drop = n_s1 = 0
    for p in paths:
        dpath = os.path.join(out2, "records", solve_name(p), "DONE.json")
        meta = read_meta(p)
        if os.path.exists(dpath):
            with open(dpath) as fh:
                dn = json.load(fh)
            if len(dn["records"]) != len([f for f in os.listdir(os.path.dirname(dpath)) if f.startswith("r_")]):
                raise RuntimeError("il_roots finish: %s: DONE lists %d records, folder has others" % (p, len(dn["records"])))
            if dn["n_records"] + dn["n_dropped"] != dn["n_stage1_records"]:
                raise RuntimeError("il_roots finish: %s: %d written + %d dropped != %d stage-1 records" % (
                    p, dn["n_records"], dn["n_dropped"], dn["n_stage1_records"]))
            dropped_i = {x["i"] for x in dn["dropped"]}
            for x in dn["dropped"]:
                ck = cell_key(x["cell"])
                row = _add(tab, ck, x["cell"], "dropped")
                row["drop_reasons"][x["reason"]] = row["drop_reasons"].get(x["reason"], 0) + 1
                drops.append(dict(x, solve=dn["solve"], stage1_file=p))
            for i, r in enumerate(meta.get("recs") or []):
                c = cell_of(meta, r["k"])
                _add(tab, cell_key(c), c, "stage1_records")
                if i not in dropped_i:
                    _add(tab, cell_key(c), c, "records")
            n_rec += dn["n_records"]
            n_drop += dn["n_dropped"]
            n_s1 += dn["n_stage1_records"]
        elif os.path.exists(err_path(out2, p)):               # a solve that raised: all its records dropped, counted
            with open(err_path(out2, p)) as fh:
                er = json.load(fh)
            errors.append(er)
            for i, r in enumerate(meta.get("recs") or []):
                c = cell_of(meta, r["k"])
                _add(tab, cell_key(c), c, "stage1_records")
                row = _add(tab, cell_key(c), c, "dropped")
                why = "error: %s" % er["error"][:120]
                row["drop_reasons"][why] = row["drop_reasons"].get(why, 0) + 1
                drops.append(dict(k=int(r["k"]), i=i, reason=why, cell=c, solve=solve_name(p), stage1_file=p))
                n_drop += 1
                n_s1 += 1
        else:
            missing.append(solve_name(p))
    if missing:
        log("finish: %d stage-1 solves without DONE or error (first %s): stage2/DONE.json NOT written" % (
            len(missing), missing[:3]))
        return 4
    if n_rec + n_drop != n_s1:
        raise RuntimeError("il_roots finish: %d written + %d dropped != %d stage-1 records" % (n_rec, n_drop, n_s1))
    tmp = os.path.join(out2, "drops.jsonl.tmp")
    with open(tmp, "w") as fh:
        for x in drops:
            fh.write(json.dumps(x, default=K._jd) + "\n")
    os.replace(tmp, os.path.join(out2, "drops.jsonl"))
    s1 = os.path.join(jd, "stage1", "DONE.json")
    done = dict(format=FORMAT_IL, job=jd, n_solves=len(paths), n_solves_error=len(errors), n_stage1_records=n_s1,
                n_records=n_rec, n_dropped=n_drop, cells=sorted(tab.values(), key=lambda r: cell_key(
                    dict(r))), stage1_done_sha256=(hashlib.sha256(open(s1, "rb").read()).hexdigest()
                                                   if os.path.exists(s1) else None),
                record_layout="stage2/records/<flow>_N<NNN>/<solve>/r_XXX.npz (+ DONE.json, solve.npz)",
                drops="stage2/drops.jsonl", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    mx = float(os.environ.get("IL_ROOTS_MAX_ERROR_FRAC", "0.05"))
    if paths and len(errors) > mx * len(paths):               # systematic failure: a STOP, not a drop count
        K.wjson(os.path.join(out2, "FAILED_errors.json"), dict(done, max_error_frac=mx))
        log("finish: %d of %d solves raised (> %.0f %%): stage2/DONE.json NOT written (see FAILED_errors.json)" % (
            len(errors), len(paths), 100 * mx))
        return 5
    K.wjson(os.path.join(out2, "DONE.json"), done)
    log("finish: %d solves (%d raised, records counted as drops), stage-1 records %d = written %d + dropped %d; "
        "%d cells" % (len(paths), len(errors), n_s1, n_rec, n_drop, len(tab)))
    return 0


def wait_stage1(jd, wait_s, poll_s=30.0):
    p = os.path.join(jd, "stage1", "DONE.json")
    t_end = time.time() + float(wait_s)
    while not os.path.exists(p):
        if time.time() >= t_end:
            return False
        time.sleep(min(poll_s, max(0.0, t_end - time.time())))
    return True


def missing_solves(jd):
    out2 = os.path.join(jd, "stage2")
    return [p for p in solve_files(jd) if not solve_done(out2, p)]


def run(jd, nproc, wait_s, log=say):
    """wait for stage 1, then rounds of worker processes on the one GPU: P, then P/2, then 1 for whatever is still
    without a DONE (a crashed worker, an OOM, a solve that raised); then finish (writes stage2/DONE.json last)"""
    if not wait_stage1(jd, wait_s):
        log("stage 1 not done (%s/stage1/DONE.json missing after %s s)" % (jd, wait_s))
        return 3
    os.makedirs(os.path.join(jd, "stage2", "log"), exist_ok=True)
    env = dict(os.environ)
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    # PREFLIGHT (standing rule, 12 Nov, job 28780482): build EVERY flow's case, one process per flow (nnj: one case
    # per process), before any per-solve work; a failure stops the stage as a missing input (rc 3), nothing booked
    flows = sorted({flow_of(p) for p in missing_solves(jd)})
    bad = []
    for flow in flows:
        lp = os.path.join(jd, "stage2", "log", "preflight_case_%s.log" % flow)
        with open(lp, "a") as lf:
            r = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "casecheck", "--job", jd, "--flow",
                                flow], env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        log("preflight: case %s -> rc %d (%s)" % (flow, r, lp))
        if r != 0:
            bad.append(flow)
    if bad:
        log("preflight FAILED: the case(s) %s cannot be built: STOP before any solve (missing input, not drops)" % bad)
        return 3
    rounds = []
    P = int(nproc)
    while P >= 1:
        rounds.append(P)
        P = P // 2 if P > 1 else 0
    for rnd, P in enumerate(rounds[:3] if len(rounds) >= 3 else rounds):
        miss = missing_solves(jd)
        if not miss:
            break
        fw = flow_workers(miss, max(1, min(P, len(miss))))
        if rnd == 0:                                           # Sanaa 12 Nov: IL_ROOTS_WORKERS sets the first round
            st = workers_setting()
            if st:
                log("round 0: IL_ROOTS_WORKERS %s replaces the default split %s" % (st, fw))
                fw = apply_setting(fw, st)
        log("round %d: %d solves without DONE; workers per flow %s" % (rnd, len(miss), fw))
        ps, case_fail = [], False
        for flow, nf in fw:
            for i in range(nf):
                lf = open(os.path.join(jd, "stage2", "log", "worker_r%d_%s_w%d.log" % (rnd, flow, i)), "a")
                ps.append((subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "work", "--job", jd,
                                             "--flow", flow, "--wid", str(i), "--nproc", str(nf)], env=env, stdout=lf,
                                            stderr=subprocess.STDOUT), lf, flow))
        for pr, lf, flow in ps:
            rc = pr.wait()
            lf.close()
            log("round %d worker (%s) rc %s" % (rnd, flow, rc))
            case_fail = case_fail or rc == 2
        if case_fail:                                          # a missing input: retry rounds cannot help
            log("round %d: a flow's case could not be built (stage2/log/case_failed_*.json): no further rounds" % rnd)
            break
    return finish(jd, log=log)


def casecheck(flow, log=say):
    """build ONE flow's case and its targets' scheme (the stage-2 wiring), nothing else; rc 0 ok, 3 failed"""
    try:
        be = Backend()
        c, fl = be.case(flow)
        ts = be.G1.make_scheme(be.H, be.NJ, c, NM.PRESET)
        log("casecheck %s: ok (t0 %r, h_RK3 %r, u0 %s, scheme %s, jf %s)" % (
            flow, float(c.t0), float(c.h), tuple(c.u0.shape), type(ts).__name__, ts.o.get("jf")))
        return 0
    except BaseException as ex:                                # noqa: BLE001
        log("casecheck %s: FAILED %s: %s | %s" % (flow, type(ex).__name__, str(ex)[:500], traceback.format_exc()))
        return 3


def listing(jd, nproc, log=say):
    paths = solve_files(jd)
    for flow, nf in flow_workers(paths, nproc):
        fp = [p for p in paths if flow_of(p) == flow]
        split, load = work_split(fp, nf)
        log("%s: %d stage-1 solves, %d workers; expected wall per worker (s, measured n2d3 medians at 6 workers/GPU): "
            "%s" % (flow, len(fp), nf, [round(x) for x in load]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("run", "work", "finish", "list", "casecheck"):
        s = sub.add_parser(c)
        s.add_argument("--job", required=True)
        if c in ("run", "work", "list"):
            s.add_argument("--nproc", type=int, default=6)
        if c == "work":
            s.add_argument("--wid", type=int, required=True)
            s.add_argument("--flow", default=None)
        if c == "casecheck":
            s.add_argument("--flow", required=True)
        if c == "run":
            s.add_argument("--wait-s", type=float, default=0.0)
    a = ap.parse_args(argv)
    jd = job_dir(a.job)
    if a.cmd == "run":
        return run(jd, a.nproc, a.wait_s)
    if a.cmd == "work":
        return work(jd, a.wid, a.nproc, flow=a.flow)
    if a.cmd == "finish":
        return finish(jd)
    if a.cmd == "casecheck":
        return casecheck(a.flow)
    return listing(jd, a.nproc)


if __name__ == "__main__":
    sys.exit(main())
