"""il_rec.py -- in-loop round 1, STAGE 1 recording (spec s7; record only, nothing numerical changes).

    il_rec.install(sch, rec, arm_dir, meta) -> ILRec        (il_gen calls it right after nof_core.install)
    ILRec.finish(rc) -> rc_add (0, or 5 when an arm check is False or the recording had a problem)
    il_rec.write_stage_done(job_root)                        (the job writes <job>/stage1/DONE.json LAST)

Reused AS IS (imported): nof_core.PassRecorder (rows, pieces.csv, net_c_mean_raw / net_d_mean: the recorder il_gen
already installed, untouched), nof_core.StepSaver (here on EVERY step), the projection's after-means (nzm.install's
on_note -> PassRecorder.note_zm, wired by il_gen).  est_bound is replay_o4.est_bound of 823d7a68, VERBATIM (copied: the
file is not on this branch; test_il_rec checks the text against git show 823d7a68).  replay_o4.KeepAll cannot run here
as is (it raises at the first piece and on any net pass); the keeper below keeps the same thing (every iterate u_k of
every full attempt) without raising.

What is added (all record only):
  * a pass_hook CHAINED after the PassRecorder (rec first, then this): holds device references only (no sync, no
    arithmetic, no ledger); per solve the begin / pass / end events;
  * an OUTERMOST sch.step wrapper: after the inner step (nof_core's wall already taken) the step's solves are written;
  * est_k = (3/10) h |alpha(u_k)| at every pass of every full attempt, by est_bound on a SHADOW scheme (meta['shadow']
    or meta['make_shadow']()): a separate net-free instance with its own problem, L, ledger and counters.  The live sch
    is never passed to est_bound (it calls setL and charges the ledger);
  * the would-fire exit pass of every full attempt: the first k >= 2 with rho_k = |D_k| / |D_(k-1)| <= 1 and
    F(rho_k) |D_k| <= 0.1 est_k, F = rhem3.fac_g7 (= rho / (1 - rho), the full step's own F).  Never acts.

On-disk layout = helper D's STAGE1_LAYOUT_PROPOSAL (accepted by the lead), under
  <IL_DATA_ROOT>/<job>/stage1/runs/<flow>_N<NNN>/      (no IL_DATA_ROOT: <arm_dir>/il_stage1/...; job = meta['job'] /
                                                        IL_JOB / SLURM_JOB_ID / 'local')
  solves/s<step:05d>_a<attempt>_p<piece_idx:03d>.npz   EVERY full attempt (attempt = main | rational_fallback | retry,
        p000) and every piece with >= 1 net call (attempt 'piece', p001.. in begin order within the step).
        float64: S_u S_um S_uq S_f S_fm S_fq S_Jf (full), u0 (piece), uP, u_last, u_acc, it_u (full: [npass, *state],
        row j = u_k of pass k = j), rec_u (pieces only; full: it_u[recs[i].k]).
        rec_d, rec_c float64, rec_dprev float32 ([n_rec, *state]; c = the correction the scheme ADDED, after the projection).
        '_meta' (json string): labels, passes[] (every pass, est / would-fire values on full attempts), recs[],
        would_fire, rec_k, files' dtypes.
  steps/step_XXXX.npz + steps/index.csv                StepSaver as is (every step)
  RUN.json                                              written by finish(): counts, bytes, problems, arm checks
The .npz writes run on ONE background thread (host arrays only, built in the main thread after the step's wall);
finish() drains it.  obj.run_dir = <...>/runs/<run>.  No jax import at module import (write_stage_done is jax-free).
"""
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import nof_core as K

NET_EVENT_KEYS = ("net_on", "nd_d", "nD", "q_d", "q_D", "q_gate", "q_in", "cross_l", "stop_reads")   # = n2d3_core's
HIST = ("u", "um", "uq", "f", "fm", "fq", "Jf")
EXIT_THETA = 0.1                                     # spec s7: F(rho) |D| <= 0.1 est (record only)
FORMAT = "il_stage1_v1"


# ------------------------------------------------------------------------------------------------ est_bound (823d7a68)
def est_bound(R3, sch, S, u, Lpt, tn1, h):
    """(3/10) h |alpha(u)|: rhem3 _step_body's embedded estimate (alpha_parts kernel, ALPHA3, EWom[0], p.norm), with
    the scheme's own f / jvp / ft / Lap; L formed at Lpt (production: L of the stopping pass)"""
    sch.setL(Lpt)
    with sch.led.component("est"):
        fu = sch.f(u, tn1)
        Jfu = sch.jvp(u, fu, tn1) + sch.ft(u, tn1)
        a_f, a_u = sch._kern["alpha_parts"](S["fq"], S["fm"], S["f"], S["Jf"], fu, Jfu, S["uq"], S["um"], S["u"], u, h,
                                            R3.ALPHA3)
        alpha = a_f - sch.Lap(a_u)
        return float(R3.HEM3["EWom"][0] * h * sch.p.norm(alpha))
# ------------------------------------------------------------------------------------------------ end of the copy


class _All:
    """StepSaver's step set: every step"""

    def __contains__(self, _i):
        return True

    def __iter__(self):
        return iter(())


def _fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _jd(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def pass_label(k):
    k = int(k)
    return None if k < 2 else (k if k <= 3 else ">=4")


def would_fire(passes, est, fac, theta=EXIT_THETA):
    """(k, value, threshold) of the first pass k >= 2 with rho_k <= 1 and fac(rho_k) |D_k| <= theta est_k; None if none.
    passes: the solve's pass rows (rho = |D_k| / |D_(k-1)|, nD = |D_k|); est: est_k per row (None = no estimate)"""
    for p, e in zip(passes, est):
        rho, nD = p.get("rho"), p.get("nD")
        if int(p["k"]) < 2 or rho is None or nD is None or e is None or not (rho <= 1.0):
            continue
        v, thr = float(fac(rho)) * float(nD), theta * float(e)
        if v <= thr:
            return dict(k=int(p["k"]), value=v, thr=thr, rho=rho, nD=nD, est=e)
    return None


class ILRec:
    def __init__(self, sch, rec, arm_dir, meta):
        from integrators.scheme import rhem3 as R3
        self.R3, self.sch, self.rec = R3, sch, rec
        self.meta = dict(meta or {})
        self.problems, self.n_files, self.bytes, self.n_records, self.n_solves = [], 0, 0, 0, 0
        self.bytes_f64, self.bytes_f32 = 0, 0
        self.n_full, self.n_full_fire, self.n_est = 0, 0, 0
        self.per_step = []                               # (step, bytes) for the size table
        self.wall_s = 0.0
        rm = dict(getattr(rec, "meta", None) or {})
        m = self.meta
        self.flow = m.get("flow") or rm.get("case")
        self.N = m.get("N", rm.get("N"))
        self.h_rk3 = _fl(m.get("h_rk3"))
        self.job = str(m.get("job") or os.environ.get("IL_JOB") or os.environ.get("SLURM_JOB_ID") or "local")
        root = os.environ.get("IL_DATA_ROOT")
        base = os.path.join(root, self.job) if root else os.path.join(arm_dir or ".", "il_stage1_job")
        self.job_root = base
        self.run = m.get("run") or "%s_N%03d" % (self.flow, int(self.N or 0))
        self.run_dir = os.path.join(base, "stage1", "runs", self.run)
        self.sdir = os.path.join(self.run_dir, "solves")
        os.makedirs(self.sdir, exist_ok=True)
        self.net_path = m.get("net_path", os.environ.get("N2D3_NET"))
        self.net_sha = m.get("net_sha", os.environ.get("N2D3_NET_SHA256"))
        p = getattr(sch, "prob_raw", None)
        self.gamma = m.get("gamma", getattr(p, "gamma", None))
        dx = m.get("dx", getattr(p, "dx", None))
        self.dx = None if dx is None else [float(x) for x in np.atleast_1d(np.asarray(dx, dtype=np.float64))]
        # the shadow scheme (est_bound only): never the live one
        sh = m.get("shadow")
        if sh is None and m.get("make_shadow") is not None:
            sh = m["make_shadow"]()
        if sh is sch:
            raise RuntimeError("il_rec: the shadow scheme is the live scheme")
        if sh is not None and getattr(sh, "pass_net", None) is not None:
            raise RuntimeError("il_rec: the shadow scheme must carry no pass net")
        if sh is not None and getattr(sh, "p", None) is getattr(sch, "p", object()):
            raise RuntimeError("il_rec: the shadow scheme shares the live scheme's problem object")
        self.shadow = sh
        if sh is None:
            self.problems.append("no shadow scheme (meta 'shadow' / 'make_shadow'): est_k and would-fire not recorded")
        # StepSaver on EVERY step (as is); il_gen's arm may already carry one
        if m.get("stepsaver", True):
            if rec.saver is None:
                rec.saver = K.StepSaver(os.path.join(self.run_dir, "steps"), [], to_host=np.asarray,
                                        meta=dict(rm, run=self.run))
            rec.saver.steps = _All()
        self.stepsaver_dir = rec.saver.out if rec.saver is not None else None
        # chain the pass hook after the recorder; wrap the step outermost
        self._hook0 = sch.pass_hook
        if self._hook0 is not rec:
            self.problems.append("sch.pass_hook was not the PassRecorder at install")
        sch.pass_hook = self._hook
        self._step0 = sch.step
        sch.step = self._step
        self.cur = None
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="il_rec_w")   # np.savez off the main thread
        self._futs = []

    # ---- pass hook (device references only)
    def _hook(self, ev):
        if self._hook0 is not None:
            self._hook0(ev)
        c = self.cur
        if c is None:
            return
        e = ev.get("ev")
        if e == "begin":
            kind = ev["kind"]
            if kind == "piece":
                c["n_piece"] += 1
            s = dict(kind=kind, attempt=(ev.get("attempt") if kind == "full" else "piece"),
                     piece_idx=(0 if kind == "full" else c["n_piece"]), depth=(0 if kind == "full" else ev.get("depth")),
                     h=float(ev["h"]), t0=(_fl(ev.get("t0")) if kind == "piece" else c["t"]), t1=_fl(ev.get("t1")),
                     nu=float(ev["nu"]), u0=ev.get("u0"), uP=(ev.get("uP") if kind == "piece" else ev.get("u0")),
                     passes=[], it_u=[], recs=[], r_u=[], r_d=[], r_dp=[], r_c=[], dprev=None, last=None,
                     end_ok=None, end_reason=None, u_acc=None, closed=False)
            c["solves"].append(s)
            return
        if not c["solves"]:
            return
        s = c["solves"][-1]
        if e == "pass":
            k = int(ev["k"])
            net = "D" in ev
            nd_d = float(ev["nd_d"]) if net else float(ev["nd"])
            nD = float(ev["nD"]) if net else float(ev["nd"])
            rho = ev.get("q_D") if net else ev.get("q")
            row = dict(k=k, q=_fl(ev.get("q")), nd=_fl(ev.get("nd")), nu=float(ev["nu"]), nd_d=nd_d, nD=nD,
                       q_gate=(_fl(ev.get("q_gate")) if net else _fl(ev.get("q"))), q_D=_fl(rho), rho=_fl(rho),
                       net_on=int(bool(ev.get("net_on"))) if net else 0, test=ev.get("test"), act=ev.get("act"),
                       phi_pre=ev.get("phi_pre"))
            s["passes"].append(row)
            if s["kind"] == "full":
                s["it_u"].append(ev["u"])
            if net and ev.get("net_on"):
                r = dict(k=k, nd=_fl(ev.get("nd")), nu=float(ev["nu"]), q=_fl(ev.get("q")), test=ev.get("test"),
                         act=ev.get("act"), q_phi=_fl(ev.get("q_gate")), rho=_fl(ev.get("q_D")), pass_label=pass_label(k))
                r.update({kk: (ev.get(kk) if not isinstance(ev.get(kk), float) else _fl(ev.get(kk)))
                          for kk in NET_EVENT_KEYS})
                s["recs"].append(r)
                if s["kind"] == "piece":
                    s["r_u"].append(ev["u"])
                s["r_d"].append(ev["d"])
                s["r_dp"].append(s["dprev"])
                s["r_c"].append(ev.get("c"))
            s["dprev"] = ev.get("d")
            s["last"] = (ev.get("u"), ev.get("D") if net else ev.get("d"))
            return
        if e == "end":
            s.update(end_ok=bool(ev.get("ok")), end_reason=str(ev.get("reason")),
                     u_acc=(ev.get("u") if ev.get("ok") else None), closed=True)

    # ---- outermost step wrapper
    def _step(self, S, dt, tight=False):
        self.cur = dict(i=len(self.rec.steps), S=S, dt=float(dt), t=float(S["t"]), solves=[], n_piece=0)
        out = None
        try:
            out = self._step0(S, dt, tight=tight)
            return out
        finally:
            c, self.cur = self.cur, None
            t1 = time.perf_counter()
            try:
                self._flush(c, out)
            except Exception as ex:                      # noqa: BLE001  record only: never changes the run
                self.problems.append("step %d: write failed: %s: %s" % (c["i"], type(ex).__name__, str(ex)[:300]))
            self.wall_s += time.perf_counter() - t1

    # ---- writing (host, after the step)
    def _labels(self, c):
        N = int(self.N) if self.N is not None else None
        third = min(2, (3 * c["i"]) // N) if N else None
        return dict(format=FORMAT, run=self.run, flow=self.flow, N=N, M=(c["dt"] / self.h_rk3 if self.h_rk3 else None),
                    h_rk3=self.h_rk3, dt=c["dt"], step=c["i"], t_step=c["t"], third=third, net_sha=self.net_sha,
                    net_path=self.net_path, gamma=_fl(self.gamma), dx=self.dx, arm=self.meta.get("arm"), job=self.job)

    def _ests(self, c, s):
        if self.shadow is None or s["kind"] != "full" or s["t1"] is None:
            return [None] * len(s["passes"])
        S, out = c["S"], []
        for j, u in enumerate(s["it_u"]):
            try:
                out.append(est_bound(self.R3, self.shadow, S, u, u, s["t1"], s["h"]))
                self.n_est += 1
            except Exception as ex:                      # noqa: BLE001
                self.problems.append("step %d %s pass %d: est failed: %s" % (c["i"], s["attempt"], j, str(ex)[:200]))
                out.append(None)
        return out

    def _flush(self, c, out):
        lab = self._labels(c)
        full_ok = None
        for s in c["solves"]:
            if s["kind"] == "full":
                full_ok = s["end_ok"]
        nbytes0 = self.bytes
        step_ok = out is not None
        for s in c["solves"]:
            if s["kind"] == "piece" and not s["recs"]:
                continue
            ests = self._ests(c, s)
            wf = None
            if s["kind"] == "full":
                self.n_full += 1
                for row, e in zip(s["passes"], ests):
                    row["est"] = e
                    if e is not None and int(row["k"]) >= 2 and row["rho"] is not None and row["rho"] <= 1.0:
                        row["fire_val"] = float(self.R3.fac_g7(row["rho"])) * row["nD"]
                        row["fire_thr"] = EXIT_THETA * e
                wf = would_fire(s["passes"], ests, self.R3.fac_g7)
                self.n_full_fire += int(wf is not None)
            arrs = {}
            f64 = lambda a: np.asarray(a, dtype=np.float64)   # noqa: E731
            if s["kind"] == "full":
                for kk in HIST:
                    if kk in c["S"]:
                        arrs["S_" + kk] = f64(c["S"][kk])
                if s["it_u"]:
                    arrs["it_u"] = np.stack([f64(u) for u in s["it_u"]])
            else:
                arrs["u0"] = f64(s["u0"])
                if s["r_u"]:
                    arrs["rec_u"] = np.stack([f64(u) for u in s["r_u"]])
            if s["uP"] is not None:
                arrs["uP"] = f64(s["uP"])
            if s["last"] is not None and s["last"][0] is not None and s["last"][1] is not None:
                arrs["u_last"] = f64(s["last"][0]) + f64(s["last"][1])
            if s["u_acc"] is not None:
                arrs["u_acc"] = f64(s["u_acc"])
            if s["recs"]:
                z = np.zeros_like(f64(s["r_d"][0]))
                arrs["rec_d"] = np.stack([f64(d) for d in s["r_d"]])
                arrs["rec_dprev"] = np.stack([f64(d) if d is not None else z for d in s["r_dp"]]).astype(np.float32)
                arrs["rec_c"] = np.stack([f64(x) if x is not None else z for x in s["r_c"]])
            attempt_ok = s["end_ok"] if s["kind"] == "piece" else full_ok
            sid = "s%05d_a%s_p%03d" % (c["i"], s["attempt"], s["piece_idx"])
            meta = dict(lab, kind=s["kind"], member=s["kind"], attempt=s["attempt"], depth=s["depth"],
                        piece_idx=s["piece_idx"], h=s["h"], h_over_dt=s["h"] / c["dt"], t0=s["t0"], t1=s["t1"],
                        S_t=(_fl(c["S"].get("t")) if s["kind"] == "full" else None), nu=s["nu"], end_ok=s["end_ok"],
                        end_reason=s["end_reason"], attempt_ok=attempt_ok, step_returned=step_ok,
                        solve_id="%s/%s" % (self.run, sid), passes=s["passes"], recs=s["recs"],
                        rec_k=[r["k"] for r in s["recs"]], n_rec=len(s["recs"]), would_fire=wf,
                        exit_rule="first k >= 2 with rho <= 1 and fac_g7(rho) |D_k| <= %g est_k (record only)" % EXIT_THETA,
                        est_rule="replay_o4.est_bound (823d7a68) on the shadow scheme, L at u_k, est at it_u[k]",
                        dtypes={k: str(v.dtype) for k, v in arrs.items()},
                        it_u_row="it_u[j] = u_k of pass k = j (full); rec_u only in pieces (full: it_u[rec_k[i]])")
            arrs["_meta"] = np.array(json.dumps(meta, default=_jd))
            p = os.path.join(self.sdir, sid + ".npz")
            for k, v in arrs.items():
                if k == "_meta":
                    continue
                if v.dtype == np.float64:
                    self.bytes_f64 += v.nbytes
                else:
                    self.bytes_f32 += v.nbytes
            nb = sum(v.nbytes for v in arrs.values())
            self.bytes += nb
            self.n_solves += 1
            self.n_records += len(s["recs"])
            self._futs.append((p, self._pool.submit(self._write, p, arrs)))   # host arrays only: the thread never
        self.per_step.append((c["i"], self.bytes - nbytes0))                  # touches the scheme or the device

    def _write(self, p, arrs):
        tmp = p + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, p)
        with self._lock:
            self.n_files += 1
            self.bytes_disk = getattr(self, "bytes_disk", 0) + os.path.getsize(p)

    def drain(self):
        """wait for every queued write; failures -> problems"""
        futs, self._futs = self._futs, []
        for p, f in futs:
            try:
                f.result()
            except Exception as ex:                      # noqa: BLE001
                self.problems.append("write %s failed: %s: %s" % (os.path.basename(p), type(ex).__name__, str(ex)[:200]))

    def finish(self, rc=None):
        self.drain()
        self._pool.shutdown(wait=True)
        sv = self.rec.saver
        checks = self.meta.get("arm_checks") or {}
        bad = [k for k, v in checks.items() if isinstance(v, dict) and not v.get("ok", True)]
        stepsaver_bytes = getattr(sv, "bytes", None) if sv is not None else None
        nst = max(len(self.per_step), 1)
        out = dict(format=FORMAT, run=self.run, flow=self.flow, N=self.N, rc_in=rc, n_steps=len(self.per_step),
                   n_solves=self.n_solves, n_records=self.n_records, n_full_attempts=self.n_full,
                   n_full_would_fire=self.n_full_fire, n_est=self.n_est, solves_bytes=self.bytes,
                   solves_bytes_on_disk=getattr(self, "bytes_disk", 0), n_files_written=self.n_files,
                   solves_bytes_f64_arrays=self.bytes_f64, solves_bytes_f32_arrays=self.bytes_f32,
                   solves_bytes_per_step_mean=self.bytes / nst, stepsaver_dir=self.stepsaver_dir,
                   stepsaver_bytes=stepsaver_bytes,
                   stepsaver_bytes_per_step_mean=(stepsaver_bytes / nst if stepsaver_bytes is not None else None),
                   per_step_solves_bytes=self.per_step, wall_record_s=self.wall_s, problems=self.problems[:50],
                   n_problems=len(self.problems), arm_checks=checks, arm_checks_failed=bad,
                   shadow=(type(self.shadow).__name__ if self.shadow is not None else None),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        K.wjson(os.path.join(self.run_dir, "RUN.json"), out)
        print("[il_rec] %s: %d solves files (%d records, %d full attempts, %d would-fire), %.1f MB solves + %s MB "
              "StepSaver, %d problems, arm checks failed %s" % (
                  self.run, self.n_solves, self.n_records, self.n_full, self.n_full_fire, self.bytes / 1e6,
                  None if stepsaver_bytes is None else round(stepsaver_bytes / 1e6, 1), len(self.problems), bad),
              flush=True)
        return 5 if (bad or self.problems) else 0


def install(sch, rec, arm_dir, meta):
    return ILRec(sch, rec, arm_dir, meta)


def write_stage_done(job_root):
    """<job_root>/stage1/DONE.json from every runs/*/RUN.json (the job calls it LAST)"""
    rd = os.path.join(job_root, "stage1", "runs")
    runs = []
    for r in sorted(os.listdir(rd)):
        p = os.path.join(rd, r, "RUN.json")
        if os.path.isfile(p):
            with open(p) as fh:
                runs.append(json.load(fh))
    out = dict(format=FORMAT, runs=[r["run"] for r in runs], n_solves={r["run"]: r["n_solves"] for r in runs},
               n_records={r["run"]: r["n_records"] for r in runs},
               n_problems={r["run"]: r["n_problems"] for r in runs},
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    K.wjson(os.path.join(job_root, "stage1", "DONE.json"), out)
    return out
