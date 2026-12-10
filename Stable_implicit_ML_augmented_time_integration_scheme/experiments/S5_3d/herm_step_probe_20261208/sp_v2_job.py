"""sp_v2_job.py -- TRAINING_DATA_SPEC_v2 Taylor-Green cases (sections 2, 3a, 3b, 3e, 4b, 4c, 6): ONE GPU, every child on
the shared pool (sp_tg_pool, packed by measured memory).  Jobs (spec section 6) by a case filter: --jobs A (2-D 64^2 x3 +
3-D 64^3 x5), B (128^2 x2, 256^2 x2), C (selection x4); 'A,C' runs both on one card.
Per case (one thread each; everything resumable from its files):
  develop  dev 1: coefficient = the 3d first guess; the case DEVELOPED from the TG u(0) with its own law and coefficient
           to t0 1.2 by the present cases' own build (sp_v2_chain setup: 2-D lk_chain setup / 3-D cs_case.py setup; the
           law in by sp_tg_law); D = dt_ref x rho(L_cond) at the developed start state (sp_v2_rho: the scheme's exact
           heat Jacobian, power iteration).  |D / D_target - 1| <= 0.10 -> accepted; else dev 2 at c x D_target / D;
           dev 2 outside 10 % -> STOP flag (no reference, no search).  levels/<case>.json + LEVELS.csv written the moment
           the level is fixed (or stopped).
  ref      cs_ltj ref of the accepted development (sfc smooth flux + 48 h_RK3 warm-up + RK3 reference), as every case
  search   plain HERM lock6 (sp_tg_run through sp_v2_chain entry): 64 -> sp_search.drive_new_case from N_ref;
           128 / 256 -> scan 0.5 0.7 1 1.4 2 x N_ref (256: 0.7 1 1.4, job B cut 9 Dec), drive_new_case from the scan, then the x1.1 fill between
           the finest all-fallback N and the first N with mean <= 6; ladder_3c (status 'proposed'); keep rule (4c): >= 3
           ladder steps with mean >= 6, else flagged; D at the ladder's largest step = dt_max x rho (rho measured at the
           HERM start in every run's meta); reference HERM at 4 x the largest N; second leg 8 x for the case named in
           sp_v2_cases.SECOND_LEG
  rows     probe_rows.csv (sp_tg_job.rows), LEVELS.csv, LADDERS.csv
    python -B sp_v2_job.py all|probe|rows|dry --run RUN --code-root ROOT --jobs A[,B,C]"""
import argparse
import csv
import json
import os
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
CS16 = os.path.join(S5, "nn2_inloop1", "cs16")
for _d in (HERE,):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sp_v2_cases as VC  # noqa: E402
import sp_tg_cases as TC  # noqa: E402
import sp_tg_job as SJ  # noqa: E402
import sp_tg_pool as PL  # noqa: E402
import sp_search as SS  # noqa: E402

CHAIN = os.path.join(HERE, "sp_v2_chain.py")
RHO = os.path.join(HERE, "sp_v2_rho.py")
RUNPY = os.path.join(HERE, "sp_tg_run.py")
PY = sys.executable
GIB = float(1 << 30)
# first peaks (bytes): HERM from the censuses (2-D 64^2 155 MB, 3-D 1.50 GB) scaled with cells; builds (RK3 spin-up /
# reference) ~2 x HERM's.  Every finished child re-measures its key (meta.json peak or the [cs_peak] line of its log).
PEAK0 = {"h2_64": 1.6e8, "h2_128": 6.4e8, "h2_256": 2.5e9, "h3_64": 1.51e9,
         "b2_64": 3.2e8, "b2_128": 1.3e9, "b2_256": 5.0e9, "b3_64": 3.0e9}
KEEP_MIN = 3


def say(m):
    print("[sp_v2 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def tc_ns(cases):
    return types.SimpleNamespace(SPAN=VC.SPAN, cases=lambda: cases, config_path=TC.config_path, PRESENT2=TC.PRESENT2,
                                 IDENTITY=(), MATCH=(), NEWLAWS=())


MECH_STOP = ("rho measurement rc", "setup rc")
SEARCH_RULE = "fine_end v1 (mean <= 6 and fall back <= 1/2; commit 43ad7de4)"


class JobV2(SJ.Job):
    def __init__(self, a, cases):
        SJ.Job.__init__(self, a)
        self.cases = cases
        self.reg_lock = threading.Lock()
        self.accepted = {}
        self.fakeb = os.environ.get("SP_V2_FAKE_BUILD")
        if self.fakeb and os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("sp_v2_job: SP_V2_FAKE_BUILD is a laptop-test switch; refused inside Slurm")

    def chain(self, *args):
        return [PY, "-B", self.fakeb or CHAIN] + list(args)

    # ---------------------------------------------------------------------------------------------- registry / env
    def reg_path(self):
        return self.p("v2_registry.json")

    def register(self, lab, c, coef):
        with self.reg_lock:
            reg = SJ.rjson(self.reg_path(), {}) or {}
            reg[lab] = dict(dim=c["dim"], N=c["N_grid"], law=c["law"], coef=float(coef), case=c["id"])
            SJ.wjson(self.reg_path(), reg)

    def build(self, *x):
        return self.p("build", *x)

    def env_v2(self, tid, d=None):
        e = {kk: vv for kk, vv in os.environ.items() if kk not in SJ.CLEAN}
        e.update(LTJ_CASE_ROOT=self.build("cases"), G10P_SRC_OUT=self.build("ref_out"),
                 G10P_SRC_WORK=self.build("ref_work"), G10P_PRICE_ROOT=self.build("prices"), IL_REC_OFF="1",
                 JAX_ENABLE_X64="1", LK_IDENTITY_DIR=self.build("identity"), LK_TASK=tid, SP_V2_REG=self.reg_path())
        if d:
            e["BN_KHK_FRESH_DIR"] = d
        return e

    def task(self, tid, cmd, env, key, prio, d=None):
        t = PL.Task(tid, cmd, env, self.p("log", tid + ".log"), key, prio, cwd=self.code)
        t._dir = d or ""
        self.pool.run(t)
        return t

    # ---------------------------------------------------------------------------------------------- develop
    def develop(self, c):
        """the coefficient loop of spec section 2; returns the accepted development dict or None (flagged)"""
        lv = SJ.rjson(self.p("levels", c["id"] + ".json"))
        if lv and lv.get("status") == "STOP" and any(w in str(lv.get("why", "")) for w in MECH_STOP):
            os.makedirs(self.p("levels", "mechanical_stops"), exist_ok=True)
            SJ.wjson(self.p("levels", "mechanical_stops", "%s_%d.json" % (c["id"], int(time.time()))), lv)
            lv = None
        if lv and lv.get("status") in ("accepted", "STOP"):
            return lv if lv["status"] == "accepted" else None
        key = "b%d_%d" % (c["dim"], c["N_grid"])
        coef, devs = c["guess"], []
        for i in range(1, VC.MAX_DEV + 1):
            coef = VC.coef_of(coef)
            lab = VC.label(c["dim"], c["N_grid"], c["law"], coef)
            self.register(lab, c, coef)
            rec = SJ.rjson(os.path.join(self.build("cases"), lab, "setup.json"), {}) or {}
            if not rec.get("complete"):
                t = self.task("setup_%s" % lab, self.chain("setup", "--case", lab, "--root", self.build("cases")),
                              self.env_v2("setup:%s" % lab), key, c["prio"])
                rec = SJ.rjson(os.path.join(self.build("cases"), lab, "setup.json"), {}) or {}
                if not rec.get("complete"):
                    return self.level(c, "STOP", devs, why="development %d (%s): setup rc %s, no complete record "
                                                            "(log %s)" % (i, lab, t.rc, t.log))
            rp = self.p("levels", "dev", lab + ".json")
            m = SJ.rjson(rp)
            if not m:
                t = self.task("rho_%s" % lab, self.chain("entry", RHO, "--case", lab, "--root", self.build("cases"),
                                               "--dt-ref", repr(c["dt_ref"]), "--out", rp),
                              self.env_v2("rho:%s" % lab), key, c["prio"])
                m = SJ.rjson(rp)
                if not m:
                    return self.level(c, "STOP", devs, why="development %d (%s): rho measurement rc %s (log %s)" % (
                        i, lab, t.rc, t.log))
            dv = dict(dev=i, label=lab, coef=coef, D=m["D"], rho=m["rho"], rho40_setup=m.get("rho40_setup_record"),
                      t0=m.get("t0"), h_rk3=m.get("h_rk3"), window=m.get("window"), start_sha256=m.get("start_sha256"),
                      power_converged=(m.get("power") or {}).get("converged"), spinup=m.get("spinup"),
                      D_over_target=m["D"] / c["D_target"])
            devs.append(dv)
            say("%s dev %d: c %r -> D %.4g (target %g)" % (c["id"], i, coef, m["D"], c["D_target"]))
            if abs(m["D"] / c["D_target"] - 1.0) <= VC.D_TOL:
                return self.level(c, "accepted", devs)
            if not (m["D"] > 0):
                return self.level(c, "STOP", devs, why="D %r not positive" % m["D"])
            coef = coef * c["D_target"] / m["D"]
        return self.level(c, "STOP", devs, why="D not within %g of the target after %d developments" % (
            VC.D_TOL, VC.MAX_DEV))

    def level(self, c, status, devs, why=""):
        last = devs[-1] if devs else {}
        lv = dict(case=c["id"], dim=c["dim"], grid=VC.grid_str(c["dim"], c["N_grid"]), law=c["law"],
                  D_target=c["D_target"], status=status, why=why, coefficient=last.get("coef"), D_reached=last.get("D"),
                  label=last.get("label"), t0=last.get("t0"), start_state_sha256=last.get("start_sha256"),
                  h_rk3=last.get("h_rk3"), window=last.get("window"), dt_ref=c["dt_ref"], N_ref=c["N_ref"],
                  developments=devs, job=c["job"], split=c["split"], utc=time.strftime("%FT%TZ", time.gmtime()),
                  rule="D = dt_ref x rho(L_cond) at the developed start state; accepted within %g; <= %d developments"
                       % (VC.D_TOL, VC.MAX_DEV))
        SJ.wjson(self.p("levels", c["id"] + ".json"), lv)
        self.levels_csv()
        say("LEVEL %s: %s c %s D %s %s" % (c["id"], status, lv["coefficient"], lv["D_reached"], why))
        return lv if status == "accepted" else None

    def levels_csv(self):
        rows = []
        d = self.p("levels")
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(".json"):
                r = SJ.rjson(os.path.join(d, f), {}) or {}
                rows.append({k: r.get(k) for k in ("case", "dim", "grid", "law", "D_target", "status", "coefficient",
                                                     "D_reached", "t0", "start_state_sha256", "label", "h_rk3",
                                                     "window", "split", "job", "why")})
        with self.reg_lock:
            with open(self.p("LEVELS.csv.tmp"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["case"])
                w.writeheader()
                w.writerows(rows)
            os.replace(self.p("LEVELS.csv.tmp"), self.p("LEVELS.csv"))

    # ---------------------------------------------------------------------------------------------- reference build
    def ref_complete(self, lab):
        rf = SJ.rjson(os.path.join(self.build("ref_out"), "json", "halves_fullT_vs_ark3_3d", "reference",
                                   lab + ".json"), {}) or {}
        return bool(rf.get("complete"))

    def ref_build(self, c, lab):
        if self.ref_complete(lab):
            return True
        e = self.env_v2("ref:%s" % lab)
        e.update(LTJ_MON=self.build("mon"), LTJ_DUMP=self.build("dump"))
        t = self.task("ref_%s" % lab, self.chain("entry", os.path.join(CS16, "cs_ltj.py"), "ref", "--out",
                                       self.build("ref_out"), "--work", self.build("ref_work"), "--case", lab,
                                       "--stock-work", self.build("ref_work")), e,
                      "b%d_%d" % (c["dim"], c["N_grid"]), c["prio"])
        return self.ref_complete(lab)

    # ---------------------------------------------------------------------------------------------- probe runs
    def probe_run(self, c, N, leg, coef=None):
        mk = self.marker(c["id"], N)
        r = SJ.rjson(mk)
        if r is not None and r.get("status") != "ok":
            SJ.wjson("%s.failed_%d.json" % (mk[:-5], int(time.time())), r)
            r = None
        if r is None:
            lab = self.accepted[c["id"]]["label"]
            out_root = self.p("runs", c["id"])
            d = os.path.join(out_root, "herm_lock6", lab, "N%04d" % int(N), "plain")
            if os.path.isdir(d) and not os.path.isfile(os.path.join(d, "meta.json")):
                os.rename(d, "%s.partial_%s" % (d, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
            tid = "%s_N%04d" % (c["id"], N)
            args = ["--dim", str(c["dim"]), "--case", lab, "--N", str(int(N)), "--out-root", out_root, "--config",
                    TC.config_path(self.code, c["dim"]), "--law", "orig", "--coef", "0.0", "--span", repr(VC.SPAN),
                    "--tag", c["id"]]
            cmd = ([PY, "-B", self.fake] + args) if self.fake else ([PY, "-B", CHAIN, "entry", RUNPY] + args)
            t = self.task(tid, cmd, self.env_v2(tid, d), "h%d_%d" % (c["dim"], c["N_grid"]), c["prio"], d)
            meta = SJ.rjson(os.path.join(d, "meta.json"), {}) or {}
            r = dict(case=c["id"], kind="v2", dim=c["dim"], law=c["law"], grid=VC.grid_str(c["dim"], c["N_grid"]),
                     D_target=c["D_target"], coefficient=self.accepted[c["id"]]["coefficient"], label=lab, N=int(N),
                     leg=leg, rc=t.rc, dir=d, attempts=t.attempts, mf=t.mf)
            try:
                r.update(SJ.ST.stats_bn(d))
                r["records_ok"] = True
            except Exception as ex:                        # noqa: BLE001
                r.update(records_ok=False, records_error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
            for k in ("dt", "span", "t0", "T", "CFL", "CFL_definition", "D", "D_definition", "rho_Lcond", "exit_rule",
                      "budget", "lock_ok", "peak_bytes", "wall_s", "tree", "law_state"):
                r[k] = meta.get(k)
            es = (meta.get("measures") or {}).get("end_state") or {}
            r["end_state"], r["end_state_sha256"], r["t_end"] = es.get("path"), es.get("sha256"), es.get("t")
            r["status"] = "ok" if (t.rc in (0, 6) and meta.get("status") == "ok" and r["records_ok"]) else \
                "failed: rc %s %s" % (t.rc, meta.get("status") or r.get("records_error") or "")
            SJ.wjson(mk, r)
        else:
            r["leg"] = r.get("leg") or leg
        with self.lock:
            self.results.setdefault(c["id"], {})[int(N)] = r
        return dict(r)

    def runs_parallel(self, c, Ns, leg):
        th = [threading.Thread(target=self.probe_run, args=(c, N, leg)) for N in Ns]
        [x.start() for x in th]
        [x.join() for x in th]
        return {N: dict(self.results[c["id"]][N], _leg=leg) for N in Ns}

    def case_thread(self, c):
        try:
            lv = self.develop(c)
            if lv is None:
                return
            self.accepted[c["id"]] = lv
            if not self.ref_build(c, lv["label"]):
                return self.flag(c, "reference build of %s failed (RUN/log/ref_%s.log)" % (lv["label"], lv["label"]))
            run = lambda N, leg: self.probe_run(c, N, leg)        # noqa: E731
            log = lambda s: say("%s %s" % (c["id"], s))            # noqa: E731
            if c["N_grid"] == 64:
                res = SS.drive_new_case(run, list(c["scan"]), VC.SPAN, log=log)
            else:
                self.runs_parallel(c, list(c["scan"]), "scan")
                res = SS.drive_new_case(run, list(c["scan"]), VC.SPAN, log=log)
                ok = [N for N in res if res[N].get("status") in ("ok", None)]
                fine = [N for N in ok if SS.fine_end(res[N])]
                full = [N for N in res if SS.all_fall_back(res[N])]
                n_hi, n_lo = (min(fine) if fine else max(res)), (max(full) if full else min(res))
                fill, N = [], n_hi
                while True:
                    N = int(round(N / 1.1))
                    if N <= n_lo:
                        break
                    if N not in res:
                        fill.append(N)
                if fill:
                    res.update(self.runs_parallel(c, fill, "fill"))
            nmax = max(res)
            if c.get("ref_factor", 4):                         # 0 on 128^2 / 256^2 (job B cut, sp_v2_cases.REF_FACTOR)
                self.probe_run(c, int(c.get("ref_factor", 4)) * nmax, "ref")
            if c["second_leg"]:
                self.probe_run(c, 8 * nmax, "ref8")
            self.write_search_v2(c, res)
        except Exception as ex:                                    # noqa: BLE001
            import traceback
            self.flag(c, "raised %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()[-2000:]))

    def write_search_v2(self, c, res):
        lad = SS.ladder_3c(res, VC.SPAN)
        lad["status"] = "proposed"
        steps = [res[N] for N in lad["N"] if N in res]
        n6 = sum(1 for r in steps if (r.get("fullpass_mean") or 0) >= 6.0)
        Nmin = min(lad["N"]) if lad["N"] else None
        rho = (res.get(Nmin) or {}).get("rho_Lcond") if Nmin else None
        out = dict(case=c["id"], dim=c["dim"], grid=VC.grid_str(c["dim"], c["N_grid"]), law=c["law"],
                   D_target=c["D_target"], level=self.accepted.get(c["id"]), probed=sorted(res),
                   legs={N: (r.get("_leg") or r.get("leg")) for N, r in res.items()}, ladder=lad,
                   keep=dict(n_ge6=n6, ok=n6 >= KEEP_MIN, rule="spec v2 4c: >= %d ladder steps with mean >= 6" % KEEP_MIN),
                   D_at_largest_step=((VC.SPAN / Nmin) * rho) if (Nmin and rho) else None,
                   D_at_largest_step_rule="dt(N_min of the ladder) x rho(L_cond) at the HERM start (that run's meta)",
                   flag="" if n6 >= KEEP_MIN else "KEEP RULE FAILED: %d ladder steps with mean >= 6" % n6, span=VC.SPAN)
        out["rule_version"] = SEARCH_RULE
        out["tree"] = os.environ.get("SP_TREE")
        prev = SJ.rjson(self.p("search", c["id"] + ".json"))
        if prev and (prev.get("ladder") or {}).get("N") != lad["N"] or (prev and prev.get("rule_version") != SEARCH_RULE):
            os.makedirs(self.p("search", "superseded"), exist_ok=True)
            prev["superseded_reason"] = ("ladder recomputed under %s (tree %s); the previous ladder came from %s"
                                         % (SEARCH_RULE, out["tree"], prev.get("rule_version") or "the pre-fine-end rule"))
            SJ.wjson(self.p("search", "superseded", "%s_%s.json" % (c["id"], (prev.get("tree") or "pre43ad7de4")[:8])),
                     prev)
        SJ.wjson(self.p("search", c["id"] + ".json"), out)
        say("%s ladder %s keep %s D_max %s" % (c["id"], lad["N"], out["keep"]["ok"], out["D_at_largest_step"]))

    def level_state(self):
        lv = [SJ.rjson(self.p("levels", c["id"] + ".json"), {}) or {} for c in self.cases]
        mech = [c["id"] for c, x in zip(self.cases, lv) if x.get("status") == "STOP"
                and any(w in str(x.get("why", "")) for w in MECH_STOP)]
        acc = [c["id"] for c, x in zip(self.cases, lv) if x.get("status") == "accepted"]
        return mech, acc

    def levels_unfinished(self):
        mech, acc = self.level_state()
        if mech or not acc:
            return True
        for cid in acc:
            se = SJ.rjson(self.p("search", cid + ".json"), {}) or {}
            if se.get("rule_version") != SEARCH_RULE:
                return True
        return False

    def probe(self):
        name, cb = PL.card_bytes()
        if cb is None:
            cb = float(os.environ.get("SP_TG_CARD_BYTES", 46068 * (1 << 20)))
        peaks = dict(PEAK0)
        pk_file = self.p("done", "peaks.json")
        for k, v in (SJ.rjson(pk_file, {}) or {}).items():
            peaks[k] = max(peaks.get(k, 0.0), float(v))

        def peak_of(t):
            pk = (SJ.rjson(os.path.join(getattr(t, "_dir", "") or "", "meta.json"), {}) or {}).get("peak_bytes")
            if not pk:
                try:
                    for ln in open(t.log, errors="replace"):
                        if ln.startswith("[cs_peak]") and "peak_bytes_in_use" in ln:
                            pk = int(ln.split("peak_bytes_in_use")[1].split()[0])
                except (OSError, ValueError, IndexError):
                    pass
            if pk:
                cur = SJ.rjson(pk_file, {}) or {}
                cur[t.peak_key] = max(float(cur.get(t.peak_key, 0.0)), float(pk))
                SJ.wjson(pk_file, cur)
            return pk
        self.pool = PL.Pool(cb, peaks, say=say, peak_of=peak_of)
        th = [threading.Thread(target=self.case_thread, args=(c,), name=c["id"]) for c in self.cases]
        [x.start() for x in th]
        [x.join() for x in th]
        SJ.wjson(self.p("done", "pool_log.json"), self.pool.log_rows)
        self.ladders_csv()
        mech, acc = self.level_state()
        if mech or not acc:
            say("probe: rc 5 (mechanical STOP %s; accepted %d of %d): a failure never ends as success"
                % (mech, len(acc), len(self.cases)))
            return 5
        return 0

    def ladders_csv(self):
        rows = []
        for c in self.cases:
            s = SJ.rjson(self.p("search", c["id"] + ".json"), {}) or {}
            for N in (s.get("ladder") or {}).get("N", []):
                r = SJ.rjson(self.marker(c["id"], N), {}) or {}
                rows.append(dict(case=c["id"], grid=VC.grid_str(c["dim"], c["N_grid"]), law=c["law"],
                                 D_target=c["D_target"], N=N, dt=VC.SPAN / N, CFL=r.get("CFL"),
                                 D_at_step=(VC.SPAN / N) * r["rho_Lcond"] if r.get("rho_Lcond") else None,
                                 mean_passes=r.get("fullpass_mean"), share_fallback=r.get("share_fallback"),
                                 status="proposed", keep_ok=(s.get("keep") or {}).get("ok")))
        with open(self.p("LADDERS.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["case"])
            w.writeheader()
            w.writerows(rows)

    def identity_records(self):
        return None

    def stage(self):
        name, cb = PL.card_bytes()
        SJ.wjson(self.p("plan.json"), dict(cases=self.cases, gpu=name, card_bytes=cb, peaks0=PEAK0,
                                           utc=time.strftime("%FT%TZ", time.gmtime())))
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "probe", "rows", "all", "dry"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--jobs", required=True, help="comma list of A, B, C (spec v2 section 6), D (the 2-D D 1 gap, 10 Dec)")
    a = ap.parse_args(argv)
    a.run = os.path.abspath(a.run)
    jobs = [x.strip() for x in a.jobs.split(",") if x.strip()]
    if not jobs or any(j not in ("A", "B", "C", "D") for j in jobs):
        raise SystemExit("sp_v2_job: --jobs %r" % a.jobs)
    cases = VC.cases(jobs)
    SJ.TC = tc_ns(cases)                                   # sp_tg_job.rows reads its case table here (this process)
    job = JobV2(a, cases)
    for sub in ("done", "log", "levels", "search", "build"):
        os.makedirs(job.p(sub), exist_ok=True)
    if a.cmd == "dry":
        for c in cases:
            say("%-20s job %s dim %d grid %d law %-5s D %-5s guess %.4e -> label %s; N_ref %d scan %s second leg %s" % (
                c["id"], c["job"], c["dim"], c["N_grid"], c["law"], c["D_target"], c["guess"],
                VC.label(c["dim"], c["N_grid"], c["law"], c["guess"]), c["N_ref"], list(c["scan"]), c["second_leg"]))
        return 0
    for ph in (("stage", "probe", "rows") if a.cmd == "all" else (a.cmd,)):
        # Phase markers are ADVISORY (structural fix, 9 Dec, after three marker misses): every start re-enters every
        # phase; each phase decides from its own per-case outputs what work is left (setup.json complete, levels,
        # cached run markers with status ok, the reference run, the search file under SEARCH_RULE).
        if (SJ.rjson(job.p("done", ph + ".json"), {}) or {}).get("ok"):
            say("%s: marker present (advisory only); phase re-entered" % ph)
        t0 = time.time()
        r = getattr(job, ph)()
        SJ.wjson(job.p("done", ph + ".json"), dict(ok=r == 0, rc=r, wall_s=time.time() - t0, jobs=jobs,
                                                    job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("SP_TREE")))
        if r:
            return r
    return 0


if __name__ == "__main__":
    sys.exit(main())
