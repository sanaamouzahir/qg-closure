"""sp_tg_job.py -- the Taylor-Green stage-1 probe job (TRAINING_DATA_SPEC 8 Dec, 3b + the 64^2 / 64^3 new cases of 3c and
2c): ONE GPU, children packed by measured memory (sp_tg_pool), numpy only in this process (no jax).
Phases (resumable: RUN/done/<phase>.json; every finished run has RUN/done/runs/<case>_N<NNNN>.json and is never rerun):
  stage    inputs present (stored roots, census folders of the identity rungs, configs), GPU name / memory, plan.json
  probe    one thread per case, all on the same pool, in this order of priority:
             0  3b: 2-D kappa0 T^3 0.2 and 0.317: N 123 rerun (its end state + the census identity), then
                sp_search.drive_up_to_full_fallback (x1.1 up until EVERY step falls back or HERM fails, <= 6 runs)
             1  gate (law path): for 2-D 0.2 and 3-D 0.2, 1-step runs with --dump-ops through the census path (orig)
                and through sp_tg_law with K = kappa0 T^3: f(u0) and jG(u0, v) compared (bit for bit recorded; the new-
                law cases start only if max rel diff <= 1e-14); + a 20-step run through the law path vs the census
                run's first 20 steps (rows compared; record only)
             1  match: per (dim, level 0.2 / 0.8 / 0.4) and law (constant, kappa0 rho): rho(L_cond) at the start state
                of the kappa0 T^3 case (orig path) and of the law at c = 1 (1-step runs, fresh processes) -> c =
                rho_T3 / rho_1; re-measured in a fresh process and rescaled until |rho(c) / rho_T3 - 1| <= 1e-3
                (<= 5 rounds); c <= 0 or not finite -> the case is flagged and not run
             1  identity: 3-D kappa0 T^3 0.2 N 220 rerun vs the A' census (bn_c3cmp; record only); the 2-D identity
                is the 3b N 123 reruns vs the tg2 census (bn_c3cmp; record only)
             2  3c: sp_search.drive_new_case from the matched kappa0 T^3 case's ladder (up until every step falls
                back, down until mean <= 6), ladder_3c
           after a case's legs: the reference HERM at 4 x the largest N run (dt_min / 4); the named second leg
           (2-D 3b kappa0 0.2; 3-D constant matched to 0.2) at 8 x
  rows     probe_rows.csv (one row per (case, N): sp_stats fields + meta + leg + dt ratio + errors + status),
           RUN/search/<case>.json (window by the old rule, ladder_3c / 3b ladder, flags), match.json, gate.json
    python -B sp_tg_job.py stage|probe|rows|all|dry --run RUN --code-root ROOT
Errors: rel L2 = |u - u_ref| / |u_ref| over all fields (flattened) at the end of the span; |e|_S = sqrt(sum (w e)^2) with
w = the reference end state's stop-norm weights (rf.Norm(u_ref).w); tau = floor x nu of the reference run's last full
solve (solves.csv); err_over_tau = |e|_S / tau.
Laptop test switch (refused inside Slurm): SP_TG_FAKE_CHILD = a python script run instead of the solver child."""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
BNV = os.path.join(S5, "nn2_inloop1", "benign_v1")
CHAIN = os.path.join(S5, "big1_tgv2d_20261203", "tg2_chain.py")
RUNPY = os.path.join(HERE, "sp_tg_run.py")
for _d in (HERE,):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sp_stats as ST  # noqa: E402
import sp_search as SS  # noqa: E402
import sp_tg_cases as TC  # noqa: E402
import sp_tg_pool as PL  # noqa: E402

PY = sys.executable
PEAK0 = {2: 1.6e8, 3: 1.51e9}         # census measured: tg2 TG2k0p2_64 N184 155 MB; A' TGVL_64 1.50 GB (max of the A' rows)
GATE_RTOL = 1e-14
MATCH_TOL, MATCH_ROUNDS = 1e-3, 5
GATE_STEPS = 20
CLEAN = ("G10P_PRICE_ROOT", "LTJ_CASE_ROOT", "HL_PRICE_TABLE", "LTJ_DUMP", "LTJ_MON", "FOC_LASTFIELD", "LTJ_JOB",
         "G10P_SRC_OUT", "G10P_SRC_WORK", "BN_FINAL_MARK", "BN_KHK_FRESH_DIR", "LK_TASK", "LK_IDENTITY_DIR",
         "XLA_PYTHON_CLIENT_MEM_FRACTION", "NOF_G10_ROWS", "CS_SPIN_OVERRIDE", "CS_PROBE")
SKIP_COLS = ("wall_step_s", "wall_solve_s", "net_fwd_s", "record_s", "rec_s", "saved")


def say(m):
    print("[sp_tg_job %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp.%d" % threading.get_ident(), "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(p + ".tmp.%d" % threading.get_ident(), p)


def rjson(p, d=None):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return d


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


class Job(object):
    def __init__(self, a):
        self.a, self.run_root, self.code = a, a.run, a.code_root
        self.pool = None
        self.lock = threading.Lock()
        self.results = {}                  # case id -> {N: row}
        self.match = rjson(self.p("match.json"), {}) or {}
        self.gate = rjson(self.p("gate.json"), {}) or {}
        self.fake = os.environ.get("SP_TG_FAKE_CHILD")
        if self.fake and os.environ.get("SLURM_JOB_ID"):
            raise SystemExit("sp_tg_job: SP_TG_FAKE_CHILD is a laptop-test switch; refused inside Slurm")

    def p(self, *x):
        return os.path.join(self.run_root, *x)

    # ---------------------------------------------------------------------------------------------- children
    def env(self, dim, k, tid, d):
        e = {kk: vv for kk, vv in os.environ.items() if kk not in CLEAN}
        r = TC.roots(dim, k)
        if "HL_PRICE_TABLE" in r and not os.path.isfile(r["HL_PRICE_TABLE"]):
            r.pop("HL_PRICE_TABLE")                     # bn_aprime.case_env's rule
        e.update(r)
        e.update(IL_REC_OFF="1", JAX_ENABLE_X64="1", LK_IDENTITY_DIR=self.p("identity"), LK_TASK=tid,
                 BN_KHK_FRESH_DIR=d)
        return e

    def cmd(self, dim, lab, N, out_root, law="orig", coef=0.0, max_steps=None, tag="", dump=None, no_rho=False):
        args = ["--dim", str(dim), "--case", lab, "--N", str(int(N)), "--out-root", out_root, "--config",
                TC.config_path(self.code, dim), "--law", law, "--coef", repr(float(coef)), "--span", repr(TC.SPAN),
                "--tag", tag] + (["--max-steps", str(int(max_steps))] if max_steps else []) + (
            ["--dump-ops", dump] if dump else []) + (["--no-rho"] if no_rho else [])
        if self.fake:
            return [PY, "-B", self.fake] + args
        if dim == 2:
            return [PY, "-B", CHAIN, "entry", RUNPY] + args
        return [PY, "-B", RUNPY] + args

    def child(self, tid, dim, k, lab, N, out_root, prio, law="orig", coef=0.0, max_steps=None, tag="", dump=None,
              no_rho=False):
        """one child run (blocking); returns (rc, run dir, meta, task)"""
        d = os.path.join(out_root, "herm_lock6", lab, "N%04d" % int(N), "plain" + ("_smoke" if max_steps else ""))
        mt = rjson(os.path.join(d, "meta.json"))
        if mt is not None and (not dump or os.path.isfile(dump)):      # finished before a restart: never rerun
            t = PL.Task(tid, [], {}, "", dim)
            t.attempts, t.mf = [dict(cached=True)], None
            return mt.get("rc"), d, mt, t
        if os.path.isdir(d) and mt is None:
            dst = "%s.partial_%s" % (d, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            os.rename(d, dst)                              # an interrupted run: kept aside, rerun fresh
            say("%s: interrupted folder moved aside: %s" % (tid, dst))
        t = PL.Task(tid, self.cmd(dim, lab, N, out_root, law, coef, max_steps, tag, dump, no_rho),
                    self.env(dim, k, tid, d), self.p("log", tid + ".log"), dim, prio, cwd=self.code)
        t._dir = d
        self.pool.run(t)
        return t.rc, d, rjson(os.path.join(d, "meta.json"), {}) or {}, t

    # ---------------------------------------------------------------------------------------------- probe runs
    def marker(self, cid, N):
        return self.p("done", "runs", "%s_N%04d.json" % (cid, int(N)))

    def probe_run(self, c, N, leg, coef=None):
        """sp_search's run(N, leg): the (case, N) row (cached by its marker)"""
        mk = self.marker(c["id"], N)
        r = rjson(mk)
        if r is None:
            law = c["law"]
            co = coef if coef is not None else (0.0 if law == "orig" else self.match[c["id"]]["coef"])
            rc, d, meta, t = self.child("%s_N%04d" % (c["id"], N), c["dim"], c["level"], c["label"], N,
                                        self.p("runs", c["id"]), c["prio"], law, co, tag=c["id"])
            r = dict(case=c["id"], kind=c["kind"], dim=c["dim"], law=law, level=c["level"], coefficient=co, N=int(N),
                     leg=leg, rc=rc, dir=d, attempts=t.attempts, mf=t.mf)
            try:
                r.update(ST.stats_bn(d))
                r["records_ok"] = True
            except Exception as ex:                        # noqa: BLE001
                r["records_ok"] = False
                r["records_error"] = "%s: %s" % (type(ex).__name__, str(ex)[:300])
            for k in ("dt", "span", "t0", "T", "CFL", "CFL_definition", "D", "D_definition", "rho_Lcond", "exit_rule",
                      "budget", "lock_ok", "peak_bytes", "wall_s", "tree", "law_words", "k_law", "grid"):
                r[k] = meta.get(k)
            es = (meta.get("measures") or {}).get("end_state") or {}
            r["end_state"], r["end_state_sha256"], r["t_end"] = es.get("path"), es.get("sha256"), es.get("t")
            r["status"] = "ok" if (rc in (0, 6) and meta.get("status") == "ok" and r["records_ok"]) else \
                "failed: rc %s %s" % (rc, meta.get("status") or r.get("records_error") or "")
            wjson(mk, r)
        else:
            r["leg"] = r.get("leg") or leg
            # Fix 8 Dec: markers written by tree 3e692e76 read nof's rc 6 (= completed, cost unpriced; hl_job.NOF_OK_RC)
            # as a failure. Re-derived from the stored facts; the original status is kept in status_marker_3e692e76.
            if (str(r.get("status", "")).startswith("failed: rc 6") and r.get("rc") == 6 and r.get("records_ok")
                    and r.get("end_state_sha256")):
                r["status_marker_3e692e76"] = r["status"]
                r["status"] = "ok"
                wjson(mk, r)
        with self.lock:
            self.results.setdefault(c["id"], {})[int(N)] = r
        return dict(r)

    # ---------------------------------------------------------------------------------------------- gate / match
    def gate_law(self):
        if self.gate.get("done"):
            return self.gate
        g = dict(rule="f(u0), jG(u0, v): census path (orig) vs sp_tg_law K = kappa0 T^3; new-law cases need max rel "
                      "diff <= %g; bitwise recorded" % GATE_RTOL, rows=[])
        out = {}

        def one(dim, law):
            k = 0.2
            dump = self.p("gate", "ops_%dd_%s.npz" % (dim, law))
            rc, d, meta, _t = self.child("gate_ops_%dd_%s" % (dim, law), dim, k, TC.label(dim, k), TC.start_ladder(dim, k)[0],
                                         self.p("gate", "%dd_%s" % (dim, law)), 1, law, (k if law == "t3" else 0.0),
                                         max_steps=1, dump=dump, no_rho=True)
            out[(dim, law)] = (rc, dump)
        th = [threading.Thread(target=one, args=(dim, law)) for dim in (2, 3) for law in ("orig", "t3")]
        [x.start() for x in th]
        [x.join() for x in th]
        import numpy as np
        ok_all = True
        for dim in (2, 3):
            row = dict(dim=dim)
            try:
                A = np.load(out[(dim, "orig")][1])
                B = np.load(out[(dim, "t3")][1])
                for key in ("u0", "f", "jG"):
                    a_, b_ = A[key], B[key]
                    same = a_.shape == b_.shape and bool(np.array_equal(a_, b_))
                    rel = float(np.max(np.abs(a_ - b_)) / max(float(np.max(np.abs(a_))), 1e-300)) if a_.size and \
                        a_.shape == b_.shape else (0.0 if a_.shape == b_.shape else math.inf)
                    row[key + "_bitwise"], row[key + "_maxrel"] = same, rel
                row["ok"] = all(row[k + "_maxrel"] <= GATE_RTOL for k in ("u0", "f", "jG")) and A["f"].size > 0
            except Exception as ex:                        # noqa: BLE001
                row.update(ok=False, error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
            ok_all = ok_all and row["ok"]
            g["rows"].append(row)
        # 20 steps through the law path (t3) vs the census run's first 20 steps (record only)
        g["short"] = []
        for dim, N in ((2, 184), (3, 220)):
            k = 0.2
            rc, d, meta, _t = self.child("gate_short_%dd" % dim, dim, k, TC.label(dim, k), N,
                                         self.p("gate", "short_%dd" % dim), 1, "t3", k, max_steps=GATE_STEPS, no_rho=True)
            g["short"].append(dict(dim=dim, N=N, rc=rc, **cmp_rows(TC.census_dir(dim, k, N), d, GATE_STEPS)))
        g.update(law_ok=bool(ok_all), done=True, utc=time.strftime("%FT%TZ", time.gmtime()))
        wjson(self.p("gate.json"), g)
        self.gate = g
        say("gate: law path ok %s; rows %s; short %s" % (ok_all, g["rows"], [(x["dim"], x.get("identical")) for x in g["short"]]))
        return g

    def rho_of(self, dim, k, law, coef, tag):
        rc, d, meta, _t = self.child("match_%s" % tag, dim, k, TC.label(dim, k), TC.start_ladder(dim, k)[0],
                                     self.p("match", tag), 1, law, coef, max_steps=1)
        return meta.get("rho_Lcond"), dict(rc=rc, dir=d, rho=meta.get("rho_Lcond"),
                                           conv=((meta.get("measures") or {}).get("rho_Lcond") or {}).get("converged"))

    def match_level(self, dim, k):
        key = "%dd_%s" % (dim, TC.tag(k))
        rT, recT = self.rho_of(dim, k, "orig", 0.0, key + "_t3")
        rec = dict(dim=dim, level=k, rho_t3=rT, t3=recT, laws={})
        for law in TC.NEWLAWS:
            cid = TC.case_id(dim, law, k)
            hist = []
            r1, rec1 = self.rho_of(dim, k, law, 1.0, "%s_%s_c1" % (key, law))
            hist.append(dict(coef=1.0, **rec1))
            c, ok = None, False
            if rT and r1 and rT > 0 and r1 > 0:
                c = rT / r1
                for i in range(MATCH_ROUNDS):
                    rc_, recc = self.rho_of(dim, k, law, c, "%s_%s_r%d" % (key, law, i))
                    hist.append(dict(coef=c, **recc))
                    if not rc_ or rc_ <= 0:
                        break
                    if abs(rc_ / rT - 1.0) <= MATCH_TOL:
                        ok = True
                        break
                    c = c * rT / rc_
            phys = bool(c is not None and math.isfinite(c) and c > 0)
            rec["laws"][law] = dict(case=cid, coef=c, ok=bool(ok and phys), physical=phys, history=hist,
                                    rule="rho(L_cond(law, c)) at the start state == rho(L_cond(kappa0 T^3)) to %g" % MATCH_TOL)
            with self.lock:
                self.match[cid] = dict(coef=c, ok=bool(ok and phys), dim=dim, level=k, law=law, rho_t3=rT)
        return rec

    def do_match(self):
        if all(TC.case_id(d, law, k) in self.match for d, k in TC.MATCH for law in TC.NEWLAWS):
            return
        recs = {}
        th = []
        for dim, k in TC.MATCH:
            th.append(threading.Thread(target=lambda dd=dim, kk=k: recs.__setitem__((dd, kk), self.match_level(dd, kk))))
        [x.start() for x in th]
        [x.join() for x in th]
        wjson(self.p("match_detail.json"), {"%dd_%s" % k: v for k, v in recs.items()})
        wjson(self.p("match.json"), self.match)
        say("match: %s" % {k: (v["coef"], v["ok"]) for k, v in self.match.items()})

    # ---------------------------------------------------------------------------------------------- one case
    def case_thread(self, c):
        try:
            run = lambda N, leg: self.probe_run(c, N, leg)        # noqa: E731
            if c["kind"] == "3b":
                res = SS.drive_up_to_full_fallback(run, c["start"], TC.SPAN, log=lambda s: say("%s %s" % (c["id"], s)))
            else:
                if not self.gate.get("law_ok"):
                    return self.flag(c, "law gate failed: not run")
                m = self.match.get(c["id"]) or {}
                if not m.get("ok"):
                    return self.flag(c, "no matched coefficient (%s): not run" % m)
                res = SS.drive_new_case(run, c["start"], TC.SPAN, log=lambda s: say("%s %s" % (c["id"], s)))
            nmax = max(res)
            self.probe_run(c, 4 * nmax, "ref")
            if c["second_leg"]:
                self.probe_run(c, 8 * nmax, "ref8")
            self.write_search(c, res)
        except Exception as ex:                                    # noqa: BLE001
            self.flag(c, "raised %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()[-2000:]))

    def flag(self, c, why):
        wjson(self.p("search", c["id"] + ".json"), dict(case=c["id"], flag=why))
        say("%s FLAGGED: %s" % (c["id"], why))

    def write_search(self, c, res):
        res = {N: r for N, r in res.items()}
        out = dict(case=c["id"], kind=c["kind"], dim=c["dim"], law=c["law"], level=c["level"], label=c["label"],
                   coefficient=(self.match.get(c["id"]) or {}).get("coef"), split=c["split"],
                   probed=sorted(res), legs={N: r.get("_leg") for N, r in res.items()},
                   window_old_rule=SS.window(res), span=TC.SPAN)
        if c["kind"] == "3b":
            present = TC.PRESENT2[c["level"]]
            out["ladder"] = dict(N=sorted(set(present) | set(N for N in res if N != 123)), rule="3b: present ladder "
                                 "(locked) + every probed step", flag="" if SS.all_fall_back(res[min(res)])
                                 else "full fallback not reached in %d runs" % SS.UP3B_MAX)
        else:
            out["ladder"] = SS.ladder_3c(res, TC.SPAN)
            out["ladder"]["status"] = "proposed, not confirmed"
        wjson(self.p("search", c["id"] + ".json"), out)

    def identity_3d(self):
        dim, k, N = TC.IDENTITY[2]
        c = dict(id="IDENT_TGVk0p2_64", kind="identity", dim=dim, law="orig", level=k, label=TC.label(dim, k), prio=1)
        self.probe_run(c, N, "identity")

    # ---------------------------------------------------------------------------------------------- phases
    def stage(self):
        name, cb = PL.card_bytes()
        miss = []
        for dim, k in TC.MATCH + ((2, 0.317),):
            for v in TC.roots(dim, k).values():
                if not os.path.exists(v) and not v.endswith(".json"):
                    miss.append(v)
        for dim, k, N in TC.IDENTITY + ((2, 0.2, 184),):
            if not os.path.isfile(os.path.join(TC.census_dir(dim, k, N), "solves.csv")):
                miss.append(TC.census_dir(dim, k, N))
        for dim in (2, 3):
            if not os.path.isfile(TC.config_path(self.code, dim)):
                miss.append(TC.config_path(self.code, dim))
        rec = dict(ok=not miss, missing=miss, gpu=name, card_bytes=cb, cases=TC.cases(), identity=TC.IDENTITY,
                   match=TC.MATCH, span=TC.SPAN, peaks0=PEAK0, run=self.run_root, code=self.code,
                   utc=time.strftime("%FT%TZ", time.gmtime()))
        wjson(self.p("plan.json"), rec)
        say("stage: gpu %s %s B; missing %s" % (name, cb, miss))
        return 0 if not miss else 2

    def probe(self):
        name, cb = PL.card_bytes()
        if cb is None:
            cb = float(os.environ.get("SP_TG_CARD_BYTES", 46068 * (1 << 20)))
        peaks = dict(PEAK0)
        for f in [os.path.join(dp, x) for dp, _dn, fn in os.walk(self.p("done", "runs")) for x in fn]:
            r = rjson(f, {}) or {}
            if r.get("peak_bytes") and r.get("dim") in (2, 3):
                peaks[r["dim"]] = max(peaks[r["dim"]], float(r["peak_bytes"]))

        def peak_of(t):
            m = rjson(os.path.join(getattr(t, "_dir", ""), "meta.json"), {}) or {}
            return m.get("peak_bytes")
        self.pool = PL.Pool(cb, peaks, say=say, peak_of=peak_of)
        cs = TC.cases()
        th = [threading.Thread(target=self.case_thread, args=(c,), name=c["id"]) for c in cs if c["kind"] == "3b"]
        th.append(threading.Thread(target=self.identity_3d, name="identity_3d"))
        [x.start() for x in th]
        self.gate_law()
        self.do_match()
        th3 = [threading.Thread(target=self.case_thread, args=(c,), name=c["id"]) for c in cs if c["kind"] == "3c"]
        [x.start() for x in th3]
        [x.join() for x in th + th3]
        wjson(self.p("done", "pool_log.json"), self.pool.log_rows)
        self.identity_records()
        return 0

    def identity_records(self):
        rows = []
        for dim, k, N in TC.IDENTITY:
            cid = TC.case_id(2, "orig", k) if dim == 2 else "IDENT_TGVk0p2_64"
            d = (rjson(self.marker(cid, N), {}) or {}).get("dir")
            if not d:
                rows.append(dict(dim=dim, level=k, N=N, identical=None, why="no run"))
                continue
            x = subprocess.run([PY, "-B", os.path.join(BNV, "bn_c3cmp.py"), "--herm", TC.census_dir(dim, k, N), "--bn", d,
                                "--json", self.p("identity_cmp", "%dd_%s_N%04d.json" % (dim, TC.tag(k), N))],
                               capture_output=True, text=True) if not self.fake else None
            rows.append(dict(dim=dim, level=k, N=N, census=TC.census_dir(dim, k, N), run=d,
                             identical=(x.returncode == 0) if x else None, rc=x.returncode if x else None,
                             verdict=((x.stdout.strip().splitlines() or [""])[0][:300]) if x else "fake child"))
        wjson(self.p("identity.json"), dict(rule="census rung rerun vs the stored census run, bn_c3cmp (every common "
                                               "column except timing / record-only; row.json ledger): RECORD ONLY",
                                         rows=rows))

    def rows(self):
        import numpy as np
        out = []
        for c in TC.cases() + [dict(id="IDENT_TGVk0p2_64", kind="identity", dim=3, law="orig", level=0.2)]:
            runs = {}
            for f in sorted(os.listdir(self.p("done", "runs"))) if os.path.isdir(self.p("done", "runs")) else []:
                if f.startswith(c["id"] + "_N"):
                    r = rjson(self.p("done", "runs", f), {}) or {}
                    runs[int(r["N"])] = r
            if not runs:
                continue
            refs = {r["leg"]: r for r in runs.values() if r.get("leg") in ("ref", "ref8")}
            ref = refs.get("ref")
            ur, w, tau = None, None, None
            if ref and ref.get("end_state") and os.path.isfile(ref["end_state"]):
                ur = np.load(ref["end_state"])
                wp = os.path.join(ref["dir"], "norm_w_end.npy")
                w = np.load(wp) if os.path.isfile(wp) else None
                tau = tau_of(ref["dir"])
            prev = None
            for N in sorted(runs, key=lambda n: (runs[n].get("leg") in ("ref", "ref8"), -n)):
                r = dict(runs[N])
                r["dt_ratio_to_prev"] = (float(prev) / N) if prev else None      # dt_N / dt_prev = N_prev / N
                prev = N
                r.update(error_vs_ref(r, ur, w, tau, ref))
                if r.get("leg") == "ref" and refs.get("ref8"):
                    r.update({"ref_check_" + k: v for k, v in error_vs_ref(
                        r, np.load(refs["ref8"]["end_state"]) if refs["ref8"].get("end_state") else None,
                        np.load(os.path.join(refs["ref8"]["dir"], "norm_w_end.npy")) if os.path.isfile(os.path.join(
                            refs["ref8"]["dir"], "norm_w_end.npy")) else None, tau_of(refs["ref8"]["dir"]),
                        refs["ref8"]).items()})
                r.pop("attempts", None)
                out.append(r)
        cols = []
        for r in out:
            for k in r:
                if k not in cols:
                    cols.append(k)
        os.makedirs(self.run_root, exist_ok=True)
        with open(self.p("probe_rows.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            for r in out:
                wr.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
        say("rows: %d rows -> %s" % (len(out), self.p("probe_rows.csv")))
        return 0


def tau_of(d):
    """floor x nu of the run's last full solve (the absolute stop threshold at the end state)"""
    try:
        so = [x for x in csv.DictReader(open(os.path.join(d, "solves.csv"))) if x["kind"] == "full"]
        x = so[-1]
        return fnum(x["floor"]) * fnum(x["nu"])
    except Exception:                                              # noqa: BLE001
        return None


def error_vs_ref(r, ur, w, tau, ref):
    import numpy as np
    o = dict(ref_N=(ref or {}).get("N"), err_rel_l2=None, err_stop_norm=None, tau_end=tau, err_over_tau=None,
             err_norm="stop norm |e|_S = sqrt(sum (w e)^2), w = rf.Norm(u_ref).w of the reference end state")
    if ur is None or not r.get("end_state") or not os.path.isfile(r["end_state"]):
        return o
    u = np.load(r["end_state"])
    if u.shape != ur.shape:
        o["err_note"] = "shape %s vs ref %s" % (u.shape, ur.shape)
        return o
    e = u - ur
    o["err_rel_l2"] = float(np.linalg.norm(e.ravel()) / np.linalg.norm(ur.ravel()))
    if w is not None:
        ww = np.asarray(w, dtype=np.float64)
        if ww.ndim == 1 and ww.size == e.shape[0]:
            ww = ww.reshape((-1,) + (1,) * (e.ndim - 1))
        o["err_stop_norm"] = float(np.sqrt(np.sum((ww * ww) * e * e)))
        if tau:
            o["err_over_tau"] = o["err_stop_norm"] / tau
    return o


def cmp_rows(census_dir, d, nsteps):
    """the first nsteps counted steps of two runs: steps.csv and solves.csv, every common column except timing /
    saved (record only)"""
    out = dict(census=census_dir, run=d)
    try:
        diffs, ncmp = [], 0
        for f in ("steps.csv", "solves.csv"):
            A = list(csv.DictReader(open(os.path.join(census_dir, f))))
            B = list(csv.DictReader(open(os.path.join(d, f))))
            A = [x for x in A if int(x["step"]) < nsteps]
            B = [x for x in B if int(x["step"]) < nsteps]
            if len(A) != len(B):
                diffs.append("%s: %d vs %d rows" % (f, len(A), len(B)))
                continue
            for x, y in zip(A, B):
                for k in x:
                    if k in y and k not in SKIP_COLS and not k.startswith("wall") and k not in ("N", "case"):
                        ncmp += 1
                        if x[k] != y[k]:
                            diffs.append("%s step %s %s: %s | %s" % (f, x["step"], k, x[k][:60], y[k][:60]))
        out.update(identical=not diffs, n_compared=ncmp, first_diffs=diffs[:20], n_diffs=len(diffs))
    except Exception as ex:                                        # noqa: BLE001
        out.update(identical=False, error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    return out


def dry(job):
    say("plan: %d cases" % len(TC.cases()))
    for c in TC.cases():
        say("  %-20s %s dim %d law %-5s level %-5s start %s second leg %s" % (c["id"], c["kind"], c["dim"], c["law"],
                                                                             c["level"], list(c["start"]), c["second_leg"]))
        say("     cmd: %s" % " ".join(job.cmd(c["dim"], c["label"], c["start"][0], job.p("runs", c["id"]), c["law"],
                                               1.0 if c["law"] != "orig" else 0.0, tag=c["id"])))
        say("     env roots: %s" % TC.roots(c["dim"], c["level"]))
    for pk in (PEAK0[2], PEAK0[3]):
        for card in (46068 * (1 << 20), 81559 * (1 << 20)):
            say("  mf(peak %.3g B, card %.0f GiB) = %.4f -> %d procs fit" % (pk, card / PL.GIB, PL.mf_of(pk, card),
                                                                         min(PL.NMAX, int(PL.LIMIT / PL.mf_of(pk, card)))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "probe", "rows", "all", "dry"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--code-root", required=True)
    a = ap.parse_args(argv)
    a.run = os.path.abspath(a.run)
    job = Job(a)
    os.makedirs(job.p("done"), exist_ok=True)
    if a.cmd == "dry":
        return dry(job)
    rc = 0
    for ph in (("stage", "probe", "rows") if a.cmd == "all" else (a.cmd,)):
        if rjson(job.p("done", ph + ".json"), {}).get("ok") and ph != "rows":
            say("%s: done (marker), skipped" % ph)
            continue
        t0 = time.time()
        r = getattr(job, ph)()
        wjson(job.p("done", ph + ".json"), dict(ok=r == 0, rc=r, wall_s=time.time() - t0,
                                                 job=os.environ.get("SLURM_JOB_ID"), tree=os.environ.get("SP_TREE")))
        if r:
            say("%s rc %d: STOP" % (ph, r))
            return r
        rc = max(rc, r)
    return rc


if __name__ == "__main__":
    sys.exit(main())
