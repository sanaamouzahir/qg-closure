"""sp_tg256_job.py -- the 2-D Taylor-Green 256^2 probe (TRAINING_DATA_SPEC 2b / 3c): build + probe in ONE GPU job.
  build   per kappa0 (0.2, 0.8), a CHILD `sp_tg256_job.py build --kappa k` (both at once): tg2_job.build UNCHANGED (lk_job's
          measured build caps, lk_chain setup = u(0) -> RK3 spin-up to t0 1.2 -> h_RK3, W; cs_ltj ref = smooth flux + 48
          h_RK3 warm-up + RK3 reference; the slab identity check) on the 256 labels of sp_tg256_chain, in its own folder
          RUN/build_k<k> (cases, ref_out, ref_work, done, report).  Resumable (cs.run_dag markers, spin-up / ref
          checkpoints).  Reproducible: the 64 cases' own build, only N differs; nothing stored is read.
  probe   as soon as a case's build is complete (setup + ref), its cases start on the shared pool (sp_tg_pool):
            TG2_orig_k0p2_256, TG2_orig_k0p8_256  kappa0 T^3 (the census path, no law swap)
            TG2_const_m0p2_256, TG2_rho_m0p2_256  constant / kappa0 rho matched to kappa0 T^3 0.2 at the 0.2 start state
                                                  (sp_tg_law; gate + match as the 64 job, 2-D only)
          per case: SCAN N 123 175 250 350 500 700 (in parallel) -> sp_search.drive_new_case from the scan (up until every
          step falls back, down until mean <= 6) -> FILL: x1.1 steps (N -> round(N / 1.1)) from the first N with mean <= 6
          to the finest N where every step falls back, in parallel -> ladder_3c -> reference at 4 x the largest N
  rows    probe_rows.csv, search/<case>.json (sp_tg_job.rows)
The job reuses sp_tg_job.Job with its case table re-pointed (sp_tg_job.TC = this module's TC256, in this process only).
The pool shares the card with the build children: its packing limit is LIMIT256 (0.60) while a build runs, 0.90 after.
HERM peak at 256: first estimate 16 x the 64^2 measured peak (155 MB) = 2.5 GB; re-measured from every finished run.
    python -B sp_tg256_job.py all|build|probe|rows|dry --run RUN --code-root ROOT [--kappa k (build only)]"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
TGD = os.path.join(S5, "big1_tgv2d_20261203")
for _d in (HERE, TGD):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import sp_tg256_chain as C256  # noqa: E402
import sp_tg_cases as TC  # noqa: E402
import sp_tg_job as SJ  # noqa: E402
import sp_tg_pool as PL  # noqa: E402
import sp_search as SS  # noqa: E402

CHAIN256 = os.path.join(HERE, "sp_tg256_chain.py")
PY = sys.executable
SCAN = (123, 175, 250, 350, 500, 700)
PEAK256 = 16 * 1.55e8
LIMIT256 = 0.60
KAPPAS = C256.KAPPAS


def say(m):
    print("[sp_tg256 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def build_dir(run, k):
    return os.path.join(run, "build_k%s" % TC.tag(k))


def make_tc(run):
    """the case table of the 256 job, shaped like sp_tg_cases (the names sp_tg_job.Job reads)"""
    def label(dim, k):
        return "TG2k%s_256" % TC.tag(k)

    def roots(dim, k):
        b = build_dir(run, k)
        return dict(LTJ_CASE_ROOT=b + "/cases", G10P_SRC_OUT=b + "/ref_out", G10P_SRC_WORK=b + "/ref_work")

    def case_id(dim, law, k):
        return "TG2_%s_%s%s_256" % (law, "k" if law in ("orig", "t3") else "m", TC.tag(k))

    def start_ladder(dim, k):
        return SCAN

    def cases():
        out = [dict(id=case_id(2, "orig", k), kind="3c", dim=2, law="orig", level=k, label=label(2, k), start=SCAN,
                    split="train", second_leg=False, prio=2) for k in KAPPAS]
        out += [dict(id=case_id(2, law, 0.2), kind="3c", dim=2, law=law, level=0.2, label=label(2, 0.2), start=SCAN,
                     split="train", second_leg=False, prio=2) for law in TC.NEWLAWS]
        return out
    return types.SimpleNamespace(SPAN=TC.SPAN, NEWLAWS=TC.NEWLAWS, MATCH=((2, 0.2),), IDENTITY=(), tag=TC.tag,
                                 label=label, roots=roots, case_id=case_id, start_ladder=start_ladder, cases=cases,
                                 census_dir=lambda dim, k, N: "", config_path=TC.config_path, PRESENT2=TC.PRESENT2)


def build_complete(run, k):
    lab = C256.labels()[KAPPAS.index(k)]
    b = build_dir(run, k)
    su = SJ.rjson(os.path.join(b, "cases", lab, "setup.json"), {}) or {}
    rf = SJ.rjson(os.path.join(b, "ref_out", "json", "halves_fullT_vs_ark3_3d", "reference", lab + ".json"), {}) or {}
    return bool(su.get("complete") and rf.get("complete"))


# ------------------------------------------------------------------------------------------------ build (child)
def build_one(run, code, k):
    """tg2_job.build UNCHANGED at grid 256, kappa0 k, in RUN/build_k<k> (this process: the 256 labels applied)"""
    C256.apply()
    import tg2_job as TJ
    LJ = TJ.LJ
    LJ.CHAIN = CHAIN256                                    # every build child through the 256 chain
    TJ.CHAIN = CHAIN256
    TJ.MODE["kappas"] = [float(k)]
    b = build_dir(run, k)
    a = argparse.Namespace(run=b, out=b, grid=C256.GRID, mode="full",
                           M=dict(mode="full", kappas=[float(k)], grid=C256.GRID, rungs=[], max_steps=None))
    for sub in ("done", "log", "report", "identity"):
        os.makedirs(os.path.join(b, sub), exist_ok=True)
    if build_complete(run, k):
        say("build k %s: complete, skipped" % k)
        return 0
    cfg = LJ.load_cfg(os.path.join(TGD, "tg2_config.json"))
    t0 = time.time()
    rc, rec = TJ.build(a, cfg)
    SJ.wjson(os.path.join(b, "done", "build_sp.json"), dict(rc=rc, rec=rec, wall_s=time.time() - t0,
                                                           complete=build_complete(run, k)))
    say("build k %s: rc %s complete %s" % (k, rc, build_complete(run, k)))
    return 0 if build_complete(run, k) else (rc or 4)


# ------------------------------------------------------------------------------------------------ probe
class Job256(SJ.Job):
    def cmd(self, dim, lab, N, out_root, law="orig", coef=0.0, max_steps=None, tag="", dump=None, no_rho=False):
        c = SJ.Job.cmd(self, dim, lab, N, out_root, law, coef, max_steps, tag, dump, no_rho)
        if not self.fake:
            c[2] = CHAIN256                                  # [PY, -B, tg2_chain.py, entry, ...] -> the 256 chain
        return c

    def env(self, dim, k, tid, d):
        e = SJ.Job.env(self, dim, k, tid, d)
        e["LK_IDENTITY_DIR"] = self.p("identity_probe")       # the builds' identity checks stay clean
        return e

    def gate_law(self):
        if self.gate.get("done"):
            return self.gate
        import numpy as np
        out = {}
        for law in ("orig", "t3"):
            dump = self.p("gate", "ops_256_%s.npz" % law)
            rc, d, meta, _t = self.child("gate_ops_256_%s" % law, 2, 0.2, SJ.TC.label(2, 0.2), SCAN[0],
                                         self.p("gate", "256_%s" % law), 1, law, (0.2 if law == "t3" else 0.0),
                                         max_steps=1, dump=dump, no_rho=True)
            out[law] = dump
        row = dict(dim=2, grid=256)
        try:
            A, B = np.load(out["orig"]), np.load(out["t3"])
            for key in ("u0", "f", "jG"):
                a_, b_ = A[key], B[key]
                row[key + "_bitwise"] = bool(a_.shape == b_.shape and np.array_equal(a_, b_))
                row[key + "_maxrel"] = float(np.max(np.abs(a_ - b_)) / max(float(np.max(np.abs(a_))), 1e-300)) \
                    if a_.size and a_.shape == b_.shape else float("inf")
            row["ok"] = all(row[k + "_maxrel"] <= SJ.GATE_RTOL for k in ("u0", "f", "jG")) and A["f"].size > 0
        except Exception as ex:                              # noqa: BLE001
            row.update(ok=False, error="%s: %s" % (type(ex).__name__, str(ex)[:300]))
        self.gate = dict(rows=[row], law_ok=bool(row["ok"]), done=True, rule="as the 64 job, at 256, 2-D only",
                         utc=time.strftime("%FT%TZ", time.gmtime()))
        SJ.wjson(self.p("gate.json"), self.gate)
        say("gate 256: %s" % row)
        return self.gate

    def runs_parallel(self, c, Ns, leg):
        th = [threading.Thread(target=self.probe_run, args=(c, N, leg)) for N in Ns]
        [x.start() for x in th]
        [x.join() for x in th]
        return {N: self.results[c["id"]][N] for N in Ns}

    def case_thread(self, c):
        try:
            if c["law"] != "orig":
                if not self.gate.get("law_ok"):
                    return self.flag(c, "law gate failed: not run")
                m = self.match.get(c["id"]) or {}
                if not m.get("ok"):
                    return self.flag(c, "no matched coefficient (%s): not run" % m)
            res = self.runs_parallel(c, list(SCAN), "scan")
            run = lambda N, leg: self.probe_run(c, N, leg)        # noqa: E731
            res = SS.drive_new_case(run, list(SCAN), SJ.TC.SPAN, log=lambda s: say("%s %s" % (c["id"], s)))
            for N, r in res.items():
                r.setdefault("_leg", r.get("leg"))
            ok = [N for N in res if res[N].get("status") in ("ok", None)]
            fine = [N for N in ok if (res[N].get("fullpass_mean") or 99) <= 6.0]
            full = [N for N in res if SS.all_fall_back(res[N])]
            n_hi = min(fine) if fine else max(res)
            n_lo = max(full) if full else min(res)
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
            self.probe_run(c, 4 * nmax, "ref")
            self.write_search(c, res)
        except Exception as ex:                              # noqa: BLE001
            import traceback
            self.flag(c, "raised %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()[-2000:]))

    def probe(self):
        name, cb = PL.card_bytes()
        if cb is None:
            cb = float(os.environ.get("SP_TG_CARD_BYTES", 46068 * (1 << 20)))
        peaks = {2: PEAK256}
        rd = self.p("done", "runs")
        for f in (os.listdir(rd) if os.path.isdir(rd) else []):
            r = SJ.rjson(os.path.join(rd, f), {}) or {}
            if r.get("peak_bytes"):
                peaks[2] = max(peaks[2], float(r["peak_bytes"]))

        def peak_of(t):
            return (SJ.rjson(os.path.join(getattr(t, "_dir", ""), "meta.json"), {}) or {}).get("peak_bytes")
        self.pool = PL.Pool(cb, peaks, limit=LIMIT256, say=say, peak_of=peak_of)
        builds = {}
        for k in KAPPAS:
            if build_complete(self.run_root, k) or self.fake:
                continue
            lg = open(self.p("log", "build_k%s.log" % TC.tag(k)), "ab")
            builds[k] = (subprocess.Popen([PY, "-B", os.path.abspath(__file__), "build", "--run", self.run_root,
                                           "--code-root", self.code, "--kappa", repr(k)], stdout=lg,
                                          stderr=subprocess.STDOUT, cwd=self.code), lg)
            say("build k %s started (pid %d)" % (k, builds[k][0].pid))
        started, th = set(), []
        cs = SJ.TC.cases()
        while True:
            for k, (p, lg) in list(builds.items()):
                if p.poll() is not None:
                    lg.close()
                    builds.pop(k)
                    say("build k %s: rc %s complete %s" % (k, p.returncode, build_complete(self.run_root, k)))
            if not builds:
                self.pool.limit = PL.LIMIT
            for k in KAPPAS:
                if k in started or not (build_complete(self.run_root, k) or self.fake):
                    continue
                started.add(k)
                if k == 0.2:
                    self.gate_law()
                    self.do_match()
                for c in cs:
                    if c["level"] == k:
                        t = threading.Thread(target=self.case_thread, args=(c,), name=c["id"])
                        t.start()
                        th.append(t)
            if not builds and len(started) == len(KAPPAS):
                break
            if not builds and any(not build_complete(self.run_root, k) for k in KAPPAS if k not in started):
                say("build FAILED for %s: their cases are not run" % [k for k in KAPPAS if k not in started])
                for k in KAPPAS:
                    if k not in started:
                        for c in cs:
                            if c["level"] == k:
                                self.flag(c, "256 build of kappa0 %s failed (RUN/log/build_k*.log)" % k)
                break
            time.sleep(20.0)
        [t.join() for t in th]
        SJ.wjson(self.p("done", "pool_log.json"), self.pool.log_rows)
        return 0

    def identity_records(self):
        return None

    def stage(self):
        name, cb = PL.card_bytes()
        SJ.wjson(self.p("plan.json"), dict(cases=SJ.TC.cases(), scan=SCAN, gpu=name, card_bytes=cb, peak0=PEAK256,
                                           limit_during_build=LIMIT256, builds={k: build_dir(self.run_root, k)
                                                                                for k in KAPPAS}))
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "build", "probe", "rows", "all", "dry"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--kappa", type=float, default=None)
    a = ap.parse_args(argv)
    a.run = os.path.abspath(a.run)
    if a.cmd == "build":
        return build_one(a.run, a.code_root, a.kappa)
    C256.apply()
    SJ.TC = make_tc(a.run)                                 # this process only: sp_tg_job reads its case table here
    job = Job256(a)
    os.makedirs(job.p("done"), exist_ok=True)
    os.makedirs(job.p("log"), exist_ok=True)
    if a.cmd == "dry":
        for c in SJ.TC.cases():
            say("%s: %s roots %s" % (c["id"], " ".join(job.cmd(2, c["label"], 123, job.p("runs", c["id"]), c["law"],
                                                              1.0 if c["law"] != "orig" else 0.0, tag=c["id"])),
                                     SJ.TC.roots(2, c["level"])))
        say("labels: %s; grids %s" % (C256.labels(), C256.PH.GRIDS_SWEEP))
        say("mf(peak %.3g) on L40S %.4f -> %d procs under %.2f" % (PEAK256, PL.mf_of(PEAK256, 46068 * (1 << 20)),
                                                                   int(LIMIT256 / PL.mf_of(PEAK256, 46068 * (1 << 20))),
                                                                   LIMIT256))
        return 0
    for ph in (("stage", "probe", "rows") if a.cmd == "all" else (a.cmd,)):
        if (SJ.rjson(job.p("done", ph + ".json"), {}) or {}).get("ok") and ph != "rows":
            say("%s: done (marker), skipped" % ph)
            continue
        t0 = time.time()
        r = getattr(job, ph)()
        SJ.wjson(job.p("done", ph + ".json"), dict(ok=r == 0, rc=r, wall_s=time.time() - t0,
                                                    job=os.environ.get("SLURM_JOB_ID")))
        if r:
            return r
    return 0


if __name__ == "__main__":
    sys.exit(main())
