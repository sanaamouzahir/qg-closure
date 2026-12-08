"""test_sp_pc.py -- laptop tests of the HERM step probe former Part C (sp_pc_*), on the REAL modules, CPU, float64,
through the real writers (pa_run stage / smoke / child, sp_pc_run stage / measure / child / rows; nothing hand-made):
  reader_real     sp_pc_stats on a REAL campaign record (fetched, read-only): every identity holds
  stage_real      sp_pc_run stage on the REAL fetched start states (A3 ref_h2 t 2, C1 rung2 t 4): sha pins, scaled.json pin,
                  options record, C1 HERM exit-rule-ON check; every run seeded (resume set); measure on both (D, CFL)
  resume_equal    C0 at the 64 x 128 test grid (PA_TEST_NSCALE 0.25): pa_run's own run to t 0.1 -> its checkpoint is the
                  "stored state"; (i) pa_run's own resume to t 0.2, (ii) the probe run (sp_pc_run child, N 81 over 0.1 =
                  the same dt) from that state: end states equal bit for bit, hl steps.csv equal; reader identities hold
  decide_rows     the stop rule on that record (decision + the second probe's readiness), the rows phase writes
                  probe_rows.csv / search.json / probe_meta.json
    <jax py> -B test_sp_pc.py --out DIR --fetch FETCH_PC --campaign-rec RUN_DIR [--only name,...]"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAD = os.path.join(os.path.dirname(HERE), "paper_anchored_herm_20261206")
sys.path.insert(0, HERE)
RES = {}


def check(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print("  %-13s %s  %s" % (name, "ok  " if ok else "FAIL", json.dumps(info, default=str)[:1500]), flush=True)


def rj(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return {}


def run(script, args, env, timeout=7200):
    p = subprocess.run([sys.executable, "-B", script] + args, env=env, timeout=timeout, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-3000:]


def sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def reader_real():
    import sp_pc_stats as ST
    s = ST.stats_hl(A.campaign_rec)
    check("reader_real", s.get("checks_ok") and s.get("n_counted_all", 0) > 100, checks=s.get("checks"),
          n=s.get("n_counted_all"), share_fallback=s.get("share_fallback"), fullpass_mean=s.get("fullpass_mean"))


def stage_real():
    o = os.path.join(A.out, "stage_real")
    env = dict(os.environ, PC_SRC_3D=os.path.join(A.fetch, "campaign_3d_2"),
               PC_SRC_2D=os.path.join(A.fetch, "campaign_2d_2"), PC_CASES="A3,C1", PC_TREE="laptop-test")
    env.pop("PC_TEST_OVERRIDES", None)
    env.pop("PA_TEST_NSCALE", None)
    rc, tail = run(os.path.join(HERE, "sp_pc_run.py"), ["stage", "--out", o], env)
    st = rj(os.path.join(o, "checks", "stage.json"))
    seeds = {}
    import sp_pc_spec as C
    for cid in ("A3", "C1"):
        for n, lg in C.runs(cid):
            d = os.path.join(o, "runs", cid, "N%d" % n)
            m, ck = rj(os.path.join(d, "meta.json")), rj(os.path.join(d, "ckpt.json"))
            seeds["%s:%d" % (cid, n)] = bool(m and ck and sha(os.path.join(d, "ckpt.npy")) == C.START[cid][3] and
                                             abs(m["dt"] * n - C.fam(cid)["span"]) < 1e-15 and m["exit_rule"] == "ON"
                                             and (round((m["t_end"]) / m["dt"]) % m["n_per_out"]) == 0)
    ok = rc == 0 and st.get("ok") and all(seeds.values())
    mrc, mtail = (None, None)
    if ok:
        mrc, mtail = run(os.path.join(HERE, "sp_pc_run.py"), ["measure", "--out", o], env, timeout=10800)
    ms = {c: {k: rj(os.path.join(o, "measure", "%s.json" % c)).get(k) for k in ("rho_heat", "s0", "dx_min", "D", "CFL")}
          for c in ("A3", "C1")}
    check("stage_real", ok and mrc == 0, rc=rc, stage_why=st.get("why"),
          c1_herm=(st.get("cases", {}).get("C1") or {}).get("herm_exit_on"), seeds=seeds, measure_rc=mrc, measure=ms,
          tail=None if (rc == 0 and mrc == 0) else (tail, mtail))


def resume_equal():
    import numpy as np
    w = os.path.join(A.out, "resume_equal")
    pa = os.path.join(PAD, "pa_run.py")
    env = dict(os.environ, PA_TEST_NSCALE="0.25")
    env.pop("PC_TEST_OVERRIDES", None)
    r0 = os.path.join(w, "pa_t0")
    if not os.path.isfile(os.path.join(r0, "runs", "C0", "rung0", "end.json")):
        for args in (["stage", "--out", r0, "--part", "2d"], ["smoke", "--out", r0, "--part", "2d", "--only", "C0"],
                     ["child", "--task", "herm:C0:0", "--out", r0]):
            rc, tail = run(pa, args, dict(env, PA_TEST_TEND="0.1"))
            if rc:
                check("resume_equal", False, step=args[0], rc=rc, tail=tail)
                return
    d0 = os.path.join(r0, "runs", "C0", "rung0")
    ck = rj(os.path.join(d0, "ckpt.json"))
    if abs(float(ck["t"]) - 0.1) > 1e-12:
        check("resume_equal", False, why="pa checkpoint not at t 0.1", ck=ck)
        return
    m0 = rj(os.path.join(d0, "meta.json"))
    # (i) pa_run's own resume path: a fresh RUN holding the run's resume set, T_END 0.2
    r1 = os.path.join(w, "pa_resume")
    d1 = os.path.join(r1, "runs", "C0", "rung0")
    if not os.path.isfile(os.path.join(d1, "end.json")):
        os.makedirs(d1, exist_ok=True)
        for f in ("meta.json", "norm_w.npy", "ckpt.json", "ckpt.npy"):
            shutil.copyfile(os.path.join(d0, f), os.path.join(d1, f))
        os.makedirs(os.path.join(r1, "inputs"), exist_ok=True)
        shutil.copyfile(os.path.join(r0, "scaled.json"), os.path.join(r1, "scaled.json"))
        shutil.copyfile(os.path.join(r0, "inputs", "herm_scheme_options.json"),
                        os.path.join(r1, "inputs", "herm_scheme_options.json"))
        rc, tail = run(pa, ["child", "--task", "herm:C0:0", "--out", r1], dict(env, PA_TEST_TEND="0.2"))
        if rc:
            check("resume_equal", False, step="pa resume", rc=rc, tail=tail)
            return
    # (ii) the probe from the same state: a campaign-shaped source tree (the stored state = pa's checkpoint bytes)
    src = os.path.join(w, "src2d")
    sd = os.path.join(src, "runs", "C0", "ref_h2")
    os.makedirs(sd, exist_ok=True)
    os.makedirs(os.path.join(src, "inputs"), exist_ok=True)
    shutil.copyfile(os.path.join(d0, "ckpt.npy"), os.path.join(sd, "state_t0p1.npy"))
    for f in ("meta.json", "norm_w.npy"):
        shutil.copyfile(os.path.join(d0, f), os.path.join(sd, f))
    shutil.copyfile(os.path.join(r0, "scaled.json"), os.path.join(src, "scaled.json"))
    shutil.copyfile(os.path.join(A.fetch, "campaign_2d_2", "inputs", "herm_scheme_options.json"),
                    os.path.join(src, "inputs", "herm_scheme_options.json"))      # the REAL campaign record
    n_pa = int(m0["n_per_out"])                                                  # 0.1 / dt of the pa rung
    ovr = dict(START={"C0": [2, "ref_h2", "state_t0p1.npy", sha(os.path.join(sd, "state_t0p1.npy")), "test"]},
               FAM={"2": dict(t0=0.1, span=0.1, N=[n_pa, int(round(n_pa / 1.5))], dt_spec=[0.1 / n_pa, 0.1])},
               SCALED_SHA=sha(os.path.join(src, "scaled.json")), REF2=[], ORDER=["C0"], SRC_ROOT={"2": src, "3": src})
    penv = dict(env, PC_TEST_OVERRIDES=json.dumps(ovr), PC_CASES="C0", PC_TREE="laptop-test")
    r2 = os.path.join(w, "probe")
    sp = os.path.join(HERE, "sp_pc_run.py")
    for args in (["stage", "--out", r2], ["measure", "--out", r2], ["child", "--task", "pc:C0:%d" % n_pa, "--out", r2]):
        rc, tail = run(sp, args, penv)
        if rc:
            check("resume_equal", False, step="probe " + args[0], rc=rc, tail=tail)
            return
    d2 = os.path.join(r2, "runs", "C0", "N%d" % n_pa)
    m2 = rj(os.path.join(d2, "meta.json"))
    a1 = np.load(os.path.join(d1, "ckpt.npy"))
    a2 = np.load(os.path.join(d2, "state_t0p2.npy"))
    ck1 = rj(os.path.join(d1, "ckpt.json"))

    def steps(d):
        rows = list(csv.DictReader(open(os.path.join(d, "seg_00", "hl_records", "steps.csv"))))
        return [{k: v for k, v in r.items() if k != "run"} for r in rows]
    s1, s2 = steps(d1), steps(d2)
    import sp_pc_stats as ST
    st2 = ST.stats_hl(d2)
    check("resume_equal", float(ck1["t"]) == 0.2 and a1.shape == a2.shape and bool(np.array_equal(a1, a2))
          and s1 == s2 and st2["checks_ok"] and m2["dt"] == float(m0["dt"]),
          dt_pa=m0["dt"], dt_probe=m2["dt"], shape=list(a2.shape), max_abs=float(np.max(np.abs(a1 - a2))),
          steps=(len(s1), len(s2)), steps_equal=s1 == s2, checks=st2["checks"], fallback=st2.get("all_share_fallback"),
          fullpass_mean=st2.get("all_fullpass_mean"))
    RES["_probe"] = dict(run=r2, env=ovr, n=n_pa)


def decide_rows():
    p = RES.get("_probe")
    if not p:
        check("decide_rows", False, why="resume_equal did not run")
        return
    env = dict(os.environ, PA_TEST_NSCALE="0.25", PC_TEST_OVERRIDES=json.dumps(p["env"]), PC_CASES="C0")
    code = ("import sys, json; sys.path.insert(0, %r); import sp_pc_run as S; "
            "n2 = S.C.probe_N('C0')[1]; print(json.dumps(dict(dec=S.decide(%r, 'C0'), "
            "ready=S.ready(%r, S.C.task('C0', n2)), skipped=S.skipped(%r, S.C.task('C0', n2)))))"
            % (HERE, p["run"], p["run"], p["run"]))
    r = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
    try:
        dj = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        check("decide_rows", False, tail=(r.stdout + r.stderr)[-2000:])
        return
    dec = rj(os.path.join(p["run"], "decide", "C0.json"))
    consistent = (dj["dec"] == "go") == (dec.get("share_fallback") is not None and dec["share_fallback"] <= 0.5) \
        and dj["ready"] == (dj["dec"] == "go") and dj["skipped"] == (dj["dec"] == "stop")
    rc, tail = run(os.path.join(HERE, "sp_pc_run.py"), ["rows", "--out", p["run"]], env)
    rows = list(csv.DictReader(open(os.path.join(p["run"], "report", "probe_rows.csv")))) if rc == 0 else []
    r0 = [x for x in rows if x["N"] == str(p["n"])]
    pm = rj(os.path.join(p["run"], "runs", "C0", "N%d" % p["n"], "probe_meta.json"))
    check("decide_rows", consistent and rc == 0 and r0 and r0[0].get("checks_ok") == "True" and r0[0].get("D") and
          r0[0].get("CFL") and pm.get("end_state_sha256"), decision=dj, decide=dec, rows=len(rows),
          row0={k: r0[0].get(k) for k in ("N", "dt", "CFL", "D", "share_fallback", "fullpass_mean", "status",
                                          "err_note", "end_state_sha256")} if r0 else None,
          tail=None if rc == 0 else tail)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fetch", required=True)
    ap.add_argument("--campaign-rec", required=True)
    ap.add_argument("--only", default="reader_real,stage_real,resume_equal,decide_rows")
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    for name in A.only.split(","):
        globals()[name]()
    RES.pop("_probe", None)
    json.dump(RES, open(os.path.join(A.out, "test_sp_pc.json"), "w"), indent=1, default=str)
    bad = [k for k, v in RES.items() if not v["ok"]]
    print("test_sp_pc: %d/%d ok%s" % (len(RES) - len(bad), len(RES), (" FAILED " + ",".join(bad)) if bad else ""))
    sys.exit(1 if bad else 0)
