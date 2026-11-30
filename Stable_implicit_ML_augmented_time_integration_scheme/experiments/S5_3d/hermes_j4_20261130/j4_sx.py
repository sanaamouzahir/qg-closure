"""j4_sx.py -- S-record: the recording half of the solver job (TO_LANE_012 Part B: S-X0, S-X2, S-X3; TO_LANE_015 section
3; S-X1 and S-X4 are S-quick, j4_sq.py), ONE packed GPU job.  Exit rule ON on every run; no solver rule is changed;
rhem3.py / hermlocked.py / eq_passes.py / hn_inloop.py are imported, never edited.  The runs are hn_inloop's (the locked
twin lock6 with the closed-form stencil LIN, fit 'a', through eq_passes' 'corr' loop):

  S-X0  no run: j4_sx0.py reads the ladder (J2-full, NIGHT/j2r2): the 34 attempts of J2-fast rejected after a fire,
        under LIN ALT gate 0.5 and LIN ONE gates 0.4 / 0.6
  S-X2  recording runs: TGVk0p2_64 N 156, 165 and KHr_64 N 215; LIN ONE gate 0.5 and HERM.  HERM is recorded through
        hn_inloop's identity path I1 (correction forced to zero; == HERM bit for bit under the I1 label rule) and runs
        AFTER its stencil sibling (it stores the fields of the same step indices).  Recorder: j4_sxrec.RecX.
        TO_LANE_015: + KHk0p0336_64 N 215 (a HELD-OUT case): HERM, LIN ONE gate 0.5 and gate 0.4.  Every file of it is
        marked 'H' (folder names *_H, column heldout = H, HELD_OUT_H.txt): its records never enter a J4 fit or training.
  S-X3  records after a fire: the six rungs, LIN ONE gate 0.5 (the J2-fast run again), 20 attempts that fired, spread
        evenly over the steps (chosen from the SAME run's rate_trajectories of J2-fast); passes k (fire), k + 1, k + 2
        captured by v2_rec (arm A's recorder, unchanged); after the march, on the live scheme, u* by arm A's route
        (v2_stageb.ustar: continuation / Newton, tight solves 1e-12) and d_j with tight solves (v2_unroll.phi_forward)
Every recorded run is compared bit for bit with the same run of J2-fast (hl_job.identity_compare: passes / pieces /
steps CSVs without timing columns, the ledger, the errors); a difference is reported as FAILED and the job ends rc 5.
Pricing: hn_inloop.price's rule, with the arm labels kept (hn_inloop.price overwrote them: FROM_LANE_009 flag 1).

    python j4_sx.py run --case C --N n --arm ARM --out-root O --lin W.npz [--max-steps k] [--sx2] [--sample-base B]
                        [--sx3-traj CSV --sx3-out DIR]                                     (child, one run)
    python j4_sx.py all --night NIGHT [--sub sx] [--j2 j2r2] [--smoke-only]                (driver)"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_common as JC  # noqa: E402  (numpy only)
import hn_inloop as HI  # noqa: E402  (no jax at import; puts the tree root and the solver folders on sys.path)

J, J8 = HI.J, HI.J8
RUNGS = (("TGVk0p2_64", (156, 165, 175)), ("KHr_64", (215, 226, 246)))
SX2_RUNGS = (("TGVk0p2_64", 156), ("TGVk0p2_64", 165), ("KHr_64", 215))
LIN5, LIN4 = "LIN_ONE_g0.5", "LIN_ONE_g0.4"
REC_TAG = {LIN5: "LIN_ONE_g0p5_rec", "I1": "I1_rec", LIN4: "LIN_ONE_g0p4_rec"}
H_RUNG = ("KHk0p0336_64", 215)                           # TO_LANE_015: held-out case, S-X2 only, every file marked 'H'
H_ARMS = (LIN5, LIN4, "I1")
SX3_N = 20
SX3_GB = 10.0
SX2_GB = 20.0
N_REC_RUNS = 9                                           # recording runs with a field sample: 3 rungs x 2 + the H rung x 3
LABELS = ("fire", "after fire 1", "after fire 2")


def say(m):
    print("[j4_sx %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ one run (child)
def run_child(a):
    import j4_sxrec as XR
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    BOX = None
    if a.sx2:
        RecX = XR.make_recx(HI.Rec)
        RecX.g = float(a.arm.split("_g")[-1]) if a.arm.startswith("LIN_") else 0.5
        RecX.held = "H" if a.held_out else ""
        RecX.budget_bytes = SX2_GB * 1e9 / float(N_REC_RUNS)
        if a.sample_base:                                # HERM (I1) run: the stencil sibling's sampled steps
            sd = HI.run_dir(a.sample_base, a.case, a.N, smoke=bool(a.max_steps))
            sp = sd and os.path.join(sd, "sx2_sample.json")
            if not sp or not os.path.exists(sp):
                raise SystemExit("j4_sx: the stencil run's sample (%s) is missing: run it first" % sp)
            RecX.sample_from = sp
        HI.Rec = RecX                                    # hn_inloop.run_one builds its recorder from this name
        inst0 = K.install

        def install_(sch, r, *aa, **kw):
            out = inst0(sch, r, *aa, **kw)
            XR.wrap_step(out if out is not None else sch)
            return out
        K.install = install_
    if a.sx3_traj:
        import v2_rec as R
        want = set(XR.fired_steps(a.sx3_traj, a.sx3_n, a.max_steps))
        if a.max_steps:
            want = set(sorted(want)[:2])                 # smoke: at most two u* solves

        def pick(att):
            ks = [p["k"] for p in att["passes"] if p.get("net_on")]
            return [k for k in (ks[0], ks[0] + 1, ks[0] + 2) if k < len(att["passes"])] if ks else []
        BOX = R.install(K, lambda st: st is not None and int(st) in want, pick=pick)
        BOX["want"] = sorted(want)
    rc = HI.run_one(a)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    if a.held_out and os.path.isdir(d):
        with open(os.path.join(d, "HELD_OUT_H.txt"), "w") as fh:
            fh.write("%s is a HELD-OUT case (H): the records of this folder never enter a J4 fit or training "
                     "(TO_LANE_015 section 3).\n" % a.case)
    if BOX is not None:
        try:
            st = after_fire(a, BOX, d)
        except Exception as ex:                          # noqa: BLE001  recorded: the run itself is not lost
            st = dict(ok=False, why="raised %s: %s" % (type(ex).__name__, str(ex)[:300]))
        J.wjson(os.path.join(d, "sx3_stat.json"), st)
    return rc


def after_fire(a, BOX, d):
    """S-X3 on the live scheme after the march (v2_stageb.gen's target block, for the captured fired attempts)"""
    import t1_geom as TG
    import v2_unroll as U
    import v2_ops3d as O
    import v2_stageb as VS
    stat = dict(case=a.case, N=int(a.N), want=BOX["want"], got=sorted(BOX["caps"]), rec_err=BOX["err"], fail=[], ok=False)
    if BOX["sch"] is None or not BOX["caps"]:
        stat.update(ok=not BOX["want"], why="nothing captured" if BOX["want"] else "no fired step in range")
        return stat
    sch = BOX["sch"]
    ops, C = O.Ops3D(sch), U.scheme_constants()
    z = np.load(a.lin)
    W, sig = np.asarray(z["W_" + a.lin_key], np.float64), np.asarray(z["sigma"], np.float64)
    rows, files = [], []
    for n in sorted(BOX["caps"]):
        cap = BOX["caps"][n]
        ks = sorted(cap["keep"])
        if not ks:
            stat["fail"].append(dict(n=n, why="no fired pass captured"))
            continue
        S = {k: np.asarray(v) for k, v in cap["S"].items() if k != "t"}
        Sj = {k: VS.ops_dev(v) for k, v in S.items()}
        Sj["t"] = cap["S"]["t"]
        cls = "M" if cap["outcome"] == "accepted" else "L"    # rejected attempts: Newton first (arm A's rule for L)
        u_start = VS.ops_dev(cap["u_last"]) if cap["u_last"] is not None else VS.ops_dev(cap["keep"][ks[-1]]["u"])
        us, ui = VS.ustar(ops, C, sch, Sj, cap["h"], u_start, cls, cap["nu"])
        if us is None or not VS.label_ok(ui):
            stat["fail"].append(dict(n=n, why="no u* label", info={k: v for k, v in ui.items() if k != "log"}))
            continue
        usn, w = np.asarray(us, np.float64), np.asarray(cap["w"], np.float64).reshape(-1)
        dts = []
        for j, k in enumerate(ks):
            kp = cap["keep"][k]
            u = np.asarray(kp["u"], np.float64)
            dtn = np.asarray(U.phi_forward(ops, C, Sj, cap["h"], VS.ops_dev(kp["u"]))[1], np.float64)
            e = usn - u - dtn
            ne, sd = TG.nrm(e, w), np.maximum(np.max(np.abs(dtn), axis=(1, 2, 3)), 1e-300)
            cl = TG.apply_full(TG.feat_fields(dtn, np.asarray(kp["d_prev"], np.float64), sd), W, sig * sd)
            p = cap["passes"][k]
            row = dict(case=a.case, N=int(a.N), step=n, k=k, label=LABELS[j], outcome=cap["outcome"], reason=cap["reason"],
                       q=p.get("q"), q_d=p.get("q_d"), q_gate=p.get("q_gate"), band=JC.band8(p.get("q")) or "",
                       norm_e=ne, norm_d_tight=TG.nrm(dtn, w), qhat=ne / TG.nrm(e + dtn, w), r_lin=TG.nrm(e - cl, w) / ne,
                       c7_rel=float(np.linalg.norm(dtn - kp["d"]) / max(np.linalg.norm(kp["d"]), 1e-300)),
                       ustar_method=ui.get("method"), ustar_rule=ui.get("rule"), ustar_res_over_nu=ui.get("res_over_nu"),
                       hw_e_half=JC.hw_shares(e, w, 0.5)[1], hw_e_quarter=JC.hw_shares(e, w, 0.25)[1])
            if j == 0:                                   # the measured effect of the fire in the solver
                un1 = u + np.asarray(kp["D"], np.float64)
                row["fire_factor"] = TG.nrm(usn - un1, w) / TG.nrm(usn - u, w)
                row["norm_c"] = TG.nrm(np.asarray(kp["c"], np.float64), w)
            rows.append(row)
            dts.append(dtn)
        files.append((n, ks, cap, pack(usn, S["u"], cap["keep"], ks, dts)))
    need = sum(sum(v.nbytes for v in arr.values()) for _, _, _, arr in files)
    out = os.path.join(a.sx3_out, "%s_N%04d%s" % (a.case, int(a.N), "_smoke" if a.max_steps else ""))
    os.makedirs(out, exist_ok=True)
    rep = dict(case=a.case, N=int(a.N), attempts=len(files), records=len(rows), bytes=need, gb=need / 1e9,
               share_gb=SX3_GB / 6.0, ok=need <= SX3_GB * 1e9 / 6.0, rule="10 GB over the six runs")
    print("[j4_sx] S-X3 SIZE REPORT (before writing): %s" % json.dumps(rep), flush=True)
    J.wjson(os.path.join(out, "size_report.json"), rep)
    stat.update(size=rep, n_records=len(rows))
    if not rep["ok"]:
        stat["why"] = "above this run's share of 10 GB: nothing written"
        return stat
    for n, ks, cap, arr in files:
        np.savez(os.path.join(out, "step%05d.npz" % n), step=n, ks=np.array(ks), h=np.float64(cap["h"]),
                 dt=np.float64(cap["dt"]), nu=np.float64(cap["nu"]), w=np.asarray(cap["w"]),
                 e_ref=np.float64(cap["e_ref"] if cap["e_ref"] is not None else np.nan), **arr)
    HI._wcsv(os.path.join(out, "records.csv"), rows or [dict(case=a.case, N=int(a.N), empty=1)])
    with open(os.path.join(out, "README.txt"), "w") as fh:
        fh.write("S-X3 records after a fire (TO_LANE_012 B4).  One npz per captured attempt: ustar, un (state at the start "
                 "of the step), u_fire (iterate of the fire pass k) float64; c (the applied correction), d_prev (deployed "
                 "d_(k-1)) and per recorded pass j = 0, 1, 2 (k, k+1, k+2): d_dep_j (the solver's update), d_tight_j (tight "
                 "solves) float32.\nIterates: u_(k+1) = u_fire + d_dep_0 + c, u_(k+2) = u_(k+1) + d_dep_1.  Target: e_j = "
                 "ustar - u_j - d_tight_j.  d_prev of pass k+1 is d_dep_0, D_prev of pass k+1 is d_dep_0 + c.\nScalars of "
                 "every record (from the float64 fields): records.csv.\n")
    stat["ok"] = len(stat["fail"]) <= max(1, int(0.05 * len(BOX["caps"]))) and not BOX["err"]
    return stat


def pack(ustar, un, keep, ks, d_tight):
    """the arrays of one S-X3 attempt file (see the README written beside them): u's float64, updates float32"""
    f32 = lambda x: np.asarray(x, np.float32)            # noqa: E731
    kf = ks[0]
    arr = dict(ustar=np.asarray(ustar, np.float64), un=np.asarray(un, np.float64),
               u_fire=np.asarray(keep[kf]["u"], np.float64), c=f32(keep[kf]["c"]), d_prev=f32(keep[kf]["d_prev"]))
    for j, k in enumerate(ks):
        arr["d_dep_%d" % j], arr["d_tight_%d" % j] = f32(keep[k]["d"]), f32(d_tight[j])
    return arr


def load_after_fire(npz):
    """the records of one S-X3 file as arm-A-like dicts (u, d_tight, d_prev, D_prev, e, c at the fire)"""
    z = np.load(npz)
    us, u, c = z["ustar"], np.array(z["u_fire"]), np.asarray(z["c"], np.float64)
    out, dprev, Dprev = [], np.asarray(z["d_prev"], np.float64), np.asarray(z["d_prev"], np.float64)
    for j, k in enumerate(z["ks"].tolist()):
        dd, dt = np.asarray(z["d_dep_%d" % j], np.float64), np.asarray(z["d_tight_%d" % j], np.float64)
        out.append(dict(k=k, label=LABELS[j], u=u.copy(), d_tight=dt, d_dep=dd, d_prev=dprev, D_prev=Dprev,
                        e=us - u - dt, c=c if j == 0 else None))
        D = dd + c if j == 0 else dd
        u, dprev, Dprev = u + D, dd, D
    return out


# ================================================================================================ driver pieces
def rungs():
    return [(c, N) for c, Ns in RUNGS for N in Ns]


def j2_run(a, arm, case, N):
    """the run folder of J2 (read only)"""
    return HI.run_dir(os.path.join(a.night, a.j2, "runs", HI.tag_of(arm, "on")), case, N)


def j2_traj(a, case, N):
    d = j2_run(a, LIN5, case, N)
    p = d and os.path.join(d, "rate_trajectories.csv")
    if not p or not os.path.exists(p):
        raise SystemExit("j4_sx: J2-fast's LIN ONE 0.5 run of %s N %s (rate_trajectories.csv) is missing under %s" % (
            case, N, os.path.join(a.night, a.j2)))
    return p


def base_of(H, tag, smoke=False):
    return os.path.join(H, "smoke" if smoke else "runs", tag)


def rec_tag(arm, held=False):
    return REC_TAG[arm] + ("_H" if held else "")


def cmd_of(a, H, case, N, arm, rec=False, sx2=False, sx3=False, max_steps=None, plain_tag=None, held=False):
    """(cmd, env, base folder) of one run.  rec: this file's child (recorder / capture); else hn_inloop's own child"""
    tag = rec_tag(arm, held) if rec else (plain_tag or HI.tag_of(arm, "on"))
    base = base_of(H, tag, bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, arm, "on", HI.attempt_root(base), max_steps)
    if rec:
        cmd[2] = os.path.join(CODE, "j4_sx.py")
        if sx2:
            cmd += ["--sx2"]
            if arm == "I1":
                cmd += ["--sample-base", base_of(H, rec_tag(LIN5, held), bool(max_steps))]
        if held:
            cmd += ["--held-out"]
        if sx3:
            cmd += ["--sx3-traj", j2_traj(a, case, N), "--sx3-out", os.path.join(H, "sx3")]
    return cmd, env, base


def run_ok(base, case, N, smoke=False, sx3=False):
    d = HI.run_dir(base, case, N, smoke)
    return bool(d and os.path.exists(os.path.join(d, "hl_records", "runs.csv")) and (
        not sx3 or os.path.exists(os.path.join(d, "sx3_stat.json"))))


NO_LADDER = "no ladder run to compare"


def _okl(x):
    return NO_LADDER if x.get("ok") is None and x.get("why") == NO_LADDER else bool(x.get("ok"))


def identity(base_dir, new_dir, i1=False, short=False):
    """bit for bit: new_dir (this job) against base_dir (read only).  ok None = the ladder has not run that rung (yet):
    'no ladder run to compare', not a failure (TO_LANE_017 2a)"""
    if not base_dir or not os.path.isdir(base_dir):
        return dict(ok=None, why=NO_LADDER)
    try:
        idr = J.identity_compare(base_dir, new_dir)
        if short:
            idr = HI.smoke_errT_absent(idr, J.rjson(os.path.join(base_dir, "row.json"), {}) or {},
                                       J.rjson(os.path.join(new_dir, "row.json"), {}) or {})
        if i1:
            lc = (J.rjson(os.path.join(new_dir, "hn_variant.json"), {}) or {}).get("lin_cnt") or {}
            idr = HI.smoke_i1_gate_labels(idr, base_dir, new_dir, lc.get("fires"))
    except Exception as ex:                              # noqa: BLE001
        idr = dict(ok=False, why="%s: %s" % (type(ex).__name__, str(ex)[:300]))
    return idr


def prefix_compare(full_dir, short_dir, i1=False):
    """record only (smoke): the rows of a step-limited run against the SAME steps of the full J2-fast run (passes.csv,
    steps.csv without timing columns)"""
    import cs_erefcmp as EC
    out = {}
    for f in ("passes.csv", "steps.csv"):
        x, y = EC.rows(os.path.join(full_dir, f)), EC.rows(os.path.join(short_dir, f))
        if x is None or y is None:
            out[f] = dict(identical=False, why="missing")
            continue
        st = {r.get("step") for r in y}
        x = [r for r in x if r.get("step") in st]
        if i1:
            x, y = HI._i1_norm_rows(x), HI._i1_norm_rows(y)
        diff = sorted({k for r1, r2 in zip(x, y) for k in set(r1) | set(r2) if r1.get(k) != r2.get(k)})
        out[f] = dict(identical=(len(x) == len(y) and not diff), rows=(len(x), len(y)), diff_cols=diff)
    out["ok"] = all(v["identical"] for v in out.values())
    return out


# ------------------------------------------------------------------------------------------------ smoke
def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    c0, N0, c1, N1, ms = "TGVk0p2_64", 156, "KHr_64", 215, J.SMOKE_STEPS
    waves = [[("HERM", c0, N0, {}), (LIN5, c0, N0, dict(plain_tag="LIN_ONE_g0p5_plain")),
              (LIN5, c0, N0, dict(rec=True, sx2=True, sx3=True)), (LIN5, c1, N1, dict(rec=True, sx3=True)),
              (LIN4, H_RUNG[0], H_RUNG[1], dict(rec=True, sx2=True, held=True))],
             [("I1", c0, N0, dict(rec=True, sx2=True))]]
    res, ok, peaks, dirs = dict(tree_commit=J.tree(), runs=[]), True, [], {}
    for wave in waves:
        procs = []
        for arm, case, N, kw in wave:
            cmd, env, base = cmd_of(a, H, case, N, arm, max_steps=ms, **kw)
            key = "%s%s_%s" % (arm, "_rec" if kw.get("rec") else "", case)
            lg = open(os.path.join(H, "log", "smoke_%s.log" % key.replace(".", "p")), "a")
            procs.append((key, arm, case, N, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT),
                          lg, kw))
        for key, arm, case, N, cmd, pr, lg, kw in procs:
            rc = pr.wait()
            lg.close()
            d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, case, N) + "_smoke"
            dirs[key] = d
            try:
                r, _ = J8.checks_of(None, case, HI.ARM, N, d, rc, True)
            except Exception as ex:                      # noqa: BLE001
                r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], C=None, peak_bytes=None)
            v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
            g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and not r.get("missing") and v.get("exit_installed")
                     and not v.get("rec_errors"))
            row = dict(run=key, arm=arm, case=case, N=N, rc=rc, C=r.get("C"), failed=r.get("failed"),
                       missing=r.get("missing"), peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"), dir=d)
            if kw.get("sx2"):
                xi = J.rjson(os.path.join(d, "sx2_info.json"), {}) or {}
                row["sx2"] = dict(passes=xi.get("passes"), attempts=xi.get("attempts"), errors=xi.get("errors"),
                                  norm_dev=xi.get("max_rel_dev_recorder_norm_vs_solver_norm"),
                                  size=J.rjson(os.path.join(d, "sx2_size_report.json")))
                g = g and bool(xi) and not xi.get("errors") and (xi.get("passes") or 0) > 0 and \
                    (xi.get("max_rel_dev_recorder_norm_vs_solver_norm") or 0.0) < 1e-9
            if kw.get("sx3"):
                s3 = J.rjson(os.path.join(d, "sx3_stat.json"), {}) or {}
                row["sx3"] = {k: s3.get(k) for k in ("ok", "want", "got", "fail", "n_records", "size", "why", "rec_err")}
                g = g and bool(s3.get("ok"))
            row["ok"] = g
            res["runs"].append(row)
            ok = ok and g
            peaks.append(r.get("peak_bytes") or 0)
    # identities: the recorder changes nothing (same job, same steps); HERM through I1; first steps against J2-fast
    idn = {}
    idn["LIN_rec_vs_LIN_plain"] = identity(dirs["%s_%s" % (LIN5, c0)], dirs["%s_rec_%s" % (LIN5, c0)], short=True)
    idn["I1_rec_vs_HERM"] = identity(dirs["HERM_%s" % c0], dirs["I1_rec_%s" % c0], i1=True, short=True)
    ok = ok and all(bool(v.get("ok")) for v in idn.values())
    try:
        idn["first_steps_vs_J2fast (record only)"] = dict(
            LIN=prefix_compare(j2_run(a, LIN5, c0, N0), dirs["%s_rec_%s" % (LIN5, c0)]),
            HERM=prefix_compare(j2_run(a, "HERM", c0, N0), dirs["I1_rec_%s" % c0], i1=True))
    except Exception as ex:                              # noqa: BLE001
        idn["first_steps_vs_J2fast (record only)"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
    res.update(ok=ok, identity=idn, peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s" % ("OK" if ok else "STOP"))
    return res


# ------------------------------------------------------------------------------------------------ the runs
def plan(a, H):
    """[(id, cmd, env, deps, done)]: the six LIN ONE 0.5 runs (S-X3 capture; S-X2 recorder on three), the three HERM
    (I1) recording runs after their stencil sibling, and the held-out rung (LIN ONE 0.5, LIN ONE 0.4, HERM; recorder)"""
    out = []
    c, N = H_RUNG
    for arm in H_ARMS:
        cmd, env, base = cmd_of(a, H, c, N, arm, rec=True, sx2=True, held=True)
        out.append(("recH_%s_%s_N%04d" % (REC_TAG[arm], c, N), cmd, env,
                    (("recH_%s_%s_N%04d" % (REC_TAG[LIN5], c, N),) if arm == "I1" else ()),
                    lambda base=base, c=c, N=N: run_ok(base, c, N)))
    for c, N in rungs():
        s2 = (c, N) in SX2_RUNGS
        cmd, env, base = cmd_of(a, H, c, N, LIN5, rec=True, sx2=s2, sx3=True)
        lid = "rec_LIN_%s_N%04d" % (c, N)
        out.append((lid, cmd, env, (), lambda base=base, c=c, N=N: run_ok(base, c, N, sx3=True)))
        if s2:
            cmd, env, base = cmd_of(a, H, c, N, "I1", rec=True, sx2=True)
            out.append(("rec_HERM_%s_N%04d" % (c, N), cmd, env, (lid,), lambda base=base, c=c, N=N: run_ok(base, c, N)))
    return out


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = min(nproc, 9, int(a.cpus))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes" % (mf, nproc))
    tasks = []
    for i, (tid, cmd, env, deps, done) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", deps, 1e6 - i, done=done))
    return cs.run_dag(H, tasks, nproc, "S-record: S-X2 / S-X3, %d runs" % len(tasks))


# ------------------------------------------------------------------------------------------------ tables
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None


def fire_stats(traj_rows):
    """per run: iteration of the fire, rate at the fire, largest rate after it (FROM_LANE_009's fire_rates), rejections"""
    kf, qf, qa, rj = [], [], [], {}
    for r in traj_rows:
        fs = json.loads(r["fires"]) if r.get("fires") else []
        if r["ok"] != "True":
            rj[r["reason"]] = rj.get(r["reason"], 0) + 1
        if not fs:
            continue
        k = int(fs[0]["k"])
        q = [None if x is None else float(x) for x in json.loads(r["q"])]
        kf.append(k)
        qf.append(float(fs[0]["q_gate"]))
        after = [x for x in q[k + 1:] if x is not None]
        if after:
            qa.append(max(after))
    return dict(attempts=len(traj_rows), attempts_fired=len(kf), fire_k_median=_med(kf),
                fire_k_counts=json.dumps({str(k): kf.count(k) for k in sorted(set(kf))}), rate_at_fire_median=_med(qf),
                max_rate_after_fire_median=_med(qa), rejected_rate_gt1=rj.get("rate_gt1", 0),
                rejected_pass_budget=rj.get("pass_budget", 0), rejected_other=sum(v for k, v in rj.items()
                                                                                 if k not in ("rate_gt1", "pass_budget")),
                rejected_after_fire=sum(1 for r in traj_rows if r["ok"] != "True" and int(float(r["n_fires"])) >= 1))


def price_row(H, arm, case, N, d, label):
    """hn_inloop.price's row for one run, the labels kept (arm, run are NOT overwritten by the record's own)"""
    row = dict(label=label, arm=arm, exit="on", rule="exit rule ON", case=case, N=N, run=d,
               gate=(arm.split("_g")[-1] if arm.startswith("LIN_") else ""))
    if d is None or not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
        return dict(row, ok=False, status="no records")
    sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
    try:
        r, rr = J8.checks_of(None, case, HI.ARM, N, d, sm.get("rc"), False)
    except Exception as ex:                              # noqa: BLE001
        r, rr = dict(nof="pricing raised %s: %s" % (type(ex).__name__, str(ex)[:200])), None
    rr = rr or {}
    v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
    tp = os.path.join(d, "rate_trajectories.csv")
    tr = HI._rcsv(tp) if os.path.exists(tp) else []
    fires = sum(int(x["n_fires"]) for x in tr) if tr else None
    steps = rr.get("counted_steps")
    for k in ("passes_total", "passes_accepted_full", "full_steps_accepted", "passes_rejected_attempts", "passes_pieces",
              "full_rejected_exit_rule", "max_passes_full_attempt", "err_rel_l2", "err_scheme_norm", "steps_fell_back"):
        row[k] = rr.get(k)
    row.update(ok=bool(J.nof_accept(d, None)[0] and rr.get("C") is not None), nof=r.get("nof"), C_ops=rr.get("C"),
               eps=rr.get("err_rel_l2"), steps=steps, fires=fires, q=rr.get("q_k"),
               fires_per_step=(fires / float(steps) if fires is not None and steps else None),
               pps_with_start=(rr.get("passes_total") / float(steps) if rr.get("passes_total") is not None and steps else None),
               ppafs=(rr.get("passes_accepted_full") / float(rr["full_steps_accepted"]) if rr.get("full_steps_accepted")
                      else None), lin_fires_counter=(v.get("lin_cnt") or {}).get("fires"))
    row.update(fire_stats(tr) if tr else {})
    return fire_price(row, H, case, N, d, fires)


def fire_price(row, H, case, N, d, fires):
    """the fire's price (hn_inloop.price's rule): C_ops = the ledger's arithmetic price, C = with the measured price
    (ratio LIN / N2 x the case's N2 price + 1 axpy), C_without_fire = without any price for the fire"""
    row["C"] = row["C_without_fire"] = row.get("C_ops")
    if not fires or row.get("C_ops") is None or not math.isfinite(row["C_ops"]):
        return row
    try:
        P_ = J8.price8(None, case, N, None)
        from integrators.tools import ledger3d as LG
        ops = float(P_({("run", LG.vkey("axpy", HI.NVEC)): 951, ("run", LG.vkey("scale", HI.NVEC)): 10,
                        ("run", LG.vkey("norm", HI.NVEC)): 1}))
        npr = float(getattr(P_, "net_price", float("nan")))
        rt = (J.rjson(os.path.join(H, "done", "lin_timing.json"), {}) or {}).get("ratio_lin_over_n2")
        ax = float(P_({("run", LG.vkey("axpy", HI.NVEC)): 1}))
        row.update(price_fire_ops=ops, n2_price=npr, C_without_fire=float(row["C_ops"]) - fires * ops)
        if rt is not None:
            pt = rt * npr + ax
            row.update(price_fire_measured=pt, C=float(row["C_ops"]) - fires * ops + fires * pt)
            row["lin_share_of_C"] = fires * pt / row["C"]
    except Exception as ex:                              # noqa: BLE001
        row["nof"] = "%s; LIN price raised %s: %s" % (row.get("nof"), type(ex).__name__, str(ex)[:120])
    return row


def ref_row(a, H, arm, case, N):
    """one run of the LADDER (J2, read only) as a table-A row: its own priced record hl_records_v2/runs.csv (written by
    J2's pricing), its rate trajectories; nothing is recomputed there and nothing is written"""
    d = j2_run(a, arm, case, N)
    row = dict(label="ladder", arm=arm, exit="on", rule="exit rule ON", case=case, N=N, run=d,
               gate=(arm.split("_g")[-1] if arm.startswith("LIN_") else ""))
    p = d and os.path.join(d, "hl_records_v2", "runs.csv")
    if not p or not os.path.exists(p):
        return dict(row, ok=False, status="not in the ladder (yet) or not priced there")
    rr = HI._rcsv(p)[0]
    tp = os.path.join(d, "rate_trajectories.csv")
    tr = HI._rcsv(tp) if os.path.exists(tp) else []
    fires = sum(int(x["n_fires"]) for x in tr) if tr else 0
    steps = _f(rr.get("counted_steps"))
    for k in ("passes_total", "passes_accepted_full", "full_steps_accepted", "passes_rejected_attempts", "passes_pieces",
              "full_rejected_exit_rule", "max_passes_full_attempt", "err_rel_l2", "err_scheme_norm", "steps_fell_back"):
        row[k] = _f(rr.get(k)) if rr.get(k) not in (None, "") else None
    row.update(ok=True, C_ops=_f(rr.get("C")), eps=row["err_rel_l2"], steps=steps, fires=fires, q=_f(rr.get("q_k")),
               fires_per_step=(fires / steps if steps else None),
               pps_with_start=(row["passes_total"] / steps if row["passes_total"] is not None and steps else None),
               ppafs=(row["passes_accepted_full"] / row["full_steps_accepted"] if row.get("full_steps_accepted") else None))
    row.update(fire_stats(tr) if tr else {})
    return fire_price(row, H, case, N, d, fires)


def ratios(row, h):
    """row against the HERM row h of the same rung"""
    if not h or not h.get("ok") or row.get("C") is None:
        row["ref_status"] = "no HERM reference row of the ladder"
        return row
    div = lambda x, y: (x / y) if (x is not None and y) else None      # noqa: E731
    row.update(C_HERM=h["C"], r_C=div(row["C"], h["C"]), r_C_ops=div(row.get("C_ops"), h["C"]),
               r_C_without_fire=div(row.get("C_without_fire"), h["C"]),
               r_N=div(row.get("pps_with_start"), h.get("pps_with_start")), r_ppafs=div(row.get("ppafs"), h.get("ppafs")),
               r_eps=div(_f(row.get("eps")), _f(h.get("eps"))), herm_rate=h.get("q"),
               steps_fell_back_HERM=h.get("steps_fell_back"))
    return row


def lin_timing(a, H):
    """LIN and N2 timed alone on the card (hn_inloop's own 'time' command, into this job's done/lin_timing.json)"""
    if not os.path.exists(os.path.join(H, "done", "lin_timing.json")):
        with open(os.path.join(H, "log", "lin_timing.log"), "a") as lg:
            subprocess.call([J.PY, "-B", os.path.join(HI.CODE, "hn_inloop.py"), "time", "--night", a.night], cwd=J.SI,
                            stdout=lg, stderr=subprocess.STDOUT)


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    rows, bad = [], []
    # ---- identity of every recorded run against J2-fast
    idr = []
    for c, N in rungs():
        d = HI.run_dir(base_of(H, REC_TAG[LIN5]), c, N)
        x = identity(j2_run(a, LIN5, c, N), d) if d else dict(ok=False, why="no run")
        idr.append(dict(run="LIN ONE 0.5 recorded", case=c, N=N, ok=_okl(x), detail=json.dumps(x, default=str)[:1500]))
        if (c, N) in SX2_RUNGS:
            d = HI.run_dir(base_of(H, REC_TAG["I1"]), c, N)
            x = identity(j2_run(a, "HERM", c, N), d, i1=True) if d else dict(ok=False, why="no run")
            idr.append(dict(run="HERM recorded (I1 path, I1 label rule)", case=c, N=N, ok=_okl(x),
                            detail=json.dumps(x, default=str)[:1500]))
    for arm in H_ARMS:
        d = HI.run_dir(base_of(H, rec_tag(arm, True)), *H_RUNG)
        x = identity(j2_run(a, "HERM" if arm == "I1" else arm, *H_RUNG), d, i1=(arm == "I1")) if d else dict(ok=False,
                                                                                                     why="no run")
        idr.append(dict(run="H: %s recorded" % ("HERM (I1 path, I1 label rule)" if arm == "I1" else arm), case=H_RUNG[0],
                        N=H_RUNG[1], ok=_okl(x), detail=json.dumps(x, default=str)[:1500]))
    HI._wcsv(os.path.join(rep, "sx_identity_vs_j2fast.csv"), idr)
    bad += ["identity %s %s N %s" % (r["run"], r["case"], r["N"]) for r in idr if r["ok"] is False]
    # ---- table A of this job's (recorded) reruns, next to the ladder's HERM
    for c, N, arm, held in [(c, N, LIN5, False) for c, N in rungs()] + [(H_RUNG[0], H_RUNG[1], x, True) for x in (LIN5, LIN4)]:
        row = price_row(H, arm, c, N, HI.run_dir(base_of(H, rec_tag(arm, held)), c, N), "this job's recorded rerun")
        row["heldout"] = "H" if held else ""
        ratios(row, ref_row(a, H, "HERM", c, N))
        rows.append(row)
    HI._wcsv(os.path.join(rep, "sx_recorded_runs_table_A.csv"), rows)
    # ---- S-X2 tables
    P, A_ = [], []
    for c, N, arm, held in [(c, N, arm, False) for c, N in SX2_RUNGS for arm in (LIN5, "I1")] + [
            (H_RUNG[0], H_RUNG[1], arm, True) for arm in H_ARMS]:
        d = HI.run_dir(base_of(H, rec_tag(arm, held)), c, N)
        lab = "HERM" if arm == "I1" else "LIN ONE 0.5" if arm == LIN5 else "LIN ONE 0.4"
        for f, dst in (("sx2_passes.csv", P), ("sx2_attempts.csv", A_)):
            if d and os.path.exists(os.path.join(d, f)):
                dst += [dict(r, arm_label=lab, heldout="H" if held else "") for r in HI._rcsv(os.path.join(d, f))]
        if not d or not os.path.exists(os.path.join(d, "sx2_passes.csv")):
            bad.append("S-X2 %s %s N %s" % (lab, c, N))
    if P:
        HI._wcsv(os.path.join(rep, "sx2_passes_all.csv"), P)
        HI._wcsv(os.path.join(rep, "sx2_attempts_all.csv"), A_)
        t1, t2, t3 = sx2_tables(P, A_, H)
        for nm, t in (("sx2_after_the_fire.csv", t1), ("sx2_first_rate.csv", t2), ("sx2_linear_solves.csv", t3)):
            if t:
                HI._wcsv(os.path.join(rep, nm), t)
    # ---- S-X3 table
    R3, st3 = [], []
    for c, N in rungs():
        p = os.path.join(H, "sx3", "%s_N%04d" % (c, N), "records.csv")
        if os.path.exists(p):
            R3 += [r for r in HI._rcsv(p) if r.get("label")]
        d = HI.run_dir(base_of(H, REC_TAG[LIN5]), c, N)
        s3 = J.rjson(os.path.join(d, "sx3_stat.json"), {}) if d else {}
        st3.append(dict(case=c, N=N, ok=(s3 or {}).get("ok"), n_records=(s3 or {}).get("n_records"),
                        gb=((s3 or {}).get("size") or {}).get("gb"), fail=json.dumps((s3 or {}).get("fail"), default=str)[:800],
                        why=(s3 or {}).get("why")))
        if not (s3 or {}).get("ok"):
            bad.append("S-X3 %s N %s" % (c, N))
    HI._wcsv(os.path.join(rep, "sx3_runs.csv"), st3)
    if R3:
        HI._wcsv(os.path.join(rep, "sx3_records_all.csv"), R3)
        out = []
        for c, N in rungs():
            for lab in LABELS:
                g = [r for r in R3 if r["case"] == c and int(r["N"]) == N and r["label"] == lab]
                if not g:
                    continue
                bands = {}
                for r in g:
                    bands[r.get("band") or "none"] = bands.get(r.get("band") or "none", 0) + 1
                out.append(dict(case=c, N=N, label=lab, n=len(g), r_lin_median=_med([_f(r["r_lin"]) for r in g]),
                                fire_factor_median=_med([_f(r.get("fire_factor")) for r in g]) if lab == "fire" else None,
                                rate_bands=json.dumps(bands, sort_keys=True), q_median=_med([_f(r["q"]) for r in g]),
                                hw_e_half_median=_med([_f(r["hw_e_half"]) for r in g]),
                                hw_e_quarter_median=_med([_f(r["hw_e_quarter"]) for r in g])))
        HI._wcsv(os.path.join(rep, "sx3_table.csv"), out)
    J.wjson(os.path.join(rep, "sx_status.json"), dict(failed=bad, note="HERM reference numbers (C, passes, eps) are read "
                                                      "from the ladder's own priced records (hl_records_v2/runs.csv), never "
                                                      "rewritten; rows of KHk0p0336_64 carry heldout = H"))
    say("tables: failed %s" % bad)
    return bad


def sx2_tables(P, A_, H):
    """the three tables of B3 from the recorded scalars (per case, rung, arm)"""
    nf = 5
    key = lambda r: (r["case"], r["N"], r["arm_label"], r["step"], r["attempt"])      # noqa: E731
    byatt = {}
    for r in P:
        if r.get("kind") == "full":
            byatt.setdefault(key(r), []).append(r)
    att = {key(r): r for r in A_ if r.get("kind") == "full"}
    t1, t3 = [], []
    runs_ = sorted({(r["case"], r["N"], r["arm_label"]) for r in A_})
    for c, N, arm in runs_:
        for cls in ("R", "S2", "S1", "Q1"):
            g = [k for k, r in att.items() if k[:3] == (c, N, arm) and cls in (r.get("classes") or "").split("|")]
            if not g:
                continue
            row = dict(case=c, N=N, arm=arm, cls=cls, n_attempts=len(g))
            for off, nm in ((0, "fire"), (1, "after1"), (2, "after2")):
                rr = []
                for k in g:
                    fk = att[k].get("fire_k")
                    if fk in ("", None):
                        continue
                    x = [p for p in byatt.get(k, []) if int(p["k"]) == int(float(fk)) + off]
                    rr += x
                if not rr:
                    continue
                for col in ["lam", "cos", "hw_half", "hw_quarter"] + (["c_hw_half", "c_hw_quarter", "cos_c_d"] if off == 0
                                                                      else []):
                    row["%s_%s_median" % (nm, col)] = _med([_f(p.get(col)) for p in rr])
                for f in range(nf):
                    row["%s_lam_f%d_median" % (nm, f)] = _med([_f(p.get("lam_f%d" % f)) for p in rr])
                    row["%s_cos_f%d_median" % (nm, f)] = _med([_f(p.get("cos_f%d" % f)) for p in rr])
                    sh = [(_f(p.get("ndS_f%d" % f)) / _f(p.get("nd"))) ** 2 for p in rr if _f(p.get("nd")) > 0]
                    row["%s_share_of_update_f%d_median" % (nm, f)] = _med(sh)
            t1.append(row)
        for when in ("before the fire", "at the fire", "after the fire", "no fire in the attempt"):
            its = []
            for k, ps in byatt.items():
                if k[:3] != (c, N, arm):
                    continue
                fk = att.get(k, {}).get("fire_k")
                for p in ps:
                    w = ("no fire in the attempt" if fk in ("", None) else "before the fire" if int(p["k"]) < int(float(fk))
                         else "at the fire" if int(p["k"]) == int(float(fk)) else "after the fire")
                    if w == when:
                        its.append(_f(p.get("solve_its")))
            if its:
                t3.append(dict(case=c, N=N, arm=arm, passes_of=when, n_passes=len(its), solve_its_per_pass_median=_med(its),
                               solve_its_per_pass_mean=float(np.mean([x for x in its if math.isfinite(x)]))))
    # first rate: steps with q_1 > 1 in the stencil run against the same steps of the HERM run
    t2 = []
    for c, N in sorted({(r["case"], r["N"]) for r in A_}):
        la = {r["step"]: r for r in A_ if (r["case"], r["N"], r["arm_label"]) == (c, N, "LIN ONE 0.5") and r.get("kind") == "full"
              and r.get("attempt") == "main"}
        ha = {r["step"]: r for r in A_ if (r["case"], r["N"], r["arm_label"]) == (c, N, "HERM") and r.get("kind") == "full"
              and r.get("attempt") == "main"}
        for st, r in sorted(la.items(), key=lambda x: int(x[0])):
            if not _f(r.get("q1")) > 1.0:
                continue
            h = ha.get(st, {})
            lp = {int(p["k"]): p for p in byatt.get((c, N, "LIN ONE 0.5", st, "main"), [])}
            hp = {int(p["k"]): p for p in byatt.get((c, N, "HERM", st, "main"), [])}
            row = dict(case=c, N=N, step=st, q1_LIN=r.get("q1"), q1_HERM=h.get("q1"),
                       prev_step=("fired and rejected" if r.get("prev_rejected_fell_back") == "True" and r.get("prev_fired")
                                  == "True" else "rejected, fell back" if r.get("prev_rejected_fell_back") == "True" else
                                  "fired, accepted" if r.get("prev_fired") == "True" else "plain, accepted"),
                       nd0_LIN=r.get("nd0"), nd0_HERM=h.get("nd0"), nd1_LIN=(lp.get(1) or {}).get("nd"),
                       nd1_HERM=(hp.get(1) or {}).get("nd"), n_u0_minus_un_LIN=r.get("n_u0_minus_un"),
                       n_u0_minus_un_HERM=h.get("n_u0_minus_un"))
            for f in range(nf):
                row.update({"nd0_f%d_LIN" % f: r.get("nd0_f%d" % f), "nd0_f%d_HERM" % f: h.get("nd0_f%d" % f),
                            "nd1_f%d_LIN" % f: (lp.get(1) or {}).get("nd_f%d" % f),
                            "nd1_f%d_HERM" % f: (hp.get(1) or {}).get("nd_f%d" % f),
                            "n_u0_minus_un_f%d_LIN" % f: r.get("n_u0_minus_un_f%d" % f),
                            "n_u0_minus_un_f%d_HERM" % f: h.get("n_u0_minus_un_f%d" % f)})
            row["n_un_LIN_minus_un_HERM"] = un_diff(H, c, N, st)
            t2.append(row)
    return t1, t2, t3


def un_diff(H, c, N, st):
    """|u_n(stencil run) - u_n(HERM run)|_S for a step whose fields were sampled in both runs (else '')"""
    out = ""
    try:
        f = "step%05d_main.npz" % int(st)
        held = (c, int(N)) == H_RUNG
        dl, dh = (HI.run_dir(base_of(H, rec_tag(x, held)), c, int(N)) for x in (LIN5, "I1"))
        pl, ph = os.path.join(dl, "sx2_fields", f), os.path.join(dh, "sx2_fields", f)
        if os.path.exists(pl) and os.path.exists(ph):
            import t1_geom as TG
            w = np.asarray((J.rjson(os.path.join(dl, "sx2_info.json"), {}) or {}).get("w") or [1.0] * 5)
            a_, b_ = np.load(pl)["un"], np.load(ph)["un"]
            out = TG.nrm(a_ - b_, w)
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables"))
    ap.add_argument("--night")
    ap.add_argument("--sub", default="sx")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on",))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--sx2", action="store_true")
    ap.add_argument("--sample-base")
    ap.add_argument("--sx3-traj")
    ap.add_argument("--sx3-out")
    ap.add_argument("--sx3-n", type=int, default=SX3_N)
    ap.add_argument("--held-out", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_child(a)
    os.environ["HN_SUB"] = a.sub                         # hn_inloop's own folder name (its timing file)
    a.only = None
    H = os.path.join(a.night, a.sub)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    import j4_sx0 as X0                                  # S-X0: no run
    try:
        X0.main(["--night", a.night, "--j2", a.j2, "--out", os.path.join(H, "report")])
    except SystemExit as ex:
        say("S-X0 not written: %s" % ex)
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    lin_timing(a, H)
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
