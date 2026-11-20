"""bn_kh0101.py -- the KH kappa0 0.0101 TEST case and its Stage A census in ONE job (order 20 Nov: "generate the KH sweep
and submit it as one ORCD job with optimized GPU memory use").  Additive: bn_census / bn_herm / bn_census_join / cs16
are imported, never edited.  No jax in this process (every GPU step is a child process of the cs9 pool).
Phases (bn_kh0101.slurm runs them in this order, each resumable through its done marker):
  stage   config check (bn_config_kh0101 == the census config 5276c3c8 except build_optional + the kh0101 block; C1 gate
          record), census_3's 90 run folders present; copies both configs into RUN/inputs (sha recorded)
  build   cs16's twin build for the case through the cs9 pool (packing check + OOM retry): setup (cs_spinguard2: RK3
          spin-up from u(0), v2 step, absolute high-k guard; h_RK3, window, record) -> reference (cs_ltj ref: warm-up,
          RK3 h/4 over W, h/8 + h/2 legs over the sub-window, Richardson estimate) || prices (cs_prices); case summary
  smoke   ONE rung (config kh0101.smoke), --max-steps, two processes: bn_herm_guard (the census entry) and bn_herm (the
          census_3 entry); FAIL (-> the job stops) unless both rc 0, bit-identical (bn_c3cmp), >= 1 scalar row, all finite,
          and the in-job join (bn_census_join.join_one) accepts it
  runs    plain HERM at every KH rung of the config ladder, bn_herm_guard, all rungs packed on the one GPU (cs9 pool)
  tables  join census_3's runs + this case's runs (bn_census_join, validated per row) -> RUN/joined/HERM;
          REPRODUCTION check: bn_census.tables with the census config on the joined tree must give the delivered
          census_v2_scalars_joined files byte for byte (steps / census / c4 / c5 sha256 from the config);
          then bn_census.tables with bn_config_kh0101 -> RUN/census/ (same schema, KH 0.0101 rows filled) and the
          cross-check: every row of the other 9 cases identical to the reproduction (census, steps, c4, c5)
  dry     every phase's tasks, commands, env keys and packing checks printed, nothing launched (laptop)
    python -B bn_kh0101.py stage|build|smoke|runs|tables|dry --config CFG --out RUN --census3 CENSUS3_RUN [--base-config P]
Exit: 0 ok; 2 refused (config / inputs); 4 a pool failed; 5 smoke failed; 6 a table check failed."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
for _d in (os.path.join(INL, "cs16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import bn_census as BN  # noqa: E402  (pure python; puts cs16 on the path)
import bn_census_join as BJ  # noqa: E402

PY = sys.executable
CMP_FILES = ("steps.csv", "census.csv", "c4.csv", "c5.csv")


def say(m):
    print("[bn_kh0101 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(t, p)


def K(cfg):
    return cfg["kh0101"]


def case_of(cfg):
    k = K(cfg)
    return k["case"], k["flow"], float(k["kappa0"])


# ------------------------------------------------------------------------------------------------ stage
def config_diff(cfg, base):
    """pure: the top-level keys where the two configs differ (private _path/_sha256 ignored)"""
    ks = (set(cfg) | set(base)) - {"_path", "_sha256"}
    return sorted(k for k in ks if cfg.get(k) != base.get(k))


def check_config(cfg, base):
    """(ok, record): same config as the census except the allowed keys; the flag is on; the case is the config's TEST
    KH 0.0101 with its label; C1 gate settings as the census (G5 full, G3 in (0,1), G4 finite, exit rule off)"""
    k = K(cfg)
    diff = config_diff(cfg, base)
    bo = dict(base["build_optional"], KH_0p0101=True)
    bo["_doc"] = cfg["build_optional"].get("_doc")
    lab, flow, kap = case_of(cfg)
    g = cfg["gate"]
    rec = dict(diff=diff, allowed=k["allowed_diff_keys"], base_sha256=base["_sha256"],
               base_sha_ok=base["_sha256"] == k["base_config_sha256"],
               build_optional_only_flag=(cfg["build_optional"] == bo),
               flag=bool(cfg["build_optional"]["KH_0p0101"]),
               label_ok=cfg["case_labels"][flow].get(repr(kap)) == lab,
               in_test=kap in [float(x) for x in cfg["split"]["TEST"][flow]],
               C1=dict(G1=g["G1_k_min"], G3=g["G3_q_lower"], G4=g["G4_q_upper"], G5=g["G5_level"],
                       exit_rule_generation=g["exit_rule_generation"], census_arm="plain HERM (no net)",
                       ok=(str(g["G5_level"]) == "full") and float(g["G4_q_upper"]) < 1e299
                       and 0 < float(g["G3_q_lower"]) < 1 and g["exit_rule_generation"] == "off"))
    ok = (set(diff) <= set(k["allowed_diff_keys"]) and rec["base_sha_ok"] and rec["build_optional_only_flag"]
          and rec["flag"] and rec["label_ok"] and rec["in_test"] and rec["C1"]["ok"])
    rec["ok"] = bool(ok)
    return ok, rec


def census3_runs(c3):
    """[(case, N, dir)] of census_3's run folders with the three files the join reads"""
    root = os.path.join(c3, "solver", "HERM")
    out = []
    for c in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for n in sorted(os.listdir(os.path.join(root, c))):
            d = os.path.join(root, c, n, "plain")
            if all(os.path.isfile(os.path.join(d, f)) for f in ("solves.csv", "steps.csv", "bn_scalars.csv")):
                out.append((c, int(n[1:]), d))
    return out


def stage(a, cfg, base):
    ok, rec = check_config(cfg, base)
    runs = census3_runs(a.census3)
    lab = case_of(cfg)[0]
    rec.update(census3=a.census3, census3_runs=len(runs), census3_runs_need=int(K(cfg)["census3_runs"]),
               census3_has_case=any(c == lab for c, _n, _d in runs))
    ok = ok and len(runs) == int(K(cfg)["census3_runs"]) and not rec["census3_has_case"]
    inp = os.path.join(a.out, "inputs")
    os.makedirs(inp, exist_ok=True)
    for src, name in ((cfg["_path"], "bn_config_kh0101.json"), (base["_path"], "bn_config_base.json")):
        dst = os.path.join(inp, name)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copyfile(src, dst)
    rec["inputs_sha256"] = {f: BN.sha(os.path.join(inp, f)) for f in sorted(os.listdir(inp))}
    rec.update(ok=bool(ok), utc=time.strftime("%FT%TZ", time.gmtime()), tree=os.environ.get("S5_CODE_ROOT"),
               job=os.environ.get("SLURM_JOB_ID"))
    wjson(os.path.join(a.out, "checks", "stage.json"), rec)
    say("stage: config diff %s, base sha ok %s, C1 %s, census_3 runs %d -> %s" % (
        rec["diff"], rec["base_sha_ok"], rec["C1"]["ok"], len(runs), "OK" if ok else "REFUSED"))
    return 0 if ok else 2


# ------------------------------------------------------------------------------------------------ pools
def set_caps(cfg):
    """the per-kind XLA caps of the cs pool (cs.mf reads these env names) from the config"""
    m = K(cfg)["mf"]
    for kind, env in (("setup", "CS_MF_SETUP"), ("ref", "CS_MF_REF"), ("prices", "CS_MF_PRICES"),
                      ("solver", "CS_MF_SOLVER")):
        os.environ[env] = repr(float(m[kind]))


def build_tasks(out, cfg):
    import cs
    lab = case_of(cfg)[0]
    T = [t for t in cs.build_tasks(out, [lab], 0) if t.id.split(":")[0] in ("setup", "ref", "prices")]
    for t in T:
        if t.id.startswith("setup:"):           # cs4's rule for the KH re-build: the spin-up through cs_spinguard2
            t.cmd = [cs.PY, "-B", os.path.join(INL, "cs16", "cs_spinguard2.py"), "setup", "--case", lab, "--root",
                     cs.paths(out)["cases"]]
    return T


def herm_task(out, cfg, tid, root, n, entry, max_steps=None, est=1.0, done=None):
    import cs
    lab = case_of(cfg)[0]
    cmd = [PY, "-B", os.path.join(CODE, entry), "run", "--case", lab, "--N", str(int(n)), "--arm", "plain", "--out",
           root, "--no-save", "--no-eps"]
    if max_steps:
        cmd += ["--max-steps", str(int(max_steps))]
    env = dict(BN.task_env(cfg, lab, out), NOF_OUT=root, BN_FINAL_MARK=os.path.join(out, "done", tid + ".final"))
    return cs.Task(tid, cmd, env, "solver", (), est, done=done)


def smoke_tasks(out, cfg):
    s = K(cfg)["smoke"]
    return [herm_task(out, cfg, "smoke_guard", os.path.join(out, "smoke", "guard"), s["rung"], "bn_herm_guard.py",
                      s["max_steps"]),
            herm_task(out, cfg, "smoke_orig", os.path.join(out, "smoke", "orig"), s["rung"], "bn_herm.py", s["max_steps"])]


def run_dir(out, lab, n):
    return os.path.join(BN.run_root(out), lab, "N%04d" % int(n), "plain")


def runs_tasks(out, cfg):
    lab, flow, _k = case_of(cfg)
    T = []
    for n in BN.rungs_of(cfg, flow):
        d = run_dir(out, lab, n)
        T.append(herm_task(out, cfg, "census_%s_N%04d" % (lab, n), BN.run_root(out), n, "bn_herm_guard.py",
                           est=float(n) * 2.0,
                           done=lambda d=d: os.path.isfile(os.path.join(d, "bn_scalars.csv")) and
                           os.path.isfile(os.path.join(d, "summary.json"))))
    return T


def pool(out, tasks, label, nproc):
    import cs
    import cs9  # noqa: F401  (the packing check vs the card total + OOM retry: patches cs.run_dag / cs.given_up)
    return cs.run_dag(out, tasks, nproc, label)


def build(a, cfg):
    set_caps(cfg)
    rc = pool(a.out, build_tasks(a.out, cfg), "kh0101 build", int(K(cfg)["build_nproc"]))
    s = case_summary(a.out, cfg)
    say("build: pool rc %d; setup complete %s, reference complete %s, self-convergence %s" % (
        rc, s.get("setup_complete"), s.get("ref_complete"), s.get("ref_self_convergence")))
    return 0 if (rc == 0 and s.get("setup_complete") and s.get("ref_complete")) else 4


def case_summary(out, cfg):
    """RUN/report/kh0101_case.json: the setup record's numbers + the reference's window and Richardson estimate"""
    import cs
    lab = case_of(cfg)[0]
    P = cs.paths(out)
    su = cs.rjson(os.path.join(P["cases"], lab, "setup.json"), {}) or {}
    rf = cs.rjson(os.path.join(P["ref_out"], "json", "halves_fullT_vs_ark3_3d", "reference", lab + ".json"), {}) or {}
    sc = rf.get("self_convergence") or {}
    sp = su.get("spinup") or {}
    s = dict(case=lab, setup_complete=bool(su.get("complete")), kappa0=su.get("kappa0"), h_rk3=su.get("h_rk3"),
             window=su.get("window"), t0_spinup=su.get("t0"), rungs_ljc=su.get("rungs"),
             spinup=dict(steps=sp.get("n"), wall_s=sp.get("wall_s"), rule=sp.get("rule"), h_first=sp.get("h_first"),
                         h_last_measured=sp.get("h_last_measured"), rebuilds=sp.get("rebuilds")),
             ref_complete=bool(rf.get("complete")), ref_t0=rf.get("t0"), ref_T=rf.get("T"), ref_window=rf.get("window"),
             ref_self_convergence=sc.get("verdict"), ref_order_at_sub_end=sc.get("order_at_T"),
             ref_richardson_err_h4_at_sub_end=sc.get("richardson_err_h4_at_T"),
             ref_richardson_err_h4_extrapolated_to_T=sc.get("richardson_err_h4_extrapolated_to_T"),
             ref_rule=sc.get("rule"), ref_walls=dict(h4=rf.get("wall_h4_s"), h8=rf.get("wall_h8_s"), h2=rf.get("wall_h2_s")),
             census_dt={str(n): (None if not (rf.get("T") and rf.get("t0")) else (rf["T"] - rf["t0"]) / n)
                        for n in BN.rungs_of(cfg, "KH")})
    wjson(os.path.join(out, "report", "kh0101_case.json"), s)
    return s


def read_rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def smoke(a, cfg):
    set_caps(cfg)
    s = K(cfg)["smoke"]
    lab = case_of(cfg)[0]
    rc = pool(a.out, smoke_tasks(a.out, cfg), "kh0101 smoke (1 rung, 2 entries)", int(s["nproc"]))
    sub = lambda who: os.path.join(a.out, "smoke", who, lab, "N%04d" % int(s["rung"]), "plain_smoke")   # noqa: E731
    dg, do = sub("guard"), sub("orig")
    res = dict(pool_rc=rc, rung=s["rung"], max_steps=s["max_steps"], guard_dir=dg, orig_dir=do)
    jc = os.path.join(a.out, "checks", "smoke_identity.json")
    r = subprocess.run([PY, "-B", os.path.join(CODE, "bn_c3cmp.py"), "--herm", do, "--bn", dg, "--json", jc],
                       capture_output=True, text=True)
    res["identity_rc"], res["identity_out"] = r.returncode, r.stdout[-1500:]
    try:
        rows = read_rows(os.path.join(dg, "bn_scalars.csv"))
        res["n_scalar_rows"] = len(rows)
        res["all_finite"] = all(math.isfinite(float(x[c])) for x in rows for c in ("ch%d" % i for i in range(19, 26)))
    except (OSError, ValueError, KeyError) as ex:
        res["n_scalar_rows"], res["all_finite"], res["scalars_err"] = 0, False, str(ex)
    try:
        res["joined_rows"] = BJ.join_one(dg, os.path.join(a.out, "smoke", "joined", lab, "N%04d" % int(s["rung"]),
                                                          "plain"))
        res["join_ok"] = res["joined_rows"] == res["n_scalar_rows"]
    except (ValueError, OSError, KeyError) as ex:
        res["join_ok"], res["join_err"] = False, str(ex)
    res["guard_tripped"] = os.path.isfile(os.path.join(dg, "bn_guard.json"))
    ok = (rc == 0 and res["identity_rc"] == 0 and res["n_scalar_rows"] > 0 and res["all_finite"] and res["join_ok"]
          and not res["guard_tripped"])
    res["ok"] = bool(ok)
    wjson(os.path.join(a.out, "checks", "smoke.json"), res)
    say("smoke: pool rc %d, identity rc %d, %d scalar rows, finite %s, join %s -> %s" % (
        rc, res["identity_rc"], res["n_scalar_rows"], res["all_finite"], res.get("join_ok"), "OK" if ok else "FAIL"))
    return 0 if ok else 5


def runs(a, cfg):
    set_caps(cfg)
    T = runs_tasks(a.out, cfg)
    rc = pool(a.out, T, "kh0101 census, %d rungs" % len(T), int(K(cfg)["runs_nproc"]))
    return 0 if rc == 0 else 4


# ------------------------------------------------------------------------------------------------ tables
def join_case(out, cfg, dst_root):
    """this case's completed, unaborted runs joined into dst_root; (n_rows, joined, refused, aborted)"""
    lab, flow, _k = case_of(cfg)
    n, ok, bad, ab = 0, [], [], []
    for r in BN.rungs_of(cfg, flow):
        d = run_dir(out, lab, r)
        if os.path.isfile(os.path.join(d, "bn_guard.json")):
            ab.append(dict(rung=r, guard=json.load(open(os.path.join(d, "bn_guard.json")))))
            continue
        if not os.path.isfile(os.path.join(d, "summary.json")):
            bad.append(dict(rung=r, why="no summary.json (run not completed)"))
            continue
        try:
            n += BJ.join_one(d, os.path.join(dst_root, lab, "N%04d" % r, "plain"))
            ok.append(r)
        except (ValueError, OSError, KeyError) as ex:
            bad.append(dict(rung=r, why="join refused: %s" % ex))
    return n, ok, bad, ab


def strip_case(rows, lab):
    return [r for r in rows if r.get("case") != lab]


def cross_check(new_dir, rep_dir, lab):
    """the other cases' rows of the new tables == the reproduction's rows (all four csv files; the case's own rows --
    'not built' in the reproduction, filled in the new tables -- are set aside on both sides and counted)"""
    out = {}
    for f in CMP_FILES:
        A, B = read_rows(os.path.join(new_dir, f)), read_rows(os.path.join(rep_dir, f))
        a2, b2 = strip_case(A, lab), strip_case(B, lab)
        cols_same = (list(A[0].keys()) if A else None) == (list(B[0].keys()) if B else None)
        out[f] = dict(rows_new=len(A), rows_repro=len(B), rows_other=len(a2), rows_case_new=len(A) - len(a2),
                      rows_case_repro=len(B) - len(b2), cols_same=cols_same,
                      identical_other=(a2 == b2) and cols_same and len(a2) > 0)
    return out


def tables(a, cfg, base):
    lab = case_of(cfg)[0]
    J = os.path.join(a.out, "joined", "HERM")
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), joined_root=J)
    rc_j = BJ.main(["--src", os.path.join(a.census3, "solver", "HERM"), "--dst", J])
    res["census3_join_rc"] = rc_j
    n, ok, bad, ab = join_case(a.out, cfg, J)
    res.update(case_rows_joined=n, case_rungs_joined=ok, case_refused=bad, case_guard_aborts=ab)
    rep = os.path.join(a.out, "census_v2_repro")
    BN.main(["tables", "--config", base["_path"], "--out", rep, "--solver-root", J])
    want = K(cfg)["v2_expected_sha256"]
    got = {f: BN.sha(os.path.join(rep, "census", f)) for f in CMP_FILES}
    res["v2_repro"] = dict(got=got, want=want, ok=got == want)
    BN.main(["tables", "--config", cfg["_path"], "--out", a.out, "--solver-root", J])
    C = os.path.join(a.out, "census")
    res["cross_check"] = cross_check(C, os.path.join(rep, "census"), lab)
    rows = [r for r in read_rows(os.path.join(C, "census.csv")) if r["case"] == lab]
    res["case_rows"] = [dict(rung=r["rung"], status=r["status"], steps=r["steps"]) for r in rows]
    if ab:
        with open(os.path.join(C, "guard_aborts.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(("case", "rung", "k", "step", "solve", "nonfinite_scalars", "u_finite", "last_clean_state"))
            for x in ab:
                g = x["guard"]
                t = g.get("tripped") or {}
                w.writerow((lab, x["rung"], t.get("k"), t.get("step"), t.get("solve"), ";".join(t.get("nonfinite_scalars")
                                                                                                or []), t.get("u_finite"),
                            (g.get("last_clean_state") or {}).get("path")))
    good = (rc_j == 0 and res["v2_repro"]["ok"] and all(v["identical_other"] for v in res["cross_check"].values())
            and len(rows) == len(BN.rungs_of(cfg, "KH")))
    res["ok"] = bool(good)
    res["all_rungs_ok"] = all(r["status"] == "ok" for r in rows)
    wjson(os.path.join(C, "kh0101_checks.json"), res)
    say("tables: census_3 join rc %d; case rungs joined %d, refused %d, guard aborts %d; v2 reproduction %s; other "
        "cases identical %s; %s rows of %s ok -> %s" % (
            rc_j, len(ok), len(bad), len(ab), res["v2_repro"]["ok"],
            all(v["identical_other"] for v in res["cross_check"].values()),
            sum(r["status"] == "ok" for r in rows), lab, "OK" if good else "CHECK FAILED"))
    return 0 if good else 6


# ------------------------------------------------------------------------------------------------ dry
def dry(a, cfg, base):
    import cs9
    ok, rec = check_config(cfg, base)
    say("config: diff %s (allowed %s), base sha ok %s, only the flag in build_optional %s, C1 %s -> %s" % (
        rec["diff"], rec["allowed"], rec["base_sha_ok"], rec["build_optional_only_flag"], rec["C1"]["ok"],
        "OK" if ok else "REFUSED"))
    card = float(os.environ.get("CS_CARD_MIB", "46068"))
    set_caps(cfg)
    import cs
    plan = []
    for ph, T, npr in (("build", build_tasks(a.out, cfg), int(K(cfg)["build_nproc"])),
                       ("smoke", smoke_tasks(a.out, cfg), int(K(cfg)["smoke"]["nproc"])),
                       ("runs", runs_tasks(a.out, cfg), int(K(cfg)["runs_nproc"]))):
        for kind in sorted(set(t.kind for t in T)):
            pk, need, lim = cs9.packing_ok(npr if npr > 1 else 1, cs.mf(kind), card)
            say("%s: packing %d x cap %s (%s) on %.0f MiB -> %.0f MiB (limit %.0f): %s" % (
                ph, npr, cs.mf(kind), kind, card, need, lim, "OK" if pk else "REFUSED"))
            plan.append(dict(phase=ph, kind=kind, nproc=npr, cap=cs.mf(kind), need_mib=need, limit_mib=lim, ok=pk))
            ok = ok and pk
        for t in T:
            say("  %s [%s, deps %s] %s | env %s" % (t.id, t.kind, t.deps, " ".join(os.path.basename(x) if i < 3 else x
                                                                                for i, x in enumerate(t.cmd)),
                                                 sorted(t.env)))
    wjson(os.path.join(a.out, "dry_plan.json"), dict(config=rec, packing=plan, ok=bool(ok)))
    return 0 if ok else 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stage", "build", "smoke", "runs", "tables", "dry"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-config", default=None, help="the census config (default: bn_config.json beside this file)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--census3", default=None)
    a = ap.parse_args(argv)
    cfg = BN.load_cfg(a.config)
    base = BN.load_cfg(a.base_config or os.path.join(CODE, "bn_config.json"))
    os.makedirs(a.out, exist_ok=True)
    if a.cmd in ("stage", "tables") and not a.census3:
        raise SystemExit("--census3 is required for %s" % a.cmd)
    if a.cmd == "stage":
        return stage(a, cfg, base)
    if a.cmd == "tables":
        return tables(a, cfg, base)
    if a.cmd == "dry":
        return dry(a, cfg, base)
    ok, rec = check_config(cfg, base)
    if not ok:
        say("REFUSED: config check %s" % rec)
        return 2
    return dict(build=build, smoke=smoke, runs=runs)[a.cmd](a, cfg)


if __name__ == "__main__":
    sys.exit(main())
