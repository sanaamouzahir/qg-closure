"""test_rec2d.py -- tiny laptop tests of the 2-D record path (rec2d.py / rec2d_config.py) against the real modules.
No jax, no GPU, nothing launched: the GPU children (v2_stageb gen, t2_prep case), v2_stageb index, j4_prep8, rec2d.slurm
and the `find` of the read-only check are NOT run here; their command lines and environments are checked (e).
  a  config   rec2d_config.json == text(build_config()) bytes; only the overlay keys differ from lk_config.json; the
              scheme keys equal bn_config_v2.json; every number casts with float(); labels == lk_chain.label(256, chi)
  b  census   on the laptop copies (env REC2D_TEST_SRC = .../src/<case>/N<NNNN>/plain; skipped if absent): 15 runs
              joined, rows of LKHc2em5_256 N 1280 / N 1810, eligible counts == FROM_LANE_2D_009_e.csv, sources unchanged
  c  picks    the smoke picks == the expected 12, all k = 2, one first pick per step, csv columns = bn_select's
  d  size     5,316,339,216 B; v2_budget cap = base + 8e9; a lower cap: rc 7, no data folder, no budget
  e  children [PY, -B, lk_chain.py, entry, ...]; the 2-D environment of SWEEP; LK_IDENTITY_DIR under RUN
  f  guard    RUN under SWEEP / night / v2_trainer / pool refused; RUN/done refused; W() outside RUN raises
  g  gates + reports on synthetic (5, 4, 8, 5) arrays (uniform in z, rho w = 0)
  h  git status of the worktree shows only the new folder (skipped outside a git worktree)
    python -B test_rec2d.py"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rec2d as X  # noqa: E402
import rec2d_config as RC  # noqa: E402

LJ, LKC, C, SB, BS, VB, BN = X.LJ, X.LKC, X.C, X.SB, X.BS, X.VB, X.BN
import t2_prep as TP  # noqa: E402  (numpy only at import)

RES = {}
TMP = []
ELIGIBLE = {("LKHc2em5_256", 1280, "M"): 5, ("LKHc2em5_256", 1280, "L"): 29, ("LKHc2em5_256", 1280, "E"): 34,
            ("LKHc2em5_256", 1810, "E"): 524, ("LKHc1em2_256", 1810, "E"): 1056, ("LKHc4em2_256", 1810, "E"): 173}
PICKS = {"1280|M": [9, 22, 36], "1280|L": [5, 6, 7], "1280|E": [18, 40, 54], "1810|E": [11, 15, 125]}
BYTES_12 = 5316339216


def check(name, ok, **info):
    RES[name] = bool(ok)
    print("  %-22s %s  %s" % (name, "ok  " if ok else "FAIL", info if not ok else ""), flush=True)


def tmp():
    d = tempfile.mkdtemp(prefix="rec2d_test_")
    TMP.append(d)
    return d


def rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, path + "/%d" % i)
    else:
        yield path, o


# ------------------------------------------------------------------------------------------------ a
def test_config():
    c = RC.build_config()
    t = RC.text(c)
    raw = open(RC.CONFIG, "rb").read()
    check("a_bytes", raw == t.encode("utf-8") and b"\r" not in raw)
    f, b = json.loads(raw.decode()), json.load(open(LJ.CONFIG))
    bt = open(LJ.CONFIG, newline="").read()
    check("a_writer", RC.text(b) == bt)                  # the per-key writer reproduces lk_config.json byte for byte
    tops = {k.split(".")[0] for k in RC.OVERLAY}
    same = [k for k in b if k not in tops]
    check("a_other_keys", list(f) == list(b) + ["rec2d"] and all(f[k] == b[k] for k in same)
          and all(LJ.config_text({k: b[k]})[2:-2] in t for k in same), n=len(same))
    part = all(f[top][k] == b[top][k] for top, drop in (("a_prime", ("case_roots",)), ("selection", ("ladder", "case")),
                                                         ("pass_criteria_test", ("cases",)))
               for k in b[top] if k not in drop) and all(set(f[x]) == set(b[x]) for x in ("a_prime", "selection",
                                                                                         "pass_criteria_test"))
    check("a_partial_keys", part)
    v2 = json.load(open(os.path.join(X.BNV, "bn_config_v2.json")))
    sch = [f[k] == v2[k] for k in ("twin", "use_nn1", "floor_over_nu", "pass_cap", "gate", "classes_alt17", "stage_d")
           if k in v2] + [f["a_prime"][k] == v2["a_prime"][k] for k in ("flagset", "arm", "lock_code_sha256")
                          if k in v2.get("a_prime", {})]
    check("a_scheme_keys", len(sch) == 10 and all(sch), n=len(sch))
    nums = [(p, v) for p, v in leaves(f) if isinstance(v, (int, float)) and not isinstance(v, bool)]
    ok = all(isinstance(float(v), float) for _p, v in nums) and all(isinstance(x, float) for x in f["split"]["FIT"]["LKH"])
    bare = [ln for k in RC.MANTISSA_KEYS for ln in RC._chunk(k, f[k]).split("\n") if RC._NUM.match(ln)]
    check("a_floats", ok and not bare and "    2.0e-05," in t and isinstance(f["rec2d"]["size_cap_bytes"], float),
          n=len(nums), bare=bare)
    lab = f["case_labels"]["LKH"]
    check("a_labels", lab == {repr(float(x)): LKC.label(256, x) for x in RC.CHIS} and len(lab) == 3
          and [x[0] for x in BN.cases_of(f)] == ["LKHc2em5_256", "LKHc1em2_256", "LKHc4em2_256"]
          and all(x[3] == "FIT" and x[4] for x in BN.cases_of(f)), lab=lab)
    e = LJ.case_env(RC.SWEEP, "x")
    roots = f["a_prime"]["case_roots"]
    check("a_case_roots", sorted(roots) == sorted(lab.values()) and all(
        r == dict(path="lk", **{k: e[k].replace(os.sep, "/") for k in ("LTJ_CASE_ROOT", "G10P_SRC_OUT", "G10P_SRC_WORK")})
        for r in roots.values()))
    check("a_no_backslash_paths", not any(isinstance(v, str) and "\\" in v and v.startswith("/")
                                          for _p, v in leaves(f)))   # review fix: Linux paths only
    check("a_overlay_values", f["ladders"] == {"LKH": [160, 320, 640, 1280, 1810]} and f["eval_extra_rungs"] == {"LKH": []}
          and f["selection"]["ladder"] == [160, 320, 640, 1280, 1810] and f["selection"]["case"] == ""
          and f["pass_criteria_test"]["cases"] == [] and f["split"]["SELECT"] == {"LKH": []}
          and f["split"]["TEST"] == {"LKH": []} and f["split"]["select_tail_frac"] == b["split"]["select_tail_frac"]
          and f["rec2d"]["size_cap_bytes"] == 8.0e9 and f["rec2d"]["al1_sha256"] == RC.AL1_SHA256
          and f["rec2d"]["sweep_root"] == RC.SWEEP)


# ------------------------------------------------------------------------------------------------ b, c, d
def test_census_select_size(cfg):
    src = os.environ.get("REC2D_TEST_SRC")
    if not src or not os.path.isdir(src):
        print("  b / c / d SKIPPED: REC2D_TEST_SRC not set or absent", flush=True)
        return
    files = [os.path.join(src, lab, "N%04d" % n, "plain", f) for lab, n in X.census_runs(cfg)
             for f in cfg["rec2d"]["census_files"]]
    before = [LJ.sha(p) for p in files]
    run = tmp()
    rc, rec = X.census(run, cfg, src)
    check("b_census_rc", rc == 0 and rec.get("runs") == 15, rc=rc, why=rec.get("why"))
    j = rec.get("joined_rows", {})
    check("b_joined_rows", j.get("LKHc2em5_256|1280") == 3156 and j.get("LKHc2em5_256|1810") == 3640 and len(j) == 15,
          got={k: j.get(k) for k in ("LKHc2em5_256|1280", "LKHc2em5_256|1810")})
    check("b_sources_unchanged", [LJ.sha(p) for p in files] == before and len(files) == 45 and all(
        r["sha256_before"] == r["sha256_after"] == r["sha256_copy"] for r in rec.get("files", [])))
    rows = SB.read_csv(X.R(run)["census"])
    _dc, firsts = X.candidates(cfg, rows)
    cnt = X.eligible_counts(firsts)
    check("b_eligible", cnt == ELIGIBLE, got={"%s|%d|%s" % k: v for k, v in sorted(cnt.items())})
    # ---- c
    rc, rec = X.select(run, cfg)
    sel = X.R(run)["sel"]
    st, ps = rcsv(os.path.join(sel, "selected_steps.csv")), rcsv(os.path.join(sel, "selected_passes_netoff.csv"))
    check("c_picks", rc == 0 and rec["picks"] == PICKS and rec["same_as_expected"], rc=rc, picks=rec.get("picks"))
    check("c_k2_first", len(st) == 12 and len(ps) == 12 and all(p["k"] == "2" and p["pick"] == "first"
                                                                and p["source"] == "net-off" for p in ps)
          and len({(p["case"], p["rung"], p["n"]) for p in ps}) == 12
          and all(float(p["d_over_floor"]) >= 2.0 for p in ps) and {s["case"] for s in st} == {"LKHc2em5_256"}
          and all(s["split"] == "FIT" and s["flow"] == "LKH" for s in st))
    check("c_columns", tuple(st[0].keys()) == BS.SEL_COLS and tuple(ps[0].keys()) == BS.PASS_COLS
          and json.load(open(os.path.join(sel, "cfg_v2_stageb.json")))["classes"]["eligible"] == ["M", "S", "L", "E"]
          and [t[:2] for t in SB.tasks(sel)] == [("LKHc2em5_256", 1810), ("LKHc2em5_256", 1280)]
          and [t[2] for t in SB.tasks(sel)] == [126, 55])
    bad = json.loads(json.dumps(cfg))
    bad["rec2d"]["smoke"]["expected"][0][2] = [9, 22, 37]
    run2 = tmp()
    os.makedirs(os.path.join(run2, "census"))
    shutil.copyfile(X.R(run)["census"], X.R(run2)["census"])
    check("c_differ_stops", X.select(run2, bad)[0] == X.RC_PICKS)
    bad["rec2d"]["smoke"]["max_steps"] = 11
    run3 = tmp()
    os.makedirs(os.path.join(run3, "census"))
    shutil.copyfile(X.R(run)["census"], X.R(run3)["census"])
    check("c_over_12_refused", X.select(run3, bad)[0] == X.RC_REFUSED and not os.path.exists(X.R(run3)["sel"]))
    # ---- d
    rc, rec = X.size(run, cfg)
    b = json.load(open(os.path.join(run, VB.BUDGET_FILE)))
    check("d_bytes", rc == 0 and rec["bytes"] == BYTES_12 == 12 * 443028268 and rec["steps"] == rec["records"] == 12,
          bytes=rec.get("bytes"))
    check("d_budget", b["cap_bytes"] == b["base_bytes"] + int(8e9) and b["base_bytes"] == 0 and b["margin_gb"] == 0.0
          and VB.check(run, 1)[0] and not VB.check(run, int(8e9) + 1)[0] and not os.path.exists(X.R(run)["data"]))
    low = json.loads(json.dumps(cfg))
    low["rec2d"]["size_cap_bytes"] = float(BYTES_12 - 1)
    shutil.copytree(sel, X.R(run2)["sel"], dirs_exist_ok=True)
    rc, rec = X.size(run2, low)
    check("d_refusal", rc == X.RC_SIZE == 7 and not os.path.exists(X.R(run2)["data"])
          and not os.path.exists(os.path.join(run2, VB.BUDGET_FILE)) and rec["ok"] is False, rc=rc)
    # ---- e (needs the selection)
    test_children(run, cfg)


# ------------------------------------------------------------------------------------------------ e
def test_children(run, cfg):
    os.environ["LTJ_CASE_ROOT"] = "/stale"               # a parent value lk_job.clean_parent_env must drop
    T = X.gen_tasks(run, RC.SWEEP, RC.CONFIG)
    chain = os.path.join(X.LK, "lk_chain.py")
    head = [X.PY, "-B", chain, "entry"]
    P = X.R(run)
    want = lambda c, n: head + [os.path.join(X.V2, "v2_stageb.py"), "gen", "--config", RC.CONFIG, "--sel", P["sel"],  # noqa: E731
                                "--case", c, "--rung", str(n), "--data", P["data"], "--out",
                                os.path.join(P["data"], "twin"), "--census", P["census"]]
    check("e_gen_cmds", [t[:3] for t in T] == [("rec2d_gen_LKHc2em5_256_N1810", "LKHc2em5_256", 1810),
                                               ("rec2d_gen_LKHc2em5_256_N1280", "LKHc2em5_256", 1280)]
          and all(t[3] == want(t[1], t[2]) for t in T) and os.path.isfile(chain))
    sw = LJ.P(RC.SWEEP)

    def env_ok(e, tid):
        return (e["LTJ_CASE_ROOT"] == sw["cases"] and e["G10P_SRC_OUT"] == sw["ref_out"]
                and e["G10P_SRC_WORK"] == sw["ref_work"] and e["IL_REC_OFF"] == "1" and e["LK_TASK"] == tid
                and X.under(e["LK_IDENTITY_DIR"], run) and not X.under(e["LK_IDENTITY_DIR"], RC.SWEEP)
                and e["LK_IDENTITY_DIR"] != sw["identity"] and "HL_PRICE_TABLE" not in e and "G10P_PRICE_ROOT" not in e
                and e["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false" and e["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.4"
                and e["JAX_ENABLE_X64"] == "1")
    check("e_gen_env", all(env_ok(t[4], t[0]) for t in T))
    plan, cmd, env = X.prep_cmds(run, RC.SWEEP, RC.CONFIG, "LKHc2em5_256", cfg["rec2d"]["size_cap_bytes"])
    check("e_prep_cmds", plan == [X.PY, "-B", os.path.join(X.J4, "j4_prep8.py"), "--data", P["data"], "--sel",
                                  os.path.join(P["sel"], "selected_passes_netoff.csv"), "--run", P["prep"], "--case",
                                  "LKHc2em5_256", "--which", "first", "--max-gb", "8", "--other-bytes", "0"]
          and cmd == head + [os.path.join(X.T2, "t2_prep.py"), "case", "--config", RC.CONFIG, "--data", P["data"],
                             "--run", P["prep"], "--case", "LKHc2em5_256"]
          and env_ok(env, "rec2d_prep_LKHc2em5_256") and "--test1" not in plan + cmd)


# ------------------------------------------------------------------------------------------------ f
def test_guard(cfg):
    import argparse
    ns = lambda run: argparse.Namespace(run=os.path.abspath(run), sweep=RC.SWEEP, al1=RC.AL1)   # noqa: E731
    bad = [RC.SWEEP + "/rec2d_1", RC.SWEEP, RC.NIGHT + "/x/y", RC.V2TR + "/armA/rec2d", "/orcd/pool/001/x",
           os.path.dirname(RC.SWEEP)]
    check("f_refused", all(X.guard(ns(r), cfg)[0] == X.RC_REFUSED for r in bad))
    run = tmp()
    ok = "/orcd/scratch/orcd/010/sanaamz/lecoanet_kh2d/rec2d_smoke_1"
    check("f_allowed", X.guard(ns(ok), cfg)[0] == 0 and X.guard(ns(run), cfg)[0] == 0
          and X.main(["guard", "--run", RC.SWEEP + "/r"]) == X.RC_REFUSED)
    a = ns(run)
    a.sweep = "/somewhere/else"
    check("f_sweep_is_configs", X.guard(a, cfg)[0] == X.RC_REFUSED)
    os.makedirs(os.path.join(run, "done"))
    check("f_done_exists", X.guard(ns(run), cfg)[0] == X.RC_REFUSED and X.run_all(ns(run), cfg) == X.RC_REFUSED)
    run5 = os.path.join(tmp(), "new_run")                # `all` with no stored sweep on this machine: census refuses
    rc = X.run_all(ns(run5), cfg)                        # (rc 2), the steps after it are not run, reports + readonly are
    dn = sorted(os.listdir(os.path.join(run5, "done")))
    check("f_all_plumbing", rc == X.RC_REFUSED and dn == ["census.json", "guard.json", "rc.txt", "readonly.json",
                                                          "reports.json"]
          and open(os.path.join(run5, "done", "rc.txt")).read().split()[0] == "2"
          and os.path.isfile(X.R(run5)["marker"]) and json.load(open(os.path.join(run5, "done", "guard.json")))["ok"]
          and json.load(open(os.path.join(run5, "done", "census.json")))["rc"] == 2
          and not os.path.exists(X.R(run5)["data"]), rc=rc, done=dn)
    raised = 0
    for p in (os.path.join(os.path.dirname(run), "other.json"), RC.SWEEP + "/identity", run, os.path.join(run, "..", "x")):
        try:
            X.W(run, p)
        except RuntimeError:
            raised += 1
    try:
        X.wjson(run, os.path.join(tempfile.gettempdir(), "rec2d_must_not_exist.json"), {})
    except RuntimeError:
        raised += 1
    check("f_write_helper", raised == 5 and X.W(run, os.path.join(run, "report", "a.csv"))
          and not os.path.exists(os.path.join(tempfile.gettempdir(), "rec2d_must_not_exist.json")))


# ------------------------------------------------------------------------------------------------ g
SHAPE = (5, 4, 8, 5)
CASE = "LKHc2em5_256"


def synth(run, perturb=None):
    """two records (step 6 -> fit, step 5 -> held) in v2_stageb's / t2_prep's layout; uniform in z, rho w = 0"""
    rng = np.random.default_rng(7)
    P = X.R(run)
    data, prep = P["data"], P["prep"]
    for d in (os.path.join(data, "steps"), os.path.join(data, "recs"), os.path.join(data, "gen_stat"),
              os.path.join(prep, "prep")):
        os.makedirs(d)

    def fld(scale=1.0):
        a = scale * rng.standard_normal(SHAPE[:3] + (1,)) * np.ones(SHAPE)
        a[3] = 0.0
        return a
    w = np.array([1.0, 0.5, 0.5, 0.5, 0.2])
    idx, prows, arr = [], [], {}
    for n in (6, 5):
        sf, rf = "steps/%s_N1280_s%05d.npz" % (CASE, n), "recs/%s_N1280_s%05d_k02.npz" % (CASE, n)
        S = {"S_" + k: fld() for k in SB.R_HIST}
        u, d, us = fld(), fld(1e-3), None
        us = u + d + fld(1e-4)
        np.savez(os.path.join(data, sf), **S, S_t=np.float64(2.0), h=np.float64(1e-3), dt=np.float64(1e-3), u0=fld(),
                 nu=np.float64(1.5), e_ref=np.float64(np.nan), w=w, ustar=us)
        np.savez(os.path.join(data, rf), u=u, d_dep=d * 1.01, d_tight=d, d_prev=fld(1e-3), D_prev=fld(1e-3))
        idx.append(dict(rid="%s|1280|%d|2|netoff|0" % (CASE, n), case=CASE, kappa0=2e-5, flow="LKH", rung=1280, n=n, k=2,
                        level="full", source="net-off", round=0, split="FIT", twin_class="E", q_phi=0.8,
                        d_over_floor=12.3456701, census_d_over_floor=12.3457, step_file=sf, rec_file=rf, ch19=0, ch20=0,
                        ch21=0, ch22=0, ch23=2, ch25=0, c7_rel=0.0, ustar_residual_over_nu=1e-13, sha256="h%d" % n))
        arr[idx[-1]["rid"]] = (us, u, d, w)
    SB.write_csv(os.path.join(data, "record_index.csv"), idx, SB.INDEX_COLS)
    with open(os.path.join(data, "gen_stat", "%s_N1280.json" % CASE), "w") as fh:
        json.dump(dict(case=CASE, rung=1280, identity_bad=[], target_fail_frac=0.0), fh)
    plan, cnt = C.plan_rows(SB.read_csv(os.path.join(data, "record_index.csv")))      # j4_prep8's row builder
    C.write_csv(os.path.join(prep, "index.csv"), plan)
    mm = {sp: (np.lib.format.open_memmap(os.path.join(prep, "x19_%s.npy" % sp), mode="w+", dtype=np.float32,
                                         shape=(cnt[sp], 19) + SHAPE[1:]),
               np.lib.format.open_memmap(os.path.join(prep, "t_%s.npy" % sp), mode="w+", dtype=np.float64,
                                         shape=(cnt[sp], 5) + SHAPE[1:])) for sp in ("fit", "held")}
    for r in plan:
        us, u, d, w = arr[r["rid"]]
        e = us - u - d
        sd = np.max(np.abs(d), axis=(1, 2, 3))
        safe = np.where(sd > 0, sd, 1.0)[:, None, None, None]            # rho w: 0 / 0 kept 0 here (see the report)
        x19 = np.zeros((19,) + SHAPE[1:], np.float32)
        x19[0:5] = d / safe
        x19[5:15] = rng.standard_normal((10,) + SHAPE[1:])
        mm[r["split"]][0][r["row"]] = x19
        mm[r["split"]][1][r["row"]] = e / safe
        o = dict(rid=r["rid"], case=CASE, N=r["N"], step=r["step"], k=2, split=r["split"], row=r["row"], q_k=r["q_k"],
                 band=r["band"], nd=C.nrm(d, w), ne=C.nrm(e, w), qhat=C.nrm(e, w) / C.nrm(e + d, w), ncell=160.0, qg=0.8,
                 q_in=0.8, r_zm_floor=0.0, dev_ch19_21=0.0, w_rel=0.0)
        if perturb == "ne" and r["split"] == "fit":
            o["ne"] *= 1.0 + 1e-6
        for nm, v in (("sd", sd), ("w", w), ("ss", np.zeros(5)), ("c4", np.zeros(4)), ("e3", np.zeros(3))):
            for i, x in enumerate(v):
                o["%s%d" % (nm, i)] = float(x)
        prows.append(o)
    for a, b in mm.values():
        a.flush()
        b.flush()
    del mm
    C.write_csv(os.path.join(prep, "prep", "%s.csv" % CASE), prows, TP.PREP_COLS)
    return idx


def test_gates_reports(cfg):
    run = tmp()
    idx = synth(run)
    P = X.R(run)
    rc, rec = X.gates(run, cfg)
    g = rcsv(os.path.join(P["report"], "gates.csv"))
    check("g_gates_pass", rc == 0 and rec["ok"] and len(g) == 2 and all(
        float(r["ne_arrays_rel"]) <= 1e-8 and float(r["ne_memmap_rel"]) <= 1e-8 and r["ok"] == "True" for r in g),
        rec=rec)
    s, z = (np.load(os.path.join(P["data"], idx[0][k])) for k in ("step_file", "rec_file"))
    e = s["ustar"] - z["u"] - z["d_tight"]
    hand = float(np.sqrt(np.sum(s["w"] ** 2 * np.sum(e.reshape(5, -1) ** 2, axis=1))))
    check("g_ne_value", abs(float(g[0]["ne_arrays"]) / hand - 1.0) < 1e-13 and abs(float(g[0]["ne_csv"]) / hand - 1) < 1e-9)
    run2 = tmp()
    synth(run2, perturb="ne")
    rc2, rec2 = X.gates(run2, cfg)
    check("g_ne_perturbed_fails", rc2 == X.RC_GATE and rec2["ne_failed"] == [idx[0]["rid"]] and not rec2["nonfinite"])
    mt = np.load(os.path.join(X.R(run2)["prep"], "t_held.npy"), mmap_mode="r+")
    mt[0, 3] = np.nan                                    # what an unguarded 0 / 0 on rho w would store
    mt.flush()
    del mt
    rc3, rec3 = X.gates(run2, cfg)
    check("g_nonfinite", rc3 == X.RC_GATE and rec3["nonfinite"] == [idx[1]["rid"]]
          and "memmap:t" in rcsv(os.path.join(X.R(run2)["report"], "gates.csv"))[1]["nonfinite"])
    st = json.load(open(os.path.join(P["data"], "gen_stat", "%s_N1280.json" % CASE)))
    st["identity_bad"] = [dict(n=6, k=2, got=1.0, census=2.0)]
    run4 = tmp()
    synth(run4)
    with open(os.path.join(X.R(run4)["data"], "gen_stat", "%s_N1280.json" % CASE), "w") as fh:
        json.dump(st, fh)
    check("g_identity", X.gates(run4, cfg)[1]["identity_failed"] == [r["rid"] for r in idx]
          and X.gate_identity(dict(d_over_floor="12.3456701", census_d_over_floor="12.3457"))["identity_ok"]
          and not X.gate_identity(dict(d_over_floor="12.3459", census_d_over_floor="12.3457"))["identity_ok"]
          and not X.gate_identity(dict(d_over_floor="", census_d_over_floor="12.3457"))["identity_ok"])
    # ---- reports
    zr = X.z_uniformity(run)
    zc = rcsv(os.path.join(P["report"], "z_uniformity.csv"))
    names = {r["array"] for r in zc}
    check("g_z_uniform", names == {"S_" + k for k in SB.R_HIST} | {"u0", "ustar", "u", "d_dep", "d_tight", "d_prev",
                                                                  "D_prev"}
          and len(zc) == 2 * 14 * 5 and all(r["rhow_bitwise_zero"] == "True" for r in zc)
          and all((r["value"] == "zero field") == (r["field"] == "3") for r in zc)
          and all(float(r["value"]) == 0.0 for r in zc if r["field"] != "3")
          and all(a["max_value"] == 0.0 and a["rhow_bitwise_zero_all"] and a["files"] == 2 for a in zr["arrays"]))
    a = np.array(z["u"])
    m, old = float(np.max(np.abs(a[1]))), float(a[1, 2, 3, 4])
    a[1, 2, 3, 4] += 0.5 * m
    a[3, 0, 0, 2] = 1e-300
    pr = X.z_rows("x", "u", a)
    check("g_z_perturbed", abs(pr[1]["value"] / (0.5 * m / max(m, abs(old + 0.5 * m))) - 1.0) < 1e-14
          and pr[0]["value"] == 0.0 and pr[3]["value"] == 1.0 and not pr[0]["rhow_bitwise_zero"])
    sn = dict(np.load(os.path.join(P["data"], idx[0]["step_file"])))
    check("g_e_ref_nan_allowed", np.isnan(sn["e_ref"]) and X.nonfinite(np.load(os.path.join(P["data"],
                                                                                      idx[0]["step_file"])), "s") == [])
    wd = os.path.join(tmp(), "W")
    os.makedirs(wd)
    cp = os.path.join(wd, "X.npz")
    Wm = np.arange(25, dtype=np.float64).reshape(1, 5, 5) / 50.0
    sig = np.array([[1.0, 2.0, 0.5, 1.0, 3.0]])
    np.savez(cp, W=Wm, sigma=sig, offs=np.array([[-1, 0]], np.int64), a_in="max", s_out="max")
    r0 = X.r_al1(run, cp, "0" * 64)
    check("g_r_sha_skips", r0["skipped"] and not os.path.exists(os.path.join(P["report"], "r_AL1.csv"))
          and json.load(open(os.path.join(P["report"], "r_AL1.json")))["skipped"]
          and X.r_al1(run, cp + ".absent", "0" * 64)["skipped"])
    r1 = X.r_al1(run, cp, LJ.sha(cp))
    rr = {r["rid"]: r for r in rcsv(os.path.join(P["report"], "r_AL1.csv"))}
    ok = not r1["skipped"] and len(rr) == 2
    for p, S, sp, row, pl in X.prep_records(run):
        x = np.load(os.path.join(P["prep"], "x19_%s.npy" % sp))[row].astype(np.float64)
        t = np.load(os.path.join(P["prep"], "t_%s.npy" % sp))[row]
        w = np.load(os.path.join(P["data"], pl["step_file"]))["w"]
        num = den = 0.0
        for f in range(5):
            e_f = t[f] * S["sd"][f]
            c_f = S["sd"][f] * sum(Wm[0, f, g] * sig[0, f] * x[g] for g in range(5))
            num += w[f] ** 2 * np.sum((e_f - c_f) ** 2)
            den += w[f] ** 2 * np.sum(e_f ** 2)
        got = rr[p["rid"]]
        ok = ok and abs(float(got["r_AL1"]) / np.sqrt(num / den) - 1.0) < 1e-12 and got["class"] == "E" \
            and got["k"] == "2" and got["N"] == "1280" and got["n"] == p["step"] and float(got["q_k"]) == 0.8 \
            and got["band"] == "0.8-0.95"
    check("g_r_hand", ok and tuple(next(iter(rr.values())).keys()) == X.R_COLS)
    rc5, rec5 = X.reports(tmp(), cfg, cp)                # nothing there: the reasons are written, never a stop
    check("g_reports_never_stop", rc5 == 0 and bool("failed" in rec5["r_AL1"] or rec5["r_AL1"].get("skipped")))


# ------------------------------------------------------------------------------------------------ h
def test_git():
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=HERE, capture_output=True, text=True)
    if top.returncode:
        print("  h SKIPPED: not a git worktree", flush=True)
        return
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=top.stdout.strip(),
                        capture_output=True, text=True).stdout.splitlines()
    new = os.path.relpath(HERE, top.stdout.strip()).replace(os.sep, "/") + "/"
    other = [ln for ln in st if not (ln.startswith("?? ") and ln[3:].strip('"').startswith(new))]
    check("h_git_only_new_folder", bool(st) and not other, other=other[:5], files=[ln[3:].split("/")[-1] for ln in st])


def main():
    cfg = RC.load_cfg()
    try:
        test_config()
        test_census_select_size(cfg)
        test_guard(cfg)
        test_gates_reports(cfg)
    finally:
        for d in TMP:
            shutil.rmtree(d, ignore_errors=True)
    test_git()
    bad = [k for k, v in RES.items() if not v]
    print("test_rec2d: %d/%d ok; failed %s" % (len(RES) - len(bad), len(RES), bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
