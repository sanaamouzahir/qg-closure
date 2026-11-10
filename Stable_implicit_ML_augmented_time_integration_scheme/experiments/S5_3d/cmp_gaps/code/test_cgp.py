"""test_cgp.py -- small laptop / ORCD-CPU tests of cgp.py (no jax, no simulation): patches, check_arm on the real rhem3
presets, both task graphs, the stage filter and an idempotent stage on a tiny fake run_ltj2 tree."""
import argparse
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cgp as CG  # noqa: E402

R = []


def ok(name, cond):
    R.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name), flush=True)


def ns(part, d):
    return argparse.Namespace(part=part, py="PY", out=d + "/out", work=d + "/work", code_root=d + "/tree",
                              price_root=d + "/prices", src_prices=d + "/srcprices", src_out=d + "/src_out",
                              src_work=d + "/src_work", stock_work=None, case_root=d + "/cases", write=d + "/cfg.json",
                              budget=0.92, margin_mib=2048, max_procs=8)


def offenders(cfg, roots):
    """/orcd or /home paths in a config that do not start with one of the given input / tree roots"""
    import re
    blob = json.dumps(cfg)
    for root in roots:
        blob = blob.replace(json.dumps(root)[1:-1], "<ROOT>").replace(root, "<ROOT>")
    return sorted(set(re.findall(r"(/orcd[^\"]*|/home/[^\"]*)", blob)))


def main():
    # the ORCD layout (dry runs 28634524 / 28636808): inputs under /orcd or /tmp, the tree under /home/<u>/s5_trees/<sha>
    T_, I_ = "/home/u/s5_trees/abc/SI", "/orcd/pool/x/dry"
    ok("path check on the ORCD layout: tree + inputs are not offenders, a stray /orcd path is",
       offenders({"c": [T_ + "/experiments/cgp.py", I_ + "/out/log"]}, (I_, T_)) == [] and
       offenders({"c": [T_ + "/x.py", "/orcd/pool/hard/coded"]}, (I_, T_)) == ["/orcd/pool/hard/coded"])
    good, pw = CG.check_patches()
    ok("patches active (%s)" % pw, good)
    ok("hfa arm g10p_plain = plain, preset g10p", CG.H.ARMS["g10p_plain"]["opts"] == {"preset": "g10p"}
       and CG.H.ARMS["g10p_plain"]["net"] is False)
    ok("hfa g10_plain untouched (preset g10)", CG.H.ARMS["g10_plain"]["opts"] == {"preset": "g10"})
    try:
        CG.check_arm("g10p_plain")
        ok("check_arm g10p_plain against the real rhem3 preset", True)
    except Exception as ex:                              # noqa: BLE001
        ok("check_arm g10p_plain against the real rhem3 preset (%s)" % ex, False)
    try:
        CG.check_arm("g10_plain")
        ok("check_arm refuses g10_plain (old rows are staged, never rerun)", False)
    except CG.Refused:
        ok("check_arm refuses g10_plain (old rows are staged, never rerun)", True)
    from integrators.scheme import rhem3 as R3
    ok("rhem3 g10 has no stop_v3 on (old rule unchanged)", R3.preset_switches("g10").get("stop_v3", "off") != "on")
    d = tempfile.mkdtemp(prefix="cgp_t_")
    try:
        for part in ("hq", "lq"):
            cfg = CG.task_config(ns(part, d))
            ids = [t["id"] for t in cfg["tasks"]]
            T = {t["id"]: t for t in cfg["tasks"]}
            cases = CG.PARTS[part]["cases"]
            ok("%s: stage first, no deps" % part, ids[0] == "stage:%s" % part and T[ids[0]]["deps"] == [])
            ok("%s: one ref / arms / 4 cmp per case" % part, all(
                ("ref:%s" % c in T and "arms:%s:g10p_plain" % c in T and all("cmp:%s:%s" % (c, s) in T for s in CG.COMPS))
                for c in cases))
            ok("%s: no old-rule arms task" % part, not any(":g10_plain" in i for i in ids))
            ok("%s: every cmp waits for ref rc 0 and arms finished (~)" % part, all(
                T["cmp:%s:%s" % (c, s)]["deps"] == ["ref:%s" % c, "~arms:%s:g10p_plain" % c] for c in cases for s in CG.COMPS))
            ok("%s: both norms per comparator" % part, all(len(T["cmp:%s:%s" % (c, s)]["cmds"]) == 2 for c in cases
                                                           for s in CG.COMPS))
            ok("%s: LTJ_JOB per case" % part, all(T["ref:%s" % c]["env"]["LTJ_JOB"] == CG.CASES[c]["job"] for c in cases))
            pre = CG.PARTS[part]["prefix"]
            ok("%s: ark3 prefix %s" % (part, pre), all(T["cmp:%s:ark3" % c]["cmds"][0][T["cmp:%s:ark3" % c]["cmds"][0].index(
                "--arm-prefix") + 1] == pre for c in cases))
            warm = [c for c in cases if "--search-start" in T["cmp:%s:ark4" % c]["cmds"][0]]
            ok("%s: warm ARK3/ARK4 search %s" % (part, "on" if part == "lq" else "off"),
               (len(warm) == len(cases)) if part == "lq" else not warm)
            ok("%s: RK3 / RK4 never warm" % part, not any("--search-start" in x for c in cases for s in ("rk3", "rk4")
                                                           for x in T["cmp:%s:%s" % (c, s)]["cmds"]))
            # dry run 28634524: on ORCD the temp dir itself lies under /home or /orcd; strip the inputs (d) first
            # dry run 28636808: the task commands name cgp.py inside the deployed tree (/home/.../s5_trees/<sha>): the
            # tree root is a legitimate path too; strip it as well and name any offender
            bad = offenders(cfg, (d, CG.SI))
            ok("%s: no hard-coded /orcd or /home path in the config (offenders %s)" % (part, bad[:3]), not bad)
            cp = os.path.join(d, "cfg_%s.json" % part)
            json.dump(cfg, open(cp, "w"))
            sim = os.path.join(d, "sim_%s" % part)
            os.makedirs(sim, exist_ok=True)
            import subprocess
            sch = os.path.join(CG.S5, "lean_two_jobs", "code", "ltj_sched.py")
            pr = subprocess.run([sys.executable, "-B", sch, "preflight", "--config", cp, "--sim", sim],
                                capture_output=True, text=True, env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false"))
            ok("%s: ltj_sched preflight accepts the config on a simulated card (rc %s %s)" % (
                part, pr.returncode, (pr.stdout + pr.stderr).strip()[-160:]), pr.returncode == 0)
            if part == "lq":
                ok("lq: SHC setup -> prices (exclusive) -> ref", T["prices:SHC_64"]["exclusive"] and
                   "setup:SHC_64" in T["ref:SHC_64"]["deps"] and T["ref:SHC_64"]["env"].get("LTJ_CASE_ROOT"))
                ok("lq: HOT / Q1a have no setup", "setup:HOT_64" not in T and "setup:Q1a_64" not in T)
            else:
                ok("hq: explicit ladders = run_ltj2's", T["arms:KHr_64:g10p_plain"]["cmds"][0][-3] == "100,80,65,50,40,33,25,20"
                   and T["arms:TGVL_64:g10p_plain"]["cmds"][0][-3] == "80,65,50,40,33,25,20")
        keep = CG.stage_keep
        ok("stage filter", keep("runs/g10_plain/KHr_64_N0100.json") and not keep("runs/g10_net__w66884ca4/KHr_64_N0100.json")
           and keep("cmp/rk3/KHr_64__T2000/N01000.json") and not keep("cmp/rk4/KHr_64__T2000/N01000.error.json")
           and not keep("cmp/rk4/KHr_64__T2000/N01000.attempts.json") and keep("cmp/rk3/KHr_64__T2000__stability.json")
           and keep("cmpmatch/ark4__rel_l2/g10_plain/KHr_64_N0020.json")
           and not keep("cmpmatch/ark4__rel_l2/g10_net__w14ac168d/KHr_64_N0020.json")
           and keep("match/g10_plain/KHr_64_N0020.json") and not keep("match/g10_net__w66884ca4/KHr_64_N0020.json")
           and not keep("reference/KHr_64.json") and not keep("identity/KHr_64.json"))
        src = os.path.join(d, "src_out")
        sj = CG.G1.jroot(src)
        files = {"reference/KHr_64.json": {"complete": True}, "reference/TGVL_64.json": {"complete": True},
                 "runs/g10_plain/KHr_64_N0100.json": {"N": 100}, "runs/g10_net__w66884ca4/KHr_64_N0100.json": {"N": 100},
                 "cmp/rk4/KHr_64__T2000/N01000.error.json": {"e": 1}, "cmp/rk4/KHr_64__T2000/N01000.attempts.json": {"n": 2},
                 "cmp/rk3/TGVL_64__T2000/N01000.json": {"N": 1000}, "cmp/rk3/TGVL_64__T2000/N00002.error.json": {"e": 1},
                 "ark3/KHr_64/N00273.json": {"N": 273}, "match/g10_plain/KHr_64_N0020.json": {"N_star": 273}}
        for rel, obj in files.items():
            p = os.path.join(sj, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(obj, open(p, "w"))
        for c in ("KHr_64", "TGVL_64"):
            os.makedirs(os.path.join(d, "src_work", "reference", c), exist_ok=True)
        os.makedirs(os.path.join(d, "srcprices", "KHr_64", "N64", "json"), exist_ok=True)
        json.dump({"t": 1}, open(os.path.join(d, "srcprices", "KHr_64", "N64", "json", "p.json"), "w"))
        a = ns("hq", d)
        stg_links = []

        class StagerNoLink(CG.G1.Stager):                 # laptop: no symlink privilege
            def __init__(self, *x):
                super().__init__(*x)
                self.symlink = lambda s, t: (stg_links.append((s, t)), os.makedirs(t, exist_ok=True))
                self.islink = lambda t: any(t == y for _x, y in stg_links)
                self.target = lambda t: os.path.realpath(dict((y, x) for x, y in stg_links).get(t, t))
        orig = CG.G1.Stager
        CG.G1.Stager = StagerNoLink
        try:
            rc1 = CG.stage(a)
            oj = CG.G1.jroot(a.out)
            have = sorted(os.path.relpath(os.path.join(r, f), oj).replace("\\", "/") for r, _d, fs in os.walk(oj)
                          for f in fs if "cgp_stage" not in r)
            want = sorted(["reference/KHr_64.json", "reference/TGVL_64.json", "runs/g10_plain/KHr_64_N0100.json",
                           "cmp/rk3/TGVL_64__T2000/N01000.json", "ark3/KHr_64/N00273.json",
                           "match/g10_plain/KHr_64_N0020.json"])
            ok("stage hq rc 0, exactly the wanted files (%s)" % have, rc1 == 0 and have == want)
            ok("stage copied the price table", os.path.isfile(os.path.join(d, "prices", "KHr_64", "N64", "json", "p.json")))
            rc2 = CG.stage(a)
            man = sorted(f for f in os.listdir(os.path.join(oj, "cgp_stage")))
            m2 = json.load(open(os.path.join(oj, "cgp_stage", man[-1])))
            ok("stage again (requeue): rc 0, nothing new", rc2 == 0 and not any(x.get("status") == "new" for x in m2["items"]))
            with open(os.path.join(sj, "runs/g10_plain/KHr_64_N0100.json"), "w") as fh:
                fh.write('{"N": 100, "changed": true}')
            CG.stage(a)
            m3 = json.load(open(os.path.join(oj, "cgp_stage", sorted(os.listdir(os.path.join(oj, "cgp_stage")))[-1])))
            ok("a changed source is never written over (recorded)", any("SOURCE CHANGED" in str(x) for x in m3["refused"])
               and json.load(open(os.path.join(oj, "runs/g10_plain/KHr_64_N0100.json"))) == {"N": 100})
        finally:
            CG.G1.Stager = orig
        rc = CG.main(["config", "--part", "hq", "--py", "PY", "--write", d + "/x.json"])
        ok("config without job inputs -> rc 2", rc == 2)
        os.environ["LTJ_JOB"] = "cgl"
        rc = CG.main(["arms", "--case", "KHr_64", "--arm", "g10p_plain"])
        ok("a task with the wrong LTJ_JOB for its case -> rc 2", rc == 2)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    dry = open(os.path.join(os.path.dirname(CG.CODE), "cgp_dry.slurm"), encoding="utf-8").read()
    body = open(os.path.join(CG.CODE, "cgp_body.sh"), encoding="utf-8").read()
    # dry run 28634524: stage B ran the body's preflight on a CPU node without a simulated card -> nvidia-smi rc 9 -> rc 4
    ok("dry run stage B gives the body a simulated card (LTJ_SIM_DIR) and the body passes it to preflight",
       "LTJ_SIM_DIR=" in dry.split("# ---- B", 1)[1].split("# ---- C", 1)[0]
       and "preflight --config" in body and "${LTJ_SIM_DIR:+--sim $LTJ_SIM_DIR}" in body.split("preflight --config", 1)[1][:200])
    n = sum(1 for _k, v in R if v)
    print("== test_cgp %d/%d" % (n, len(R)))
    return 0 if n == len(R) else 1


if __name__ == "__main__":
    sys.exit(main())
