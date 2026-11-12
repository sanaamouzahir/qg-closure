"""test_truth_campaign.py -- laptop tests of the campaign LAUNCHER (truth_campaign.py) and the job script (truth_all.slurm)
after the 12 Nov crash (job 28776494: 'run' died on KeyError 'E1' in 4 s, the job still exited 0).  No jax, no GPU.

    python3 -B test_truth_campaign.py SCRATCH_DIR P3_CASES_ROOT        (bash + rsync + sha256sum on PATH: WSL / Linux)
P3_CASES_ROOT: an experiments/ dir holding P3_physics_variety/cases/... (the base TGV / KH case files the E cases edit).
Tests:
  1. the bug, reproduced: in a FRESH process, tasks() without the E registration raises KeyError 'E1';
  2. every task's schedule (D and E runs): 'plan' in a fresh process builds all campaign tasks, PLAN PASS, one line each;
  3. 'run' (both layouts) gets past tasks() in a fresh process and launches every task exactly once (launch stubbed);
     its return code is 0 when every task ends 0 or 3 (guard), 5 when any task fails;
  4. 'dry' builds every task's schedule through the run path (its PLAN lines list every task), and a copy of the code
     with the registration removed (= the e37b3754 run path) makes plan FAIL and dry print 'DRY FAIL: plan';
  5. truth_all.slurm: a forced crash of 'run' gives a non-zero job exit, the copy-back still runs and is reported; a
     clean run exits 0; a failed copy-back after a clean run exits 6.  The e37b3754 script exits 0 on the same crash.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRI = "P1,P2,P3"
FAILS = []


def check(c, m):
    print(("PASS " if c else "FAIL ") + m, flush=True)
    if not c:
        FAILS.append(m)


def pyrun(code, env, cwd=HERE):
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def campaign_names(env):
    rc, out = pyrun("import sys; sys.path.insert(0, %r); import truth_cases as TC\n"
                    "for r in TC.campaign(%r): print('NAME', r['name'])" % (HERE, tuple(PRI.split(","))), env)
    assert rc == 0, out
    return [l.split()[1] for l in out.splitlines() if l.startswith("NAME ")]


def t1_bug(env, root):
    code = ("import sys; sys.path.insert(0, %r); import truth_campaign as T\n"
            "try:\n    T.tasks(%r)\nexcept KeyError as e:\n    print('KEYERROR', e); sys.exit(7)\nprint('NOERROR')"
            % (HERE, tuple(PRI.split(","))))
    rc, out = pyrun(code, env)
    check(rc == 7 and "'E1'" in out, "1 fresh-process tasks() WITHOUT registration raises KeyError 'E1' (the 12 Nov crash)")


def t2_plan(env, root, names):
    out_dir = os.path.join(root, "plan_out")
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "truth_campaign.py"), "plan", "--out", out_dir,
                        "--priorities", PRI], env=env, capture_output=True, text=True)
    lines = {l.split()[0]: l for l in p.stdout.splitlines() if l.startswith("   ") and l.split()[0] in names}
    e_names = [n for n in names if n.startswith("E")]
    d_names = [n for n in names if not n.startswith("E")]
    check(p.returncode == 0 and "PLAN PASS: %d of %d" % (len(names), len(names)) in p.stdout,
          "2 plan rc 0, PLAN PASS, %d of %d task schedules built" % (len(names), len(names)))
    check(set(lines) == set(names), "2 one schedule line per task: %d lines (%d D runs, %d E runs)" % (
        len(lines), len(d_names), len(e_names)))
    ok = True
    for n, l in lines.items():
        f = l.split()
        n_total, n_steps, samples = int(f[9]), int(f[10]), int(f[11])
        ok &= n_total > 0 and 0 < n_steps <= n_total and samples >= 2
    check(ok, "2 every schedule line has n_total > 0, 0 < n_steps <= n_total, >= 2 samples")
    e1 = lines.get("E1_N128_dtx1", "").split()
    check(bool(e1) and abs(float(e1[13]) - 31.83) < 1e-6, "2 E1 128^3 schedule ends at T = 31.83 (Re 1600, 20 t_c)")
    check(os.path.exists(os.path.join(out_dir, "_truth_cases", "cases", "E1", "case.json")),
          "2 plan registered the E cases under OUT/_truth_cases (the dir truth_run.py uses)")
    return p.stdout


STUB_RUN = r"""
import sys, json, argparse; sys.path.insert(0, %(here)r)
import truth_campaign as T
seen, FAIL = [], %(fail)r
def launch(py, out, t, gpu, frac, logs):
    seen.append(t["name"]); return FAIL.get(t["name"], 0)
T.launch = launch
T.finish = lambda py, out, ts: None
rc = T.main(["run", "--out", %(out)r, "--layout", %(layout)r, "--ngpu", %(ngpu)r, "--python", sys.executable])
print("SEEN", json.dumps(seen)); print("RC", rc)
"""


def t3_run(env, root, names):
    for layout, ngpu in (("single", "1"), ("lanes", "4")):
        for fail, want in (({}, 0), ({"TGV_N64_dtx1": 3}, 0), ({"E3_N64_dtx1": 1}, 5)):
            out = os.path.join(root, "run_%s_%d" % (layout, len(fail) and list(fail.values())[0]))
            rc, txt = pyrun(STUB_RUN % dict(here=HERE, fail=fail, out=out, layout=layout, ngpu=ngpu), env)
            seen = json.loads([l for l in txt.splitlines() if l.startswith("SEEN ")][0][5:]) if "SEEN " in txt else []
            got = int([l for l in txt.splitlines() if l.startswith("RC ")][0][3:]) if "\nRC " in txt else None
            check(rc == 0 and sorted(seen) == sorted(names) and got == want,
                  "3 run layout %s: past tasks(), every one of %d tasks launched once, task rcs %s -> campaign rc %s "
                  "(want %d)" % (layout, len(names), fail or "all 0", got, want))
            if rc != 0:
                print(txt[-2000:])


def t4_dry(env, root, names):
    out = os.path.join(root, "dry_out")
    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "truth_campaign.py"), "dry", "--out", out,
                        "--priorities", PRI, "--layout", "single", "--ngpu", "1"], env=env, capture_output=True, text=True)
    planned = [l.split()[0] for l in p.stdout.splitlines() if l.startswith("   ") and l.split()[0] in names
               and len(l.split()) == 14]
    check("PLAN PASS" in p.stdout and sorted(set(planned)) == sorted(names) and "DRY FAIL: plan" not in p.stdout,
          "4 dry lists every task's schedule via the run path (%d PLAN lines), no plan failure" % len(set(planned)))
    # the e37b3754 run path (no registration in tasks): plan must FAIL and dry must say so
    old = os.path.join(root, "code_noreg")
    shutil.copytree(HERE, old, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    src = open(os.path.join(old, "truth_campaign.py")).read()
    assert src.count("    if cases_dir is not None:\n") == 1
    open(os.path.join(old, "truth_campaign.py"), "w").write(src.replace("    if cases_dir is not None:\n",
                                                                         "    if False:\n"))
    p2 = subprocess.run([sys.executable, "-B", os.path.join(old, "truth_campaign.py"), "plan", "--out",
                         os.path.join(root, "plan_noreg"), "--priorities", PRI], env=env, capture_output=True, text=True)
    n_e = len([n for n in names if n.startswith("E")])
    n_fail_e = len([l for l in p2.stdout.splitlines() if l.startswith("PLAN FAIL: E")])
    check(p2.returncode == 1 and "PLAN FAIL: tasks() (the run path): KeyError" in p2.stdout and n_fail_e == n_e,
          "4 without the registration: plan rc 1, tasks() KeyError reported, all %d E tasks listed as failed" % n_e)
    p3 = subprocess.run([sys.executable, "-B", os.path.join(old, "truth_campaign.py"), "dry", "--out",
                         os.path.join(root, "dry_noreg"), "--priorities", PRI], env=env, capture_output=True, text=True)
    check(p3.returncode == 1 and "DRY FAIL: plan" in p3.stdout and "DRY FAIL" in p3.stdout,
          "4 without the registration: dry exits 1 with 'DRY FAIL: plan' (the 12 Nov bug is now caught by dry)")


FAKE = r'''import sys, os
cmd = sys.argv[1]
if cmd == "dry":
    print("fake dry PASS"); sys.exit(0)
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(os.path.join(out, "logs"), exist_ok=True)
open(os.path.join(out, "logs", "t.log"), "w").write("x\n")
mode = os.environ.get("FAKE_MODE", "crash")
if mode == "crash":
    raise KeyError("E1")
sys.exit(0)
'''


def slurm_run(script, root, tag, mode, keep_ok=True):
    d = os.path.join(root, "slurm_" + tag)
    code = os.path.join(d, "code")
    os.makedirs(code)
    shutil.copy(script, os.path.join(code, "truth_all.slurm"))
    open(os.path.join(code, "truth_campaign.py"), "w").write(FAKE)
    subprocess.check_call("cd %s && sha256sum truth_campaign.py > DEPLOY_MANIFEST.sha256" % code, shell=True)
    keep = os.path.join(d, "keep") if keep_ok else os.path.join(d, "blocker", "keep")
    if not keep_ok:
        open(os.path.join(d, "blocker"), "w").write("a file where the keep dir's parent should be\n")
    env = dict(os.environ, HOME=d, GS_CODE=code, GS_PY=sys.executable, GS_TRUTH_OUT=os.path.join(d, "out", "truth_runs"),
               GS_TRUTH_KEEP=keep, GS_LAYOUT="single", GS_NGPU="1", FAKE_MODE=mode, PATH=os.environ["PATH"])
    p = subprocess.run(["bash", os.path.join(code, "truth_all.slurm")], env=env, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr, keep


def t5_slurm(root):
    script = os.path.join(HERE, "truth_all.slurm")
    rc, out, keep = slurm_run(script, root, "crash", "crash")
    check(rc == 1 and "rc 1" in [l for l in out.splitlines() if l.startswith("== END")][0],
          "5 forced crash: job exit %d (want 1), END line prints rc 1" % rc)
    check("== copy-back" in out and os.path.exists(os.path.join(keep, "truth_runs", "logs", "t.log")),
          "5 forced crash: the copy-back still ran (logs copied) and is printed")
    check("== JOB EXIT 1 (campaign failed" in out, "5 forced crash: final line names the failure")
    rc, out, keep = slurm_run(script, root, "clean", "ok")
    check(rc == 0 and "== JOB EXIT 0" in out and os.path.exists(os.path.join(keep, "truth_runs", "logs", "t.log")),
          "5 clean run: job exit 0, copy-back done")
    rc, out, keep = slurm_run(script, root, "cpfail", "ok", keep_ok=False)
    check(rc == 6 and "== JOB EXIT 6" in out, "5 clean run + failed copy-back: job exit %d (want 6)" % rc)
    # the e37b3754 script on the same crash (shows what the job did on 12 Nov)
    old = os.path.join(root, "truth_all_e37b3754.slurm")
    git = subprocess.run(["git", "-C", HERE, "show", "e37b3754:./truth_all.slurm"], capture_output=True, text=True)
    if git.returncode != 0 and os.path.exists(os.environ.get("TRUTH_OLD_SLURM", "")):   # extracted beforehand (WSL on a
        git = subprocess.CompletedProcess([], 0, open(os.environ["TRUTH_OLD_SLURM"]).read())   # Windows worktree)
    if git.returncode == 0:
        open(old, "w").write(git.stdout)
        rc, out, _ = slurm_run(old, root, "old_crash", "crash")
        check(rc == 0 and "rc 0" in [l for l in out.splitlines() if l.startswith("== END")][0],
              "5 (reference) the e37b3754 script exits 0 and prints rc 0 on the same crash")
    else:
        print("SKIP 5 reference (no git history here)")


if __name__ == "__main__":
    root = os.path.abspath(sys.argv[1])
    os.makedirs(root, exist_ok=True)
    assert not os.listdir(root), "SCRATCH_DIR must be empty"
    env = dict(os.environ, INTEGRATORS_EXPERIMENTS=sys.argv[2], PYTHONDONTWRITEBYTECODE="1")
    names = campaign_names(env)
    print("campaign: %d tasks (%d E runs)" % (len(names), len([n for n in names if n.startswith("E")])))
    t1_bug(env, root)
    t2_plan(env, root, names)
    t3_run(env, root, names)
    t4_dry(env, root, names)
    t5_slurm(root)
    print("ALL CAMPAIGN TESTS PASS" if not FAILS else "%d FAILED" % len(FAILS))
    sys.exit(0 if not FAILS else 1)
