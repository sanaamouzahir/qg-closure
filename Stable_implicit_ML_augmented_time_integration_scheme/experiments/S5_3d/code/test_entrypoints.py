"""Machine check: the S5 jobs' ACTUAL entry points, in the jobs' own import order (second occurrence of "laptop tests
passed, ORCD entry point broke": probe job 26615811 and pricing job 26612367, 22 Oct -- every E31 case died in the
case-context builder on a test module's `assert "jax" not in sys.modules`, which the 16^3 laptop tests never reached
because the 16^3 cases take another branch).

    V:\\vj\\Scripts\\python.exe -B experiments/S5_3d/code/test_entrypoints.py        (laptop JAX venv; no GPU needed)

1. The command lines are READ FROM THE JOB SCRIPTS (s5_probe.slurm, s5_cost.slurm): every `$PY -B code/<script> ...`
   line that takes --case is run, for EVERY case of its loop (the six 64^3 cases; the five 128^3 ones of the price
   stage), exactly as the job runs it (same script, same sub-command, same options; $S / $OPT pointed at a temp root),
   with S5_TEST_STOP_AT_CONTEXT=1: e31ctx.context prints REACHED_CONTEXT <case> and exits 77 just before it needs the
   GPU / the pool.  Asserted: exit 77 + that line for every (stage, case) -- i.e. the entry point imported everything
   in its real order (jax included) and reached the context builder of that case without an import-order failure.
2. The same entry points run for real at 16^3 (ctx16 wiring cases): the probe (one tiny rung), the scaling stage and the
   profile stage on TGV16 -- exit 0 and their output files written.
3. The job wrappers turn ANY failed stage into a non-zero job exit with a FAILED summary (checked on the script text:
   every `exit $?` echo records a failure, and the end is `exit 1` when any was recorded).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
PY = sys.executable
LAPTOP_EXP = "C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments"


def loops(txt):
    """[(command template, [cases])] for every `$PY -B code/...` line with --case inside a `for ... in ...; do` loop"""
    out = []
    lines = txt.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r'\s*for (\w+) in (.+); do\s*$', ln)
        if not m:
            continue
        var, items = m.group(1), m.group(2)
        if items.strip() == "$PCASES":                       # s5_probe.slurm: the cases come from S5_PROBE_CASES
            dm = re.search(r'PCASES=\$\{S5_PROBE_CASES:-"([^"]+)"\}', txt)
            items = dm.group(1) if dm else items
        j = i + 1
        while j < len(lines) and lines[j].strip() != "done":
            body = lines[j]
            k = body.find("$PY -B code/")
            if k >= 0 and "--case" in body:
                cmd = body[k:].split(";")[0]
                if items.startswith('"'):                    # "TGVL_64 10" "KHr_64 10" ... (set -- $cm)
                    cases = [tuple(x.split()) for x in re.findall(r'"([^"]+)"', items)]
                else:
                    cases = [(x,) for x in items.split()]
                out.append((var, cmd, cases))
            j += 1
    return out


def expand(cmd, var, case, root):
    c = cmd.replace("$PY", PY).replace("$S", root).replace("$OPT", "--root %s --campaign test_entry" % root)
    if var == "cm":
        c = c.replace("$1", case[0]).replace("$2", case[1])
    else:
        c = c.replace("$" + var, case[0])
    c = c.replace("timeout 40m ", "").replace("timeout 60m ", "").replace("timeout 120m ", "")
    c = c.replace("$(plad %s)" % case[0], "").replace("$(plad $c)", "").replace("$PSTOP", "")   # probe options (env)
    return c.split()


def run(args, env):
    return subprocess.run(args, cwd=S5, capture_output=True, text=True, env=env, timeout=1800)


def test_slurm_entry_points_reach_every_e31_context():
    root = tempfile.mkdtemp(prefix="s5entry_")
    env = dict(os.environ, S5_TEST_STOP_AT_CONTEXT="1", PYTHONDONTWRITEBYTECODE="1")
    if not os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(S5)), "E31_lock_scheme")):   # sparse laptop tree:
        env.setdefault("S5_EXPERIMENTS", LAPTOP_EXP)          # the read-only main tree holds the E31 reference files
    # the probe job runs its code from a separate tree (S5_CODE_ROOT; here: this worktree's SI root, as deploy --dest gives)
    env["S5_CODE_ROOT"] = os.path.dirname(os.path.dirname(S5))
    n = 0
    try:
        for job in ("s5_probe.slurm", "s5_cost.slurm"):
            txt = open(os.path.join(S5, job), encoding="utf-8").read()
            found = loops(txt)
            assert found, job
            for var, cmd, cases in found:
                for case in cases:
                    args = expand(cmd, var, case, root)
                    r = run(args, env)
                    ok = r.returncode == 77 and ("REACHED_CONTEXT %s" % case[0]) in r.stdout
                    assert ok, (job, " ".join(args[1:]), r.returncode, (r.stdout + r.stderr)[-1500:])
                    jax_first = "jax_imported=True" in r.stdout
                    print("== %s: %-55s -> context of %s reached (jax imported first: %s)"
                          % (job, " ".join(args[2:4]), case[0], jax_first))
                    n += 1
        print("== %d (stage, case) entry points reached their E31 context" % n)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_16_cubed_real_runs():
    root = tempfile.mkdtemp(prefix="s5entry16_")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("S5_TEST_STOP_AT_CONTEXT", None)
    try:
        for args in (["code/s5_probe.py", "--case", "TGV16", "--ladder", "2", "--steps", "2", "--extend", "0",
                      "--dumps", "on", "--root", root, "--campaign", "test_entry16"],
                     ["code/s5_cost.py", "scaling", "--case", "TGV16", "--N", "16", "--root", root, "--campaign",
                      "test_entry16"],
                     ["code/s5_cost.py", "profile", "--case", "TGV16", "--scheme", "rhem3", "--M", "2", "--root", root,
                      "--campaign", "test_entry16"]):
            r = run([PY, "-B"] + args, env)
            assert r.returncode == 0, (args, r.returncode, (r.stdout + r.stderr)[-2000:])
            print("== 16^3 %s %s: exit 0" % (args[0], args[1] if not args[1].startswith("--") else ""))
        files = [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs]
        for need in ("rung_M2.json", "steps_M2.jsonl", "summary.json"):
            assert any(f.endswith(need) for f in files), (need, files[:20])
        assert any("profiles" in f for f in files) and any("scaling" in f for f in files), files[:30]
        print("== 16^3 outputs present (%d files)" % len(files))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_probe_code_root_vs_outputs():
    """the probe job: code + sha gates from CODE_ROOT (= $S5_CODE_ROOT, default the main tree), env / E31 paths /
    OUTPUTS from the main tree -- so a separately deployed code tree never overwrites the main tree"""
    txt = open(os.path.join(S5, "s5_probe.slurm"), encoding="utf-8").read()
    for need in ('MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme', 'CODE_ROOT=${S5_CODE_ROOT:-$MAIN}',
                 'D=$CODE_ROOT', 'C=$CODE_ROOT/experiments/S5_3d', 'S=$MAIN/experiments/S5_3d', 'PY=$MAIN/env/bin/python',
                 'export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments', 'cd $C'):
        assert need in txt, need
    chks = re.findall(r"^chk (\S+) [0-9a-f]{64}$", txt, flags=re.M)
    assert all(c.startswith("$D/") for c in chks), [c for c in chks if not c.startswith("$D/")]
    for ln in txt.splitlines():
        if "$PY -B code/" in ln and "--root" in ln:
            assert re.search(r"--root \$S[ ;]", ln), ln         # outputs to the MAIN tree
    assert re.search(r"#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/logs/"
                     r"stability_probe_20261022/", txt), "SBATCH log not in the main tree"
    print("== probe slurm: code + %d sha gates from CODE_ROOT, env / E31 / outputs from MAIN" % len(chks))


def test_wrappers_fail_on_any_failed_stage():
    for job in ("s5_probe.slurm", "s5_cost.slurm", "s5_rhem3.slurm", "s5_comparators.slurm", "s5_diag.slurm"):
        txt = open(os.path.join(S5, job), encoding="utf-8").read()
        assert "exit $?" not in txt, (job, "a stage exit code is echoed but not recorded")
        assert re.search(r'\[ \$rc -eq 0 \] \|\| fail ', txt), job
        assert 'if [ -n "$FAILS" ]; then echo "== FAILED:$FAILS' in txt and "exit 1; fi" in txt, job
        assert "--xla_gpu_deterministic_ops=true" in txt.split("$PY")[0], (job, "deterministic flag before python")
    print("== job wrappers: every stage failure recorded; non-zero exit + FAILED summary")


if __name__ == "__main__":
    test_wrappers_fail_on_any_failed_stage()
    test_probe_code_root_vs_outputs()
    test_slurm_entry_points_reach_every_e31_context()
    test_16_cubed_real_runs()
    print("ALL PASS")
