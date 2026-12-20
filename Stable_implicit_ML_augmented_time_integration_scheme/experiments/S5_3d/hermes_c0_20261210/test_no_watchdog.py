"""test_no_watchdog.py -- machine check (incident 20 Dec 2026, 2nd occurrence of the 17 Nov class; second-occurrence rule).
il2_env.sh exports IL_FAULT_LOG / IL_FAULT_EVERY=600, so the pool-guard sitecustomize dumps every thread's stack every
600 s; 12 KH 2-D workers died with rc -11 inside such a dump and each left a ~4 GB core.<pid> in /home (cwd /home, no
ulimit).  The *_nowd.slurm files unset the watchdog right after il2_env.sh, set `ulimit -c 0` and cd to $RUN.

Static part (always; stdlib only, no jax):
  S1  lint (tools/check_no_watchdog_slurm.py, run as a subprocess) on every *_nowd.slurm here: rc 0 required;
  S2  NEGATIVE TESTS first: the lint must fire on fixtures/bad_watchdog.slurm (rules W1 W3 W4), on
      fixtures/bad_watchdog_late.slurm (W1 W2 W3: unset after a python launch, watchdog re-exported) and on the two
      pre-fix slurm files hm_kh2d.slurm / hm_kh2d_all.slurm (W1: the 20 Dec incident itself);
  S3  each *_nowd.slurm / submit_*_nowd.sh equals its original once the `[nowd]` lines are dropped (and, for the submit
      copies, the slurm name is mapped back): nothing else drifted;
  S4  the pool drivers (hm_kh2d_run.py, hm_kh2d_all.py) never set IL_FAULT_* / arm faulthandler / chdir / touch the core
      limit, so a child inherits exactly the preflight's env, cwd and core limit (makes S5 valid for every child);
  S5n runtime negative test: --runtime in a subprocess with IL_FAULT_EVERY / IL_FAULT_LOG set must FAIL.
Runtime part (--runtime; the nowd slurm runs it in the preflight, in the env the pool hands to every child):
  R1  IL_FAULT_LOG and IL_FAULT_EVERY are not in the environment;
  R2  RLIMIT_CORE soft limit is 0;
  R3  cwd is not under /home, and equals $RUN when RUN is set;
  R4  the sitecustomize did not open a watchdog file for this process ($IL2_ROOT/log/faulthandler.<pid> absent);
  R5  faulthandler is enabled (PYTHONFAULTHANDLER=1 kept: real fatal signals still print a stack).
Exit 0 = ok."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
LINT = os.path.join(TREE, "tools", "check_no_watchdog_slurm.py")
NOWD = (("hm_kh2d_all_nowd.slurm", "hm_kh2d_all.slurm", None),
        ("hm_kh2d_nowd.slurm", "hm_kh2d.slurm", None),
        ("submit_kh2d_all_nowd.sh", "submit_kh2d_all.sh", ("hm_kh2d_all_nowd.slurm", "hm_kh2d_all.slurm")),
        ("submit_kh2d_nowd.sh", "submit_kh2d.sh", ("hm_kh2d_nowd.slurm", "hm_kh2d.slurm")))
NEG = (("fixtures/bad_watchdog.slurm", {"W1", "W3", "W4"}),
       ("fixtures/bad_watchdog_late.slurm", {"W1", "W2", "W3"}),
       ("hm_kh2d.slurm", {"W1", "W3", "W4"}),
       ("hm_kh2d_all.slurm", {"W1", "W3", "W4"}))
DRIVERS = ("hm_kh2d_run.py", "hm_kh2d_all.py")
FORBIDDEN = ("IL_FAULT", "dump_traceback_later", "RLIMIT_CORE", "setrlimit", "os.chdir", "cwd=")


def lint(paths):
    """(rc, set of rules fired, output) of the stand-alone lint, run as its own process (no import of tools/)"""
    p = subprocess.run([sys.executable, "-I", LINT] + list(paths), capture_output=True, text=True)
    rules = {w.split()[0] for w in (ln.split(": ", 1)[1] for ln in p.stdout.splitlines() if ": W" in ln)}
    return p.returncode, rules, p.stdout


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as fh:
        return fh.read()


def static():
    fails = []
    # S2 negative tests first
    for name, want in NEG:
        rc, rules, out = lint([os.path.join(HERE, name)])
        ok = rc == 1 and want <= rules
        print("  S2 negative %-34s rc %d fired %s want %s: %s" % (name, rc, sorted(rules), sorted(want),
                                                                    "FIRES" if ok else "SILENT"))
        if not ok:
            fails.append("S2 lint silent on %s" % name)
    # S1 the nowd slurm files
    slurms = sorted(f for f in os.listdir(HERE) if f.endswith("_nowd.slurm"))
    want = sorted(x[0] for x in NOWD if x[0].endswith(".slurm"))
    if slurms != want:
        fails.append("S1 *_nowd.slurm set %s != %s" % (slurms, want))
    rc, rules, out = lint([os.path.join(HERE, f) for f in slurms])
    print("  S1 lint %s: rc %d" % (" ".join(slurms), rc))
    if rc != 0:
        fails.append("S1 lint:\n" + out)
    # S3 nothing but the [nowd] lines differs from the originals
    for new, old, ren in NOWD:
        a = [x for x in read(new).split("\n") if "[nowd]" not in x]
        if ren:
            a = [x.replace(ren[0], ren[1]) for x in a]
        same = a == read(old).split("\n")
        print("  S3 %-26s == %-20s minus [nowd] lines: %s" % (new, old, "OK" if same else "DRIFT"))
        if not same:
            fails.append("S3 %s differs from %s beyond the [nowd] lines" % (new, old))
    # S4 the pool drivers do not re-arm the watchdog or move the cwd / core limit of a child
    for d in DRIVERS:
        hits = [(i + 1, f) for i, ln in enumerate(read(d).split("\n")) for f in FORBIDDEN if f in ln]
        print("  S4 %-16s %s" % (d, "OK" if not hits else "FAIL %s" % hits))
        if hits:
            fails.append("S4 %s: %s" % (d, hits))
    # S5n runtime negative test
    env = dict(os.environ, IL_FAULT_LOG=os.path.join(HERE, "nonexistent_dir", "faulthandler"), IL_FAULT_EVERY="600")
    p = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), "--runtime-only"], env=env,
                       capture_output=True, text=True)
    fired = p.returncode != 0 and "R1" in p.stdout
    print("  S5n runtime negative (IL_FAULT_* set): rc %d %s" % (p.returncode, "FIRES" if fired else "SILENT"))
    if not fired:
        fails.append("S5n runtime check silent with IL_FAULT_* set:\n" + p.stdout + p.stderr)
    return fails


def runtime():
    import faulthandler
    fails = []
    for v in ("IL_FAULT_LOG", "IL_FAULT_EVERY"):
        if v in os.environ:
            fails.append("R1 %s=%s is set (periodic all-thread faulthandler dump armed)" % (v, os.environ[v]))
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_CORE)[0]
        if soft != 0:
            fails.append("R2 core limit (soft) = %s, want 0" % soft)
    except ImportError:
        fails.append("R2 no resource module (not a POSIX job node)")
    cwd = os.path.realpath(os.getcwd())
    if cwd == "/home" or cwd.startswith("/home/"):
        fails.append("R3 cwd %s is under /home" % cwd)
    if os.environ.get("RUN") and cwd != os.path.realpath(os.environ["RUN"]):
        fails.append("R3 cwd %s != RUN %s" % (cwd, os.path.realpath(os.environ["RUN"])))
    if os.environ.get("IL2_ROOT"):
        wd = os.path.join(os.environ["IL2_ROOT"], "log", "faulthandler.%d" % os.getpid())
        if os.path.exists(wd):
            fails.append("R4 the sitecustomize opened a watchdog file for this process: %s" % wd)
    if not faulthandler.is_enabled():
        fails.append("R5 faulthandler not enabled (PYTHONFAULTHANDLER=1 missing)")
    for f in fails:
        print("  " + f)
    print("  runtime (pid %d, cwd %s): %s" % (os.getpid(), cwd, "OK" if not fails else "FAIL"))
    return fails


def main(argv):
    if "--runtime-only" in argv:
        return 0 if not runtime() else 1
    fails = static()
    if "--runtime" in argv:
        fails += runtime()
    print("test_no_watchdog:", "OK" if not fails else "FAIL")
    for f in fails:
        print("  " + f)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
