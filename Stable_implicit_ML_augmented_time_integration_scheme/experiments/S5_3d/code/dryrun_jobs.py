"""dryrun_jobs.py -- laptop dry run of every Slurm script of the 3-D lane (nothing is submitted, no jax is imported):

    python -B experiments/S5_3d/code/dryrun_jobs.py

Per script:
  * LF-only bytes, a bash shebang, `bash -n` (syntax), the #SBATCH header (partition; a GPU partition asks for one L40S),
    a log-directory comment (Slurm does not create the -o directory);
  * the sha gates are current: every `chk $D/<path> <sha>` line equals the file's sha256 now; a job that gates with
    `sha256sum -c <list>` has a list that verifies now;
  * every python entry point the script calls (`$PY -B <script> <cmd>` / `$PY -B -m <module> <cmd>`) answers `--help`
    (of its sub-command when it has one) in a plain python with jax ABSENT from sys.modules afterwards (the entry points
    are jax-free until they run).
Exit 0 when every check of every script passes; a table of the checks is printed.
"""
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(S5))
SCRIPTS = [os.path.join(S5, s) for s in ("s5_rhem3.slurm", "s5_comparators.slurm", "s5_cost.slurm", "s5_diag.slurm",
                                               "s5_probe.slurm", "ws_warmstart.slurm")] + \
    sorted(glob.glob(os.path.join(ROOT, "ml3d", "jobs", "*.slurm")))
PROBE = r"""
import runpy, sys
sys.dont_write_bytecode = True
sys.path.insert(0, {root!r})
sys.argv = {argv!r}
code = 0
try:
    if {mod!r}:
        runpy.run_module({mod!r}, run_name="__main__", alter_sys=True)
    else:
        sys.path.insert(0, __import__("os").path.dirname({path!r}))
        runpy.run_path({path!r}, run_name="__main__")
except SystemExit as e:
    code = e.code or 0
assert "jax" not in sys.modules, "jax imported by --help"
sys.exit(code)
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def entry_points(txt, slurm):
    """(kind, target, subcommand) of every python call; script paths resolved from the job's cd directory"""
    out = []
    base = os.path.dirname(slurm)
    for m in re.finditer(r"\$PY -B (-m )?(\S+)( [a-z][a-z0-9_]*)?", txt):
        mod, tgt, sub = bool(m.group(1)), m.group(2), (m.group(3) or "").strip()
        if tgt in ("-c",):
            continue
        if mod:
            out.append(("module", tgt, sub))
        else:
            p = tgt.replace("$D/", ROOT + "/")
            if not os.path.isabs(p):                     # relative to the job's cd directory, else to $D (the SI root)
                p = os.path.join(base, p) if os.path.exists(os.path.join(base, p)) else os.path.join(ROOT, p)
            out.append(("script", os.path.normpath(p), sub))
    seen, uniq = set(), []
    for e in out:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


IMPORT_ONLY = r"""
import importlib, sys
sys.dont_write_bytecode = True
sys.path.insert(0, {root!r})
importlib.import_module({mod!r})
assert "jax" not in sys.modules, "jax imported at module import"
"""


def import_probe(mod):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-c", IMPORT_ONLY.format(root=ROOT, mod=mod)], capture_output=True,
                       text=True, env=env, cwd=ROOT)
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:160]


def probe(kind, tgt, sub):
    argv = [tgt] + ([sub] if sub else []) + ["--help"]
    code = PROBE.format(root=ROOT, argv=argv, mod=tgt if kind == "module" else "", path=tgt if kind == "script" else "")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:160]


def check(slurm):
    res = []
    raw = open(slurm, "rb").read()
    txt = raw.decode("utf-8")
    res.append(("LF only", b"\r" not in raw, ""))
    res.append(("bash shebang", txt.startswith("#!/bin/bash"), ""))
    bash = shutil.which("bash")
    if bash:
        r = subprocess.run([bash, "-n", slurm], capture_output=True, text=True)
        res.append(("bash -n", r.returncode == 0, r.stderr.strip()[:160]))
    part = re.search(r"#SBATCH -p (\S+)", txt)
    gres = re.search(r"#SBATCH --gres=(\S+)", txt)
    ok_hdr = part is not None and (part.group(1) != "mit_normal_gpu" or (gres and gres.group(1) == "gpu:l40s:1"))
    res.append(("SBATCH header", ok_hdr, "%s %s" % (part.group(1) if part else "?", gres.group(1) if gres else "")))
    res.append(("log-dir comment", re.search(r"[Ll]og director", txt) is not None, ""))
    chks = re.findall(r"^chk \$D/(\S+) ([0-9a-f]{64})$", txt, flags=re.M)
    bad = [p for p, h in chks if not os.path.exists(os.path.join(ROOT, p)) or sha(os.path.join(ROOT, p)) != h]
    if chks:
        res.append(("sha stamps (%d)" % len(chks), not bad, ",".join(bad)[:160]))
    for lst in re.findall(r"sha256sum -c --quiet (\S+)", txt):
        p = os.path.join(ROOT, lst)
        maker = os.path.join(os.path.dirname(p), "make_sha.sh")
        if not os.path.exists(p) and os.path.exists(maker):
            res.append(("sha list %s: written at deploy by %s (absent now; the job refuses without it)" % (
                lst, os.path.relpath(maker, ROOT)), True, ""))
            continue
        if not os.path.exists(p):
            res.append(("sha list %s" % lst, False, "missing"))
            continue
        miss = []
        for ln in open(p, encoding="utf-8"):
            parts = ln.split()
            if len(parts) >= 2 and not ln.startswith("#"):
                f = parts[1].lstrip("*")
                fp = os.path.join(ROOT, f)
                if not os.path.exists(fp) or sha(fp) != parts[0]:
                    miss.append(f)
        res.append(("sha list %s" % lst, not miss, ",".join(miss)[:160]))
    for kind, tgt, sub in entry_points(txt, slurm):
        if kind != "module" and os.sep + "tests" + os.sep in os.path.abspath(tgt):
            # a test run INSIDE the job on the GPU node (jax by design, no CLI): it must compile; --help does not apply
            try:
                compile(open(tgt, encoding="utf-8").read(), tgt, "exec")
                res.append(("test compiles (runs on the GPU node, jax by design): %s" % os.path.relpath(tgt, ROOT),
                            True, ""))
            except SyntaxError as ex:
                res.append(("test compiles: %s" % os.path.relpath(tgt, ROOT), False, str(ex)[:160]))
            continue
        ok, msg = probe(kind, tgt, sub)
        name = (tgt if kind == "module" else os.path.relpath(tgt, ROOT)) + (" " + sub if sub else "")
        if ok:
            res.append(("--help jax-free: %s" % name, True, ""))
        elif kind == "module":                           # a CLI without --help: the module must still import jax-free
            ok2, msg2 = import_probe(tgt)
            res.append(("import jax-free (no --help): %s" % name, ok2, "" if ok2 else msg2))
        else:
            res.append(("--help jax-free: %s" % name, False, msg))
    if "DRYRUN" in txt and bash:                         # the job's own dry-run mode: prints every command, runs nothing
        env = dict(os.environ, DRYRUN="1", STAGES="data train apriori loopdata train_loop inloop arms", MODELS="m",
                   DATA="d", EVAL="e", ROWS="r", OUT="o")
        r = subprocess.run([bash, slurm], capture_output=True, text=True, env=env, cwd=ROOT)
        res.append(("own DRYRUN=1 mode", r.returncode == 0, "%d command lines printed" % len(r.stdout.splitlines())
                    if r.returncode == 0 else r.stderr.strip()[-160:]))
    return res


def main():
    allok = True
    for s in SCRIPTS:
        print("== %s" % os.path.relpath(s, ROOT))
        for name, ok, msg in check(s):
            allok &= bool(ok)
            print("   %-4s %s%s" % ("ok" if ok else "FAIL", name, ("  (%s)" % msg) if msg else ""))
    print("== ALL PASS" if allok else "== FAILURES ABOVE")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
