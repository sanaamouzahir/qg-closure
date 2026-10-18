"""Snapshot the integrators package into a run folder (integrators spec section 5).

    python integrators/tools/new_run.py <run_folder>            copy + stamp (refuses if <run>/code/integrators exists)
    python integrators/tools/new_run.py <run_folder> --check    re-hash the run's snapshot against its stamp

Writes
  <run>/code/integrators/            the package (every file except caches, the agents' LOG.md / HANDOFF.md, the spec)
  <run>/code/INTEGRATORS_STAMP.txt   package VERSION, git commit (+ whether integrators/ had uncommitted changes),
                                     the source path, UTC time, sha256 of every copied file
  <run>/code/integrators_boot.py     import this first in the run's code: it puts <run>/code at sys.path[0], imports
                                     the SNAPSHOT (asserted: never the live integrators/), re-checks every sha256 of
                                     the stamp, and loads the run's own add-ons <run>/code/addon_*.py as switches
The copy is verified by re-reading the written files (sha256 of the bytes on disk vs the source bytes).  No file
outside <run>/code is written; nothing is deleted or overwritten.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone

TOOLS = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(TOOLS)
ROOT = os.path.dirname(PKG)
EXCLUDE_DIRS = {"__pycache__", "spec", ".pytest_cache"}
EXCLUDE_FILES = {"LOG.md", "HANDOFF.md"}
STAMP = "INTEGRATORS_STAMP.txt"

BOOT = '''"""Boot the integrators SNAPSHOT of this run (written by integrators/tools/new_run.py).  Import it first:
    import integrators_boot  (from this folder)  -> integrators_boot.addons, integrators_boot.VERSION
It refuses to run when the imported package is not this folder's snapshot or a file differs from the stamp."""
import hashlib
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if sys.path[:1] != [CODE]:
    sys.path.insert(0, CODE)
assert "integrators" not in sys.modules or os.path.dirname(os.path.dirname(os.path.abspath(
    sys.modules["integrators"].__file__))) == CODE, ("another integrators package was imported first",
                                                     sys.modules["integrators"].__file__)
import integrators  # noqa: E402
assert os.path.dirname(os.path.dirname(os.path.abspath(integrators.__file__))) == CODE, integrators.__file__


def _verify():
    n = 0
    for ln in open(os.path.join(CODE, "INTEGRATORS_STAMP.txt"), encoding="utf-8"):
        if not ln.startswith("sha256 "):
            continue
        _, want, rel = ln.rstrip("\\n").split(" ", 2)
        with open(os.path.join(CODE, "integrators", rel), "rb") as fh:
            got = hashlib.sha256(fh.read()).hexdigest()
        assert got == want, ("snapshot file differs from its stamp", rel, got, want)
        n += 1
    assert n > 0, "empty stamp"
    return n


N_VERIFIED = _verify()
VERSION = integrators.VERSION
from integrators.scheme import addons  # noqa: E402
RUN_ADDONS = addons.load_run_addons(CODE)
'''


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def package_files():
    out = []
    for d, dirs, files in os.walk(PKG):
        dirs[:] = sorted(x for x in dirs if x not in EXCLUDE_DIRS and not x.startswith("."))
        rel_d = os.path.relpath(d, PKG)
        for f in sorted(files):
            if f.endswith((".pyc", ".pyo")) or (rel_d == "." and f in EXCLUDE_FILES):
                continue
            out.append(os.path.normpath(os.path.join(rel_d, f)).replace(os.sep, "/"))
    return out


def git_info():
    def run(args):
        try:
            return subprocess.run(["git"] + args, cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as ex:                                       # noqa: BLE001
            return "unavailable (%s)" % type(ex).__name__
    head = run(["rev-parse", "HEAD"])
    dirty = run(["status", "--porcelain", "--", "integrators"])
    return head, ("yes: " + "; ".join(dirty.splitlines()[:20])) if dirty else "no"


def snapshot(run_dir):
    code = os.path.join(os.path.abspath(run_dir), "code")
    dst = os.path.join(code, "integrators")
    if os.path.exists(dst) or os.path.exists(os.path.join(code, STAMP)):
        raise SystemExit("refusing: %s already holds a snapshot (no overwrite)" % code)
    if os.path.commonpath([os.path.abspath(dst), PKG]) == PKG:
        raise SystemExit("refusing: the run folder is inside the package")
    files = package_files()
    assert "VERSION" in files and "scheme/rhem2.py" in files, files
    os.makedirs(dst)
    rows = []
    for rel in files:
        src = os.path.join(PKG, rel)
        out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(src, out)
        with open(src, "rb") as fh:
            s_src = sha256_bytes(fh.read())
        with open(out, "rb") as fh:
            s_out = sha256_bytes(fh.read())
        assert s_src == s_out, ("copy differs", rel)
        rows.append((s_out, rel))
    head, dirty = git_info()
    version = open(os.path.join(PKG, "VERSION"), encoding="utf-8").read().strip()
    lines = ["integrators snapshot", "version %s" % version, "git_commit %s" % head,
             "integrators_uncommitted_changes %s" % dirty, "source %s" % PKG,
             "created_utc %s" % datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "files %d" % len(rows)]
    lines += ["sha256 %s %s" % r for r in rows]
    with open(os.path.join(code, STAMP), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    boot = os.path.join(code, "integrators_boot.py")
    if not os.path.exists(boot):
        with open(boot, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(BOOT)
    return code, len(rows), version, head, dirty


def check(run_dir):
    code = os.path.join(os.path.abspath(run_dir), "code")
    n, bad = 0, []
    for ln in open(os.path.join(code, STAMP), encoding="utf-8"):
        if ln.startswith("sha256 "):
            _, want, rel = ln.rstrip("\n").split(" ", 2)
            with open(os.path.join(code, "integrators", rel), "rb") as fh:
                if sha256_bytes(fh.read()) != want:
                    bad.append(rel)
            n += 1
    return n, bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_folder")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.check:
        n, bad = check(a.run_folder)
        print("checked %d files, %d differ%s" % (n, len(bad), (": " + ", ".join(bad)) if bad else ""))
        return 1 if bad or n == 0 else 0
    code, n, version, head, dirty = snapshot(a.run_folder)
    print("snapshot %s: %d files, version %s, git %s, uncommitted integrators changes: %s"
          % (code, n, version, head, dirty))
    return 0


if __name__ == "__main__":
    sys.exit(main())
