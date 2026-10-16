"""PREFLIGHT of a runner queue against the runner's REAL option path, on the bytes where it will run (machine check,
second-occurrence rule, 2026-10-16).

Why: two queue/runner mismatches in one night.
  - WINS (2026-10-14 night): queue_R_wins.txt ids refused by the deployed e31_run.py (65 of 67; the WINS tokens were
    not wired in the runner read at 21:5x).
  - X3e1 (job 26002024, 2026-10-16): OURS|H1_128|x450|base+e36+e1f001 crashed the chain with AssertionError at
    e31_run_x3.py:2711.  The runner knew the token, but ORCD's WINS/wins_arms.py (81ec955a) did not.  The pre-launch
    "dry parse" called parse() only, and on the laptop, whose module was new.
  A check that does not exercise the option path, or does not run on the deployed files, cannot catch either.

What it does: for every id of the queue (or of --ids), in a FRESH python process (the runner chains use one per
entry), import the runner from its own directory and call run_entry(id) with side-effect stubs:
  done -> False (every listed id is checked, recorded or not), write -> captured (never written),
  claim / attempts_bump / setup_process -> raise Reached (the id passed every option check; nothing claimed, no
  attempt counted, no GPU or jax touched).
An id PASSES if it reaches a stub, or returns after a captured deterministic record (e.g. TIGHT -> not_run).  It
FAILS on any exception (AssertionError, ValueError, ImportError, ...).  The loaded repo modules and their sha256 are
listed per id, so the manifest of what actually ran is in the log.
  --expect PATH=SHA256  (repeatable; PATH relative to the runner's directory): the file on disk must have that sha
                        (prefix of >= 8 hex digits allowed).  Use it for every file the queue's tokens import.
  --block-jax           any attempt to import jax raises ImportError in the child (login-node safety).
  --override MOD=PATH   TEST ONLY: preload PATH as module MOD (reproduces a stale deployed module locally).
Exit 0 = PASS (every id), 5 = FAIL (any id, or any --expect mismatch), 2 = usage.
    python preflight_queue.py --runner e31_run_x3v2.py --queue queue_R_x3_e1sweep_v2.txt --block-jax \
        --expect WINS/wins_arms_x3v2.py=c008bbdd ...
Never writes anything (stdout only).  Pure python; jax never imported with --block-jax.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

CHILD = r'''
import importlib.util, json, os, sys, hashlib
cwd, runner, eid, block, overrides, root = %(cwd)r, %(runner)r, %(eid)r, %(block)r, %(overrides)r, %(root)r
os.chdir(cwd); sys.path.insert(0, cwd)
class Reached(Exception):
    pass
if block:
    class _NoJax:
        def find_spec(self, name, path=None, target=None):
            if name == "jax" or name.startswith("jax.") or name == "jaxlib" or name.startswith("jaxlib."):
                raise ImportError("preflight --block-jax: import of %%s refused" %% name)
            return None
    sys.meta_path.insert(0, _NoJax())
for mod, path in overrides:
    spec = importlib.util.spec_from_file_location(mod, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.modules[mod] = m
res = {"eid": eid}
try:
    spec = importlib.util.spec_from_file_location("preflight_runner", os.path.join(cwd, runner))
    R = importlib.util.module_from_spec(spec); sys.modules["preflight_runner"] = R; spec.loader.exec_module(R)
    W = []
    def _reach(tag):
        def f(*a, **k):
            raise Reached(tag)
        return f
    R.done = lambda e: False
    R.write = lambda e, row: W.append({"status": (row or {}).get("status")})
    R.claim = _reach("claim")
    R.attempts_bump = _reach("attempts_bump")
    R.setup_process = _reach("setup_process")
    try:
        R.parse(eid)
        rc = R.run_entry(eid)
        res["reached"] = "returned %%r" %% (rc,)
        res["ok"] = bool(W)
        res["writes"] = W
    except Reached as ex:
        res["reached"] = "stub:%%s" %% ex.args[0]
        res["ok"] = True
except BaseException as ex:
    import traceback
    tb = traceback.extract_tb(ex.__traceback__)
    where = ["%%s:%%d" %% (os.path.basename(f.filename), f.lineno) for f in tb[-3:]]
    res["reached"] = "REFUSED %%s: %%s" %% (type(ex).__name__, str(ex)[:300])
    res["where"] = where
    res["ok"] = False
res["jax_imported"] = "jax" in sys.modules
mods = {}
for name, m in list(sys.modules.items()):
    f = getattr(m, "__file__", None)
    if f and os.path.abspath(f).startswith(root) and f.endswith(".py"):
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()[:8]
        mods[os.path.relpath(os.path.abspath(f), cwd).replace(os.sep, "/")] = h
res["repo_modules"] = dict(sorted(mods.items()))
print("PREFLIGHT_RESULT " + json.dumps(res))
'''


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def queue_ids(p):
    return [x.split("#")[0].strip() for x in open(p, encoding="utf-8", errors="replace") if x.split("#")[0].strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runner", required=True, help="runner file (its directory is the working directory)")
    ap.add_argument("--queue", help="queue file (relative to the runner's directory or absolute)")
    ap.add_argument("--ids", nargs="*", default=[], help="explicit ids (instead of / in addition to --queue)")
    ap.add_argument("--expect", action="append", default=[], help="PATH=SHA256 (relative to the runner dir)")
    ap.add_argument("--block-jax", action="store_true")
    ap.add_argument("--override", action="append", default=[], help="TEST ONLY: MOD=PATH preloaded")
    ap.add_argument("--expect-fail", action="store_true", help="TEST ONLY: invert the verdict (negative controls)")
    ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args(argv)
    runner = os.path.abspath(a.runner)
    cwd = os.path.dirname(runner)
    root = os.path.abspath(os.path.join(cwd, "..", "..", ".."))      # repo root (experiments/<study>/code/..)
    if not os.path.exists(runner):
        print("PREFLIGHT usage: no runner %s" % runner)
        return 2
    ids = list(a.ids)
    if a.queue:
        qp = a.queue if os.path.isabs(a.queue) else os.path.join(cwd, a.queue)
        ids += queue_ids(qp)
        print("PREFLIGHT queue %s sha256 %s (%d ids)" % (a.queue, sha_file(qp), len(ids)))
    if not ids:
        print("PREFLIGHT usage: no ids")
        return 2
    print("PREFLIGHT runner %s sha256 %s" % (os.path.basename(runner), sha_file(runner)))
    bad = 0
    for ex in a.expect:
        p, want = ex.split("=", 1)
        fp = os.path.join(cwd, p)
        got = sha_file(fp) if os.path.exists(fp) else "MISSING"
        ok = len(want) >= 8 and got.startswith(want)
        bad += 0 if ok else 1
        print("PREFLIGHT expect %s %s %s (want %s)" % ("OK  " if ok else "FAIL", p, got[:16], want[:16]))
    overrides = [tuple(o.split("=", 1)) for o in a.override]
    env = dict(os.environ)
    env.setdefault("E31_LANE", "R")
    if a.block_jax:
        env["JAX_PLATFORMS"] = "cpu"
    for eid in ids:
        code = CHILD % {"cwd": cwd, "runner": os.path.basename(runner), "eid": eid, "block": a.block_jax,
                        "overrides": overrides, "root": root}
        try:
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                               timeout=a.timeout)
            line = [x for x in p.stdout.splitlines() if x.startswith("PREFLIGHT_RESULT ")]
            r = json.loads(line[-1][len("PREFLIGHT_RESULT "):]) if line else \
                {"eid": eid, "ok": False, "reached": "CHILD DIED rc %s: %s" % (p.returncode, (p.stderr or p.stdout)[-400:])}
        except subprocess.TimeoutExpired:
            r = {"eid": eid, "ok": False, "reached": "TIMEOUT"}
        if a.block_jax and r.get("jax_imported"):
            r["ok"], r["reached"] = False, r["reached"] + " (jax imported)"
        bad += 0 if r["ok"] else 1
        print("PREFLIGHT %s %s -> %s%s" % ("PASS" if r["ok"] else "FAIL", eid, r["reached"],
                                           ("  at " + " < ".join(reversed(r["where"]))) if r.get("where") else ""))
        print("PREFLIGHT   modules %s" % json.dumps(r.get("repo_modules", {})))
    verdict = bad == 0
    if a.expect_fail:
        print("PREFLIGHT NEGATIVE CONTROL: %s (expected failures %s)" % ("OK" if not verdict else "NOT REFUSED",
                                                                       "seen" if not verdict else "missing"))
        return 0 if not verdict else 5
    print("PREFLIGHT %s: %d ids, %d failure(s)" % ("PASS" if verdict else "FAIL", len(ids), bad))
    return 0 if verdict else 5


if __name__ == "__main__":
    sys.exit(main())
