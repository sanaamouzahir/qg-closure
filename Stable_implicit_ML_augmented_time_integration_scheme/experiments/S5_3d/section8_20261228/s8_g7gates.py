"""s8_g7gates.py -- the three identity-pair gates of block G7 (group 66 of the combined job, tasks_66_g7gates.txt), moved
from the laptop queue (scratchpad g7c: iv_run.sh, ident.sh, h31id.sh) into the job on 30 Dec (Sanaa: laptop RAM too short).
ADDITIVE: a new module; every operand is an UNCHANGED entry point run as its own python process in its own folder; this
module only starts them and compares the files they wrote (L008: two independently produced operands, never a value
compared with itself).  Stdlib only at import (preflight).  Inside Slurm the laptop test switches (S8_TEST_*) are refused
by the entries, so the operands run at PRODUCTION size (L011: the gate runs the artifact that ships).

    python -B s8_g7gates.py pair --kind lref_a3|locked_pair|h31_preoff --out DIR [--before-tree T] [--before-sha S]

KINDS
  lref_a3      (laptop iv_run.sh) the L_ref A3 intent: s8_stage3.py vs s8_lref_entry.py stage3 with S8_LREF unset, task
               herm:50:8, both parts (lambda0, lambda0+mu); per operand 'stage' then 'child'.
  locked_pair  (laptop ident.sh) the locked switches-off pair: s8_stage3.py child vs s8_locked.py st3-child (S8_LOCKED
               unset), task herm:10:0, part lambda0+mu.
  h31_preoff   (laptop h31id.sh) HERM(3,1)/RL locked path, arm H0, K2, Courant 1.28, default env (no S8_BLOCKS /
               S8_H31_BLOCKS / S8_BLOCK_ALG / S8_BLOCK_CHOICE / S8_ROUNDOFF_PROBE): s8_cheap.py run on the BEFORE tree
               (--before-tree, deployed 9d3b20cd: no pre branch; its COMMIT.txt must say --before-sha) vs on this tree.
               The before operand's env: every value naming this tree's S5_CODE_ROOT is rewritten to the before tree.
PASS (every pair): both operands finished (rc 0, status ok / ok_halved), both wrote the final state, the state files are
  byte-identical (sha256), and the gated end.json fields are equal (lref_a3 / locked_pair: status err t_reached N
  halvings fail_reason counters ledger; h31_preoff: status eps_T t_reached counted_steps passes_per_step q_median q_max
  fallback_share counters ledger).  Every other differing end.json key is listed (not gated).  A degenerate pair (an
  operand missing, failed, or without a state) is a FAIL, never a pass.
RECORD: DIR/test.json {"ok": ..., "kind", "pairs": [...], "why": [...]} written LAST (the combo GATE=1 marker), never
  overwritten; operands under DIR/try<k>/ (k = 1 + earlier attempts: a crashed attempt is kept, the next one is fresh, so
  both operands of a comparison always come from the same attempt).  Deadline S8_DEADLINE: exit 4, no marker."""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "experiments/S5_3d/section8_20261228/"
PY = sys.executable
SCRUB = ("S8_LOCKED", "S8_LREF", "S8_BLOCKS", "S8_H31_BLOCKS", "S8_BLOCK_ALG", "S8_BLOCK_CHOICE", "S8_ROUNDOFF_PROBE",
         "PA_TEST_NO_OPTS", "PA_HERM_OPTS_SRC", "S8_TEST_NSCALE", "S8_TEST_TEND", "S8_TEST_MAXSTEPS", "S8_TEST_MAXIT",
         "S8_PART")
ST3_FIELDS = ("status", "err", "t_reached", "N", "halvings", "fail_reason", "counters", "ledger")
H31_FIELDS = ("status", "eps_T", "t_reached", "counted_steps", "passes_per_step", "q_median", "q_max", "fallback_share",
              "counters", "ledger")
NOISE = ("wall", "utc", "time", "argv", "pid", "host", "node", "path", "dir", "out", "file", "log", "job")
OK_STATUS = ("ok", "ok_halved")
TASK_A3, TASK_LOCKED = "herm:50:8", "herm:10:0"
H31 = dict(arm="H0", case="K2", courant="1.28")


def say(m):
    print("[s8_g7gates %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Deadline(Exception):
    pass


def code_root():
    return os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))


def base_env(part=None):
    env = {k: v for k, v in os.environ.items() if k not in SCRUB}
    env["S8_SERIAL"] = "1"
    if part:
        env["S8_PART"] = part
    return env


def run(argv, env, cwd, log, extra=None):
    """one operand step as its own process; Deadline when S8_DEADLINE is near"""
    dl = float(os.environ.get("S8_DEADLINE", "0") or 0)
    to = None
    if dl:
        to = dl - time.time() - 60.0
        if to <= 0:
            raise Deadline("no time left before S8_DEADLINE")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    t0 = time.time()
    with open(log, "a") as fh:
        fh.write("== %s %s\n" % (time.strftime("%FT%TZ", time.gmtime()), " ".join(argv)))
        fh.flush()
        try:
            p = subprocess.run(argv, env=env, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, timeout=to)
        except subprocess.TimeoutExpired:
            raise Deadline("operand stopped at the deadline: %s" % " ".join(argv[2:4]))
    rec = dict(argv=argv[1:], rc=p.returncode, wall_s=time.time() - t0)
    if extra:
        rec.update(extra)
    return rec


def end_fields(end, fields):
    return {k: end.get(k) for k in fields}


def other_diffs(ea, eb, fields):
    out = []
    for k in sorted(set(ea) | set(eb)):
        if k in fields or any(w in k.lower() for w in NOISE):
            continue
        if ea.get(k) != eb.get(k):
            out.append(k)
    return out


def compare(label, A, B, fields):
    """A, B: dict(rc, end (dict or None), state (path or None)); the pair verdict with its numbers"""
    why = []
    for nm, X in (("a", A), ("b", B)):
        if any(r.get("rc") != 0 for r in X["steps"]):
            why.append("%s: an operand step exited rc %s" % (nm, [r.get("rc") for r in X["steps"]]))
        if X["end"] is None:
            why.append("%s: no end.json" % nm)
        elif X["end"].get("status") not in OK_STATUS:
            why.append("%s: status %r (degenerate pair: not a pass)" % (nm, X["end"].get("status")))
        if not X["state"]:
            why.append("%s: no final state written" % nm)
    sa = sha256(A["state"]) if A["state"] else None
    sb = sha256(B["state"]) if B["state"] else None
    same_state = bool(sa and sb and sa == sb)
    if sa and sb and not same_state:
        why.append("final states differ (sha256 %s vs %s)" % (sa[:12], sb[:12]))
    fa = end_fields(A["end"] or {}, fields)
    fb = end_fields(B["end"] or {}, fields)
    bad = [k for k in fields if fa.get(k) != fb.get(k)]
    if A["end"] is not None and B["end"] is not None and bad:
        why.append("gated end.json fields differ: %s" % bad)
    rel_a = os.path.relpath(A["state"], A["dir"]) if A["state"] else None
    rel_b = os.path.relpath(B["state"], B["dir"]) if B["state"] else None
    if rel_a and rel_b and rel_a != rel_b:
        why.append("state written at different places (%s vs %s)" % (rel_a, rel_b))
    return dict(label=label, ok=not why, why=why, same_state=same_state,
                a=dict(dir=A["dir"], steps=A["steps"], state=rel_a, state_sha256=sa, fields=fa),
                b=dict(dir=B["dir"], steps=B["steps"], state=rel_b, state_sha256=sb, fields=fb),
                differing_fields_gated=bad, differing_other_keys=other_diffs(A["end"] or {}, B["end"] or {}, fields))


def st3_result(out):
    """the one finished Stage 3 row of an operand folder: runs/<rid>/end.json + the last attempt's state_tf.npy"""
    ends = sorted(glob.glob(os.path.join(out, "runs", "*", "end.json")))
    if len(ends) != 1:
        return None, None, "expected 1 finished row, found %d" % len(ends)
    rd = os.path.dirname(ends[0])
    att = sorted((int(os.path.basename(d)[1:]), d) for d in glob.glob(os.path.join(rd, "a*"))
                 if os.path.basename(d)[1:].isdigit())
    st = os.path.join(att[-1][1], "state_tf.npy") if att else None
    return rjson(ends[0]), (st if st and os.path.isfile(st) else None), None


def pair_stage3(kind, out, code):
    """lref_a3: (orig, wrap) for both parts; locked_pair: (direct, viaLocked) for lambda0+mu"""
    k8 = os.path.join(code, REL)
    st3 = [PY, "-B", k8 + "s8_stage3.py"]
    if kind == "lref_a3":                       # (arm, stage command, child command): the laptop iv_run.sh
        task, parts = TASK_A3, ("lambda0", "lambda0+mu")
        wrap = [PY, "-B", k8 + "s8_lref_entry.py", "stage3"]
        arms = (("orig", st3 + ["stage"], st3 + ["child"]), ("wrap", wrap + ["stage"], wrap + ["child"]))
    else:                                       # the laptop ident.sh (both stage by s8_stage3)
        task, parts = TASK_LOCKED, ("lambda0+mu",)
        arms = (("direct", st3 + ["stage"], st3 + ["child"]),
                ("viaLocked", st3 + ["stage"], [PY, "-B", k8 + "s8_locked.py", "st3-child"]))
    pairs = []
    for part in parts:
        tag = "L0" if part == "lambda0" else "L0mu"
        X = []
        for arm, stage_cmd, child_cmd in arms:
            d = os.path.join(out, "%s_%s" % (arm, tag))
            os.makedirs(d, exist_ok=True)
            env = base_env(part)
            log = os.path.join(d, "operand.log")
            steps = [run(stage_cmd + ["--out", d], env, code, log, dict(step="stage"))]
            steps.append(run(child_cmd + ["--out", d, "--task", task], env, code, log, dict(step="child")))
            end, st, err = st3_result(d)
            if err:
                steps.append(dict(step="collect", rc=1, why=err))
            X.append(dict(dir=d, steps=steps, end=end, state=st))
        pairs.append(compare("%s %s %s" % (kind, task, part), X[0], X[1], ST3_FIELDS))
    return pairs, {}


def tree_env(env, code, tree):
    """the before operand's environment: every value naming this tree's code root points at the before tree"""
    out = {}
    for k, v in env.items():
        out[k] = v.replace(code, tree) if code and code in v else v
    out["S5_CODE_ROOT"] = tree
    return out


def h31_result(d):
    end = rjson(os.path.join(d, "run", "end.json"))
    for rel in ("run/state_tf.npy", "run/lref_phase/state_tf.npy"):
        p = os.path.join(d, rel)
        if os.path.isfile(p):
            return end, p
    return end, None


def pair_h31(out, code, before, before_sha):
    meta = dict(before_tree=before, before_sha=before_sha, after_tree=code)
    why = []
    ct = os.path.join(before or "", "COMMIT.txt")
    line = ""
    if before and os.path.isfile(ct):
        with open(ct) as fh:
            line = fh.readline().strip()
    meta["before_commit_line"] = line
    if not before or line != "commit %s" % before_sha:
        why.append("before tree %r is not commit %s (COMMIT.txt: %r)" % (before, before_sha, line))
    if before and os.path.realpath(before) == os.path.realpath(code):
        why.append("before tree == this tree: the operands would not be independent")
    act = os.path.join(code, "COMMIT.txt")
    if os.path.isfile(act):
        with open(act) as fh:
            meta["after_commit_line"] = fh.readline().strip()
    if why:
        return [dict(label="h31_preoff", ok=False, why=why)], meta
    X = []
    for w, tree in (("before", before), ("after", code)):
        d = os.path.join(out, w)
        os.makedirs(d, exist_ok=True)
        env = base_env()
        env.pop("S8_SERIAL", None)
        env["S8_CHEAP"] = "on"
        if w == "before":
            env = tree_env(env, code, tree)
        meta["%s_env_tree_keys" % w] = sorted(k for k, v in env.items() if tree in v)
        argv = [PY, "-B", os.path.join(tree, REL, "s8_cheap.py"), "run", "--arm", H31["arm"], "--case", H31["case"],
                "--courant", H31["courant"], "--out", os.path.join(d, "run"), "--root", d]
        steps = [run(argv, env, tree, os.path.join(d, "operand.log"), dict(step="run", tree=tree))]
        end, st = h31_result(d)
        X.append(dict(dir=d, steps=steps, end=end, state=st))
    p = compare("h31_preoff H0 K2 C1.28 %s vs %s" % (before_sha[:8], meta.get("after_commit_line", "?")[7:15]),
                X[0], X[1], H31_FIELDS)
    for X_, nm in ((X[0], "a"), (X[1], "b")):
        e = X_["end"] or {}
        p[nm]["h31_choice"] = e.get("h31_choice")
        p[nm]["blocks"] = e.get("blocks")
    return [p], meta


def cmd_pair(a):
    tj = os.path.join(a.out, "test.json")
    if os.path.isfile(tj):
        say("done already: %s" % tj)
        return 0
    os.makedirs(a.out, exist_ok=True)
    k = 1 + sum(1 for x in os.listdir(a.out) if x.startswith("try") and x[3:].isdigit())
    tdir = os.path.join(a.out, "try%d" % k)
    os.makedirs(tdir)
    code = code_root()
    w0 = time.time()
    try:
        if a.kind in ("lref_a3", "locked_pair"):
            pairs, meta = pair_stage3(a.kind, tdir, code)
        elif a.kind == "h31_preoff":
            pairs, meta = pair_h31(tdir, code, a.before_tree, a.before_sha)
        else:
            raise SystemExit("s8_g7gates: unknown kind %s" % a.kind)
    except Deadline as ex:
        say("deadline: %s (no marker; the next segment starts a fresh try)" % ex)
        return 4
    ok = bool(pairs) and all(p.get("ok") for p in pairs)
    rec = dict(test="g7_%s" % a.kind, kind=a.kind, ok=ok, attempt=k, code_root=code, pairs=pairs, meta=meta,
               why=[w for p in pairs for w in p.get("why", [])], wall_s=time.time() - w0,
               utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"))
    wjson(tj, rec)
    say("gate %s: %s %s" % (a.kind, "OK" if ok else "FAILED", "; ".join(rec["why"])[:400]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pair",))
    ap.add_argument("--kind", required=True, choices=("lref_a3", "locked_pair", "h31_preoff"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--before-tree", dest="before_tree", default=None)
    ap.add_argument("--before-sha", dest="before_sha", default="9d3b20cddc0ba6a44133919ab834aa457c3e0b33")
    a = ap.parse_args(argv)
    return cmd_pair(a)


if __name__ == "__main__":
    sys.exit(main())
