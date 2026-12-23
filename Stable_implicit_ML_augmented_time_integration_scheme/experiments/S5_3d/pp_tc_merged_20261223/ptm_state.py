"""ptm_state.py -- the decisions of the merged job ptm_job.slurm (Sanaa 23 Dec: the 2-D price-table job and the TGV
training-case comparator job as ONE job).  Stdlib only, no jax, reads/writes json and sha256 only.  ADDITIVE (new folder).
The two jobs run UNCHANGED, each from its own deployed tree:
  phase 1  pp  = paa_price_tables_20261222/pp_job.slurm (tree PP_TREE), OUT = PP_OUT, ALONE on the card, FIRST
  phase 2  tc  = tgv_train_cmp_20261222/tc_job.slurm   (tree TC_TREE), OUT = TC_OUT (its own phase markers resume it)
Skip-if-done of phase 1, read from the outputs pp_job.slurm already writes:
  DONE   = PP_OUT/TABLES_SHA256.txt exists (written only after the 7-case loop and the check)
           AND PP_OUT/checks/check.json says ok true AND every tables/<case>__main.json says complete true
  inside a rerun pp_table.py itself skips every table whose json says complete (pp_table.table, first lines); a case
  cut by a requeue wrote nothing (its json is written once, at the end, atomically) and is timed again from its start.
  FAILED = the wrapper's own marker M_OUT/done/pp_phase.json status 'failed' (pp_job.slurm returned rc != 0 without a
           signal): FINAL, never retried by a later segment (no repeated re-timing; the main session decides).
Commands (exit codes in brackets):
  pp-decide --m-out M --pp-out P          prints the per-case state and the decision [0 skip, 10 run]
  pp-mark   --m-out M --pp-out P --rc RC  records the phase result after pp_job.slurm returned (not on a signal) [0]
  tc-status --tc-out T                    prints tc_job.py's phase markers (OUT/done/phase_<p>.json) [0]
  plan      --m-out M --pp-out P --tc-out T   the phase order + every skip decision, nothing run [0]
  stamp     --m-out M --root-m R --root-pp R --root-tc R --tree-m S --tree-pp S --tree-tc S
            first segment: writes M_OUT/PROVENANCE.json + M_OUT/CODE_SHA256_merged.txt (sha256 of every file of the three
            folders); later segments: checks the trees and every sha [0 ok, 2 mismatch]"""
import argparse
import hashlib
import json
import os
import sys
import time

CASES_ORDER = ("C4", "C5", "C2", "C3", "V1", "C1", "C0")          # pp_job.slurm's loop order
TC_PHASES = ("stage", "smoke", "runs", "tables", "price", "report")  # tc_job.py all
SUB = "experiments/S5_3d"
FOLDERS = dict(m="pp_tc_merged_20261223", pp="paa_price_tables_20261222", tc="tgv_train_cmp_20261222")


def say(m):
    print("[ptm %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1)
    os.replace(t, p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seg():
    return dict(job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT", "0"),
                utc=time.strftime("%FT%TZ", time.gmtime()))


# ------------------------------------------------------------------------------------------------ phase 1: price tables
def pp_cases(pp_out):
    """{case: 'complete' | 'not_alone' | 'partial' | 'missing'} from PP_OUT/tables (pp_table.table's own files)"""
    st = {}
    for c in CASES_ORDER:
        tj = os.path.join(pp_out, "tables", "%s__main.json" % c)
        T = rjson(tj)
        if isinstance(T, dict) and T.get("complete") and not T.get("dry"):
            st[c] = "complete"
        elif os.path.exists(tj + ".not_alone.json"):
            st[c] = "not_alone"
        elif os.path.exists(tj):
            st[c] = "partial"
        else:
            st[c] = "missing"
    return st


def pp_done(pp_out):
    """(done, why): DONE only from pp_job.slurm's own end products"""
    why = []
    st = pp_cases(pp_out)
    if any(v != "complete" for v in st.values()):
        why.append("tables not complete: %s" % sorted(c for c, v in st.items() if v != "complete"))
    ck = rjson(os.path.join(pp_out, "checks", "check.json"))
    if not (isinstance(ck, dict) and ck.get("ok") is True):
        why.append("checks/check.json %s" % ("absent" if ck is None else "not ok"))
    if not os.path.isfile(os.path.join(pp_out, "TABLES_SHA256.txt")):
        why.append("TABLES_SHA256.txt absent")
    return (not why), why


def pp_marker(m_out):
    return rjson(os.path.join(m_out, "done", "pp_phase.json"))


def pp_decide(m_out, pp_out, quiet=False):
    """(run?, text lines)"""
    lines = []
    st = pp_cases(pp_out)
    lines.append("pp tables: " + " ".join("%s=%s" % (c, st[c]) for c in CASES_ORDER))
    dry = rjson(os.path.join(pp_out, "tables", "C4__dry.json"))
    lines.append("pp dry pass C4: %s" % ("complete (skipped by pp_table.py)" if isinstance(dry, dict) and dry.get("complete")
                                         else "to run"))
    done, why = pp_done(pp_out)
    mk = pp_marker(m_out)
    if done:
        lines.append("PP DECISION: SKIP (done: 7/7 tables complete, check ok, TABLES_SHA256.txt present)")
        return False, lines
    if isinstance(mk, dict) and mk.get("status") == "failed":
        lines.append("PP DECISION: SKIP (FAILED, final: rc %s at job %s segment %s; not retried)"
                     % (mk.get("rc"), mk.get("job"), mk.get("segment")))
        return False, lines
    n = sum(v == "complete" for v in st.values())
    todo = [c for c in CASES_ORDER if st[c] != "complete"]
    lines.append("PP DECISION: RUN alone, before any TGV work (%d/7 tables complete and NOT re-timed; to time: %s; %s)"
                 % (n, " ".join(todo) or "none (check only)", "; ".join(why)))
    return True, lines


def cmd_pp_decide(a):
    run, lines = pp_decide(a.m_out, a.pp_out)
    for ln in lines:
        say(ln)
    return 10 if run else 0


def cmd_pp_mark(a):
    done, why = pp_done(a.pp_out)
    ok = (a.rc == 0 and done)
    rec = dict(seg(), status="done" if ok else "failed", rc=a.rc, why=why, cases=pp_cases(a.pp_out),
               check_sha256=(sha(os.path.join(a.pp_out, "checks", "check.json"))
                             if os.path.isfile(os.path.join(a.pp_out, "checks", "check.json")) else None))
    wjson(os.path.join(a.m_out, "done", "pp_phase.json"), rec)
    say("pp phase %s (rc %d%s)" % (rec["status"].upper(), a.rc, "; " + "; ".join(why) if why else ""))
    return 0


# ------------------------------------------------------------------------------------------------ phase 2: TGV comparator
def tc_status(tc_out):
    lines = []
    for ph in TC_PHASES:
        r = rjson(os.path.join(tc_out, "done", "phase_%s.json" % ph))
        if r is None:
            s = "to run"
        elif r.get("ok"):
            s = "ok (skipped by tc_job.py)" if ph != "runs" else "ok (re-entered; finished run records read, never rerun)"
        else:
            s = "recorded not ok (rerun by tc_job.py)"
        lines.append("tc phase %-6s %s" % (ph, s))
    lines.append("TC DECISION: RUN tc_job.slurm (always; its own markers decide inside)")
    return lines


def cmd_tc_status(a):
    for ln in tc_status(a.tc_out):
        say(ln)
    return 0


def cmd_plan(a):
    say("PLAN (nothing is run): segment order = gates -> stamp -> [1] pp alone -> [2] tc")
    prov = os.path.join(a.m_out, "PROVENANCE.json")
    say("[0] stamp: %s" % ("verify trees + CODE_SHA256_merged.txt" if os.path.isfile(prov) else "first segment: write"))
    run, lines = pp_decide(a.m_out, a.pp_out)
    for ln in lines:
        say("[1] " + ln)
    for ln in tc_status(a.tc_out):
        say("[2] " + ln)
    return 0


# ------------------------------------------------------------------------------------------------ provenance
def code_files(roots):
    out = []
    for key in ("m", "pp", "tc"):
        d = os.path.join(roots[key], SUB, FOLDERS[key])
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if os.path.isfile(p) and not n.endswith(".pyc"):
                out.append(p)
    return out


def cmd_stamp(a):
    roots = dict(m=a.root_m, pp=a.root_pp, tc=a.root_tc)
    trees = dict(m=a.tree_m, pp=a.tree_pp, tc=a.tree_tc)
    prov = os.path.join(a.m_out, "PROVENANCE.json")
    shaf = os.path.join(a.m_out, "CODE_SHA256_merged.txt")
    P = rjson(prov)
    if P is None:
        files = code_files(roots)
        os.makedirs(a.m_out, exist_ok=True)
        with open(shaf + ".tmp", "w") as fh:
            for p in files:
                fh.write("%s  %s\n" % (sha(p), p))
        os.replace(shaf + ".tmp", shaf)
        wjson(prov, dict(seg(), trees=trees, roots=roots, folders=FOLDERS, n_files=len(files),
                         code_sha256_file=shaf, code_sha256_file_sha256=sha(shaf)))
        say("stamp written: trees m %s pp %s tc %s, %d files" % (trees["m"], trees["pp"], trees["tc"], len(files)))
        return 0
    bad = []
    if P.get("trees") != trees:
        bad.append("trees %s != stamped %s" % (trees, P.get("trees")))
    rows = []
    try:
        with open(shaf) as fh:
            rows = [ln.rstrip("\n").split("  ", 1) for ln in fh if ln.strip()]
    except OSError as ex:
        bad.append("sha list: %s" % ex)
    if not rows:
        bad.append("sha list empty")
    for h, p in rows:
        try:
            if sha(p) != h:
                bad.append("sha differs: %s" % p)
        except OSError:
            bad.append("missing: %s" % p)
    if bad:
        say("STAMP MISMATCH: %s" % "; ".join(bad[:10]))
        return 2
    say("stamp verified: %d files, trees unchanged" % len(rows))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pp-decide", "pp-mark", "tc-status", "plan", "stamp"))
    ap.add_argument("--m-out")
    ap.add_argument("--pp-out")
    ap.add_argument("--tc-out")
    ap.add_argument("--rc", type=int)
    for k in ("m", "pp", "tc"):
        ap.add_argument("--root-%s" % k)
        ap.add_argument("--tree-%s" % k)
    a = ap.parse_args(argv)
    need = {"pp-decide": ("m_out", "pp_out"), "pp-mark": ("m_out", "pp_out", "rc"), "tc-status": ("tc_out",),
            "plan": ("m_out", "pp_out", "tc_out"),
            "stamp": ("m_out", "root_m", "root_pp", "root_tc", "tree_m", "tree_pp", "tree_tc")}[a.cmd]
    miss = [k for k in need if getattr(a, k) is None]
    if miss:
        raise SystemExit("ptm_state %s: missing %s" % (a.cmd, miss))
    return {"pp-decide": cmd_pp_decide, "pp-mark": cmd_pp_mark, "tc-status": cmd_tc_status, "plan": cmd_plan,
            "stamp": cmd_stamp}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
