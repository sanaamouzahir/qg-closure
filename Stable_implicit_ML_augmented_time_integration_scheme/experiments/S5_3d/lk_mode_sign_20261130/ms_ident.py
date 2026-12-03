"""ms_ident.py -- identity check: a (truncated) run folder vs a stored run folder of the same rung over the SAME steps.
Files: passes.csv, steps.csv, pieces.csv, solves.csv, solves_k.csv (nof's records) and hl_records/ledger_by_step.json.
Rows of the stored file with step <= the last step of the new run are compared row by row, in order; the counts must
match.  Every column present in EITHER file is compared (a column absent in one file and present in the other = a
difference; a key absent in both is equal), as exact strings, except the record-only timing columns (TIMING: wall clock
/ per-pass seconds / record time / utc).  Ledger: steps.<s> for every compared step must be equal as JSON.
Pure python (no JAX).
    python -B ms_ident.py --new DIR --stored DIR --out JSON [--steps S]
Exit 0 identical, 5 different, 2 missing files."""
import argparse
import csv
import json
import os
import re
import sys

FILES = ("passes.csv", "steps.csv", "pieces.csv", "solves.csv", "solves_k.csv")
TIMING = re.compile(r"(^wall|_wall|wall_|_s$|^rec_s$|^record_s$|utc|time_s|^t_wall|elapsed|fwd_s)")


def rows_of(p):
    with open(p, newline="") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def step_of(r):
    v = r.get("step")
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def compare_csv(pn, ps, last=None):
    cn, rn = rows_of(pn)
    cs, rs = rows_of(ps)
    if last is None:
        st = [step_of(r) for r in rn if step_of(r) is not None]
        last = max(st) if st else -1
    rs = [r for r in rs if step_of(r) is not None and step_of(r) <= last]
    rn = [r for r in rn if step_of(r) is not None and step_of(r) <= last]
    cols = sorted(set(cn) | set(cs))
    skipped = [c for c in cols if TIMING.search(c)]
    comp = [c for c in cols if c not in skipped]
    out = dict(rows_new=len(rn), rows_stored=len(rs), last_step=last, compared_cols=len(comp), skipped_cols=skipped,
               cols_only_new=sorted(set(cn) - set(cs)), cols_only_stored=sorted(set(cs) - set(cn)), diffs=[], n_diff=0)
    if len(rn) != len(rs):
        out["diffs"].append(dict(what="row count", new=len(rn), stored=len(rs)))
        out["n_diff"] += 1
    for i, (a, b) in enumerate(zip(rn, rs)):
        for c in comp:
            x, y = a.get(c), b.get(c)               # None = column absent in that file
            if x != y:
                out["n_diff"] += 1
                if len(out["diffs"]) < 20:
                    out["diffs"].append(dict(row=i, step=a.get("step"), col=c, new=x, stored=y))
    out["ok"] = out["n_diff"] == 0 and not out["cols_only_new"] and not out["cols_only_stored"]
    return out


def compare_ledger(pn, ps, last):
    a = json.load(open(pn)).get("steps") or {}
    b = json.load(open(ps)).get("steps") or {}
    keys = sorted({k for k in set(a) | set(b) if int(k) <= last}, key=int)
    bad = [k for k in keys if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True)]
    return dict(steps_compared=len(keys), n_diff=len(bad), first=bad[:10], ok=not bad and bool(keys))


def check(new, stored, steps=None):
    res = dict(new=new, stored=stored, files={}, rule=__doc__.split("\n")[1:6])
    miss = [f for f in FILES if not os.path.isfile(os.path.join(new, f)) or not os.path.isfile(os.path.join(stored, f))]
    if miss:
        res.update(ok=False, missing=miss)
        return res, 2
    last = None if steps is None else int(steps) - 1
    for f in FILES:
        res["files"][f] = compare_csv(os.path.join(new, f), os.path.join(stored, f), last)
    last = res["files"]["steps.csv"]["last_step"]
    ln, ls = (os.path.join(d, "hl_records", "ledger_by_step.json") for d in (new, stored))
    if os.path.isfile(ln) and os.path.isfile(ls):
        res["ledger_by_step"] = compare_ledger(ln, ls, last)
    else:
        res["ledger_by_step"] = dict(ok=False, why="missing", new=os.path.isfile(ln), stored=os.path.isfile(ls))
    res["ok"] = all(v["ok"] for v in res["files"].values()) and res["ledger_by_step"]["ok"] and \
        res["files"]["steps.csv"]["rows_new"] > 0
    return res, (0 if res["ok"] else 5)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args(argv)
    res, rc = check(a.new, a.stored, a.steps)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("[ms_ident] %s vs %s: %s" % (a.new, a.stored, "IDENTICAL" if rc == 0 else "DIFFERENT (rc %d)" % rc))
    return rc


if __name__ == "__main__":
    sys.exit(main())
