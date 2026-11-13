"""pec_rcs.py -- the COMPONENT PRICE TABLES of the CFL x Peclet sweep (Sanaa 12 Nov, option A: per case the two anchors
and the middle heat level = rows 1, 3, 5 of each case, 6 tables; HERM only; its own job AFTER the HERM job).  A wrapper
around lowq_recost/code/rcs.py (byte copy of 65f87fd7's, blob e4137f69; NOT edited): in-process patches only --
  P1  rcs._stack -> ltj wired as the sweep's job ('pec': pec's ljc / ltj patches, the sweep's setup records) instead of
      ltj job '1' (the low-q TGV case);
  P2  rcs.CASE / CASE_OF -> the sweep label; rcs.SCHEMES -> HERM only (hfa arm g10p_plain at the row's CFL-0.4 rung);
      rcs.TFAMILIES / TSCHEME -> the HERM shifted-solve families only (G1 real, G2 complex); rcs.rk_step_keys -> {} (no
      RK3 / RK4 comparators in this sweep);
  P3  the sample states: n_gen = W (untimed RK3 at dt = h_RK3) instead of the low-q case's 26000.
Everything else is rcs.table as is: 5 sample states (start, W/4, W/2, 3W/4, T = the restored reference state), every
component timed in interleaved synchronised rounds, the shifted solves cold + warm at the HERM tolerances with the fits
t = a + b k (+ c r0), every price / f on the same state in the same session.  Output (under the sweep's OUT):
json/rcs/table/<label>.json, prices/rcs/<label>__hermes__feq.csv.  ONE process on the card at a time (rcs sets its own
MEM_FRACTION 0.95 at import: this job runs alone).
    <jax py> -B pec_rcs.py table --out OUT --work W --case PT1_64 [--cfl 0.4] [--reps R]
    python -B pec_rcs.py rows                                  (no jax) the 6 labels
Reprice (no jax, used by pec_report): reprice(row, out) -> dict of f-eq (all, ops) with the cell's own row table when
present, else the nearest calibrated row of the same case by Pi (labelled), else None.
Exit 0 ok; 1 failed; 2 refused."""
import argparse
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(CODE))
RCS_CODE = os.path.join(S5, "lowq_recost", "code")
RCS_BLOB = "e4137f69119607d678e10dd465d898064eecd6de"
TABLE_ROWS = {"TGV": (1, 3, 5), "KH": (1, 3, 5)}        # the two anchors + the middle heat level (KH: row 1 anchor, 3, 5)
TABLE_CFL = 0.4                                         # the rung whose dt the shifted-solve families are timed at


class Refused(Exception):
    pass


def table_labels():
    import pec as P
    return [P.label_of(c, r) for c in ("TGV", "KH") for r in TABLE_ROWS[c]]


def git_blob_sha(path):
    import hashlib
    b = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def load_rcs():
    if RCS_CODE not in sys.path:
        sys.path.insert(0, RCS_CODE)
    import rcs as R
    return R


PATCHES = []


def patch(R, label, n_mid):
    """P1-P3 (idempotent per process: one label per process)"""
    import pec as P
    L = P.L
    if "rcs_stack" not in PATCHES:
        def _stack_pec(real):
            L.STATE["cmd"] = "rcs"
            if real:
                L.wire(P.JOB)
            return L
        R._stack = _stack_pec
        PATCHES.append("rcs_stack")
    R.CASE = label
    R.CASE_OF[0] = label
    R.SCHEMES = {"hermes": dict(N=int(n_mid), runner="arm", arm=P.ARM, comparator=None, variant=None,
                                words="HERM: rhem3 preset g10p, plain Picard + halves (hfa arm %s), the row's CFL %g rung"
                                      % (P.ARM, TABLE_CFL))}
    R.TFAMILIES = tuple(x for x in R.TFAMILIES if x[1] == "hermes")
    R.TSCHEME = {"hermes": R.TSCHEME["hermes"]}
    R.rk_step_keys = lambda case, u, jax, dts: {}
    PATCHES.append("rcs: CASE %s, HERM N %d only, families %s" % (label, n_mid, [x[0] for x in R.TFAMILIES]))
    return R


def table(a):
    import pec as P
    import ljc
    if a.case not in table_labels():
        raise Refused("table: %s is not one of the table rows %s" % (a.case, table_labels()))
    R = load_rcs()
    sha = git_blob_sha(R.__file__)
    if sha != RCS_BLOB:
        raise Refused("rcs.py is not the 65f87fd7 blob %s (got %s)" % (RCS_BLOB, sha))
    root = os.environ.get("LTJ_CASE_ROOT")
    rec = ljc.load_record(root, a.case) if root else None
    if not (rec and rec.get("complete")):
        raise Refused("table %s: no complete setup record under LTJ_CASE_ROOT %r" % (a.case, root))
    n_mid = P.ns_for(rec, (a.cfl,))[0]
    patch(R, a.case, n_mid)
    ns = argparse.Namespace(out=a.out, work=a.work, reps=a.reps, n_gen=int(rec["window"]), rep_n=None)
    print("[pec_rcs] table %s: HERM N %d (CFL %g), n_gen %d, patches %s" % (a.case, n_mid, a.cfl, ns.n_gen, PATCHES),
          flush=True)
    rc = R.table(ns, real=True)
    tj = os.path.join(R.rroot(a.out), "table", "%s.json" % a.case)
    if rc == 0 and os.path.exists(tj):
        T = R.rjson(tj)
        T["pec"] = dict(label=a.case, cfl=a.cfl, N=n_mid, rcs_blob=sha, patches=list(PATCHES), kappa0=rec.get("kappa0"),
                        pi_start=rec.get("pi_start"))
        R.wjson(tj, T)
    return rc


# ------------------------------------------------------------------------------------------------ repricing (no jax)
def _tables(outs):
    R = load_rcs()
    tabs = {}
    for o in outs:
        d = os.path.join(R.rroot(o), "table")
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith(".json"):
                    T = R.rjson(os.path.join(d, fn))
                    if T.get("complete") and (T.get("feq_tables") or {}).get("hermes"):
                        tabs[fn[:-5]] = T
    return tabs


def reprice(row, outs, recs, cache={}):
    """f-eq of a stored HERM row with the component table: the row's own label table, else the nearest table of the same
    case by |log Pi| (labelled); rcs.cost_feq both conventions (all; ops = start excluded, bookkeeping dropped)"""
    import math
    R = load_rcs()
    key = tuple(outs)
    if key not in cache:
        cache[key] = _tables(outs)
    tabs = cache[key]
    lab = row["case"]
    fam = (recs.get(lab) or {}).get("case_family")
    pi = (recs.get(lab) or {}).get("pi_start")
    src = lab if lab in tabs else None
    if src is None and fam and pi:
        cand = [(abs(math.log(float(t["pec"]["pi_start"]) / float(pi))), k) for k, t in tabs.items()
                if (recs.get(k) or {}).get("case_family") == fam and (t.get("pec") or {}).get("pi_start")]
        src = min(cand)[1] if cand else None
    if src is None:
        return dict(feq_component=None, feq_component_ops=None, component_table=None,
                    component_table_note="no component table for this case yet (pec_rcs job)")
    tab = tabs[src]["feq_tables"]["hermes"]
    a_, m1 = R.cost_feq(row, tab, "hermes")
    o_, m2 = R.cost_feq(row, tab, "hermes", ops=True)
    return dict(feq_component=a_, feq_component_ops=o_, component_table=src,
                component_table_note="own row" if src == lab else "nearest row of the same case by Pi (%s)" % src,
                component_missing_keys=sorted(set(m1) | set(m2)))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("table", "rows"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--cfl", type=float, default=TABLE_CFL)
    ap.add_argument("--reps", default=None)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "rows":
            print(" ".join(table_labels()))
            return 0
        if not (a.out and a.work and a.case):
            raise Refused("table needs --out --work --case")
        return table(a)
    except Refused as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.path.insert(0, CODE)
    sys.exit(main())
