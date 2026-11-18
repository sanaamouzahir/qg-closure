"""bn_c3cmp.py -- check C3 (spec v1 §14): with the gate forced closed, the HERMES class (bn_run --bn-mode closed)
reproduces HERM (cs_solver / wp_solver HERM, arm plain) BIT FOR BIT on the same case, N and --max-steps.  No jax.
Compared: every column the two runs' passes.csv / solves.csv / steps.csv have in COMMON, except timing and the
record-only columns listed in RECORD_ONLY (columns a net arm fills by construction: arm label, gate rate, net flags);
plus row.json ledger, ledger_by_comp, nsteps, nsubfb, t_end, and the per-step accepted-state field means.
Columns present in only one run are listed (never silently ignored).
    python -B bn_c3cmp.py --herm DIR_HERM --bn DIR_BN [--json OUT]       exit 0 identical, 4 differ, 2 unreadable"""
import argparse
import csv
import json
import os
import sys

TIMING_PREFIX = ("wall",)
TIMING = {"net_fwd_s", "rec_s", "record_s", "t_wall"}
RECORD_ONLY = {"arm", "q_phi", "q_in", "q_in_fed", "q_D", "q_d", "q_stop", "nd_stop", "net_on", "gate_open", "cross_l",
               "act", "n_nn", "n_net", "n_gate_open", "net_calls", "net_calls_attempts", "net_calls_pieces",
               "net_calls_ledger", "gate_opens", "q_phi_list", "q_D_list", "c", "c_over_d", "phi_pre", "g1_net_skipped",
               "g3_scale", "net_c_mean_raw", "net_d_mean", "f3_D_floor", "f3_d_floor", "c_mean", "c_mean_raw",
               "c_mean_after", "D_share", "theta_fired", "theta_fired_any", "saved",
               "piece_floor_reads"}   # the label of rhem4's piece-floor SETTING ('' without a net, 'D' in the net class);
                                      # added 18 Nov after job 29560721: only differing column, all 40 KH piece rows equal
                                      # in every numeric column
ROW_KEYS = ("ledger", "ledger_by_comp", "nsteps", "nsubfb", "t_end", "status", "halvings")


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def cmp_csv(pa, pb):
    A, B = rows(pa), rows(pb)
    ca, cb = set(A[0]) if A else set(), set(B[0]) if B else set()
    drop = lambda k: k in TIMING or k in RECORD_ONLY or k.startswith(TIMING_PREFIX)   # noqa: E731
    common = sorted(k for k in ca & cb if not drop(k))
    out = dict(n_a=len(A), n_b=len(B), only_herm=sorted(ca - cb), only_bn=sorted(cb - ca), compared=common, diff=[])
    if len(A) != len(B):
        out["diff"].append("row count %d vs %d" % (len(A), len(B)))
        return out
    for i, (a, b) in enumerate(zip(A, B)):
        for k in common:
            if a[k] != b[k]:
                out["diff"].append("row %d col %s: %r vs %r" % (i, k, a[k][:80], b[k][:80]))
                if len(out["diff"]) > 20:
                    return out
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--herm", required=True)
    ap.add_argument("--bn", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = dict(herm=a.herm, bn=a.bn, files={}, row={})
    try:
        for f in ("passes.csv", "solves.csv", "steps.csv", "pieces.csv"):
            res["files"][f] = cmp_csv(os.path.join(a.herm, f), os.path.join(a.bn, f))
        ra = json.load(open(os.path.join(a.herm, "row.json")))
        rb = json.load(open(os.path.join(a.bn, "row.json")))
    except (OSError, ValueError, IndexError) as ex:
        res["error"] = "%s: %s" % (type(ex).__name__, ex)
        print(json.dumps(res, indent=1, default=str))
        return 2
    for k in ROW_KEYS:
        res["row"][k] = ra.get(k) == rb.get(k)
    n_rows = sum(v["n_a"] for v in res["files"].values())
    ok = all(not v["diff"] for v in res["files"].values()) and all(res["row"].values()) and n_rows > 0
    res["identical"] = ok
    res["n_rows_compared"] = n_rows
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    print("C3 %s: %s vs %s (%d rows; row keys %s)" % ("IDENTICAL" if ok else "DIFFERS", a.herm, a.bn, n_rows,
                                                     res["row"]))
    for f, v in res["files"].items():
        print("  %s: compared %d cols, only HERM %s, only BN %s, diffs %s" % (f, len(v["compared"]), v["only_herm"],
                                                                          v["only_bn"], v["diff"][:5]))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
