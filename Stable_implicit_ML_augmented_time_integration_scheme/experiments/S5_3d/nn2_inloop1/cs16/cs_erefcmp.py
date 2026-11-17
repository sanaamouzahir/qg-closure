"""cs_erefcmp.py -- the Eref smoke's comparison (no jax).  Per (arm, case, N) three short runs under SMOKE/<variant>/:
'base' (cs_solver.py), 'off' (cs_solver_eref.py, CS_PIECE_EREF=off), 'on' (=on).  Checks: off == base BIT FOR BIT on
passes.csv / pieces.csv / steps.csv (timing columns dropped) and the row ledger; on: pieces, cs_eref_none / some,
cs_piece_theta, stop kinds, passes per piece (mean / max), side by side with off.  Writes SMOKE/eref_smoke.md / .json.
    python -B cs_erefcmp.py --smoke SMOKE"""
import csv
import glob
import json
import os
import statistics
import sys

TIMING = {"wall_pass_s", "net_fwd_s", "rec_s", "record_s", "wall_s", "wall_step_s", "t_wall", "wall"}   # record_s: 17 Nov fix (timing; job 29456263 false FAIL)


def rows(p):
    try:
        R = list(csv.DictReader(open(p, newline="")))
    except OSError:
        return None
    return [{k: v for k, v in r.items() if k not in TIMING and not k.startswith("wall")} for r in R]


def run_dir(smoke, var, arm, case, N):
    a = "plain" if arm == "HERM" else "IL2"
    return os.path.join(smoke, var, arm, case, "N%04d" % N, a + "_smoke")


def stats(d):
    rw = json.load(open(os.path.join(d, "row.json")))
    sm = json.load(open(os.path.join(d, "summary.json")))
    pcs = rows(os.path.join(d, "pieces.csv")) or []
    np_ = [int(float(r["npass"])) for r in pcs if r.get("npass") not in (None, "")]
    kinds = {}
    for r in pcs:
        kinds[r.get("stop_kind") or "none"] = kinds.get(r.get("stop_kind") or "none", 0) + 1
    v3 = rw.get("v3_counters") or {}
    return dict(n_pieces=sm.get("n_pieces"), pieces_rows=len(pcs), stop_kinds=kinds,
                passes_per_piece_mean=(statistics.mean(np_) if np_ else None), passes_per_piece_max=max(np_, default=None),
                cs_eref_none=v3.get("cs_eref_none"), cs_eref_some=v3.get("cs_eref_some"),
                cs_piece_theta=v3.get("cs_piece_theta"), passes_total=sm.get("passes_total"),
                src={k[7:]: v for k, v in v3.items() if k.startswith("cs_src_")},
                full_rejected=sm.get("full_attempts_rejected"), n_full_attempts=sm.get("n_full_attempts"), rc=sm.get("rc"))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    smoke = argv[argv.index("--smoke") + 1]
    out, md = [], ["| arm | case | N | off == base | pieces off / on | e_ref none / some (on) | theta stops (on) | "
                   "passes per piece off / on (mean, max) | stop kinds on | e_ref source counts (on) |", "|" + "---|" * 10]
    for d in sorted(glob.glob(os.path.join(smoke, "on", "*", "*", "N*"))):
        arm, case, N = d.split(os.sep)[-3], d.split(os.sep)[-2], int(d.split(os.sep)[-1][1:])
        rec = dict(arm=arm, case=case, N=N)
        db, do, dn = (run_dir(smoke, v, arm, case, N) for v in ("base", "off", "on"))
        same = True
        for f in ("passes.csv", "pieces.csv", "steps.csv"):
            a, b = rows(os.path.join(db, f)), rows(os.path.join(do, f))
            ok = a is not None and a == b
            rec["identical_" + f] = ok
            same = same and ok
        try:
            la = json.load(open(os.path.join(db, "row.json"))).get("ledger")
            lb = json.load(open(os.path.join(do, "row.json"))).get("ledger")
            rec["identical_ledger"] = la == lb
            same = same and la == lb
        except (OSError, ValueError):
            rec["identical_ledger"] = False
            same = False
        rec["off_bit_identical"] = same
        try:
            rec["off"], rec["on"] = stats(do), stats(dn)
        except (OSError, ValueError) as ex:
            rec["error"] = str(ex)
        out.append(rec)
        if "on" in rec:
            f, n = rec["off"], rec["on"]
            md.append("| %s | %s | %d | %s | %s / %s | %s / %s | %s | %.2f, %s / %.2f, %s | %s | %s |" % (
                arm, case, N, same, f["n_pieces"], n["n_pieces"], n["cs_eref_none"], n["cs_eref_some"],
                n["cs_piece_theta"], f["passes_per_piece_mean"] or 0, f["passes_per_piece_max"],
                n["passes_per_piece_mean"] or 0, n["passes_per_piece_max"], n["stop_kinds"], n["src"]))
    json.dump(out, open(os.path.join(smoke, "eref_smoke.json"), "w"), indent=1)
    open(os.path.join(smoke, "eref_smoke.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return 0 if out and all(r.get("off_bit_identical") for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
