"""wp_report4.py -- wp_report3.py (unchanged) + the leftover-solve repair (incident 16 Nov, job 29362856).
wp_solvek.flush records the solves still in prob.solves at the end of a run but does not clear them, so after a run that
BROKE mid-step (its last step's solves never taken) the next run of the same comparator process picks those records up
in its first take() call: its solves_k check fails (e.g. ARK4 warm KH N 65: 330 records vs 325 in the ledger) and
wp_report priced it by kbar.  Repair, checked: for a comparator run whose check failed, drop the records of take-call 0
that precede the run's own first step ONLY when the remaining records then pass wp_solvek.check against the run's
ledger exactly (count and sum k + r0 per kind); else the kbar pricing stays (flagged).  Commands as wp_report.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_report as WR  # noqa: E402
import wp_report3  # noqa: E402,F401  (installs report2 + report3 on WR)
import wp_solvek as SK  # noqa: E402

_read0 = SK.read
REPAIRS = []


def repaired(d, name):
    """the run's records, with take-call 0's leftover prefix dropped when that makes the ledger check pass"""
    rs = _read0(d, name)
    N = int(name[1:6]) if name.startswith("N") else None
    if N is None:
        return rs
    row = WR.rjson(os.path.join(d, "N%05d.json" % N), {}) or {}
    led = row.get("ledger") or {}
    if SK.check(rs, led, None)["ok"]:
        return rs
    first = [r for r in rs if r["take_call"] == 0]
    rest = [r for r in rs if r["take_call"] != 0]
    for cut in range(1, len(first) + 1):
        cand = first[cut:] + rest
        if SK.check(cand, led, None)["ok"]:
            REPAIRS.append(dict(dir=d, N=N, dropped=cut, kept=len(cand)))
            return cand
    return rs


SK.read = repaired
_new_rows3 = WR.new_rows


def new_rows(out, P, case, T, ag):
    """comparator runs whose stored check failed: retried with the repaired records (sol passed through read)"""
    import json
    for t in P["tasks"]:
        if t["case"] != case or t["kind"] != "cmp":
            continue
        d = os.path.join(out, "cmp", "%s__%s" % (t["scheme"], t["variant"]), case)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not (f.endswith("_wp.json") and f.startswith("N")):
                continue
            p = os.path.join(d, f)
            w = WR.rjson(p, {}) or {}
            if (w.get("solves_check") or {}).get("ok"):
                continue
            N = int(f[1:6])
            row = WR.rjson(os.path.join(d, "N%05d.json" % N), {}) or {}
            if not row.get("completed"):
                continue
            rs = repaired(d, "N%05d_solves_k" % N)
            chk = SK.check(rs, row.get("ledger") or {}, None)
            if chk["ok"]:
                w2 = dict(w, solves_check=chk, solves_check_repair="wp_report4: leftover prefix of take-call 0 dropped")
                with open(os.path.join(d, "N%05d_wp_repaired.json" % N), "w") as fh:
                    json.dump(w2, fh, indent=1, default=str)
    rows = _new_rows3(out, P, case, T, ag)
    for r in rows:
        d = r.get("task") and os.path.join(out, "cmp", "%s__%s" % (r["scheme"], r["variant"]), case)
        if d and not r.get("solves_k_check") and os.path.exists(os.path.join(d, "N%05d_wp_repaired.json" % r["N"])):
            r["solves_k_repaired"] = True
    return rows


WR.new_rows = new_rows
_wp_json0 = WR.rjson


def rjson(p, default=None):
    """N<k>_wp.json -> its repaired copy when one exists (the per-solve pricing then uses the repaired records)"""
    if p.endswith("_wp.json"):
        q = p[:-len("_wp.json")] + "_wp_repaired.json"
        if os.path.exists(q):
            return _wp_json0(q, default)
    return _wp_json0(p, default)


WR.rjson = rjson

if __name__ == "__main__":
    rc = WR.main()
    print("[wp_report4] leftover-solve repairs: %d %s" % (len(REPAIRS), REPAIRS[:20]))
    sys.exit(rc)
