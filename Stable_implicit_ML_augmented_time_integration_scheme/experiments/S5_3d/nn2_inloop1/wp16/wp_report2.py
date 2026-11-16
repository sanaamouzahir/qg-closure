"""wp_report2.py -- wp_report.py (unchanged) + the coordinator's change of 16 Nov: the zero-mean projection of the net
output (nzm.install: per net call one norm + one axpy of the state length, charged sch._V('norm', n), sch._V('axpy', n))
is a REAL operation of the scheme, not bookkeeping.  It is charged WITH the net forward under BOTH net pricings:
    C_nn_<way> = net calls x (nn price <way> + price norm[n] + price axpy[n])
and its axpy is taken out of the 'other' keys (where wp_report priced it) so nothing is counted twice; the projection's
norm was excluded there as bookkeeping (its key is the stop-test norm's), so it is added here.  Per HERMES row:
C_projection (f-eq) and its share of the net cost under each pricing.  Commands as wp_report.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wp_report as WR  # noqa: E402

_new_rows0 = WR.new_rows


def new_rows(out, P, case, T, ag):
    rows = _new_rows0(out, P, case, T, ag)
    pr, nnp = WR.price_keys(T)
    for r in rows:
        nn = int(r.get("nn_calls") or 0)
        if r.get("arm") != "HERMES" or not nn:
            continue
        n = 5 * 64 ** 3
        kn, ka = "norm[n=%d]" % n, "axpy[n=%d]" % n
        pn, pa = pr.get(kn), pr.get(ka)
        if not (WR.fin(pn) and WR.fin(pa)):
            r["flags"] = (r.get("flags") or "") + "; projection unpriced (no %s / %s price)" % (kn, ka)
            r["C_v2"] = r["C_measured_nn"] = r["C_arith_nn"] = None
            continue
        proj = nn * (pn + pa)
        r["C_other"] = r["C_other"] - nn * pa
        if WR.fin(r.get("C_v2")):
            r["C_v2"] = r["C_v2"] - nn * pa
        r["C_v2_kbar"] = r["C_v2_kbar"] - nn * pa
        r["C_projection"] = proj
        r["C_nn_measured"] = nn * nnp["measured"] + proj
        r["C_nn_arith"] = nn * nnp["arith"] + proj
        r["projection_share_of_net_measured"] = proj / r["C_nn_measured"] if r["C_nn_measured"] else None
        r["projection_share_of_net_arith"] = proj / r["C_nn_arith"] if r["C_nn_arith"] else None
        r["projection_rule"] = "nzm: per net call 1 %s + 1 %s, charged with the net (coordinator 16 Nov)" % (kn, ka)
        r["C_measured_nn"] = (r["C_v2"] + r["C_nn_measured"]) if WR.fin(r.get("C_v2")) else None
        r["C_arith_nn"] = (r["C_v2"] + r["C_nn_arith"]) if WR.fin(r.get("C_v2")) else None
    return rows


WR.new_rows = new_rows

if __name__ == "__main__":
    sys.exit(WR.main())
