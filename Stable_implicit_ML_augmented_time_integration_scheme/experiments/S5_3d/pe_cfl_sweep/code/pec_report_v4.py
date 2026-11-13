"""pec_report_v4.py -- ADDITIVE: pec_report_v3 (g10p rate key, rejections from the steps) + three per-cell q columns
(Sanaa 13 Nov: 'record everything'; main's reconciliation of q_map < 1 cells marked 'net needed').  Nothing edited.

Per full-step attempt, over its passes k >= 1 (q = clean_rate, else the v3 key order):
  q_last_*        the rate at the attempt's LAST pass = the pass that stopped it (floor / theta) or rejected it (rate > 1)
  q_attmax_*      the attempt's LARGEST rate
  q_ge2_abovefloor_*   passes k >= 2 whose PREVIOUS update is well above the plain floor: |d_(k-1)| / nu > FLOOR_X x
                  3e-10 = 3e-9 (nu = D / D_over_nu of the pass; the g10p plain floor is |d| <= 3e-10 nu), i.e. the rate is
                  not a ratio of floor-level (round-off / inexact-solve) updates
each as median / p90 / max / n / fraction > 1 over the cell; the exact rule is also written in the column
q_columns_rule_v4 of every cell.  Output: <out>/tables_v4/ (v3's tables stay).  Gate as v3 (all q_map blank -> 3).
    python -B pec_report_v4.py --out OUT --case-root CR --price-root PR [--tables DIR] [--final]"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec_report_v3 as V3  # noqa: E402

PR = V3.PR
PLAIN_FLOOR = 3.0e-10
FLOOR_X = 10.0
THRESH = FLOOR_X * PLAIN_FLOOR
RULE = ("per full-step attempt, passes k >= 1, q = clean_rate (else raw_rate, q_phi_uncapped, q_phi, rate_tested, q_D): "
        "q_last = rate of the last pass (the stopping or rejecting pass); q_attmax = largest rate of the attempt; "
        "q_ge2_abovefloor = passes k >= 2 with |d_(k-1)| / nu > %g (= %g x the g10p plain floor 3e-10), nu = D / D_over_nu; "
        "each: median / p90 / max / n / fraction > 1 over the cell" % (THRESH, FLOOR_X))


def _nu(p):
    try:
        D, r = float(p.get("D")), float(p.get("D_over_nu"))
        return D / r if r > 0 else None
    except (TypeError, ValueError):
        return None


def extra_q(row):
    last, amax, above = [], [], []
    n_excl = 0
    for s in row.get("steps_detail") or []:
        for at in s.get("attempts") or []:
            ps = at.get("passes") or []
            qs = [(int(p.get("k") or 0), V3.q_of(p), p) for p in ps]
            qk = [(k, q) for k, q, _p in qs if k >= 1 and q is not None]
            if qk:
                last.append(qk[-1][1])
                amax.append(max(q for _k, q in qk))
            prev = {int(p.get("k") or 0): p for p in ps}
            for k, q, p in qs:
                if k < 2 or q is None:
                    continue
                pp = prev.get(k - 1)
                nu = _nu(pp) if pp else None
                try:
                    dprev = float(pp.get("d")) if pp else None
                except (TypeError, ValueError):
                    dprev = None
                if nu and dprev is not None and dprev / nu > THRESH:
                    above.append(q)
                else:
                    n_excl += 1
    out = {}
    out.update(PR.qstats(last, "q_last"))
    out.update(PR.qstats(amax, "q_attmax"))
    out.update(PR.qstats(above, "q_ge2_abovefloor"))
    out.update(q_ge2_excluded_near_floor=n_excl, q_ge2_floor_threshold_over_nu=THRESH, q_columns_rule_v4=RULE)
    return out


_CELL3 = V3.cell_of_v3


def cell_of_v4(r, rec, ref, price_root, tables, write_detail=True, outs=None, recs=None):
    c = _CELL3(r, rec, ref, price_root, tables, write_detail, outs, recs)
    c.update(extra_q(r))
    return c


QUANT_V4 = (("q_last_median", "q at the stopping / rejecting pass (median over attempts)"),
            ("q_attmax_median", "largest q per attempt (median over attempts)"),
            ("q_ge2_abovefloor_median", "q, passes >= 2 with |d_(k-1)|/nu > %g (median)" % THRESH))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tables" not in argv:
        argv += ["--tables", os.path.join(argv[argv.index("--out") + 1], "tables_v4")]
    V3.cell_of_v3 = cell_of_v4
    for q in reversed(QUANT_V4):                         # the per-case md tables get the three new quantities too
        if q not in PR.MAP_QUANTITIES:
            PR.MAP_QUANTITIES = (PR.MAP_QUANTITIES[:4] + (q,) + PR.MAP_QUANTITIES[4:])
    return V3.main(argv)


if __name__ == "__main__":
    sys.exit(main())
