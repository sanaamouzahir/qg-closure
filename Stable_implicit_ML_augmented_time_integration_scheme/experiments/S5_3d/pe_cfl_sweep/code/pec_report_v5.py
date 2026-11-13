"""pec_report_v5.py -- ADDITIVE: pec_report_v4 + the per-row start label in every case and cell row ('start_label':
the relax start of the high-conduction KH rows, else the RK3 spin-up from u(0)) and the relax record (T_relax, steps,
stored-state sha).  Nothing edited.  Output <out>/tables_v5 by default.
    python -B pec_report_v5.py --out OUT --case-root CR --price-root PR [--tables DIR] [--final]"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec_report_v4 as V4  # noqa: E402
import pec_relax as RX  # noqa: E402

PR = V4.PR
_CASE = PR.case_row
_CELL4 = V4.cell_of_v4


def start_fields(rec):
    sp = rec.get("spinup") or {}
    return dict(start_label=rec.get("start_label") or RX.SPIN_LABEL, start_T_relax=sp.get("T_relax"),
                start_relax_steps=sp.get("n") if rec.get("start_label") else None,
                start_state_sha256=(rec.get("start_state") or {}).get("sha256"))


def case_row_v5(lab, rec):
    r = _CASE(lab, rec)
    r.update(start_fields(rec))
    return r


def cell_of_v5(r, rec, *a, **k):
    c = _CELL4(r, rec, *a, **k)
    c.update(start_fields(rec))
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tables" not in argv:
        argv += ["--tables", os.path.join(argv[argv.index("--out") + 1], "tables_v5")]
    PR.case_row = case_row_v5
    V4.cell_of_v4 = cell_of_v5
    q = ("start_label", "start rule of the row")
    if q not in PR.MAP_QUANTITIES:
        PR.MAP_QUANTITIES = (q,) + tuple(PR.MAP_QUANTITIES)
    return V4.main(argv)


if __name__ == "__main__":
    sys.exit(main())
