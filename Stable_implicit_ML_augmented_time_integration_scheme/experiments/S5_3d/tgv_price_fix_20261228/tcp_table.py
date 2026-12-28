"""tcp_table.py -- child entry of the TGV price-table fix (28 Dec): cmp20/cmp20_table.py UNCHANGED (prewire by the case's
group, then wp16's wp_table.py unchanged: same rcs V2 protocol, same states, same dts, alone on the card), with ONE
declared difference: cost3d.axpy_slope wrapped by tcp_axpy.install (non-positive axpy slope -> arithmetic net price null
for that state, recorded in the table json; see tcp_axpy.py).  Launched through the case's chain exactly as
cmp20_table.py was (`tg2_chain.py entry` / `sp_v2_chain.py entry`).
    <jax py> -B <chain> entry tcp_table.py --plan P --case C -- table --case C --out OUT --work W --dts ... --tag cmp20"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CMP20 = os.path.join(os.path.dirname(HERE), "cmp20")
for _d in (CMP20, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import tcp_axpy as TA  # noqa: E402  (pure python)


def table_json(argv):
    """OUT/tables/<case>__<tag>.json of the wp_table args (wp_table.table's own path rule)"""
    a = argv[5:]
    out = a[a.index("--out") + 1]
    case = a[a.index("--case") + 1]
    tag = a[a.index("--tag") + 1] if "--tag" in a else "main"
    return os.path.join(out, "tables", "%s__%s.json" % (case, tag))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    from integrators.tools import cost3d as C3              # pure python (ledger3d); no jax
    log = []
    TA.install(C3, log)
    import cmp20_table
    tj = table_json(argv)
    existed = os.path.exists(tj)
    rc = cmp20_table.main(argv)
    if rc == 0 and not existed and log:
        rec = TA.annotate(tj, log)
        print("[tcp_table] %s: axpy_slope calls %d, fallback %s" % (
            tj, len(log), "none" if rec is None else "%d state(s) %s" % (rec["n_fallback"],
                                                                         [s["state"] for s in rec["states"]])),
              flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
