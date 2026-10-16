"""X4R parse check (laptop, no jax): every id of the round-1 queue parses in the VERSIONED runner e31_run_x4r.py; every
RHEM id's options parse in x4_re31; window lengths computed; no jax imported; non-RHEM ids untouched by x4_re31.
    python x4_rcheck_parse.py <queue.txt> <out.json>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.abspath(os.path.join(HERE, "..", "..", "..", "E31_lock_scheme", "code"))
sys.path.insert(0, E31C)


def main(qp, outp):
    import e31_run_x4r as R31
    assert "jax" not in sys.modules, "runner import pulled jax"
    sys.path.append(HERE)
    import x4_re31 as XR
    assert "jax" not in sys.modules, "x4_re31 import pulled jax"
    ids = [x.split("#")[0].strip() for x in open(qp, encoding="utf-8") if x.split("#")[0].strip()]
    rows = []
    for e in ids:
        kind, case, M, mode = R31.parse(e)
        r = {"id": e, "kind": kind, "case": case, "M": M, "mode": mode}
        if kind == "RHEM":
            cfg = XR.parse_opts(e.split("|")[3].split("+")[1:])
            r["cfg"] = cfg
            r["n_intervals"] = XR.n_intervals(R31, case, M, mode)
            r["hot"] = case in R31.HOT_CASES
        rows.append(r)
    assert "jax" not in sys.modules
    out = {"queue": qp, "n": len(rows), "rows": rows, "jax_imported": "jax" in sys.modules,
           "runner_sha256": R31.sha_file(R31.__file__), "pass": True}
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    for r in rows:
        print(r["id"], r.get("n_intervals"), r.get("cfg"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
