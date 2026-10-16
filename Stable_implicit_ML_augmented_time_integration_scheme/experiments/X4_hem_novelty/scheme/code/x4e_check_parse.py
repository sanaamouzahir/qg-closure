"""PARSE CHECK of the versioned runner e31_run_x4e.py on every id of queue_R_x4e_wform.txt / queue_R_x4e_lpred.txt
(laptop, no jax): the X3 check_parse_x3 child (side-effect stubs, setup_process stub raises BEFORE jax) with the runner
name swapped.  Every launch id must reach the setup stub, import no jax, replace no production object and NOT import
x4s_eform before the stub (its install sits after install_set); controls: an OFF id (no token) and +lpred without +hpred
(must be refused at parse time).
    python x4e_check_parse.py   -> ../eform/parse_x4e.json
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(EXP, "X3_numerics_lane", "code", "item1_heatpc"))
import check_parse_x3 as P  # noqa: E402

P.CHILD = P.CHILD.replace("import e31_run_x3 as R", "import e31_run_x4e as R").replace(
    'res["x3_imported"] = "x3_heatpc" in sys.modules',
    'res["x3_imported"] = "x3_heatpc" in sys.modules\nres["x4e_imported"] = "x4s_eform" in sys.modules')
assert "e31_run_x4e" in P.CHILD


def main():
    out, allok = [], True
    cases = []
    for q in ("queue_R_x4e_wform.txt", "queue_R_x4e_lpred.txt"):
        for e in P.ids(os.path.join(P.E31C, q)):
            x3 = "pslog" in e.split("|")[3].split("+")
            cases.append((e, "x3" if x3 else "anyok"))
    cases += [("OURS|H1_128|x1000|ext+e36", "off"), ("OURS|H1_128|x1000|ext+e36+lpred", "refuse"),
              ("OURS|H1_128|x1000|ext+e36+wform", "anyok")]
    for eid, ex in cases:
        r, ok = P.run(eid, False, ex)
        ok = ok and not r.get("x4e_imported", False)
        r["pass"] = bool(ok)
        allok &= ok
        out.append(r)
        print(json.dumps({k: r.get(k) for k in ("eid", "expect", "pass", "reached", "x3_imported", "x4e_imported",
                                                "jax_imported", "replaced", "error")}), flush=True)
    json.dump(out, open(os.path.join(HERE, "..", "eform", "parse_x4e.json"), "w"), indent=1)
    print("PARSE CHECK", "PASS" if allok else "FAIL", len(out), "ids")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
