"""test_kh2d_all_unit.py -- laptop unit test of hm_kh2d_all's bookkeeping against the real module (no jax): bind reads
the coefficient from the reused HERM task's meta.json (per case) and points HERM_RUN at the case's campaign; refs_case
records "t2 unavailable" without failing; same_time (L033) raises on a missing save time and on a dt mismatch; task
dirs per case.  Uses a temporary HM_PA_ROOT tree.  Exit 0 = ok."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    tmp = tempfile.mkdtemp(prefix="kh2d_all_unit_")
    os.environ["HM_PA_ROOT"] = tmp
    os.environ.pop("HM_TEST_TEND", None)
    import hm_kh2d_all as M
    coefs = {"C1": 0.011, "C2": 0.022, "C3": 0.033, "V1": 0.044, "C4": 0.055, "C5": 0.066}
    for c, (camp, rs) in M.CASES.items():
        for r in rs:
            d = os.path.join(tmp, camp, "runs", c, "rung%d" % r)
            os.makedirs(d)
            json.dump(dict(coef=coefs[c] + r, dt_repr=repr(0.1 / (r + 1)), t_save=[0.0, 2.0, 4.0]),
                      open(os.path.join(d, "meta.json"), "w"))
        for ref in ("ref_h", "ref_h2"):
            os.makedirs(os.path.join(tmp, camp, "runs", c, ref))
            for t in ((4.0,) if c == "C5" else (2.0, 4.0)):
                open(os.path.join(tmp, camp, "runs", c, ref, M.sname(t)), "w").close()
    fails = []
    for c, (camp, rs) in M.CASES.items():
        for r in rs:
            if M.bind(c, r) != coefs[c] + r or M.K.CID != c or M.K.COEF != coefs[c] + r:
                fails.append("bind %s r%d" % (c, r))
            if os.environ["HERM_RUN"] != os.path.join(tmp, camp) or M.K.lab_herm_dir(r) != os.path.join(tmp, camp, "runs", c, "rung%d" % r):
                fails.append("HERM_RUN %s r%d" % (c, r))
        if M.tdir_all("/o", c, "HX", 1).replace("\\", "/").split("/")[3] != c:
            fails.append("tdir %s" % c)
    r5, r1 = M.refs_case("C5"), M.refs_case("C1")
    if not (r5["ok"] and r5["t2_errors"].startswith("unavailable") and r1["ok"] and r1["t2_errors"] == "available"):
        fails.append("refs_case %r %r" % (r5, r1))
    a, b = (os.path.join(tmp, "campaign_2d_5", "runs", "C1", "rung%d" % r) for r in (0, 1))
    M.same_time(a, a, 4.0, True)
    for args in ((a, b, 4.0, True), (a, a, 3.0, False)):
        try:
            M.same_time(*args)
            fails.append("same_time did not raise on %r" % (args[2:],))
        except AssertionError:
            pass
    try:
        M.bind("C9")
        fails.append("unknown case accepted")
    except SystemExit:
        pass
    print("test_kh2d_all_unit:", "OK" if not fails else "FAIL %s" % fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
