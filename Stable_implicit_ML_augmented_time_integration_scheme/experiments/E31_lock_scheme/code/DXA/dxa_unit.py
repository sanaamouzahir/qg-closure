"""E31 DXA laptop unit checks (pure python / numpy; no jax, no ORCD).
  1 windows and time maps: K values, every fine comparison point maps inside (or is reported outside) the coarse
    window, brackets = floor / ceil, hot bump exact (c_128 = 4 c_64), DH extra checkpoints and check points saved
  2 register_e6 on a stand-in e6_state: ('HOTCOND', 128) -> E31 pool; HOTCOND_64 and the CDX state unchanged; idempotent
  3 patch_make_ctx on a stand-in E26 module: every case but HOT_128 calls the original; idempotent
  4 dxa_dx_diff on synthetic references: fine = prolongation of a coarse field linear in time -> interpolated
    difference at round-off, nearest-state difference = the time offset (non-zero), exact mode, missing files reported,
    REFCHK rows read, identity held
  5 dxa_state_check.one_state on synthetic states: totals pass; a 1e-9 perturbation fails; no columns -> not_available
  6 base identity (separate processes, pre-DXA source c35e80c8 executed from git with its real file path): Z.CASES /
    CASES31 / REFS_DEFAULT / WENO_CASES / E36_WENO and the DS / DH default entry lists only GAIN the DXA keys
    python dxa_unit.py      -> PASS / FAIL per item; exit 0 only if all pass
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import dxa_state as DXA  # noqa: E402

RES = {}
BASE = "c35e80c8"     # the commit before DXA (d75c5ac2): identity = only DXA keys gained vs the pre-DXA code


def item(name, ok, detail=""):
    RES[name] = bool(ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def t1():
    ok = (DXA.K_KHr128, DXA.K_B2128, DXA.K_H164, DXA.KX_H164, DXA.K_Q1a64, DXA.KX_Q1a64) == (1646, 1715, 2261, 3392,
                                                                                             672, 1009)
    det = []
    for case in ("KHr", "B2", "TGVL", "H1", "Q1a"):
        P = DXA.PAIRS[case]
        xs = [DXA.map_time(P["fine"], P["coarse"], c) for c in DXA.PTS[case]]
        inside = [0.0 <= x <= P["Kc"] for x in xs]
        det.append("%s x[0] %.3f x[-1] %.3f inside %d/%d" % (case, xs[0], xs[-1], sum(inside), len(xs)))
        ok = ok and all(inside[1:])              # every point after t0 inside the coarse window
    ok = ok and DXA.ST_[("HOTCOND", 128)][1] * 4 == DXA.HOT_H64 and all(c % 4 == 0 for c in DXA.PTS["HOT"])
    for c in ("H1_64", "Q1a_64"):
        P = DXA.PAIRS[c.split("_")[0]]
        b = DXA.DH_ADD[c]["extra"]
        for cf in DXA.PTS[c.split("_")[0]][1:]:
            x = DXA.map_time(P["fine"], P["coarse"], cf)
            ok = ok and int(np.floor(x)) in b and int(np.floor(x)) + 1 in b
    os.environ["E31DH_CASES"] = "H1_64:Q1a_64:HOT_128"
    sys.path.insert(0, os.path.join(CODE, "DH"))
    import e31_dh as D
    for c in ("H1_64", "Q1a_64", "HOT_128"):
        cp = set(D.checkpoints(c))
        ok = ok and set(D.DH[c]["extra"]) <= cp and set(D.check_pts(c)) <= cp and D.kmax(c) in cp
    ok = ok and D.kmax("HOT_128") == DXA.HOT_REF_K and D.entries()[0] == "REF|H1_64" and len(D.entries()) == 18
    del os.environ["E31DH_CASES"]
    item("1_windows_maps", ok, "; ".join(det))


def standin_st():
    ST = types.ModuleType("e6_state_standin")
    ST.STATES = {"HOTCOND": {"source": "e8"}, "BLOBcm": {"source": "e4"}}
    exec("import os\n"
         "def state_dir(state, grid):\n    return os.path.join('/E8/states', '%s_%d' % (state, grid))\n"
         "def state_files(state, grid):\n    d = state_dir(state, grid)\n"
         "    return {'dir': d, 'u': os.path.join(d, 'output', 'state.npy')}\n", ST.__dict__)
    return ST


def t2():
    sys.path.insert(0, os.path.join(CODE, "CDX"))
    import cdx_state as CS
    ST = standin_st()
    CS.register_e6(ST)
    f1 = DXA.register_e6(ST)
    f2 = DXA.register_e6(ST)
    ok = f1 == f2 and f1["dir"] == DXA.HOT_DIR
    ok = ok and ST.state_dir("HOTCOND", 64) == os.path.join("/E8/states", "HOTCOND_64")
    ok = ok and ST.state_dir("BLOBcm64t", 128) == CS.STATE_DIR and ST.state_dir("BLOBcm", 64).endswith("BLOBcm_64")
    item("2_register_e6", ok, f1["dir"])


def t3():
    Z = types.ModuleType("e26_standin")
    calls = []
    Z.make_ctx = lambda case: calls.append(case) or ("orig", case)
    DXA.patch_make_ctx(Z)
    DXA.patch_make_ctx(Z)
    r = [Z.make_ctx(c) for c in ("HOT_64", "H1_64", "KHr_128", "Q1a_128")]
    ok = calls == ["HOT_64", "H1_64", "KHr_128", "Q1a_128"] and all(x[0] == "orig" for x in r)
    ok = ok and getattr(Z.make_ctx, "_dxa", False) and not getattr(Z.make_ctx._orig, "_dxa", False)
    item("3_patch_make_ctx", ok, "HOT_128 alone redirected (jax path not exercised on the laptop)")


def prolong(a):
    return np.repeat(np.repeat(np.repeat(a, 2, axis=1), 2, axis=2), 2, axis=3)


def t4():
    import dxa_dx_diff as DD
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((5, 4, 4, 4)) + 3.0, rng.standard_normal((5, 4, 4, 4))
    with tempfile.TemporaryDirectory() as td:
        df, dc, dfe, dce = (os.path.join(td, x) for x in ("f", "c", "fe", "ce"))
        for d in (df, dc, dfe, dce):
            os.makedirs(d)
        # synthetic pair: coarse t0 0.0, h 1.0, saved every unit 0..10; fine t0 -0.3, h 0.25 (offset start)
        DXA.ST_[("SYN", 8)], DXA.ST_[("SYN", 4)] = (-0.3, 0.25), (0.0, 1.0)
        for c in range(11):
            np.save(os.path.join(dc, "h4_%06d.npy" % c), A + c * B)
        pts = [0, 4, 9, 21, 40]
        for c in pts:
            t = -0.3 + 0.25 * c
            np.save(os.path.join(df, "h4_%06d.npy" % c), prolong(A + t * B))
        P = dict(fine=("SYN", 8), coarse=("SYN", 4), Kc=10, exact=False, arms={"lin": (df, dc, 1e-9)})
        rows = [DD.one_point(P, df, dc, c, {}, 1e-9) for c in pts]
        ok = rows[0].get("interp") is None and rows[0]["nearest"]["c_coarse"] == 0
        ok = ok and all(r["interp"]["scheme_norm"] <= 1e-13 for r in rows[1:])
        ok = ok and rows[2]["nearest"]["scheme_norm"] > 1e-6 and abs(rows[2]["nearest"]["t_offset"]) > 1e-3
        ok = ok and max(r["identity_restriction_totals_rel"] for r in rows) <= 1e-14
        os.remove(os.path.join(dc, "h4_%06d.npy" % 5))
        miss = DD.one_point(P, df, dc, 21, {}, 1e-9)
        ok = ok and miss["status"] == "missing_coarse_ref"
        # exact mode (hot-bump rule c_fine = 4 c_coarse)
        DXA.ST_[("SYE", 8)], DXA.ST_[("SYE", 4)] = (0.0, 0.25), (0.0, 1.0)
        for c in (0, 2):
            np.save(os.path.join(dce, "h4_%06d.npy" % c), A + c * B)
            np.save(os.path.join(dfe, "h4_%06d.npy" % (4 * c)), prolong(A + c * B))
        PE = dict(fine=("SYE", 8), coarse=("SYE", 4), Kc=10, exact=True, ratio=4, arms={}, refchk_coarse="X")
        re_ = DD.one_point(PE, dfe, dce, 8, {1: (2e-9, "REFCHK"), 3: (1e-9, "REFCHK8")}, None)
        ok = ok and re_["used"] == "exact" and re_["nearest"]["scheme_norm"] == 0.0 and re_["e_ref_coarse"] == 2e-9
        # REFCHK rows reader (REFCHK8 preferred at equal c)
        ent = os.path.join(td, "ent")
        os.makedirs(ent)
        json.dump({"row": {"rows": [{"c": 10, "e_ref": 3e-9}, {"c": 20, "e_ref": None}]}},
                  open(os.path.join(ent, "REFCHK__SYN.json"), "w"))
        json.dump({"row": {"rows": [{"c": 10, "e_ref_h4_from_h8": 1e-9}]}}, open(os.path.join(ent, "REFCHK8__SYN.json"), "w"))
        DD.DH_ENT = ent
        rr = DD.refchk_rows("SYN")
        ok = ok and rr == {10: (1e-9, "REFCHK8")}
    item("4_dx_diff_synthetic", ok, "interp max %.1e, nearest %.2e" % (max(r["interp"]["scheme_norm"] for r in rows[1:]),
                                                                       rows[2]["nearest"]["scheme_norm"]))


def t5():
    import dxa_state_check as SC
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as td:
        n, L = 8, 1.0
        u = rng.standard_normal((5, n, n, n)) + 3.0
        run = os.path.join(td, "run")
        os.makedirs(os.path.join(run, "tables"))
        d = os.path.join(td, "S_8")
        for s in ("output", "setup"):
            os.makedirs(os.path.join(d, s))
        np.save(os.path.join(d, "output", "state.npy"), u)
        tot = DXA.totals(u, L / n)
        json.dump({"t": 0.25, "h_RK3": 0.01, "verified": True, "source": {"steps_csv": os.path.join(run, "tables", "steps.csv")}},
                  open(os.path.join(d, "output", "state.json"), "w"))
        json.dump({"domain": {"x": {"range": [0.0, L], "cells": n}}}, open(os.path.join(d, "setup", "case.json"), "w"))

        def diag(cols, vals):
            with open(os.path.join(run, "tables", "diagnostics.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t"] + cols)
                w.writerow([0.1] + [1.0] * len(cols))
                w.writerow([0.25] + vals)
        SC.SRC["S"] = td
        DXA.ST_[("S", 8)] = (0.25, 0.01)
        diag(["mass", "E_total"], [repr(tot["mass"]), repr(tot["E_total"])])
        r1, _, _ = SC.one_state(("S", 8), {})
        diag(["mass", "E_total"], [repr(tot["mass"] * (1 + 1e-9)), repr(tot["E_total"])])
        r2, _, _ = SC.one_state(("S", 8), {})
        diag(["rho_max"], ["1.0"])
        r3, _, _ = SC.one_state(("S", 8), {})
        ok = (r1["totals_vs_run"]["status"] == "ok" and r1["builder_ok"] and r2["totals_vs_run"]["status"] == "mismatch"
              and r3["totals_vs_run"]["status"].startswith("not_available"))
    item("5_state_check_synthetic", ok, "%s / %s / %s" % (r1["totals_vs_run"]["status"], r2["totals_vs_run"]["status"],
                                                          r3["totals_vs_run"]["status"]))


DUMP = r'''
import json, os, sys, subprocess
which, path, mod, BASE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
os.environ.setdefault("E31_LANE", "S")
src = open(path).read() if which == "work" else subprocess.run(["git", "show", BASE + ":./" + os.path.basename(path)],
      cwd=os.path.dirname(path), capture_output=True, check=True).stdout.decode()
sys.path.insert(0, os.path.dirname(path))
g = {"__file__": path, "__name__": "dxa_identity_" + which}
exec(compile(src, path, "exec"), g)
out = {}
if mod == "run":
    Z = g["Z"]
    out = {"Z.CASES": {k: repr(sorted(v.items())) for k, v in Z.CASES.items()},
           "CASES31": {k: repr(sorted(v.items())) for k, v in g["CASES31"].items()},
           "REFS": {k: repr(sorted(v.items())) for k, v in g["REFS_DEFAULT"].items()},
           "WENO_CASES": list(g["WENO_CASES"]), "E36_WENO": list(g["E36_WENO"])}
elif mod == "ds":
    out = {"entries": g["entries"](), "CASES": sorted(g["CASES"])}
else:
    out = {"entries": g["entries"](), "DH": sorted(g["DH"])}
print("@@JSON" + json.dumps(out))
'''


def dump(which, path, mod):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "dump.py")
        open(p, "w").write(DUMP)
        env = dict(os.environ)
        env.pop("E31DH_CASES", None)
        env.pop("E31DS_CASES", None)
        r = subprocess.run([sys.executable, p, which, path, mod, BASE], capture_output=True, text=True, env=env, timeout=900)
    line = [x for x in r.stdout.splitlines() if x.startswith("@@JSON")]
    assert line, (which, path, r.stderr[-2000:])
    return json.loads(line[0][6:])


def t6():
    det, ok = [], True
    add_run = set(DXA.RCASES)
    for mod, path in (("run", os.path.join(CODE, "e31_run.py")), ("ds", os.path.join(CODE, "DS", "e31_ds.py")),
                      ("dh", os.path.join(CODE, "DH", "e31_dh.py"))):
        h, w = dump("head", path, mod), dump("work", path, mod)
        if mod == "run":
            for k in ("Z.CASES", "CASES31", "REFS"):
                gained = set(w[k]) - set(h[k])
                same = all(w[k][x] == h[k][x] for x in h[k])
                exp = add_run if k != "REFS" else set(DXA.REFS_ADD)
                ok = ok and same and gained == exp and set(h[k]) <= set(w[k])
                det.append("%s +%d" % (k, len(gained)))
            for k in ("WENO_CASES", "E36_WENO"):
                ok = ok and w[k] == h[k] + list(DXA.WENO_ADD)
        else:
            ok = ok and w["entries"] == h["entries"]
            gained = set(w["CASES" if mod == "ds" else "DH"]) - set(h["CASES" if mod == "ds" else "DH"])
            ok = ok and gained == (set(DXA.DS_ADD) if mod == "ds" else set(DXA.DH_ADD))
            det.append("%s default entries %d identical, +%d cases" % (mod, len(w["entries"]), len(gained)))
    item("6_head_identity", ok, "; ".join(det))


def t7():
    """DXA-FIX: per-case gate and the TGVr_128 admission rule (E5 VSTEP)."""
    import dxa_gate as GT
    import dxa_state_check as SC
    with tempfile.TemporaryDirectory() as td:
        def pair(ok):
            return {"pass": ok, "fine": {"admission": "x"}, "coarse": {"admission": "y"},
                    "restriction_preserves_totals_rel": 1e-16}
        json.dump({"pairs": {"KHr": pair(True), "B2": pair(True), "H1": pair(True), "Q1a": pair(True),
                             "TGVL": pair(False)}}, open(os.path.join(td, "state_check.json"), "w"))
        GT.DXA_RES = td
        r1 = GT.main(["g", "KHr,B2"])
        r2 = GT.main(["g", "H1,Q1a,HOT"])                       # no hot_prep.json yet -> 4
        json.dump({"pass": True}, open(os.path.join(td, "hot_prep.json"), "w"))
        r3 = GT.main(["g", "H1,Q1a,HOT"])
        r4 = GT.main(["g", "TGVL"])
        r5 = GT.main(["g", "XYZ"])
        ok = (r1, r2, r3, r4, r5) == (0, 4, 0, 4, 2)
        # admission: TGVr_128 builder-unverified, admitted only by the E5 VSTEP pass
        rng = np.random.default_rng(9)
        u = rng.standard_normal((5, 8, 8, 8)) + 3.0
        d = os.path.join(td, "TGVr_8")
        for s in ("output", "setup"):
            os.makedirs(os.path.join(d, s))
        np.save(os.path.join(d, "output", "state.npy"), u)
        json.dump({"t": 1.0, "h_RK3": 0.1, "verified": False, "source": {}}, open(os.path.join(d, "output", "state.json"), "w"))
        json.dump({"domain": {"x": {"range": [0.0, 1.0], "cells": 8}}}, open(os.path.join(d, "setup", "case.json"), "w"))
        SC.SRC["TGVr"] = td
        DXA.ST_[("TGVr", 8)] = (1.0, 0.1)
        orig = SC.vstep_pass
        res = {}
        for v in (True, None, False):
            SC.vstep_pass = lambda v=v: v
            key = ("TGVr", 8)
            # the rule is keyed on ('TGVr', 128): on any other state it must not apply
            r, _, _ = SC.one_state(key, {})
            res[v] = r
        SC.vstep_pass = orig
        ok = ok and all(res[v]["admission"] == "none" for v in res)        # 8^3 is not TGVr_128: rule not applied
        r6, _, _ = SC.one_state(("TGVr", 8), {"TGVr_8": "accepted"})
        ok = ok and r6["admission"] == "E4 ACCEPTED_STATES" and r6["builder_ok"]
        SC.vstep_pass = lambda: True
        k128 = ("TGVr", 128)
        saved = DXA.ST_[k128]
        os.rename(d, os.path.join(td, "TGVr_128"))
        DXA.ST_[k128] = (1.0, 0.1)
        orig_load = SC.load_state
        SC.load_state = lambda key: (u, json.load(open(os.path.join(td, "TGVr_128", "output", "state.json"))), 1.0 / 8)
        r7, _, _ = SC.one_state(k128, {})
        SC.vstep_pass = lambda: None
        r8, _, _ = SC.one_state(k128, {})
        SC.load_state, SC.vstep_pass, DXA.ST_[k128] = orig_load, orig, saved
        ok = ok and r7["admission"] == "E5 VSTEP pass" and r7["builder_ok"] and r8["admission"] == "none"             and not r8["builder_ok"]
    item("7_gate_per_case_and_admission", ok, "gate exits %s; TGVr_128 %s / %s" % ((r1, r2, r3, r4, r5),
                                                                                    r7["admission"], r8["admission"]))


if __name__ == "__main__":
    for f in (t1, t2, t3, t4, t5, t6, t7):
        try:
            f()
        except Exception as ex:
            import traceback
            traceback.print_exc()
            item(f.__name__, False, "raised %s: %s" % (type(ex).__name__, ex))
    n = sum(RES.values())
    print("== DXA unit: %d/%d PASS" % (n, len(RES)))
    sys.exit(0 if n == len(RES) else 1)
