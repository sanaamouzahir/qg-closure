"""Unit checks of code/stage1/preS1_judge.py on synthetic inputs shaped like the real ones (dxa_dx_diff json rows,
e31_tables cells, wins_tables.md lock table).  Pure python; writes only to a temp dir.  python stage1/preS1_judge_unit.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preS1_judge as J  # noqa: E402

TMP = tempfile.mkdtemp(prefix="preS1_unit_")
J.DXA_DIR = TMP
ok = 0


def check(name, cond):
    global ok
    assert cond, name
    ok += 1
    print("PASS", name)


def dxa(key, sn, complete=True, ident=1e-16):
    rows = [{"c_fine": c, "t": 1.0 + c, "status": "ok", "used": "interp", "identity_restriction_totals_rel": ident,
             "interp": {"scheme_norm": s, "rel_l2_per_var": {"rho": 10 * s, "E": s}}, "nearest": {"scheme_norm": s}}
            for c, s in enumerate(sn)]
    if not complete:
        rows.append({"c_fine": 99, "t": 2.0, "status": "missing_fine_ref"})
    json.dump({"arms": {"linear upwind-5": {"rows": rows}}, "identity_max": ident, "complete": complete},
              open(os.path.join(TMP, "dx_diff_%s.json" % key), "w"))


def cell(eid, status, errs=None, wres=None, M=1, recon="UPWIND5", acc=None):
    case = eid.split("|")[1]
    return {"eid": eid, "case": case, "status": status, "errs": errs or {}, "wres_arm": wres, "M": M, "mode": "base",
            "recon": recon, "e36": True, "start": "ramp", "method": "ours", "e36acc": acc or {}}


q = set(J.queue_ids(os.path.join(J.CODE, "queue_R_dxall.txt")))
# KHr: coarse case, ceiling err 9.1e-5 at T = 400
base = {e: cell(e, s, er) for e, s, er in [
    ("OURS|KHr_64|x75|base+e36", "ok", {400: 9.1e-5}), ("OURS|KHr_64|x100|base+e36", "failed_step", {100: 2.9e-5})]}
r = J.judge_convergence("KHr_64", base, q)
check("missing dx json -> pending", r["status"] == "pending")
dxa("KHr", [5e-5, 1e-5])
r = J.judge_convergence("KHr_64", base, q)
check("resolves, dx below the scheme error, fine cells missing -> pass (missing cells cannot decide)",
      r["status"] == "pass" and r["dominates"] is False)
dxa("KHr", [1e-3, 2e-3])
r = J.judge_convergence("KHr_64", base, q)
check("resolves, dx dominates, fine cells missing -> pending", r["status"] == "pending")
c2 = dict(base)
c2.update({e: cell(e, s) for e, s in [("OURS|KHr_128|x75|base+e36", "ok"), ("OURS|KHr_128|x100|base+e36", "ok"),
                                      ("OURS|KHr_128|x308|base+e36", "ok")]})
r = J.judge_convergence("KHr_64", c2, q)
check("dominates + ceiling changed (100 completes on 128) -> resolution-limited",
      r["status"] == "resolution-limited" and r["ceiling_changed"])
c2["OURS|KHr_128|x100|base+e36"] = cell("OURS|KHr_128|x100|base+e36", "failed_step")
r = J.judge_convergence("KHr_64", c2, q)
check("dominates, ceiling unchanged -> pass", r["status"] == "pass")
dxa("KHr", [2e-2])
r = J.judge_convergence("KHr_64", c2, q)
check("dx 2e-2 > RES_TOL -> resolution-limited", r["status"] == "resolution-limited" and r["resolves"] is False)
dxa("KHr", [1e-4], complete=False)
check("incomplete json -> pending", J.judge_convergence("KHr_64", c2, q)["status"] == "pending")
dxa("KHr", [1e-4], ident=1e-6)
check("identity broken -> pending", J.judge_convergence("KHr_64", c2, q)["status"] == "pending")
dxa("TGVL", [1e-3])
r = J.judge_convergence("TGVL_128", {"OURS|TGVL_64|x98|ext+e36": cell("OURS|TGVL_64|x98|ext+e36", "ok", {200: 1e-5})}, q)
check("fine-role case passes with the 64^3 note", r["status"] == "pass" and "FINE grid" in r["reason"])
check("not scheduled", J.judge_convergence("TGVm_64", {}, q)["status"] == "not_scheduled")

# WENO: slab 10x is the only queued WRES rung of the slab
plan = J.wres_plan()
check("WRES plan: slab rung 10x, 5 arms", sorted(plan["SLABprm_64"]) == ["fwr_fix", "fwr_n", "fwr_p", "sweno4", "sweno6"]
      and all(len(v) == 1 for v in plan["SLABprm_64"].values()))
b = "OURS|SLABprm_64|x10|base+weno5z+e36"
cw = {b: cell(b, "failed_step", {290: 3.08e-4, 100: 1e-4}, recon="WENO5Z", M=10)}
check("no WRES cells -> pending", J.judge_weno("SLABprm_64", cw, plan)["status"] == "pending")
for a in plan["SLABprm_64"]:
    e = b + "+" + a
    cw[e] = cell(e, "ok" if a in ("fwr_p", "fwr_fix") else "failed_step", {290: 3.0e-4, 100: 1.05e-4, 400: 5e-4},
                 wres=a, recon="WENO5Z", M=10, acc={"fd_equiv_wall_s": 100.0 if a == "fwr_p" else 150.0})
r = J.judge_weno("SLABprm_64", cw, plan)
check("approved = cheapest passing arm (fwr_p)", r["status"] == "approved arm fwr_p" and r["approved_arm"] == "fwr_p")
cw[b + "+fwr_p"]["errs"] = {290: 4e-4, 100: 1e-4}
r = J.judge_weno("SLABprm_64", cw, plan)
check("fwr_p error x1.3 vs live -> fwr_fix approved", r["status"] == "approved arm fwr_fix")
cw[b + "+fwr_fix"]["status"] = "failed_step"
r = J.judge_weno("SLABprm_64", cw, plan)
check("all decided, none passes -> rejected", r["status"] == "rejected")
check("n/a on a linear case", J.judge_weno("TGVm_64", cw, plan)["status"] == "n/a")

# wins lock table
md = os.path.join(TMP, "wins_tables.md")
J.WINS_MD, J.WINS_CELLS = md, os.path.join(TMP, "wins_cells.json")


def wmd(rows):
    open(md, "w", encoding="utf-8").write("\n".join(
        ["x", "## Lock verdict (win on every case = lockable)", "", "| arm | TGVm_64 | B2_64 | lockable |",
         "|---|---|---|---|"] + rows + [""]))


wmd(["| e1f1 | WIN | n/a (base fails every rung) | LOCKABLE |", "| e1f03 | LOSS | n/a | not lockable |",
     "| fftpc | WIN | n/a | LOCKABLE |"])
w = J.judge_wins(False)
check("two locked arms listed with the combination caveat", w["locked"] == ["e1f1", "fftpc"] and "combination" in w["reason"])
wmd(["| e1f1 | WIN | x | LOCKABLE |", "| e1f03 | WIN | x | LOCKABLE |", "| fftpc | LOSS | x | not lockable |"])
json.dump([{"id": "B|1", "arm": "base", "w_eq": 10.0}, {"id": "B|1+e1f1", "arm": "e1f1", "w_eq": 9.0},
           {"id": "B|1+e1f03", "arm": "e1f03", "w_eq": 8.0}], open(J.WINS_CELLS, "w"))
w = J.judge_wins(False)
check("both E1 factors lockable -> the cheaper (e1f03)", w["locked"] == ["e1f03"])
wmd(["| e1f1 | PENDING | x | PENDING |", "| e1f03 | WIN | x | LOCKABLE |", "| fftpc | LOSS | x | not lockable |"])
check("any pending -> pending", J.judge_wins(False)["status"] == "pending")
wmd(["| e1f1 | LOSS | x | not lockable |", "| e1f03 | LOSS | x | not lockable |", "| fftpc | LOSS | x | not lockable |"])
check("none lockable -> none", J.judge_wins(False)["status"] == "none")
print("preS1_judge_unit: %d checks PASS" % ok)
