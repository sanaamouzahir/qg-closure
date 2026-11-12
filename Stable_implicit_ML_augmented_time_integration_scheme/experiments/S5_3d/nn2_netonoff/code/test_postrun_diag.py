"""test_postrun_diag.py -- laptop tests of postrun_diag.py (diagnostic job, 11 Nov 2026).   python -B test_postrun_diag.py
(1) TOY with the new recorder keys (solve_its, solve_rel_true_max, solve_tol_max, c_mean, D_share, e_piece_list,
    stop_kind, parent, field_mean, record-only cost): two flows x arms A / C1, every number hand-computed:
    looser floor (passes saved, rejected piece accepted instead + its halving subtree, leftover in units of e),
    relative test fires where F*D <= theta*e, plain-rate reject = no change on A, gate / cap counts on C1,
    reject-threshold spares, arm table (counts, cost, depth structure, rejections after a net call, drift), accuracy
    rule (PASS within 15%, FAIL on a late 1.6x level and on an up-jump), flows never pooled.
(2) REAL LOGS (skipped when absent): run_c2 net-off (= arm A) reproduces check 9's relative-test cells exactly
    (KH depth 0: F=1 theta=1 45/45 fired, 134 saved, leftover 0.63 e, 0 unsafe; F=q/(1-q) 44 fired, 293 saved,
    1.62 e, 87% unsafe; rejected pieces stopped 31 / 72 of 109; TGV leftover at the floor 5.3 e, 95% unsafe)."""
import csv
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postrun_diag as PD  # noqa: E402

REAL = r"C:/Users/mouza/Downloads/nn2_combined_diag_20261111/run_c2/c"
HR = 0.01            # toy h_RK3
DT = 0.25            # toy step = 25 h_RK3
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL", msg)


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


# ----------------------------------------------------------------------------------------------- toy writer
PASS_COLS = ["arm", "case", "N", "step", "solve", "kind", "attempt", "depth", "h_over_dt", "t0", "k", "nu", "d", "D", "c",
             "c_over_d", "D_over_nu", "q_phi", "q_in", "q_in_fed", "q_D", "q_d", "q_stop", "nd_stop", "net_on",
             "gate_open", "cross_l", "act", "test", "stop", "reject", "n_f", "n_f_fd", "n_rhs", "n_krylov", "n_solve",
             "n_nn", "ledger", "wall_pass_s", "net_fwd_s", "h", "phi_pre", "floor", "floor_thr", "e_ref", "theta",
             "theta_val", "theta_thr", "F_q", "d_share", "D_share", "d_mean", "c_mean", "c_mean_raw", "c_mean_after",
             "n_solves_log", "solve_its", "solve_its_max", "solve_tol_min", "solve_tol_max", "solve_rel_true_max",
             "solve_rel_true", "solve_its_list", "e_piece", "e_piece_src", "theta_fired", "rec_s"]


def write(path, rows, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def solve(step, sid, kind, depth, h, t0, D, ok, qplain=None, net=None, cod=None, qgate=None, reason=None, nu=1.0,
          thr=False):
    """D = |D_k|/nu sequence (nu = 1 unless given); last pass = the production stop (floor if ok else rate_gt1);
    thr: the passes log the floor 3e-10 and floor_thr = floor * nu (the diag recorder's columns)"""
    rows = []
    for k, x in enumerate(D):
        q = D[k] / D[k - 1] if k else None
        last = k == len(D) - 1
        act = ("stop" if ok else "reject") if last else None
        test = ("floor" if ok else "rate_gt1") if last else None
        n_on = (net or [0] * len(D))[k]
        rows.append(dict(step=step, solve=sid, kind=kind, attempt="main" if kind == "full" else None, depth=depth,
                         t0=t0 if kind == "piece" else None, k=k, nu=nu, d=x, D=x, D_over_nu=x, q_phi=(qgate or {}).get(k, q),
                         floor=(3e-10 if thr else None), floor_thr=(3e-10 * nu if thr else None),
                         q_D=q, q_d=(qplain or {}).get(k, q), q_stop=q, net_on=n_on,
                         c_over_d=(cod or {}).get(k, 0.0), act=act, test=test, n_krylov=3,
                         solve_its=4 + k, solve_rel_true_max=1e-12 * (k + 1), solve_tol_max=1e-11,
                         c_mean=json.dumps([1e-12, -2e-12]) if n_on else None, D_share=json.dumps([0.75, 0.25]),
                         e_piece=None, ledger=json.dumps({"main|L_apply": 2, "main|L_form[3d]": 1})))
    sv = dict(step=step, solve=sid, kind=kind, depth=depth, h=h, t0=t0 if kind == "piece" else None, nu=nu,
              npass=len(D), ok=bool(ok), reason=reason or ("floor" if ok else "rate_gt1"),
              stop_kind="floor" if ok else None, parent=None, e_piece_list=json.dumps([None] * len(D)),
              ledger=json.dumps({"main|L_apply": 2 * len(D), "main|L_form[3d]": len(D)}))
    return rows, sv


def toy_run(root, arm, case, N, errs, net_arm=False, nu=1.0, thr=False, cost_head=None, summary_extra=None,
            row_extra=None):
    d = os.path.join(root, case, "N%04d" % N, arm)
    P, S, ST = [], [], []
    t = 0.0
    for step in range(4):
        t0 = 1.0 + step * DT
        sid = 0
        sol = []
        # full attempt: rejected at pass 3 (q 1.2); on the net arm the net acted at the reject pass with gate rate 1.3
        # and |c| > |d|
        sol.append(solve(step, 0, "full", 0, DT, t0, [1e-4, 5e-5, 2e-5, 2.4e-5], False,
                         net=[0, 0, 1, 1] if net_arm else None, qgate={3: 1.3} if net_arm else None,
                         cod={3: 1.5} if net_arm else None, nu=nu, thr=thr))
        # piece 1 (depth 0): rejected at pass 4, rate 1.03, D at the reject 2.06e-9 (floor 3e-9 holds there)
        sol.append(solve(step, 1, "piece", 0, DT / 2, t0, [1e-6, 1e-7, 1e-8, 2e-9, 2.06e-9], False,
                         reason="piece: pass rate 1.03 > 1 (rate_gt1 rule, v3)", nu=nu, thr=thr))
        # pieces 2, 3 (depth 1, inside piece 1's span): accepted at the floor, q = 0.1
        sol.append(solve(step, 2, "piece", 1, DT / 4, t0, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10], True, nu=nu, thr=thr))
        sol.append(solve(step, 3, "piece", 1, DT / 4, t0 + DT / 4, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10], True, nu=nu, thr=thr))
        # piece 4 (depth 0, second half): accepted
        sol.append(solve(step, 4, "piece", 0, DT / 2, t0 + DT / 2, [1e-6, 1e-7, 1e-8, 1e-9, 1e-10], True, nu=nu, thr=thr))
        for rows, sv in sol:
            for r in rows:
                r.update(arm=arm, case=case, N=N)
            sv.update(arm=arm, case=case, N=N)
            P += rows
            S.append(sv)
        ST.append(dict(arm=arm, case=case, N=N, step=step, t_from=t0, t=t0 + DT, dt=DT, kind="three_step_substep_fallback",
                       fell_back=True, eps_scheme=errs[step], field_mean=json.dumps([1.0 + 1e-9 * step, 0.5])))
    write(os.path.join(d, "passes.csv"), P, PASS_COLS)
    write(os.path.join(d, "solves.csv"), S, list(S[0].keys()))
    write(os.path.join(d, "steps.csv"), ST, list(ST[0].keys()))
    # checkpoints every 100 h_RK3 = every 4 steps: use c = 25 * (step + 1) as 'checkpoints' (toy)
    E = [dict(c=25 * (i + 1), t=1.0 + (i + 1) * DT, scheme_norm=errs[i], rel_l2=errs[i]) for i in range(4)]
    write(os.path.join(d, "errors.csv"), E, ["c", "t", "scheme_norm", "rel_l2"])
    cost = dict(cost_head=(1000.0 * (1.5 if net_arm else 1.0)) if cost_head is None else cost_head, cost_total=1100.0, cost_status="ok", price_table="toy.csv",
                counts=dict(n_f=100, n_Jf=99, n_solve_real=40, n_solve_complex=40, n_krylov=300, n_Lform=50))
    with open(os.path.join(d, "summary.json"), "w") as f:
        json.dump(dict(dict(arm=arm, case=case, N=N, completed=True, status="ok", cost=cost, priced=True,
                            record_only=dict(total_s=1.25)), **(summary_extra or {})), f)
    with open(os.path.join(d, "row.json"), "w") as f:
        json.dump(dict(dict(case=case, h_rk3=HR, floor_knobs=dict(piece_floor=3e-10)), **(row_extra or {})), f)


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cellget(rows, **kw):
    out = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    assert len(out) == 1, (kw, len(out))
    return out[0]


def test_toy():
    tmp = tempfile.mkdtemp(prefix="pdiag_")
    try:
        root = os.path.join(tmp, "run")
        # KH: C1 within 10% (PASS);  TGV: C1 1.6x at the end (FAIL, late + jump)
        toy_run(root, "plain", "KHr_64", 80, [1e-8, 1e-8, 1e-8, 1e-8])
        toy_run(root, "net", "KHr_64", 80, [1e-8, 1.05e-8, 1.1e-8, 1.1e-8], net_arm=True)
        toy_run(root, "plain", "TGVL_64", 65, [1e-8, 1e-8, 1e-8, 1e-8])
        toy_run(root, "net", "TGVL_64", 65, [1e-8, 1e-8, 1e-8, 1.6e-8], net_arm=True)
        # a smoke folder is ignored; arm P logs an ABSOLUTE e_piece (nu = 1 here, so e/nu = e)
        toy_run(root, "plain_smoke", "KHr_64", 80, [5e-8] * 4)
        # hermite estimate for one piece (step 0 solve 2; ABSOLUTE values, nu_state = the log's nu = 1) + an exact
        # leftover for the rejected piece (step 0 solve 1)
        hp = os.path.join(tmp, "herm.csv")
        write(hp, [dict(arm="A", case="KHr_64", N="N0080", step=0, solve=2, piece=2, nu_state=1.0, e_herm_E=4e-10,
                        e_herm_noE=8e-10, e_prod=1e-9)],
              ["arm", "case", "N", "step", "solve", "piece", "nu_state", "e_herm_E", "e_herm_noE", "e_prod"])
        tp = os.path.join(tmp, "truth.csv")
        write(tp, [dict(case="KHr_64", step=0, solve=1, k=5, E_over_nu=1e-10)], ["case", "step", "solve", "k", "E_over_nu"])
        out = os.path.join(tmp, "out")
        # law estimate from a toy Richardson table: C = 1e-15 everywhere
        rp = os.path.join(tmp, "rich.csv")
        write(rp, [dict(case=c, c_start=x, C=1e-15, status="ok") for c in ("KHr_64", "TGVL_64") for x in (0, 50, 100)],
              ["case", "c_start", "C", "status"])
        rc = PD.main(["--run", root, "--out", out, "--alias", "plain=A", "--alias", "net=C1", "--hermite", hp,
                      "--truth", tp, "--rich", rp])
        check(rc == 0, "toy rc %r" % rc)
        for flow in ("KHr_64_N80", "TGVL_64_N65"):
            for f in ("wouldfire.csv", "wouldfire_solves.csv", "arms.csv", "accuracy_points.csv", "accuracy_steps.csv",
                      "accuracy_verdict.csv", "runs.csv"):
                check(os.path.isfile(os.path.join(out, flow, f)), "%s/%s missing" % (flow, f))
            arms = rows_of(os.path.join(out, flow, "arms.csv"))
            check({a["flow"] for a in arms} == {flow}, "arms.csv pools flows: %s" % {a["flow"] for a in arms})
            check([a["arm"] for a in arms] == ["A", "C1"], "arm order %s" % [a["arm"] for a in arms])
        wf = rows_of(os.path.join(out, "KHr_64_N80", "wouldfire.csv"))
        rho = PD.RHO_MEASURED["KHr_64"]
        # floor 1e-9, pieces, all depths, arm A (law e): accepted pieces 3 per step x 4 = 12; each fires at k = 3
        # (D = 1e-9 <= 1e-9) -> 1 pass saved each; the rejected piece (D = 2e-9 / 2.06e-9) is NOT saved at 1e-9
        c = cellget(wf, arm="A", family="floor", candidate="floor 1e-09", estimate="law", scope="piece", depth="all")
        check(c["n_acc"] == "12" and c["acc_fired"] == "12" and c["passes_saved_acc"] == "12", "floor 1e-9 acc %s" % c)
        check(c["rej_would_accept"] == "0", "floor 1e-9 should not save the rejected piece")
        # leftover at k = 3: rho * D_4 = rho * 1e-10; e(law) depth 1: 1e-15 * (6.25)^5, depth 0: 1e-15 * 12.5^5
        e1, e0 = 1e-15 * 6.25 ** 5, 1e-15 * 12.5 ** 5
        lo = sorted([rho * 1e-10 / e1] * 8 + [rho * 1e-10 / e0] * 4)
        check(close(float(c["left_over_e_median"]), (lo[5] + lo[6]) / 2), "floor leftover median %s vs %s" % (c["left_over_e_median"], (lo[5] + lo[6]) / 2))
        check(close(float(c["unsafe_frac"]), sum(x > 1 for x in lo) / 12.0), "unsafe frac %s" % c["unsafe_frac"])
        # floor 3e-9: the rejected depth-0 piece is accepted at k = 3 (2e-9 <= 3e-9): own passes saved 4 - 3 = 1,
        # subtree = the two depth-1 pieces inside it (5 + 5 passes) per step
        c = cellget(wf, arm="A", family="floor", candidate="floor 3e-09", estimate="law", scope="piece", depth="all")
        check(c["rej_would_accept"] == "4" and c["rej_would_accept_top"] == "4", "floor 3e-9 rej %s" % c["rej_would_accept"])
        check(c["rej_own_passes_saved"] == "4" and c["rej_subtree_passes_top"] == "40", "subtree %s" % c["rej_subtree_passes_top"])
        # accepted pieces at floor 3e-9 fire at k = 3 too (1e-9 <= 3e-9; k = 2 has 1e-8)
        check(c["passes_saved_acc"] == "12", "floor 3e-9 saved %s" % c["passes_saved_acc"])
        check(c["passes_saved_total"] == str(12 + 4 + 40), "total %s" % c["passes_saved_total"])
        # the exact leftover of the rejected piece at step 0 (k_fire 3 -> E_4? truth given at k = 5: none) -> n = 0
        check(c["rej_exact_n"] == "0", "exact n %s" % c["rej_exact_n"])
        # full attempts never reach the floor
        c = cellget(wf, arm="A", family="floor", candidate="floor 3e-09", estimate="law", scope="full", depth="all")
        check(c["n_rej"] == "4" and c["rej_would_accept"] == "0", "full floor %s" % c)
        # relative test F=1 theta=1, law e, depth 1: fires at the first k >= 2 with D_k <= e1 = 9.5e-12: never (D_4 = 1e-10)
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="law", scope="piece", depth="1")
        check(c["acc_fired"] == "0", "relative depth1 fired %s" % c["acc_fired"])
        # depth 0: e0 = 3.05e-10 -> k = 3 (1e-9 > e0), k = 4 is the floor pass itself -> not fired (k < k_end)
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="law", scope="piece", depth="0")
        check(c["acc_fired"] == "0", "relative depth0 fired %s" % c["acc_fired"])
        # F = q/(1-q) (q = 0.1 -> 1/9): depth 0 at k = 3: 1e-9/9 = 1.1e-10 <= 3.05e-10 -> fires, saved 1 per piece;
        # rejected depth-0 piece at k = 3: q = 0.2 -> 0.25 * 2e-9 = 5e-10 > e0 -> no
        c = cellget(wf, arm="A", family="relative", candidate="F=q/(1-q) theta=1", estimate="law", scope="piece", depth="0")
        check(c["acc_fired"] == "4" and c["passes_saved_acc"] == "4" and c["rej_would_accept"] == "0", "rel geo d0 %s" % c)
        # hermite estimate exists for one solve only
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="hermite", scope="piece", depth="all")
        check(c["e_missing"] == str(16 - 1), "hermite missing %s" % c["e_missing"])
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="hermite_noEinv", scope="piece", depth="all")
        check(c["e_missing"] == str(16 - 1), "hermite_noEinv missing %s" % c["e_missing"])
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="ref_measured", scope="piece", depth="all")
        check(c["e_missing"] == str(16 - 1), "ref_measured missing %s" % c["e_missing"])
        c = cellget(wf, arm="C1", family="relative", candidate="F=1 theta=1", estimate="hermite", scope="piece", depth="all")
        check(c["e_missing"] == "16", "hermite rows of arm A must not reach C1: %s" % c["e_missing"])
        sol = [r for r in rows_of(os.path.join(out, "KHr_64_N80", "wouldfire_solves.csv"))
               if r["estimate"] == "hermite" and r["arm"] == "A" and r["step"] == "0" and r["solve"] == "2"
               and r["candidate"] == "floor 1e-09"]
        check(len(sol) == 1 and close(float(sol[0]["e_over_nu"]), 4e-10), "hermite e/nu %s" % [x["e_over_nu"] for x in sol])
        # lagged = the previous accepted PIECE: full attempts never get one (4 of 4 missing); pieces: the run's first two
        # pieces (step 0 solves 1, 2) come before any accepted piece (2 of 16 missing)
        c = cellget(wf, arm="A", family="floor", candidate="floor 1e-09", estimate="lagged", scope="full", depth="all")
        check(c["e_missing"] == "4", "lagged missing (full) %s" % c["e_missing"])
        c = cellget(wf, arm="A", family="floor", candidate="floor 1e-09", estimate="lagged", scope="piece", depth="all")
        check(c["e_missing"] == "2", "lagged missing (piece) %s" % c["e_missing"])
        # plain-rate reject on A = no change
        c = cellget(wf, arm="A", family="reject_plain_rate", scope="piece")
        check(c["acc_would_reject"] == "0" and c["rej_earlier"] == "0", "plain-rate on A %s" % c)
        # reject threshold 1.05: spares the piece rejected at 1.03 (x4), not the full attempt (1.2)
        c = cellget(wf, arm="A", family="reject_threshold", candidate="reject at applied rate > 1.05", scope="piece")
        check(c["rej_spared"] == "4" and c["passes_at_stake_top"] == "40", "rej thr %s" % c)
        c = cellget(wf, arm="A", family="reject_threshold", candidate="reject at applied rate > 1.05", scope="full")
        check(c["rej_spared"] == "0", "rej thr full %s" % c["rej_spared"])
        # gate / cap on C1: one hit per full attempt, at the reject pass
        for fam in ("gate_upper", "cap_c"):
            c = cellget(wf, arm="C1", family=fam, scope="full")
            check(c["net_passes_hit"] == "4" and c["hit_at_reject_pass"] == "4" and c["net_calls"] == "8", "%s %s" % (fam, c))
            c = cellget(wf, arm="A", family=fam, scope="full")
            check(c["net_passes_hit"] == "0", "%s on A" % fam)
        # arm table
        arms = {a["arm"]: a for a in rows_of(os.path.join(out, "KHr_64_N80", "arms.csv"))}
        A, C = arms["A"], arms["C1"]
        check(A["passes_total"] == str(4 * (4 + 5 * 4)), "passes_total %s" % A["passes_total"])
        check(A["pieces_d0_acc"] == "4" and A["pieces_d0_rej"] == "4" and A["pieces_d1_acc"] == "8", "depth table")
        check(A["full_rejected"] == "4" and A["full_accepted"] == "0", "full")
        check(C["net_calls"] == "8" and A["net_calls"] == "0", "net calls")
        check(close(float(C["cost_head_vs_A"]), 1.5), "cost ratio %s" % C["cost_head_vs_A"])
        check(C["rej_after_net_at_reject_pass"] == "4" and close(float(C["rej_after_net_share"]), 0.5), "rej after net %s" % C["rej_after_net_share"])
        check(close(float(A["rej_D_over_floor_median"]), (2.06e-9 / 3e-10 + 2.4e-5 / 3e-10) / 2), "rej D/floor %s" % A["rej_D_over_floor_median"])
        check(A["inner_it_source"] == "solve_its" and close(float(A["inner_it_per_pass_max"]), 8.0), "inner its %s" % A["inner_it_per_pass_max"])
        check(close(float(A["inner_tol_achieved_max"]), 5e-12), "achieved tol %s" % A["inner_tol_achieved_max"])
        check(close(float(A["field0_drift_final"]), 3e-9, 1e-6) and float(A["field1_drift_final"]) == 0.0, "drift %s" % A["field0_drift_final"])
        check(close(float(C["c_mean_field1_mean"]), -2e-12) and A.get("c_mean_field0_mean", "") == "", "c_mean fields")
        check(close(float(A["D_share_field0_mean"]), 0.75), "share")
        check(close(float(A["record_only_total_s"]), 1.25), "record-only")
        check(A["L_apply"] == str(4 * 2 * 24) and A["n_f"] == "100", "raw counts")
        # accuracy
        v = rows_of(os.path.join(out, "KHr_64_N80", "accuracy_verdict.csv"))[0]
        check(v["verdict"].startswith("PASS"), "KH accuracy %s" % v["verdict"])
        v = rows_of(os.path.join(out, "TGVL_64_N65", "accuracy_verdict.csv"))[0]
        check(v["verdict"].startswith("FAIL") and "higher" in v["verdict"], "TGV accuracy %s" % v["verdict"])
        # an up-jump (x1.6) after c = 600 is flagged: rerun the TGV toy on a c axis shifted past 600
        rep = open(os.path.join(out, "REPORT.md"), encoding="utf8").read()
        check("## KHr_64_N80" in rep and "## TGVL_64_N65" in rep and "$" not in rep and "\\frac" not in rep, "report")
        pts = [dict(c=c, ratio=1.0) for c in (700, 800)]
        check(PD.verdict("PASS", "FAIL", "").startswith("FAIL: up-jump"), "jump verdict")
        check(PD.direction([0.8]) == "better" and PD.direction([1.2, 0.8]) == "mixed", "direction")
        del pts
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_nu_join():
    """nu per solve = the logged floor threshold / the logged floor; the Hermite table's ABSOLUTE values are divided by
    it; nu recomputed from the saved state must equal it (NuMismatch otherwise); solves.csv nu disagreeing with the
    threshold is an anomaly; a table without the recorder's solve id is refused"""
    tmp = tempfile.mkdtemp(prefix="pdiag_nu_")
    try:
        root = os.path.join(tmp, "run")
        nu = 1.5878965230792113                       # a real logged nu (run_2 early smoke, KH step 0)
        toy_run(root, "plain", "KHr_64", 80, [1e-8] * 4, nu=nu, thr=True)
        hcols = ["arm", "case", "N", "step", "solve", "nu_state", "e_herm_E", "e_herm_noE", "e_prod"]
        hp = os.path.join(tmp, "herm.csv")
        write(hp, [dict(arm="A", case="KHr_64", N="N0080", step=1, solve=3, nu_state=nu * (1 + 3e-16), e_herm_E=6e-10,
                        e_herm_noE=9e-10, e_prod=3e-10)], hcols)
        out = os.path.join(tmp, "out")
        rc = PD.main(["--run", root, "--out", out, "--alias", "plain=A", "--hermite", hp])
        check(rc == 0, "nu toy rc %r" % rc)
        run = rows_of(os.path.join(out, "KHr_64_N80", "runs.csv"))[0]
        check(run["nu_checked"] == "1" and run["nu_checked_from_floor_thr"] == "1" and float(run["nu_max_rel_diff"]) < 1e-15,
              "nu check counted from the floor threshold %s" % run)
        sol = [r for r in rows_of(os.path.join(out, "KHr_64_N80", "wouldfire_solves.csv"))
               if r["estimate"] == "hermite" and r["step"] == "1" and r["solve"] == "3" and r["candidate"] == "floor 1e-09"]
        check(len(sol) == 1 and close(float(sol[0]["e_over_nu"]), 6e-10 / nu), "hermite / log nu %s" % [x["e_over_nu"] for x in sol])
        r = PD.Run(os.path.join(root, "KHr_64", "N0080", "plain"), {"plain": "A"})
        check(all(s["nu_src"] == "floor_thr / floor" and close(s["nu"], nu, 1e-15) for s in r.solves), "nu from floor_thr")
        # the assert: a state nu that differs from the log's (1e-9 relative) stops postrun
        write(hp, [dict(arm="A", case="KHr_64", N="N0080", step=1, solve=3, nu_state=nu * (1 + 1e-9), e_herm_E=6e-10)], hcols)
        try:
            PD.main(["--run", root, "--out", out, "--alias", "plain=A", "--hermite", hp])
            raised = False
        except PD.NuMismatch:
            raised = True
        check(raised, "NuMismatch on a 1e-9 nu difference")
        # solves.csv nu != floor_thr / floor -> anomaly (the threshold wins)
        sp = os.path.join(root, "KHr_64", "N0080", "plain", "solves.csv")
        S = rows_of(sp)
        S[7]["nu"] = "1.0"
        write(sp, S, list(S[0].keys()))
        r = PD.Run(os.path.join(root, "KHr_64", "N0080", "plain"), {"plain": "A"})
        check(any("!= solves.csv nu" in x for x in r.anom) and close(r.solves[7]["nu"], nu, 1e-15), "solves nu anomaly")
        # an old table (no 'solve' column) is refused
        write(hp, [dict(arm="A", case="KHr_64", step=1, piece=3, nu=nu, e_herm_E=6e-10)],
              ["arm", "case", "step", "piece", "nu", "e_herm_E"])
        try:
            PD.load_hermite(hp)
            refused = False
        except ValueError:
            refused = True
        check(refused, "old hermite table without 'solve' refused")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_lagged_piece():
    """SPEC 'lagged previous piece': an accepted FULL attempt between two pieces is skipped; e = e(prev piece) (h/h_prev)^5"""
    import numpy as np

    class Rich:
        src = "toy"

        def C(self, case, c):
            return 1.0

    class Rn:
        case, arm, arm_logged, N, e_logged_col = "KHr_64", "A", "A", 80, "e_piece_list"
    run = Rn()
    one = dict(D=np.array([1e-9]), qa=np.array([0.1]), n=1, c0=0.0, nu=2.0)
    run.solves = [dict(one, step=0, solve=0, kind="piece", acc=True, h=0.1, Hh=1.0, e_logged=7.0 / 2.0),
                  dict(one, step=1, solve=1, kind="full", acc=True, h=0.4, Hh=4.0, e_logged=5.0 / 2.0),
                  dict(one, step=2, solve=2, kind="piece", acc=False, h=0.2, Hh=2.0, e_logged=float("nan"))]
    PD.attach_estimates(run, Rich(), PD.HermLookup({}), {})
    s0, f, s2 = run.solves
    check(close(s2["e_lagged"], 7.0 * 2.0 ** 5 / 2.0) and s2["e_lagged_src"] == "piece step 0 solve 0",
          "lagged from the previous piece %s %s" % (s2["e_lagged"], s2["e_lagged_src"]))
    check(math.isnan(f["e_lagged"]) and math.isnan(s0["e_lagged"]), "no lagged on a full attempt / the first piece")


def test_price_table():
    """one locked price table: equal fingerprints pass; a different sha or a missing one on some arm stops postrun"""
    tmp = tempfile.mkdtemp(prefix="pdiag_price_")
    try:
        root = os.path.join(tmp, "run")
        toy_run(root, "plain", "KHr_64", 80, [1e-8] * 4)
        toy_run(root, "net", "KHr_64", 80, [1e-8] * 4, net_arm=True)

        def stamp(arm, sha):
            sp = os.path.join(root, "KHr_64", "N0080", arm, "summary.json")
            d = json.load(open(sp))
            if sha is None:
                d.pop("price_table_fingerprint", None)
            else:
                d["price_table_fingerprint"] = dict(root="/prices/locked", files=10, sha256=sha)
            json.dump(d, open(sp, "w"))
        out = os.path.join(tmp, "out")
        stamp("plain", "a" * 64)
        stamp("net", "a" * 64)
        rc = PD.main(["--run", root, "--out", out, "--alias", "plain=A", "--alias", "net=C1"])
        rep_ = open(os.path.join(out, "REPORT.md"), encoding="utf8").read()
        check(rc == 0 and "one fingerprint for all 2 runs" in rep_, "price table: equal fingerprints pass")
        for other in ("b" * 64, None):
            stamp("net", other)
            try:
                PD.main(["--run", root, "--out", out, "--alias", "plain=A", "--alias", "net=C1"])
                raised = False
            except PD.PriceTableMismatch:
                raised = True
            check(raised, "price table: %s on one arm stops postrun" % ("another sha" if other else "no fingerprint"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


CHECK9_TABLE = r"C:/Users/mouza/Downloads/pstop_check9_theta_sweep_20261111/table_flow_depth_theta.csv"


def test_check9_table():
    """check 7/9 logic is re-implemented (check9.py / check78.py run their analysis at import, so they cannot be
    imported): on the real run_c2 net-off logs, EVERY overlapping cell of check 9's published table (C current = law,
    F in {1, q/(1-q)}, theta in {0.1, 1}, per flow x depth) is reproduced: counts exactly, medians / p95 / unsafe
    fractions to 1e-9 relative"""
    if not (os.path.isdir(REAL) and os.path.isfile(CHECK9_TABLE)):
        print("SKIP check 9 table (absent)")
        return
    import hashlib
    check(hashlib.sha256(open(CHECK9_TABLE, "rb").read()).hexdigest() == PD.CHECK9_TABLE_SHA256,
          "published check 9 table sha256 = the one named in REPORT.md")
    tmp = tempfile.mkdtemp(prefix="pdiag_c9_")
    try:
        rc = PD.main(["--run", REAL, "--out", tmp, "--alias", "plain=A", "--alias", "net=C1"])
        check(rc == 0, "check9 table rc")
        pub = [r for r in rows_of(CHECK9_TABLE) if r["C_variant"] == "C current" and float(r["theta"]) in (0.1, 1.0)]
        flows = {"KHr_64": "KHr_64_N80", "TGVL_64": "TGVL_64_N65"}
        fmap = {"F=1": "F=1", "F=q/(1-q)": "F=q/(1-q)"}
        # published column -> (postrun column, kind)    kind: int = exact, float = 1e-9 relative (blank == blank)
        cols = (("n_accepted", "n_acc", int), ("n_rejected", "n_rej", int), ("passes_accepted", "passes_acc", int),
                ("fired_before_floor", "acc_fired", int), ("saved_total", "passes_saved_acc", int),
                ("rejected_stopped_by_candidate", "rej_would_accept", int),
                ("NXT_over_e_median", "left_over_e_median", float), ("NXT_over_e_p95", "left_over_e_p95", float),
                ("NXT_unsafe_frac", "unsafe_frac", float), ("floor_over_e_median", "floor_over_e_median", float))
        n_cells, bad = 0, []
        for r in pub:
            wf = rows_of(os.path.join(tmp, flows[r["flow"]], "wouldfire.csv"))
            c = cellget(wf, arm="A", family="relative", candidate="%s theta=%g" % (fmap[r["F"]], float(r["theta"])),
                        estimate="law", scope="piece", depth=r["depth"])
            n_cells += 1
            for pc, oc, kind in cols:
                a, b = r[pc].strip(), c[oc].strip()
                if kind is int:
                    if pc == "rejected_stopped_by_candidate" and a == "" and r["n_rejected"] == "0":
                        a = "0"                          # check 9 writes no value when a cell has no rejected piece
                    ok = a != "" and int(float(a)) == int(float(b))
                else:
                    ok = (a == "" and b == "") or (a != "" and b != "" and close(float(a), float(b), 1e-9))
                if not ok:
                    bad.append((r["flow"], r["depth"], r["F"], r["theta"], pc, a, b))
        check(n_cells == len(pub) and n_cells >= 12 and not bad, "check 9 published table reproduced on %d cells (%d mismatches %s)" % (
            n_cells, len(bad), bad[:4]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


WINDOW = 2000.0          # toy window in h_RK3 (as the cases)
T0 = 1.0


def job2_run(root, arm, case, N, cost, err, errs=None, net=False, **over):
    """a toy run with the job-2 recorder fields: row h_rk3 / dt / Nt_planned / T, summary finite_guard_ok /
    err_T_finite / err_T_scheme_norm / t0 / priced / rc (over: replacements, to test the typed reader)"""
    se = dict(finite_guard_ok=True, finite_guard_fired=False, n_nonfinite_outputs=0, err_T_finite=True,
              err_T_scheme_norm=err, err_T_rel_l2=err * 10, t0=T0, priced=True, rc=0)
    re_ = dict(h_rk3=HR, dt=WINDOW * HR / N, Nt_planned=N, T=T0 + WINDOW * HR)
    for k, v in over.items():
        (se if k in se else re_)[k] = v
    toy_run(root, arm, case, N, errs or [1e-8] * 4, net_arm=net, cost_head=cost, summary_extra=se, row_extra=re_)


NS = {"KHr_64": (65, 80, 100), "TGVL_64": (50, 65, 80)}
DEF_N = {"KHr_64": 80, "TGVL_64": 65}


def wp_a(N):
    """arm A: cost = 10 N, error = 1e-2 / cost^2 (a power law, so log-log interpolation is exact)"""
    c = 10.0 * N
    return c, 1e-2 / c ** 2


def wp_b(N):
    """arm B1: 0.8 x A's cost and 1.21 x A's error at the same N -> at EQUAL error B1 / A = 0.8 x 1.1 = 0.88"""
    c, e = wp_a(N)
    return 0.8 * c, 1.21 * e


def test_job2():
    """diag job 2: per-arm baseline from nof_core.baseline_of (G -> C2), two roots joined by (flow, N, arm), a
    duplicate is an error, work-precision ratio at equal error (hand value 0.88), typed recorder fields"""
    sys.path.insert(0, HERE)
    import nof_core as K
    if not hasattr(K, "baseline_of"):
        print("SKIP test_job2: this folder's nof_core has no baseline_of (job-1 recorder); run on the job-2 merged tree")
        return
    tmp = tempfile.mkdtemp(prefix="pdiag_job2_")
    try:
        r2, r3, r4 = (os.path.join(tmp, x) for x in ("run_2", "run_3", "run_dup"))
        for case in NS:
            n = DEF_N[case]
            job2_run(r2, "A", case, n, *wp_a(n))
            job2_run(r2, "B1", case, n, *wp_b(n))
            job2_run(r2, "C2", case, n, 1500.0, 2e-8, net=True)
            for m in NS[case]:
                if m != n:
                    job2_run(r3, "A", case, m, *wp_a(m))
                    job2_run(r3, "B1", case, m, *wp_b(m))
        job2_run(r3, "G1", "KHr_64", 80, 1400.0, 2e-8, errs=[1e-8, 1e-8, 1e-8, 1.6e-8], net=True)
        job2_run(r3, "G3", "KHr_64", 80, 1450.0, 2e-8, net=True, T=99.0)          # plan identity broken
        job2_run(r3, "G2", "TGVL_64", 65, 1500.0, 2e-8, net=True, finite_guard_ok="yes")   # wrong dtype
        out = os.path.join(tmp, "out")
        rc = PD.main(["--run", r3, "--run", r2, "--out", out])
        check(rc == 0, "job2 rc %r" % rc)
        acc = {(f, v["arm"]): v for f in ("KHr_64_N80", "TGVL_64_N65")
               for v in rows_of(os.path.join(out, f, "accuracy_verdict.csv"))}
        want = {("KHr_64_N80", "G1"): "C2", ("KHr_64_N80", "G3"): "C2", ("KHr_64_N80", "B1"): "A",
                ("KHr_64_N80", "C2"): "A", ("TGVL_64_N65", "G2"): "C2", ("TGVL_64_N65", "B1"): "A"}
        check(all(acc.get(k, {}).get("baseline") == b for k, b in want.items()) and ("KHr_64_N80", "A") not in acc,
              "per-arm baseline from nof_core.baseline_of: %s" % {k: acc.get(k, {}).get("baseline") for k in want})
        check(acc[("KHr_64_N80", "G1")]["verdict"].startswith("FAIL"), "G1 judged against C2 (1.6x at the end)")
        arms = {a["arm"]: a for a in rows_of(os.path.join(out, "KHr_64_N80", "arms.csv"))}
        check(set(arms) == {"A", "B1", "C2", "G1", "G3"} and arms["G1"]["baseline"] == "C2" and
              close(float(arms["G1"]["cost_head_vs_baseline"]), 1400.0 / 1500.0) and
              close(float(arms["G1"]["cost_head_vs_A"]), 1400.0 / 800.0), "two roots joined at KH N80; cost vs baseline")
        an = open(os.path.join(out, "anomalies.txt")).read()
        check("finite_guard_ok = 'yes' is not a bool" in an and "x Nt_planned" in an and "T 99.0" in an,
              "typed recorder fields: wrong dtype and broken dt x Nt = T - t0 flagged")
        runs = {(r["arm"]): r for r in rows_of(os.path.join(out, "KHr_64_N80", "runs.csv"))}
        check(close(float(runs["A"]["row_dt"]), WINDOW * HR / 80) and runs["A"]["row_Nt_planned"] == "80" and
              runs["A"]["summary_finite_guard_ok"] == "True" and runs["A"]["summary_err_T_finite"] == "True",
              "row / summary fields read into runs.csv")
        # work-precision: hand values
        wp = rows_of(os.path.join(out, "work_precision", "work_precision.csv"))
        bad = []
        for case, ns in NS.items():
            for at, n, ok in (("B1", ns[0], False), ("B1", ns[1], True), ("B1", ns[2], True),
                              ("A", ns[0], True), ("A", ns[1], True), ("A", ns[2], False)):
                r = [x for x in wp if x["flow"] == case and x["point_arm"] == at and x["N"] == str(n)]
                if len(r) != 1:
                    bad.append((case, at, n, "rows %d" % len(r)))
                    continue
                r = r[0]
                if ok and not (r["cost_ratio_B1_over_A"] and close(float(r["cost_ratio_B1_over_A"]), 0.88, 1e-12)):
                    bad.append((case, at, n, r["cost_ratio_B1_over_A"]))
                if not ok and (r["cost_ratio_B1_over_A"] or "NOT DETERMINED" not in r["note"]):
                    bad.append((case, at, n, "expected NOT DETERMINED", r["note"]))
        check(not bad and len(wp) == 12, "work-precision: B1 / A = 0.88 at equal error, outside range NOT DETERMINED %s"
              % bad[:3])
        check(all(os.path.isfile(os.path.join(out, "work_precision", c + ".png")) for c in NS), "work-precision figures")
        rep_ = open(os.path.join(out, "REPORT.md"), encoding="utf8").read()
        check("log(cost) linear in log(error at T)" in rep_ and "G1 vs C2" in rep_, "report states interpolation and baselines")
        # a point without a finite error at T is left out of the curve, with the reason
        class Rr:
            pass
        x = Rr()
        x.case, x.arm, x.N, x.dir = "KHr_64", "A", 65, "d"
        x.summary, x.sf = dict(cost=dict(cost_head=650.0)), dict(err_T_finite=False, err_T_scheme_norm=None, priced=True)
        pts, out_ = PD.wp_curve([x], "KHr_64", "A")
        check(pts == [] and out_ == [(65, "no finite error at T")], "wp_curve leaves a point without error at T out")
        # the same (flow, N, arm) under two roots is an error
        job2_run(r4, "A", "KHr_64", 80, *wp_a(80))
        try:
            PD.main(["--run", r3, "--run", r2, "--run", r4, "--out", os.path.join(tmp, "out_dup")])
            raised = False
        except PD.DuplicateRun as ex:
            raised = "KHr_64 N 80 arm A found twice" in str(ex)
        check(raised, "duplicate (flow, N, arm) across roots -> DuplicateRun")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_jump():
    """accuracy(): an arm up-jump above 1.5x between checkpoints after c = 600 fails, a late level within 15% passes"""
    class R:
        pass
    b, a = R(), R()
    for r, errs in ((b, [1e-8] * 12), (a, [1e-8] * 6 + [1.6e-8] + [1.05e-8] * 5)):
        r.errors = [dict(c=100 * (i + 1), t=0, scheme_norm=e) for i, e in enumerate(errs)]
        r.steps, r.flow, r.case, r.tc0, r.hr = [], "KHr_64_N80", "KHr_64", 0.0, 1.0
    b.arm, a.arm = "A", "X"
    p, s, v = PD.accuracy(b, a)
    check(v["jump_rule"] == "FAIL" and v["upjumps_arm_over_1p5"] == "c700:x1.60", "jump %s" % v["upjumps_arm_over_1p5"])
    check(v["late_rule"] == "FAIL", "late (c 700 = 1.6x inside the last 1000) %s" % v["late_rule"])
    b.errors = [dict(c=100 * (i + 1), t=0, scheme_norm=1e-8) for i in range(20)]
    a.errors = [dict(c=100 * (i + 1), t=0, scheme_norm=e) for i, e in enumerate([2e-8] * 2 + [1.1e-8] * 18)]
    p, s, v = PD.accuracy(b, a)
    check(v["verdict"].startswith("PASS"), "early-only change passes the late rule %s" % v["verdict"])
    check(v["early_max_abs_dev"] > 0.9, "early change is reported %s" % v["early_max_abs_dev"])


def test_real():
    if not os.path.isdir(REAL):
        print("SKIP real logs (absent)")
        return
    tmp = tempfile.mkdtemp(prefix="pdiag_real_")
    try:
        rc = PD.main(["--run", REAL, "--out", tmp, "--alias", "plain=A", "--alias", "net=C1"])
        check(rc == 0, "real rc")
        wf = rows_of(os.path.join(tmp, "KHr_64_N80", "wouldfire.csv"))
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="law", scope="piece", depth="0")
        check((c["n_acc"], c["passes_acc"], c["acc_fired"], c["passes_saved_acc"]) == ("45", "566", "45", "134"), "check9 F=1 %s" % c)
        check(abs(float(c["left_over_e_median"]) - 0.63) < 0.01 and abs(float(c["left_over_e_p95"]) - 0.77) < 0.01
              and float(c["unsafe_frac"]) == 0.0, "check9 F=1 leftover %s" % c["left_over_e_median"])
        check(c["rej_would_accept"] == "31" and c["n_rej"] == "109", "check9 F=1 rejected %s" % c["rej_would_accept"])
        c = cellget(wf, arm="A", family="relative", candidate="F=q/(1-q) theta=1", estimate="law", scope="piece", depth="0")
        check((c["acc_fired"], c["passes_saved_acc"], c["rej_would_accept"]) == ("44", "293", "72"), "check9 geo %s" % c)
        check(abs(float(c["left_over_e_median"]) - 1.62) < 0.01 and abs(float(c["unsafe_frac"]) - 0.867) < 0.002, "check9 geo leftover")
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=0.1", estimate="law", scope="piece", depth="1")
        check(abs(float(c["left_over_e_median"]) - 0.22) < 0.01 and abs(float(c["unsafe_frac"]) - 0.15) < 0.01, "check9 KH d1")
        wf = rows_of(os.path.join(tmp, "TGVL_64_N65", "wouldfire.csv"))
        c = cellget(wf, arm="A", family="relative", candidate="F=1 theta=1", estimate="law", scope="piece", depth="0")
        check(c["acc_fired"] == "0" and abs(float(c["left_over_e_median"]) - 5.3) < 0.05 and abs(float(c["unsafe_frac"]) - 0.95) < 0.01, "check9 TGV")
        arms = {a["arm"]: a for a in rows_of(os.path.join(tmp, "KHr_64_N80", "arms.csv"))}
        check(close(float(arms["A"]["cost_head"]), 23981.51695751485) and arms["A"]["passes_total"] == "3308", "KH A cost/passes")
        check(arms["C1"]["net_calls"] == "2364" and arms["C1"]["pieces_rejected"] == "318", "KH C1 structure")
        v = rows_of(os.path.join(tmp, "KHr_64_N80", "accuracy_verdict.csv"))[0]
        check(close(float(v["final_ratio"]), 2.4393150126707527e-08 / 1.1255256186050882e-08), "final ratio")
        an = open(os.path.join(tmp, "anomalies.txt")).read().strip()
        check(an == "", "anomalies on the real logs: %s" % an[:300])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_toy()
    test_nu_join()
    test_lagged_piece()
    test_price_table()
    test_check9_table()
    test_job2()
    test_jump()
    test_real()
    print("FAILURES: %d" % len(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)
