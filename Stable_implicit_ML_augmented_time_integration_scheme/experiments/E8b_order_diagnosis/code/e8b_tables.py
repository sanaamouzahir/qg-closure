"""E8b tables from the fetched GPU entries (laptop, numpy-free).  python e8b_tables.py [entries_dir] > tables.md"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "results", "orcd_entries")


def load(eid):
    p = os.path.join(D, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def g(x, f="%.3e"):
    return "–" if x is None else (f % x)


def slopes(errs, Ms):
    out = []
    for a, b, ma, mb in zip(errs[:-1], errs[1:], Ms[:-1], Ms[1:]):
        out.append("%.2f" % (math.log(b / a) / math.log(mb / ma)) if (a and b and a > 0 and b > 0) else "–")
    return ", ".join(out)


def ref_line(tag, js):
    r = load("%s|ref" % tag)
    if r is None or r.get("status") != "ok":
        return "reference missing (%s)" % (r or {}).get("status")
    s = ["j=%s: A %.1e, B %.1e" % (j, r["est"][str(j)]["estA"], r["est"][str(j)]["estB"]) for j in js]
    return ("compensated RK3 h/8, Richardson p=3 vs h/4 (wall %.0f s); reference error in the scheme norm, A = |fine-coarse|/7, "
            "B = |R(h/8,h/4)-R(h/4,h/2)|: " % r["wall_s"]) + "; ".join(s) + \
           "; max|lambda(L)| (Arnoldi 40) = %.4g (t0 %s, end %s; rel. Ritz residual %.1e / %.1e)" % (
               r["max_abs_lambda_L"], r["L_spectrum_arnoldi40"]["t0"]["extreme"], r["L_spectrum_arnoldi40"]["t_end"]["extreme"],
               r["L_spectrum_arnoldi40"]["t0"]["extreme_rel_residual"], r["L_spectrum_arnoldi40"]["t_end"]["extreme_rel_residual"])


def global_table(prefix, Ms, T):
    print("| slope | " + " | ".join("%d x h" % m for m in Ms) + " | slopes |")
    print("|---|" + "---|" * (len(Ms) + 1))
    for v in ("FD", "EX"):
        rows = [load("%s|%s|M%d" % (prefix, v, m)) for m in Ms]
        errs = [r.get("err_end") if r else None for r in rows]
        print("| %s | " % v + " | ".join(g(e) for e in errs) + " | %s |" % slopes(errs, Ms))
    print()
    print("| slope | M | steps | max|x| | passes mean / max | capped | stalled | not ok | non-finite | max G/G0 | wall s | status |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in ("FD", "EX"):
        for m in Ms:
            r = load("%s|%s|M%d" % (prefix, v, m))
            if r is None:
                print("| %s | %d | not recorded |||||||||" % (v, m))
                continue
            if "steps" not in r:
                print("| %s | %d | %s |||||||||" % (v, m, r.get("status")))
                continue
            print("| %s | %d | %d | %.3f | %.1f / %d | %d | %d | %d | %d | %s | %.0f | %s |" % (
                v, m, r["steps_after_start"], r["max_x"], r["passes_mean"], max(r["passes"]), r["n_capped"],
                r["n_stalled"], r["n_not_ok"], r["n_nonfinite"], g(r["max_G_final_over_G0"], "%.1e"), r["wall_s"],
                r["status"]))
    print()


def local_table(tag):
    print("| slope | M | error | max|x| | passes | G/G0 | status | ref A | ref B |")
    print("|---|---|---|---|---|---|---|---|---|")
    for v in ("FD", "EX"):
        r = load("%s|local|%s" % (tag, v))
        if r is None or "per_M" not in r:
            print("| %s | not recorded / %s ||||||||" % (v, (r or {}).get("status")))
            continue
        for m, x in r["per_M"].items():
            print("| %s | %s | %s | %.3f | %d | %s | %s | %.1e | %.1e |" % (v, m, g(x["err"]), x["max_x"], x["passes"],
                                                                          g(x["G_final_over_G0"], "%.1e"), x["status"],
                                                                          x["ref_estA"], x["ref_estB"]))
        print("| %s slopes | %s ||||||||" % (v, ", ".join("–" if s is None else "%.2f" % s for s in r["slopes"])))
    print()


def main():
    print("## Part A1 (weak heater 128^3, kappa0/100; end t0 + 64 h)\n")
    print(ref_line("A", [64]) + "\n")
    global_table("A1", (1, 2, 4, 8), 64)
    print("## Part A2 (end t0 + 512 h)\n")
    print(ref_line("A", [512]) + "\n")
    global_table("A2", (8, 16, 32, 64), 512)
    print("## Part A one-step (u_n at t0 + 64 h)\n")
    local_table("A")
    print("## Part B (Taylor-Green 128^3; end t0 + 64 h)\n")
    print(ref_line("B", [64]) + "\n")
    global_table("B", (1, 2, 4, 8), 64)
    print("### Part B one-step (u_n at t0 + 8 h)\n")
    local_table("B")
    print("## Part C (weak heater 128^3, original kappa0; ONE step, S0; reference RK3 at h_RK3 from the same u_n)\n")
    print("| M | slope | error (Norm u_n) | ref err est | passes | stop | residual eval (t_f) | step cost (t_f) | predictor | residual evals | chord products | precond CG | other | n_f | n_jvp | FGMRES its |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in (10, 20, 30):
        r = load("C|M%d" % m)
        if r is None or "runs" not in r:
            print("| %d | %s |" % (m, (r or {}).get("status")))
            continue
        for v in ("FD", "EX", "CD"):
            x = r["runs"][v]
            s = x["split_tf"]
            print("| %d | %s | %s | %.1e | %d | %s | %.2f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %d | %d | %s |" % (
                m, v, g(x["err"]), r["ref_err_est_norm_un"], x["passes"], x["stop"], x["residual_eval_tf"],
                x["step_cost_tf"], s["predictor"], s["residual_evals"], s["chord_products"], s["preconditioner_CG"],
                s["other"], x["n_f"], x["n_jvp"], x["fgmres_its"]))
    r = load("C|M10")
    if r:
        print("\nt_f = %.3f ms (measured in the job)\n" % r["t_f_ms"])
    print("## Part D (FD gate along v = f/|f|, c = 1e-7; pass <= 1e-6)\n")
    print("| state | gated rel err along f | verdict | random dirs J max | J(Jv) max | additivity of A max | A at M |")
    print("|---|---|---|---|---|---|---|")
    for st in ("Q1a_128", "H1_128", "TGVr_128", "B2_64", "B2_128"):
        r = load("D|%s" % st)
        if r is None or "gated_along_f_rel_l2" not in r:
            print("| %s | %s ||||||" % (st, (r or {}).get("status")))
            continue
        q = r["reported_random"]
        print("| %s | %.2e | %s | %.2e | %.2e | %.2e | %g |" % (st, r["gated_along_f_rel_l2"], r["status"], q["max_J_rel"],
                                                             q["max_JJ_rel"], q["max_additivity_rel"], r["chord_A_at_M"]))


if __name__ == "__main__":
    main()
