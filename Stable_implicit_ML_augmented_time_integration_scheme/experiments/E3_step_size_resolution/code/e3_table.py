"""E3 per-case table (markdown) from results/summary.json:  python e3_table.py [--res ../results] > table.md

One row per (case, population): h_heat (min over outputs, c_p form), h_ac (min), h_RK3 (adaptive min), observed
RK3 order p_succ range over (t, field in rho, mom, E) and the fraction inside [2.7, 3.3], h_acc(p = 1..4) with
C = C_cal (min over t and fields) and the gain min_t h_acc(p=3)/h_RK3(t), per tolerance kind; then gate flags.
"""
import argparse
import json
import os

import e3_common as C


def f(x, fmt="%.3g"):
    return "-" if x is None else (fmt % x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(C.E3, "results"))
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.res, "summary.json")))
    SCH = [("p1_Ccal", "p=1 [norm-RK3cal]"), ("p2_Ccal", "p=2 [norm-RK3cal]"), ("p3_Ccal", "p=3 [norm-RK3cal = RK3 measured]"),
           ("p4_Ccal", "p=4 [norm-RK3cal]"), ("p1_C1", "p=1 [norm-bound]"), ("p2_C1", "p=2 [norm-bound]"),
           ("p3_C1", "p=3 [norm-bound]"), ("p4_C1", "p=4 [norm-bound]"), ("RK3_PE", "RK3 [RK-PE]"),
           ("BDF4", "BDF4 [exact-LMM]"), ("AM4", "AM4 [exact-LMM]"), ("SBDF4_impl", "SBDF4 [exact-LMM, implicit part]"),
           ("ARK4", "ARK4(3)6L [norm-bound only]"), ("RK3_fit", "RK3 [measured p_fit law]"), ("RK3_top3", "RK3 [measured top rung, h^3 up]")]
    print("h_acc = min over t_k and fields (rho, mom, E); gain = min over t_k of h_acc/h_RK3(t); cells 'h_acc / gain'.")
    print()
    print("| case | pop | h_heat | h_ac | h_RK3 | p_succ range (frac in band) | tol | " + " | ".join(l for _, l in SCH) + " |")
    print("|" + "---|" * (7 + len(SCH)))
    for cid, s in S.items():
        for pop, d in s["per_pop"].items():
            pr = d.get("p_succ_range")
            prs = "-" if not pr else "%.2f..%.2f (%.2f)" % (pr[0], pr[1], d.get("p_succ_frac_in_band") or 0)
            tks = sorted({k.rsplit("|", 1)[0] for k in d if "|" in k})   # tol kind, or "win:<name>[t0,t1]|<tol kind>"
            for tk in tks:
                cells = []
                for key, _ in SCH:
                    c = d.get("%s|%s" % (tk, key), {})
                    cells.append("%s / %s" % (f(c.get("h_acc_min")), f(c.get("gain_min"))))
                print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    cid, pop, f(s["h_heat_cp_min"]), f(s["h_ac_min"]), f(s["h_RK3_min_at_outputs"]), prs, tk,
                    " | ".join(cells)))
    print()
    print("| case | pop | G1 order | G2 x2 predict | G2L local | G2PE global | G2LPE local | G3 ref<<tol | G4 FD1=f | G7 FD vs AD | G8 Taylor | G5 limiters | G6 fronts |")
    print("|" + "---|" * 13)
    for cid, s in S.items():
        g = s["gates"]
        for pop in g.get("smooth_pops", []):
            q = g[pop]

            def cell(key, v="value"):
                x = q[key]
                val = x.get(v, x.get("frac_in_band"))
                if x.get("pass") is None:
                    return "n/a"
                return "%s (%s)" % ("PASS" if x.get("pass") else "FAIL", f(val))
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                cid, pop, cell("G1_order"), cell("G2_prediction_x2"), cell("G2L_local_x2"), cell("G2PE_global_x2"),
                cell("G2LPE_local_x2"), cell("G3_ref_vs_dt0_4_over_tol_max"), cell("G4_fd1_vs_f_max"),
                cell("G7_fd_plateau_vs_ad_max_k<=4"), cell("G8_taylor_last_over_tol_max"),
                "PASS" if g["G5_limiters"]["pass"] else "FAIL",
                "-" if g["G6_fronts_max_cells"]["pass"] is None else "%s (%s cells)" % (
                    "PASS" if g["G6_fronts_max_cells"]["pass"] else "FAIL", f(g["G6_fronts_max_cells"]["value"]))))


if __name__ == "__main__":
    main()
