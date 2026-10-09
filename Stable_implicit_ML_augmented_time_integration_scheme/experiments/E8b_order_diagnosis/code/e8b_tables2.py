"""Tables for E8b GPU job 2 (Addendum 2).  python e8b_tables2.py [entries_dir] [--full] > tables2.md"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith("--")]
FULL = "--full" in sys.argv
D = args[0] if args else os.path.join(os.path.dirname(HERE), "results", "orcd_entries")


def load(eid):
    p = os.path.join(D, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def g(x, f="%.3e"):
    return "–" if x is None else (f % x)


def sl(v):
    return ", ".join("–" if s is None else "%.2f" % s for s in (v or []))


def st(r):
    return "not recorded" if r is None else str(r.get("status"))


def part1():
    print("## Part 1a: RK3 alone, weak heater 128^3, kappa0/100, h = original h_RK3\n")
    r16, rk = load("P1a|ref16"), load("P1a|rk3")
    if r16 and "diff_vs_E8b_richardson_scheme_norm" in r16:
        print("Reference difference |Kahan RK3 h/16 - E8b Richardson (h/8 vs h/4)| in the scheme norm, with the E8b "
              "Richardson error estimates A/B:\n")
        print("| time (x h) | Kahan16 - Richardson | E8b A | E8b B |")
        print("|---|---|---|---|")
        for j, v in r16["diff_vs_E8b_richardson_scheme_norm"].items():
            e = (r16.get("E8b_richardson_est") or {}).get(j) or {}
            print("| %s | %.2e | %s | %s |" % (j, v, g(e.get("estA"), "%.1e"), g(e.get("estB"), "%.1e")))
        print()
    else:
        print("ref16: %s\n" % st(r16))
    for nm, rr in (("1a (limiters on)", rk), ("1b (limiters off)", load("P1b|rk3"))):
        if rr is None or "global" not in rr:
            print("RK3 %s: %s\n" % (nm, st(rr)))
            continue
        print("RK3 alone %s, global error at t0 + 64 h:\n" % nm)
        print("| dt | steps | err vs Kahan RK3 h/16 | err vs Richardson h/8-h/4 |")
        print("|---|---|---|---|")
        for m, d in rr["global"].items():
            print("| %s x h | %d | %s | %s |" % (m, d["steps"], g(d.get("err_vs_kahan16")), g(d.get("err_vs_richardson"))))
        print("\nslopes: vs Kahan16 %s; vs Richardson %s\n" % (sl(rr.get("global_slopes_vs_kahan16")),
                                                           sl(rr.get("global_slopes_vs_richardson"))))
        print("RK3 one step from u_n at t0 + 64 h:\n")
        print("| dt | err vs Kahan16 | err vs Richardson |")
        print("|---|---|---|")
        for m, d in rr["local"].items():
            print("| %s x h | %s | %s |" % (m, g(d.get("err_vs_kahan16")), g(d.get("err_vs_richardson"))))
        print("\nslopes: vs Kahan16 %s; vs Richardson %s\n" % (sl(rr.get("local_slopes_vs_kahan16")),
                                                           sl(rr.get("local_slopes_vs_richardson"))))
    print("## Part 1b: limiters off\n")
    rf = load("P1b|ref")
    if rf is None or rf.get("status") != "ok":
        print("reference: %s %s\n" % (st(rf), (rf or {}).get("error", "")))
    else:
        print("Limiter state: `%s`\n" % json.dumps(rf.get("limiters"), default=str))
        print("Reference (limiters off): compensated RK3 h/8 Richardson vs h/4; A = |fine-coarse|/7, B = vs Richardson(h/4,h/2); "
              "and Kahan RK3 h/16.  max|lambda(L)| = %.4g\n" % rf["max_abs_lambda_L"])
        print("| time (x h) | A | B | Kahan16 - Richardson |")
        print("|---|---|---|---|")
        for j, e in rf["est"].items():
            print("| %s | %.1e | %.1e | %.1e |" % (j, e["estA"], e["estB"], e["kahan16_minus_richardson"]))
        print()
    print("New scheme (FD slope, 1e-9 stop, cap 50), limiters off, global error at t0 + 64 h:\n")
    print("| M | error | max|x| | passes mean / max | capped | stalled | not ok | non-finite | status |")
    print("|---|---|---|---|---|---|---|---|---|")
    errs = []
    for m in (1, 2, 4, 8):
        r = load("P1b|FD|M%d" % m)
        if r is None or "steps" not in r:
            print("| %d | %s |||||||| " % (m, st(r)))
            errs.append(None)
            continue
        errs.append(r.get("err_end"))
        print("| %d | %s | %.3f | %s / %s | %d | %d | %d | %d | %s |" % (
            m, g(r.get("err_end")), r["max_x"], g(r.get("passes_mean"), "%.1f"), max(r["passes"]) if r["passes"] else "–",
            r["n_capped"], r["n_stalled"], r["n_not_ok"], r["n_nonfinite"], r["status"]))
    s = [math.log(b / a) / math.log(2) if (a and b) else None for a, b in zip(errs[:-1], errs[1:])]
    print("\nslopes: %s\n" % sl(s))
    r = load("P1b|local|FD")
    if r and "per_M" in r:
        print("New scheme one step from u_n at t0 + 64 h (limiters off):\n")
        print("| M | error | passes | G/G0 | status | ref A | ref B |")
        print("|---|---|---|---|---|---|---|")
        for m, x in r["per_M"].items():
            print("| %s | %s | %d | %s | %s | %.1e | %.1e |" % (m, g(x["err"]), x["passes"], g(x["G_final_over_G0"], "%.1e"),
                                                          x["status"], x["ref_estA"], x["ref_estB"]))
        print("\nslopes: %s\n" % sl(r["slopes"]))
    else:
        print("one-step: %s\n" % st(r))


def part2():
    print("## Part 2: Taylor-Green 128^3, M = 2, 1e-9 stop, 50 steps, twice\n")
    a, b, k = load("P2|run1"), load("P2|run2"), load("P2|rk3own")
    for nm, r in (("run 1", a), ("run 2", b)):
        print("%s: %s, host %s, device %s, steps done %s" % (nm, st(r), (r or {}).get("host"), (r or {}).get("device"),
                                                            (r or {}).get("n_steps_done")))
    print()
    pa = {s["step"]: s for s in (a or {}).get("per_step", [])}
    pb = {s["step"]: s for s in (b or {}).get("per_step", [])}
    pk = {s["step"]: s for s in (k or {}).get("per_step", [])}
    print("| step | err run 1 | err run 2 | run1 - run2 | ratio run 1 | ratio run 2 | RK3 own err | RK3 own ratio | RK3-ref A | "
          "RK3 err est (h vs h/2) | G/G0 run 1 | G/G0 run 2 | passes 1 / 2 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in range(1, 51):
        x, y, z = pa.get(s, {}), pb.get(s, {}), pk.get(s, {})
        ea, eb = x.get("step_err_refnorm"), y.get("step_err_refnorm")
        print("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s |" % (
            s, g(ea), g(eb), g(abs(ea - eb) if (ea is not None and eb is not None) else None, "%.1e"),
            g(x.get("err_ratio"), "%.3f"), g(y.get("err_ratio"), "%.3f"), g(z.get("rk3_err_refnorm")),
            g(z.get("rk3_err_ratio"), "%.3f"), g(z.get("ref_estA"), "%.1e"), g(x.get("rk3_ref_err_est"), "%.1e"),
            g(x.get("G_final_over_G0"), "%.1e"), g(y.get("G_final_over_G0"), "%.1e"), x.get("passes", "–"),
            y.get("passes", "–")))
    print("\n(errors in the norm with the scales of the RK3 reference at that time; ratio = err_k / err_{k-1} in the "
          "E8 march convention, scales of u_n)\n")


def part3():
    print("## Part 3: sound waves, AD (exact) chord products vs FD products\n")
    print("| n | y | products | M | steps | passes mean / max | max inner its | capped steps | amp ratio min / max | "
          "RK3 amp ratio | min p / p0 | status |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in (16, 4):
        for y in ("0p35", "0p7", "1p5", "3"):
            for v in ("EX", "FD"):
                r = load("P3|n%d|%s|y%s" % (n, v, y))
                if r is None or not r.get("per_step"):
                    print("| %d | %s | %s | %s |||||||| " % (n, y.replace("p", "."), v, st(r)))
                    continue
                per = r["per_step"]
                pas = [q["passes"] for q in per]
                inn = [q["max_inner"] for q in per if q.get("max_inner") is not None]
                ar = [q["amp_ratio"] for q in per if q.get("amp_ratio") is not None]
                arr = [q["amp_ratio_ref"] for q in per if q.get("amp_ratio_ref") is not None]
                mp = [q["min_p_over_p0"] for q in per if q.get("min_p_over_p0") is not None]
                src = "AD" if v == "EX" else ("FD (E9 entry)" if r.get("status") == "from_E9" else "FD")
                print("| %d | %s | %s | %s | %d | %.1f / %d | %s | %d | %s / %s | %s | %s | %s |" % (
                    n, y.replace("p", "."), src, g(r.get("M"), "%.3g"), len(per), sum(pas) / len(pas), max(pas),
                    max(inn) if inn else "–", sum(1 for q in per if q.get("capped")),
                    g(min(ar) if ar else None, "%.6f"), g(max(ar) if ar else None, "%.6f"),
                    g(sum(arr) / len(arr) if arr else None, "%.6f"), g(min(mp) if mp else None, "%.6f"),
                    r.get("run_status", r.get("status"))))
    print()
    if FULL:
        for n in (16, 4):
            for y in ("0p35", "0p7", "1p5", "3"):
                for v in ("EX", "FD"):
                    r = load("P3|n%d|%s|y%s" % (n, v, y))
                    if not r or not r.get("per_step"):
                        continue
                    print("### n=%d y=%s %s per step\n" % (n, y, v))
                    print("| step | inner its per pass | passes | capped | amp ratio | min p / p0 |")
                    print("|---|---|---|---|---|---|")
                    for q in r["per_step"]:
                        print("| %d | %s | %d | %s | %s | %s |" % (q["step"], q["inner_its_per_pass"], q["passes"], q["capped"],
                                                             g(q.get("amp_ratio"), "%.6f"), g(q.get("min_p_over_p0"), "%.6f")))
                    print()


def part4():
    print("## Part 4: conduction bump on a hot background (64^3)\n")
    b = load("P4|build")
    if b is None:
        print("build: not recorded\n")
        return
    print("build status: %s %s\n" % (b.get("status"), b.get("error", "")))
    if "desc" in b:
        d = b["desc"]
        print("T_bg = %.6g (max T of the weak heater 64^3; its median T = %.6g), p = %.6g (median p), peak 4 T_bg, sigma 6 "
              "cells; kappa %s\n" % (d["T_background"], d["T_median_base"], d["p_uniform"], d["kappa"]))
        print("RK3 conduction-limited step h_cond = %.6g (0.9 x 2.51/|lambda_max(J_G)|, lambda = %s), acoustic step "
              "h_ac = %.6g (CFL 0.9); used h = %.6g\n" % (b["h_cond"], b["h_sources"].get("lambda_max_JG"), b["h_ac"],
                                                          b["h_RK3_used"]))
    if b.get("z_at_M"):
        print("| M | z_L (heat eigenvalue x dt) | largest |z_N| |")
        print("|---|---|---|")
        for m, z in b["z_at_M"].items():
            print("| %s | %.3f %+.3fi | %.3f |" % (m, z["z_L"][0], z["z_L"][1], z["abs_z_N_max"]))
        print()
    print("| M | steps done | final err | max err ratio (steps 5-50) | capped | stalled | passes mean / max | max inner its | "
          "min rho | min p | min T | status |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in (20, 30, 50, 100):
        r = load("P4|M%d" % m)
        if r is None or not r.get("per_step"):
            print("| %d | %s |||||||||| " % (m, st(r)))
            continue
        per = r["per_step"]
        rat = [q["err_ratio"] for q in per[4:] if q.get("err_ratio") is not None]
        inn = [x for q in per for x in (q.get("inner_its_per_pass") or []) if x is not None]
        ph = [q.get("phys_u_next") or {} for q in per]
        mr = [p.get("min_rho") for p in ph if p.get("min_rho") is not None]
        mpp = [p.get("min_p") for p in ph if p.get("min_p") is not None]
        mt = [p.get("min_T") for p in ph if p.get("min_T") is not None]
        pas = [q["passes"] for q in per]
        print("| %d | %d | %s | %s | %d | %d | %.1f / %d | %s | %s | %s | %s | %s |" % (
            m, len(per), g(per[-1].get("step_err")), g(max(rat) if rat else None, "%.3f"),
            sum(1 for q in per if q.get("capped")), sum(1 for q in per if q.get("stalled")), sum(pas) / len(pas), max(pas),
            max(inn) if inn else "–", g(min(mr) if mr else None, "%.6g"), g(min(mpp) if mpp else None, "%.6g"),
            g(min(mt) if mt else None, "%.6g"), r.get("status")))
    print()
    if FULL:
        for m in (20, 30, 50, 100):
            r = load("P4|M%d" % m)
            if not r or not r.get("per_step"):
                continue
            print("### M = %d per step\n" % m)
            print("| step | err | ratio | RK3 ref err est | capped | stalled | passes | inner its | min rho | min p | min T |")
            print("|---|---|---|---|---|---|---|---|---|---|---|")
            for q in r["per_step"]:
                p = q.get("phys_u_next") or {}
                print("| %d | %s | %s | %s | %s | %s | %d | %s | %s | %s | %s |" % (
                    q["step"], g(q.get("step_err")), g(q.get("err_ratio"), "%.3f"), g(q.get("rk3_ref_err_est"), "%.1e"),
                    q.get("capped"), q.get("stalled"), q["passes"], q.get("inner_its_per_pass"),
                    g(p.get("min_rho"), "%.6g"), g(p.get("min_p"), "%.6g"), g(p.get("min_T"), "%.6g")))
            print()


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
