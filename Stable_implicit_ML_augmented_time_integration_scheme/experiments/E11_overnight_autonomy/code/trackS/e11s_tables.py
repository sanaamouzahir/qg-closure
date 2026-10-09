"""E11 Track S tables (laptop, pure python).  python e11s_tables.py <entries_dir> > tables.md"""
import json
import math
import os
import sys

MS = (1, 2, 4, 8)


def ld(d, eid):
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    return json.load(open(p))["row"] if os.path.exists(p) else None


def g(x):
    return "-" if x is None else ("%.3e" % x if isinstance(x, float) else str(x))


def sl(errs):
    out = []
    for a, b, ma, mb in zip(errs[:-1], errs[1:], MS[:-1], MS[1:]):
        out.append("%.2f" % (math.log(b / a) / math.log(mb / ma)) if (a and b and a > 0 and b > 0) else "-")
    return " / ".join(out)


def ref_block(r, tag, jn):
    print("Reference: compensated (Kahan) SSP-RK3 marches at h/16, h/8, h/4, h/2 from the start state.")
    print("Richardson = h/8 extrapolated against h/4 (p = 3); Kahan h/16 = the plain h/16 march.  h_RK3 = %s; "
          "max|lambda(L)| (Arnoldi 40, heat Jacobian, start and end) = %s." % (g(r["h_rk3"]), g(r["max_abs_lambda_L"])))
    print("max|dt lambda(L)| at M = 1, 2, 4, 8: " + ", ".join("%.4f" % r["max_x_at_M"][str(m)] for m in MS) + "\n")
    print("Reference's own error, scheme norm | t0 + 64h | " + " | ".join("t0+%dh" % (jn + m) for m in MS))
    print("|---|---|" + "---|" * len(MS))
    for k, lab in (("estA", "h/8 march error, |h/8 - h/4|/7"), ("estB", "Richardson error, |R(8,4) - R(4,2)|"),
                   ("estK16", "Kahan h/16 error, |h/16 - h/8|/7"), ("K16_minus_R", "|Kahan h/16 - Richardson|")):
        print("| %s | %s | %s |" % (lab, g(r["est"]["64"][k]), " | ".join(g(r["est"][str(jn + m)][k]) for m in MS)))
    print()


def main(d):
    for tag, name, jn in (("S1", "Taylor-Green 128^3, kappa0/100", 8),
                          ("S2", "weak heater 128^3, kappa0/100, linear-weight reconstruction", 64)):
        print("## %s\n" % name)
        r = ld(d, "%s|ref" % tag)
        if tag == "S2":
            s = ld(d, "S2|setup")
            print("Setup read-back: %s\n" % (json.dumps({k: s.get(k) for k in (
                "status", "error", "setup_original", "parsed_setup_reconstruction_stencil",
                "live_convective_solver_stencil", "reconstruction_variable", "jvp_rule", "rel_l2_f_linear_vs_wenoz",
                "jvp_vs_central_fd_rel_l2")}) if s else "missing"))
        if not r or r.get("status") != "ok":
            print("reference: %s\n" % (r and (r.get("status"), r.get("error"))))
            continue
        ref_block(r, tag, jn)
        variants = ("FD", "EX") if tag == "S1" else ("EX",)
        k = ld(d, "%s|rk3" % tag)
        for lab, key in (("Richardson", "richardson"), ("Kahan h/16", "kahan16")):
            print("Global error at t0 + 64h vs %s | M=1 | M=2 | M=4 | M=8 | slopes" % lab)
            print("|---|---|---|---|---|---|")
            if k and k.get("status") == "ok":
                e = [k["global"][str(m)]["err_vs_" + key] for m in MS]
                print("| RK3 alone | %s | %s |" % (" | ".join(g(x) for x in e), sl(e)))
            for v in variants:
                rows = [ld(d, "%s|%s|M%d" % (tag, v, m)) for m in MS]
                e = [(x or {}).get("err_vs_" + key) for x in rows]
                print("| new scheme, %s slope | %s | %s |" % (v, " | ".join(g(x) for x in e), sl(e)))
            print()
        print("New-scheme solver stats (global runs) | M | status | passes mean | capped | stalled | non-finite | "
              "max final |G|/|G0|")
        print("|---|---|---|---|---|---|---|---|")
        for v in variants:
            for m in MS:
                x = ld(d, "%s|%s|M%d" % (tag, v, m)) or {}
                print("| %s | %d | %s | %s | %s | %s | %s | %s |" % (v, m, x.get("status"), g(x.get("passes_mean")),
                      x.get("n_capped"), x.get("n_stalled"), x.get("n_nonfinite"), g(x.get("max_G_final_over_G0"))))
        print()
        for lab, key in (("Richardson", "richardson"), ("Kahan h/16", "kahan16")):
            print("One-step error from t0 + %dh vs %s | M=1 | M=2 | M=4 | M=8 | slopes" % (jn, lab))
            print("|---|---|---|---|---|---|")
            if k and k.get("status") == "ok":
                e = [k["local"][str(m)]["err_vs_" + key] for m in MS]
                print("| RK3 alone | %s | %s |" % (" | ".join(g(x) for x in e), sl(e)))
            for v in variants:
                x = ld(d, "%s|local|%s" % (tag, v))
                e = [((x or {}).get("per_M") or {}).get(str(m), {}).get("err_vs_" + key) for m in MS]
                print("| new scheme, %s slope | %s | %s |" % (v, " | ".join(g(y) for y in e), sl(e)))
            print()
        for v in variants:
            x = ld(d, "%s|local|%s" % (tag, v))
            if x and x.get("per_M"):
                print("one-step %s passes: %s" % (v, ", ".join("M=%d: %s" % (m, x["per_M"][str(m)].get("passes"))
                                                         for m in MS)))
        print()
        bad = [e for e in os.listdir(d) if e.startswith(tag) and
               not str(json.load(open(os.path.join(d, e)))["row"].get("status")).startswith("ok")]
        if bad:
            print("Entries not ok: %s\n" % ", ".join(bad))


if __name__ == "__main__":
    main(sys.argv[1])
