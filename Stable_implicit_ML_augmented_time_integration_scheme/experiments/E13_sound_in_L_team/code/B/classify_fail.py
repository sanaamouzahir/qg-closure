"""PART_B: for every march where the ruled rule (R) failed, classify what old S0 did after that step on the same history.
  S0 outcome classes: 'non-finite', 'wall', 'grew > 1e3x' (driver stop), 'completed, ratio off >2%' (waves), 'completed, accurate' (waves within 2% of
  prediction; spot: rho error within 1.5x of the frozen-at-u_n floored-norm reference run), else 'completed, other'.
Also checks: every step R accepted equals S0's step (same kind class, same G/G0) up to R's last step (shared history).
Usage: python classify_fail.py -> results/B/classify_fail.json + printout"""
import json, os
E13 = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(E13, "results", "B")
ref_spot = json.load(open(os.path.join(RES, "cells_frozen_un_floor_base.json")))["cells"]
out, n_identical, n_rfail = [], 0, 0
for norm in ("floor", "prod"):
    for form in ("frozen_un", "lin_uP", "full"):
        cells = json.load(open(os.path.join(RES, "cells_%s_%s_base.json" % (form, norm))))["cells"]
        for c, d in cells.items():
            R, S = d["summary"]["R"], d["summary"]["S0"]
            rs, ss = d["records"]["R"]["steps"], d["records"]["S0"]["steps"]
            # shared-history identity check on accepted steps
            for a, b in zip([x for x in rs if not x["fail"]], ss):
                assert a["G_over_G0"] == b["G_over_G0"] and a["passes"] == b["passes"], (form, norm, c, a["step"])
            if not R["status"].startswith("FAILED"):
                n_identical += 1
                assert R["status"] == S["status"] and R["steps_completed"] == S["steps_completed"], (form, norm, c)
                continue
            n_rfail += 1
            fstep = rs[-1]["step"]
            st = S["status"]
            if "nonfinite" in st:
                cls = "non-finite at %s" % st.split("step ")[1]
            elif "wall" in st:
                cls = st
            elif st.startswith("grew"):
                cls = "stopped by the driver: seeded amplitude %s" % st      # blow-up, NOT a completed march
            elif st != "ok":
                raise AssertionError("unclassified S0 status %r (%s %s %s)" % (st, form, norm, c))
            elif "ratio_vs_pred_rel" in S:
                cls = "completed, ratio off %.0f%%" % (100 * S["ratio_vs_pred_rel"]) if abs(S["ratio_vs_pred_rel"]) > 0.02 \
                    else "completed, ratio within %.2f%% of prediction" % (100 * abs(S["ratio_vs_pred_rel"]))
            elif "rho_err_rel" in S:
                r0 = ref_spot[c]["summary"]["R"].get("rho_err_rel")
                cls = "completed, rho err %.1e (frozen-floor reference %s)" % (S["rho_err_rel"], "%.1e" % r0 if r0 else "none")
            else:
                cls = "completed (%s)" % st
            # S0's acceptance at R's failing step
            s0step = ss[fstep - 1] if len(ss) >= fstep else None
            rec = {"form": form, "norm": norm, "cell": c, "R_fail_step": fstep, "R_fail_pass": rs[-1]["passes"],
                   "R_fail_G_over_G0": rs[-1]["G_over_G0"],
                   "S0_at_that_step": None if s0step is None else {"kind": s0step["kind"], "G_over_G0": s0step["G_over_G0"]},
                   "S0_outcome": cls, "S0_max_G_over_G0": S["max_G_over_G0"]}
            out.append(rec)
            print("%-9s %-5s %-10s R fails step %2d (G/G0 %.1e) | S0 there: %s %.1e | S0 then: %s" % (
                form, norm, c, fstep, rs[-1]["G_over_G0"], rec["S0_at_that_step"]["kind"] if s0step else "-",
                s0step["G_over_G0"] if s0step else 0, cls))
print("marches where R did not fail (identical to S0):", n_identical, " R failed:", n_rfail)
json.dump({"doc": __doc__, "n_identical": n_identical, "n_rfail": n_rfail, "fails": out},
          open(os.path.join(RES, "classify_fail.json"), "w"), indent=1)
