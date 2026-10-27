"""T1a/b: per-step E1 audit on the Run D lockstep cells (weak heater 128^3, 20 and 90 h_RK3, arms a and c).
Population: the 10 lockstep steps of each cell, every step (no filtering)."""
import math, sys
from e15common import steps, row

def fmt(x, p=3):
    if x is None: return "–"
    if isinstance(x, float) and not math.isfinite(x): return "inf"
    return ("%%.%dg" % p) % x

out = []
for M in (20, 90):
    for arm in ("a", "c"):
        eid = "LOCK|Q1a_128|x%d" % M + ("|c" if arm == "c" else "")
        R = row(eid)
        out.append("\n#### weak heater 128^3, %d h_RK3, arm %s (%s); n_pass=%s, ratio min/med/max=%s/%s/%s, tight spread max/err=%s"
                   % (M, arm, eid, R["n_pass"], fmt(R["ratio_min"]), fmt(R["ratio_median"]), fmt(R["ratio_max"]), fmt(R["tight_spread_max"])))
        out.append("| step | clause | passes | true-G passes | rhs kind per pass | d_k per pass | rho_k=d_k/d_{k-1} | true contraction per pass | s_hat at stop | 0.1 e_raw at stop | true ‖G‖/‖G0‖ at stop | ‖u−u_tight‖ | s_hat / ‖u−u_tight‖ | answer ratio | tight stop, ‖G‖/‖G0‖ |")
        out.append("|" + "---|" * 15)
        for s in steps(eid):
            fc = s["final_config"]
            lg = fc["e1_log"]
            tp = [r["pass"] for r in lg if r["pass"] > 0]
            d = fc["d_per_pass"]
            rho = [d[k] / d[k - 1] for k in range(1, len(d))]
            # rhs of pass k: pass 1 = G0 (item-5 extrapolated slope or true); pass k>1 = true G if pass k-1 was a true-G pass, else linear residual
            rk = ["G0" + ("x" if fc.get("item5_applied") else "")]
            for k in range(2, len(d) + 1):
                rk.append("T" if (k - 1) in tp else "L")
            last = lg[-1]
            sh = last.get("s_hat")
            e = last.get("e_raw")
            dt_ = fc.get("diff_tight")
            out.append("| %d | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s %s |" % (
                s["step"], fc["stop_fired"], fc["passes"], ",".join(map(str, tp)), ",".join(rk),
                ", ".join(fmt(x, 2) for x in d), ", ".join(fmt(x, 2) for x in rho),
                ", ".join(fmt(x, 2) for x in fc["contraction_per_pass"]), fmt(sh, 2), fmt(0.1 * e if e else None, 2),
                fmt(fc["G_final_over_G0"], 2), fmt(dt_, 2),
                fmt(sh / dt_ if (sh is not None and math.isfinite(sh) and dt_) else None, 2),
                fmt(fc.get("answer_ratio"), 2), s["tight"]["stop"].replace("tight_", ""), fmt(s["tight"]["G_final_true_over_G0"], 2)))
print("\n".join(out))
