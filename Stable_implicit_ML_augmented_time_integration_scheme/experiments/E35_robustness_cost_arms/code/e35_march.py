"""E35 section 1.5: cost arms on short 64^3 marches (laptop CPU, float64), the X1 harness pattern (X1's base reproduced
the GPU Stage-0 cells in passes / inner its / n_f / heat-CG per M^-1, X1 LOG 2026-10-12 20:00 and 20:54).

  python e35_march.py <case> <M> <arm> [--nint k] [--set pe_run]
      case in e35_steps.MARCH_CASES (Taylor-Green 64^3, P3, KH largest Mach, cloud linear); M in {5, 10, 20, 40};
      arm in e35_arms.MARCH_ARMS: base | M1 (lagged slope) | M2_m5 | M2_m20 | M3 | M4 | M5 (Eisenstat-Walker) | M6
      (float32 heat CG) | M7 (pe_run factor warm start; its base is 'base --set pe_run').
      --nint: intervals (ramp interval + nint - 1 steps at dt); default e35_steps.MARCH_NINT = 10, capped by the window.
The march is e31_run.march unchanged (ramp start, Table 1); the arm's ONE change is installed by e35_arms.install.
Recorded per cell: the runner's row (every step record, totals, f-law per step) + per step the arm's f-law, the heat
CG iterations per factor solve, the float32 / warm-start solve counts, the errors at every step against the local
references (None where the reference state is not on the laptop) -> results/marches/<case>__x<M>__<arm>[__<set>].json
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e35_common as C      # noqa: E402
import e35_steps as ST      # noqa: E402
import e35_arms as A        # noqa: E402


def out_path(case, M, arm, setname):
    sfx = "" if setname in (None, "pe_pfloor") else "__" + setname
    return os.path.join(C.RESULTS, "marches", "%s__x%s__%s%s.json" % (case, ("%g" % M).replace(".", "p"), arm, sfx))


def cg_per_factor(rec):
    h = rec.get("heat_r2") or {}
    n = int(h.get("n_real") or 0) + int(h.get("n_cplx") or 0)
    its = int(h.get("real_its") or 0) + int(h.get("cplx_its") or 0)
    return (its / n) if n else None


def main():
    a = sys.argv[1:]
    case, M, arm = a[0], float(a[1]), a[2]
    M = int(M) if M == int(M) else M
    nint = int(a[a.index("--nint") + 1]) if "--nint" in a else None
    setname = a[a.index("--set") + 1] if "--set" in a else ("pe_run" if arm == "M7" else "pe_pfloor")
    assert case in ST.MARCH_CASES and arm in A.MARCH_ARMS, (case, arm)
    assert arm != "M7" or setname == "pe_run", "M7 is a pe_run arm (spec: only if Stage 2 picks pe_run)"
    tag = "march_%s_x%s_%s_%s" % (case, M, arm, setname)
    R31 = C.bootstrap(tag)
    fam = R31.CASES31[case]["fam"]
    cx, binfo = C.base_install(R31, case, "linear", setname=setname)
    A.reset_records()
    desc = A.install(R31, cx, arm, fam, setname)
    nint = ST.march_nint(R31, case, M, nint)
    orig = R31.run_one_step
    per = []

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        n0 = dict(A.REC["heat"])
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        rec["e35_r2_rejected"] = getattr(st, "_e35_nrej", 0)
        rec["e35_r6_fresh"] = getattr(st, "_e35_nfresh", 0)
        rec["e35_final_true_G_extra"] = "final_true_G_extra" in (info.get("diag") or {})
        rec["e35_heat"] = {k: A.REC["heat"].get(k, 0) - n0.get(k, 0) for k in A.REC["heat"]}
        per.append(rec)
        return out
    R31.run_one_step = wrapper
    eid = "E35M|%s|x%s|%s" % (case, R31.mtok(M), arm)
    C.log("E35 march %s x%s %s (set %s) nint %d: %s; free RAM %.2f GB" % (case, M, arm, setname, nint, desc,
                                                                         C.free_ram_gb() or -1))
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, nint, eid, "base", "ramp", set())
    R31.run_one_step = orig
    row.update({k: v for k, v in R31.common31(cx, case).items() if k not in row})
    cv = R31.CV[fam]
    laws = []
    for rec in per:
        lw = A.f_law_arm(rec, arm, fam, cv)
        rec["e35_f_law"] = lw
        laws.append(bool(lw.get("ok")))
    tot = row["totals"]
    steps = row.get("steps") or []
    inner = [x for s in steps for x in (s.get("inner_its_per_pass") or [])]
    cgf = [cg_per_factor(s) for s in steps if cg_per_factor(s) is not None]
    res = {"case": case, "M": M, "arm": arm, "arm_desc": desc, "set": setname, "nint": nint,
           "full_window": nint == R31.n_intervals(case, M, "OURS", "base"), "family": fam, "status": row.get("status"),
           "completed": row.get("completed"), "err_end": row.get("err_end"), "errs": row.get("errs"),
           "end_units": row.get("end_units"),
           "f_total": tot.get("f_total"), "f_start": tot.get("f_start"), "f_steps": tot.get("f_steps"),
           "fcount_f_equivalents_steps": sum(float(s.get("fcount") or 0) for s in steps),
           "passes": tot.get("passes"), "inner_total": tot.get("inner_its"),
           "inner_per_pass_mean": (sum(inner) / len(inner)) if inner else None,
           "heat_cg_per_Minv": tot.get("heat_cg_per_Minv"), "heat_cg_per_factor_solve_mean":
               (sum(cgf) / len(cgf)) if cgf else None, "clauses": tot.get("clauses"),
           "f_law_runner": tot.get("f_law", {}).get("held"), "f_law_checked": tot.get("f_law", {}).get("checked"),
           "f_law_arm_held": sum(laws), "f_law_arm_checked": len(laws),
           "records": {k: v for k, v in A.REC.items() if k != "pred"}, "base_info": binfo,
           "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(), "cpu": R31._e35_cpu,
           "jaxfluids": R31._e35_jf, "code_sha256": C.code_shas(), "row": row}
    if res["completed"] and (res["err_end"] is None or not math.isfinite(res["err_end"])):
        res["note"] = "completed without an end error: the reference state at %s units is not on the laptop" % (
            res["end_units"])
    C.atomic_json(out_path(case, M, arm, setname), res)
    C.log("E35 march done %s x%s %s: status %s f_total %s passes %s inner %s err_end %s law %d/%d wall %.0f s" % (
        case, M, arm, res["status"], res["f_total"], res["passes"], res["inner_total"], res["err_end"],
        res["f_law_arm_held"], res["f_law_arm_checked"], res["wall_s"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
