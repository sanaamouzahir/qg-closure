"""E28 T3 tables: kept-space carry vs reset vs recompute (one change each, vs the production carry), the slope change
(FD vs complex-step stable tangent), the outer-iteration diagnostics, and the Sod no-harm check.
Usage: python t3_tables.py [--ws optionB]  -> results/T3/T3_tables.md (+ T3_summary.json).  Re-run any time.
Errors are filled from the T2 references (t2_tables.fill_errors)."""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t2_common as TC  # noqa: E402
import t2_tables as T2  # noqa: E402

HEATED = ("wave_rest_h30", "spot_rest_h30", "wave_m03_h30", "wave_m07_h30", "spot_m03_h30", "wave_rest_h1000")
CONTROL = ("wave_m03_h0",)
VARIANTS = (("", "carry (production)"), ("__nokept", "reset (kept emptied every solve)"),
            ("__recompute", "recompute (C = A U rebuilt every solve)"), ("__cs", "complex-step slope (carry)"),
            ("__tc", "carry + true-residual check (new-run default)"), ("__nokept__tc", "reset + true check"))


def fe(x, f="%.2e"):
    return T2.fe(x, f)


def cell_line(lab, c):
    s1 = c["steps"][0] if c["steps"] else {}
    gh = " ".join(fe(g, "%.1e") for g in (s1.get("Ghist") or [])[:6])
    return "| %s | %g | %s | %s | %s | %.1f | %.2f | %s | %s |" % (
        lab, c["cfl"], "done 30" if c["completed"] else c["status"], fe(c.get("err_end")), c["n_steps_done"],
        c["f_per_step"], c["wall_per_step_s"], fe(c["passes_mean"], "%.2f"), gh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=None)
    a = ap.parse_args()
    if a.ws is None:
        import e28_weights as EW
        a.ws = EW.WeightSet.from_env().name
    mdir = os.path.join(TC.RES, "march_%s" % a.ws)
    ckdir = os.path.join(mdir, "ck")
    out = ["# E28 T3 tables (weight set %s)\n" % a.ws,
           "mu^-1 by the TWO-SOLVE form in every cell. Cells as T2 (1 RK3 start + 30 steps, T = 31 dt, acoustic CFL = max(c+|u|) dt/dx). Each variant differs from the "
           "production arm by ONE change: kept space carried (production) / emptied at every GCRO solve / rebuilt C = A U "
           "at every solve; or the slope in G by complex step. Columns: status, error at T vs the T2 reference, accepted "
           "steps, raw f per step, wall s per step [LOADED: shared laptop at ~93 % CPU], passes per step, and G/G0 per pass of "
           "step 1.\n"]
    summ = {}
    for name in HEATED + CONTROL:
        refs, rmeta = T2.load_refs(name)
        out.append("\n## %s\n" % name)
        for arm in ("H", "Hcg10", "F3adk2F1", "F3adk2F1S6", "F3adk2F1cg10", "F3adk2F2", "F3adk2F2S6", "F1", "F1S6", "F2", "F2S6"):
            rows = []
            for suf, lab in VARIANTS:
                fn = os.path.join(mdir, "%s__%s%s.json" % (name, arm, suf))
                if not os.path.exists(fn):
                    continue
                res = json.load(open(fn))
                for key in sorted(res["cells"], key=float):
                    c = res["cells"][key]
                    T2.fill_errors(c, refs if (refs is None or TC.mult_of(c["cfl"], TC.N_STEPS) in refs) else None, ckdir)
                    rows.append((float(key), lab, c))
                    summ.setdefault(name, {}).setdefault(arm, {}).setdefault(lab, {})[key] = {
                        k: c.get(k) for k in ("completed", "status", "err_end", "f_per_step", "wall_per_step_s",
                                              "passes_mean", "n_steps_done")}
            if not any(l != "carry (production)" for _, l, _ in rows):
                continue
            out.append("\n### %s\n" % arm)
            out.append("| variant | CFL | status | err(T) | accepted steps | f/step | wall s/step | passes/step | "
                       "step-1 G/G0 per pass |")
            out.append("|---|---|---|---|---|---|---|---|---|")
            for cfl, lab, c in sorted(rows, key=lambda r: (r[0], r[1])):
                out.append(cell_line(lab, c))
    # diagnostics
    out.append("\n## Outer-iteration diagnostics (first step of the cell)\n")
    for fn in sorted(glob.glob(os.path.join(TC.RES3, "chord_diag_*.json"))):
        d = json.load(open(fn))
        for key, r in sorted(d["cells"].items(), key=lambda kv: float(kv[0])):
            out.append("- chord diag %s CFL %s (M %.0f): exact-solve min G/G0: FD chord %s, dense chord %s, Newton FD-slope "
                       "%s, Newton complex-step slope %s; FD vs dense chord %.1e" % (
                           r["state"], key, r["M"], fe(r["chord_fd"]["min"], "%.1e"), fe(r["chord_dense"]["min"], "%.1e"),
                           fe(r["newton_fd"]["min"], "%.1e"), fe(r["newton_cs"]["min"], "%.1e"), r["chord_fd_vs_dense_rel"]))
    for fn in sorted(glob.glob(os.path.join(TC.RES3, "inner_diag_*.json"))):
        d = json.load(open(fn))
        for key, r in d["cells"].items():
            out.append("- inner diag %s %s CFL %s: chord additivity %.1e" % (r["state"], r["arm"], key, r["chord_additivity_rel"]))
            for k, v in r.items():
                if k.startswith("tau_") and isinstance(v, dict):
                    out.append("    - %s (f %s): G/G0 %s; true linear residual %s; |AU - C|/|C| %s" % (
                        k, v.get("f_calls"), " ".join(fe(p["G_over_G0"], "%.1e") for p in v["passes"]),
                        " ".join(fe(p["true_lin_rel"], "%.1e") for p in v["passes"]),
                        " ".join(fe(p.get("AU_minus_C_rel"), "%.1e") for p in v["passes"])))
    fn = os.path.join(TC.RES3, "kept_fd_err.json")
    if os.path.exists(fn):
        for k, r in json.load(open(fn)).items():
            out.append("- FD chord accuracy %s: scaled chord condition %.1e; FD product relative error on recycled U median "
                       "%.1e (max %.1e) vs random directions %.1e" % (k, r["cond_scaled_chord"], r["fd_relerr_on_keptU_median"],
                                                                      r["fd_relerr_on_keptU_max"], r["fd_relerr_random_median"]))
    open(os.path.join(TC.RES3, "T3_tables.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    json.dump(summ, open(os.path.join(TC.RES3, "T3_summary.json"), "w"), indent=1, default=str)
    print("written", os.path.join(TC.RES3, "T3_tables.md"))


if __name__ == "__main__":
    main()
