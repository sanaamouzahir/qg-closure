"""KB report assembly from the entry jsons (pure python, no jax).  Writes report/KB_report.md, results/kb_table.csv,
results/kb_ratios.csv.      python kb_report.py [--results results] [--out report/KB_report.md]

Per state: one table (op, grid, h, solver, restart, tol, its, matvecs, wall/solve, wall/it, overhead/it, true
residual, peak mem, status, ratio to ours, E2/E4 reference its).  Ratio = built-in wall/solve over ours wall/solve
on the SAME row (same state, grid, op, h, tol and restart; BiCGStab vs BiCGStab).  Summary: per operator and
comparison, the ratios listed per row plus min / max / geometric mean over rows where both are status ok.
Numbers only.
"""
import argparse
import csv
import json
import math
import os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
if a.results:
    os.environ["KB_RESULTS_DIR"] = a.results

from kb_paths import REPORT_DIR, RESULTS_DIR, STATES, STATE_ORDER  # noqa: E402
from kb_plan import build_plan, SOLVERS  # noqa: E402
import kb_results as RS  # noqa: E402

OPS = ("heat_a", "heat_b", "am4", "diag")
OPNAME = {"heat_a": "(a) I - h/4 J_G", "heat_b": "(b) 25/12 I - h J_G", "am4": "AM4 I - 3/8 h J (stable tangent)",
          "diag": "M8 diag I + diag(d)", "chk": "gate check"}
SV_ORDER = {s: i for i, s in enumerate(dict.fromkeys(s for s, _ in SOLVERS))}
PARTNER = {"jax_gmres_inc": "own_gmres", "jax_gmres_bat": "own_gmres", "jax_bicgstab": "own_bicgstab"}


def g(x, fmt="%.4g"):
    if x is None:
        return "-"
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        return fmt % x
    return str(x)


def finite_pos(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def load_all():
    rows = []
    for gr in build_plan():
        for e in gr["entries"]:
            d = RS.load_entry(e["entry_id"])
            if d is not None:
                rows.append((e, d))
    return rows


def ref_str(cd):
    refs = (cd or {}).get("references") or []
    out = []
    for r in refs:
        src = r.get("source", "")
        if src.startswith("E4 L2"):
            out.append("E4L2 its=%s" % g(r.get("its") if r.get("its") is not None else r.get("count")))
        elif "M8" in src:
            out.append("E2M8 ovh=%s ms" % g(r.get("mean_ms")))
        else:
            out.append("%s its@1e-12=%s its@1e-8(est)=%s" % (src.split(" ")[0] + src.split(" ")[1],
                                                             g(r.get("count")), g(r.get("its_1e-8"))))
    return "; ".join(out) if out else "-"


def tarm_sections(rows):
    T = [(e, d) for e, d in rows if e["op"].startswith("tarm")]
    if not T:
        return []
    L = ["## Temperature-only arm (scalar T stage, N^3 unknowns)\n"]
    v = [(e, d) for e, d in T if e["op"] == "tarm_val"]
    if v:
        L.append("### Validation: H(T(u)) (own CENTRAL4 scalar path) vs JAX-Fluids f_G,E(u)\n")
        L.append("| state | N | rel-l2 H vs f_G,E | max cell diff / stencil-magnitude scale | f_G mass+mom / f_G,E | "
                 "A_P(T0)T0 identity rel-l2 | pass |")
        L.append("|---|---|---|---|---|---|---|")
        for e, d in v:
            cd = d["row"]["count_detail"]
            L.append("| %s | %d | %s | %s | %s | %s | %s |" % (e["state"], e["grid"], g(cd.get("H_vs_fG_E_rel_l2"), "%.2e"),
                     g(cd.get("max_cell_diff_over_flux_sum"), "%.2e"),
                     g(cd.get("fG_mass_mom_over_fG_E"), "%.2e"),
                     g(cd.get("AP_T0_T0_vs_rhocvT0_minus_h4_fGE_rel_l2_h5"), "%.2e"), cd.get("pass")))
        L.append("")
    a_ = [(e, d) for e, d in T if e["op"] == "tarm_asym"]
    if a_:
        L.append("### Asymmetry |<x,Ay> - <Ax,y>| / (||x|| ||Ay||), max over 3 random probe pairs\n")
        L.append("| state | N | h/h_RK3 | A_P | L_k (diffusion part) | A_P const kappa | L const kappa | kappa_f min / max |")
        L.append("|---|---|---|---|---|---|---|---|")
        for e, d in a_:
            cd = d["row"]["count_detail"]
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s / %s |" % (
                e["state"], e["grid"], e["h_mult"], g(cd.get("A_P"), "%.2e"), g(cd.get("L_k"), "%.2e"),
                g(cd.get("A_P_const_kappa"), "%.2e"), g(cd.get("L_const_kappa"), "%.2e"),
                g(cd.get("kappa_face_min"), "%.3g"), g(cd.get("kappa_face_max"), "%.3g")))
        L.append("")
    li = [(e, d) for e, d in T if e["op"] == "tarm_lin"]
    if li:
        L.append("### Picard linear system A_P(T0) dT = -F(T0), built-in solvers\n")
        L.append("| state | N | h/h_RK3 | solver | restart | tol | its | matvecs | wall ms/solve | wall ms/it | ovh ms/it | "
                 "true res | peak GB | status | CG min true res reached (ladder) | CG stalls > 1e-12 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        li.sort(key=lambda x: (x[0]["state"], x[0]["grid"], str(x[0]["h_mult"]).rjust(3), x[0]["tol"], x[0]["solver"],
                               str(x[0]["restart"])))
        for e, d in li:
            r = d["row"]
            cd = r.get("count_detail") or {}
            st = r["status"] + ("*" if cd.get("stopped_before_cap") else "")
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                e["state"], e["grid"], e["h_mult"], e["solver"], e["restart"], e["tol"], g(r.get("its")),
                g(r.get("matvecs")), g(r.get("wall_ms_per_solve")), g(r.get("wall_ms_per_it")),
                g(r.get("overhead_ms_per_it")), g(r.get("true_residual"), "%.2e"), g(r.get("peak_mem_GB"), "%.3g"), st,
                g(cd.get("cg_min_true_residual_reached"), "%.2e"), g(cd.get("cg_stalls_above_1e-12"))))
        L.append("")
    sg = [(e, d) for e, d in T if e["op"] == "tarm_stage"]
    if sg:
        L.append("### Full stage solve U - h/4 G(U) = r, r = u + h/4 G(u) (outer ||F||/||F0||)\n")
        L.append("| state | N | h/h_RK3 | method | outer to 1e-8 | outer to 1e-12 | total inner its | wall ms | final "
                 "||F||/||F0|| | ||T - T_5field|| / ||T_5field|| | status | E2 M7 (its 1e-8 / 1e-12 / GMRES its / wall ms) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        sg.sort(key=lambda x: (x[0]["state"], x[0]["grid"], str(x[0]["h_mult"]).rjust(3), x[0]["solver"]))
        for e, d in sg:
            r = d["row"]
            cd = r.get("count_detail") or {}
            m7 = cd.get("E2_M7")
            m7s = "-" if not m7 else "%s / %s / %s / %s" % (m7.get("newton_its_1e-8"), m7.get("newton_its_1e-12"),
                                                            m7.get("total_gmres_its"), g(m7.get("wall_ms")))
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                e["state"], e["grid"], e["h_mult"], e["solver"], g(cd.get("outer_to_1e-8")), g(cd.get("outer_to_1e-12")),
                g(cd.get("total_inner_its")), g(r.get("wall_ms_per_solve")), g(cd.get("F_final_rel"), "%.2e"),
                g(cd.get("T_rel_diff_vs_fivefield"), "%.2e"), r["status"], m7s))
        L.append("")
        # addendum 2: D = rho c_v scaling test (rows that recorded the five-field inner counts side by side)
        sx = [(e, d) for e, d in sg if "fivefield_inner_its" in (d["row"].get("count_detail") or {})]
        if sx:
            L.append("### Scaling test: unknown T vs e = rho c_v T (A_T D^-1), Jacobi Picard-CG; five-field inner "
                     "counts recomputed in the same group\n")
            L.append("| state | N | h/h_RK3 | method | inner its per outer | total inner | five-field inner per outer | "
                     "five-field total | rho max/min | Jacobi diag probe | wall ms | status |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for e, d in sx:
                r = d["row"]
                cd = r.get("count_detail") or {}
                ff = cd.get("fivefield_inner_its") or []
                L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    e["state"], e["grid"], e["h_mult"], e["solver"], cd.get("inner_its"), g(cd.get("total_inner_its")),
                    ff, sum(ff), g(cd.get("rho_max_over_min"), "%.3g"),
                    g(cd.get("jacobi_diag_probe_max_rel_diff"), "%.1e"), g(r.get("wall_ms_per_solve")), r["status"]))
            L.append("")
    return L


def main():
    rows = load_all()
    planned = sum(len(gr["entries"]) for gr in build_plan())
    idx = {}
    for e, d in rows:
        idx[(e["op"], e["state"], e["grid"], e["solver"], str(e["restart"]), e["tol"], str(e["h_mult"]))] = d["row"]
    ratios = []
    table = []
    for e, d in rows:
        if e["op"] == "chk" or e["op"].startswith("tarm"):
            continue
        r = d["row"]
        cd = r.get("count_detail") or {}
        ratio = None
        if e["solver"] in PARTNER:
            k = (e["op"], e["state"], e["grid"], PARTNER[e["solver"]], str(e["restart"]), e["tol"], str(e["h_mult"]))
            o = idx.get(k)
            if o is not None and finite_pos(r.get("wall_ms_per_solve")) and finite_pos(o.get("wall_ms_per_solve")):
                ratio = r["wall_ms_per_solve"] / o["wall_ms_per_solve"]
                ratios.append({"op": e["op"], "state": e["state"], "grid": e["grid"], "h_mult": e["h_mult"],
                               "tol": e["tol"], "restart": e["restart"], "builtin": e["solver"],
                               "ours": PARTNER[e["solver"]], "ratio": ratio,
                               "both_ok": r["status"] == "ok" and o["status"] == "ok",
                               "builtin_status": r["status"], "ours_status": o["status"],
                               "its_builtin": r.get("its"), "its_ours": o.get("its")})
        table.append({"state": e["state"], "grid": e["grid"], "op": e["op"], "h_mult": e["h_mult"],
                      "solver": e["solver"], "restart": e["restart"], "tol": e["tol"], "its": r.get("its"),
                      "matvecs": r.get("matvecs"), "wall_ms_per_solve": r.get("wall_ms_per_solve"),
                      "wall_ms_per_it": r.get("wall_ms_per_it"), "overhead_ms_per_it": r.get("overhead_ms_per_it"),
                      "t_op_ms": r.get("t_op_ms"), "true_residual": r.get("true_residual"),
                      "peak_mem_GB": r.get("peak_mem_GB"), "status": r.get("status"), "n_timed": r.get("n_timed"),
                      "ratio_to_ours": ratio, "operator_mode": r.get("operator_mode"), "refs": ref_str(cd),
                      "stopped_before_cap": cd.get("stopped_before_cap")})

    def skey(t):
        return (OPS.index(t["op"]), t["grid"], str(t["h_mult"]).rjust(3), t["tol"], SV_ORDER[t["solver"]],
                -1 if t["restart"] == "-" else -int(t["restart"]))
    table.sort(key=skey)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cols = list(table[0].keys()) if table else []
    with open(os.path.join(RESULTS_DIR, "kb_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for t in table:
            w.writerow(t)
    if ratios:
        with open(os.path.join(RESULTS_DIR, "kb_ratios.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ratios[0].keys()))
            w.writeheader()
            for t in ratios:
                w.writerow(t)
    L = []
    L.append("# KB: JAX built-in Krylov vs ours -- results\n")
    stc = defaultdict(int)
    for e, d in rows:
        stc[d["row"]["status"].split(":")[0]] += 1
    L.append("Planned entries %d, recorded %d. Status counts: %s.\n" % (planned, len(rows), dict(stc)))
    L.append("Columns: wall = ms per solve (mean of the timed solves, 1 warm-up excluded); wall/it = wall / its; "
             "ovh/it = (wall - matvecs x t_op) / its; t_op = operator time (ours: host composition, built-in: jitted "
             "operator); true res = ||b - A x|| / ||b|| recomputed; peak = process peak GB (fresh process per "
             "solver group); ratio = built-in wall / ours wall on the same row; refs = E2/E4 recorded its for the row. "
             "Status ok iff true res <= tol; '*' after not_converged = stopped on its own estimate before the cap. A negative "
             "ovh/it means the operator costs less inside the fused built-in loop than as a standalone dispatched "
             "call (t_op includes one dispatch).\n")
    chk = [(e, d) for e, d in rows if e["op"] == "chk"]
    if chk:
        L.append("## Gate checks\n")
        L.append("| state | op | solver | restart | pass | x diff built-in vs ours | counting vs timed x | built-in its | "
                 "built-in mv | own its | built-in true res |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for e, d in chk:
            cd = d["row"]["count_detail"]
            L.append("| %s_%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                e["state"], e["grid"], e.get("chk_op", d["extra"].get("op")), e["solver"], e["restart"], cd.get("pass"),
                g(cd.get("x_rel_diff_builtin_vs_own"), "%.2e"), g(cd.get("count_vs_timed_x_rel_diff"), "%.2e"),
                cd["builtin"].get("its"), cd["builtin"].get("matvecs"), cd["own"].get("its"),
                g(cd["builtin"].get("true_residual"), "%.2e")))
        L.append("")
    for s in STATE_ORDER:
        ts = [t for t in table if t["state"] == s]
        if not ts:
            continue
        L.append("## %s (%s)\n" % (s, STATES[s]["desc"]))
        L.append("| op | N | h/h_RK3 | solver | restart | tol | its | matvecs | wall ms/solve | wall ms/it | ovh ms/it | "
                 "true res | peak GB | status | ratio | refs |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for t in ts:
            st = t["status"] + ("*" if t["stopped_before_cap"] else "")
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                t["op"], t["grid"], t["h_mult"], t["solver"], t["restart"], t["tol"], g(t["its"]), g(t["matvecs"]),
                g(t["wall_ms_per_solve"]), g(t["wall_ms_per_it"]), g(t["overhead_ms_per_it"]),
                g(t["true_residual"], "%.2e"), g(t["peak_mem_GB"], "%.3g"), st, g(t["ratio_to_ours"], "%.3g"),
                t["refs"]))
        L.append("")
    L += tarm_sections(rows)
    L.append("## Speed ratio built-in / ours (wall per solve), per operator\n")
    L.append("| operator | built-in | ours | restart | rows (both ok) | min | geo-mean | max | rows any status |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    grp = defaultdict(list)
    for r in ratios:
        grp[(r["op"], r["builtin"], r["ours"], str(r["restart"]))].append(r)
    for k in sorted(grp, key=lambda k: (OPS.index(k[0]), SV_ORDER[k[1]], k[3])):
        v = grp[k]
        ok = [r["ratio"] for r in v if r["both_ok"]]
        gm = math.exp(sum(math.log(x) for x in ok) / len(ok)) if ok else None
        L.append("| %s | %s | %s | %s | %d | %s | %s | %s | %d |" % (
            OPNAME[k[0]], k[1], k[2], k[3], len(ok), g(min(ok) if ok else None, "%.3g"), g(gm, "%.3g"),
            g(max(ok) if ok else None, "%.3g"), len(v)))
    L.append("")
    out = a.out or os.path.join(REPORT_DIR, "KB_report.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote %s (%d rows, %d ratios)" % (out, len(table), len(ratios)))


if __name__ == "__main__":
    main()
