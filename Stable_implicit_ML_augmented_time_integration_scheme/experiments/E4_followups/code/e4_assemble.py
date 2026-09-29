"""E4 assembler: results/<L>/entries/*.json (+ e4_plan) -> results/<L>/table.csv and table.md, one table per launch.

Pure python.  NO jax (imports only the standard library, e4_paths, e4_plan): safe on the ORCD login
node.  Read-only on every entry json (never modified); every output file is rebuilt from scratch and written
atomically (tmp + os.replace).  results/<L>/results.csv (the workers' append log) is NOT touched.

    python e4_assemble.py [--results results_staging]

Rows: every planned entry in e4_plan.build_plan() order (a pending entry shows status "pending"), then recorded
entries that are not in the plan (flagged "unplanned").  L5 has no plan entries (CPU assembly: e4_l5.py).
L6 is written in long format: one row per (case, k, population, field).

Columns: E2's results.csv columns (state, grid, term_set, limiters, measurement, variant, h_mult, z_L, mean_ms,
std_ms, min_ms, compile_s, peak_mem_GB, ratio_to_f, count, status) + entry_id + the launch's new columns, expanded
from count_detail / extra.  Definitions: DEFINITIONS below (also written to results/<L>/table_definitions.json).
"""
import argparse
import csv
import glob
import io
import json
import math
import os
from collections import OrderedDict
from datetime import datetime, timezone

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None, help="results store name under the E4 root (default $E4_RESULTS_DIR or "
                                                 "results)")
if __name__ == "__main__":
    _A = ap.parse_args()
    if _A.results:
        os.environ["E4_RESULTS_DIR"] = _A.results

import e4_paths as P  # noqa: E402
from e4_plan import build_plan  # noqa: E402

THR = ("1e-6", "1e-8", "1e-10", "1e-12")
E2_STATES = tuple(P.E2_STATES_USED)
BASE_COLS = ["state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult", "z_L", "mean_ms", "std_ms",
             "min_ms", "compile_s", "peak_mem_GB", "ratio_to_f", "count", "status", "entry_id"]
DEFINITIONS = OrderedDict([
    ("z_L", "h_mult * h_RK3 * |lambda_max(J_G)|; |lambda_max(J_G)| = count_detail.abs of the M4a power entry of the "
            "same state and grid (E2 states: E2 entry M4|S|N|G|on|power_JG|-; L4/L7 states: E4 entry "
            "<L>|M4|S|N|G|on|power_JG|-); h_RK3 from the state's output/state.json. Blank if either is missing/not ok. "
            "Not computed for L6 (h_mult column = output index k) and STATE rows."),
    ("ratio_to_f", "(ms per iteration) / t_f, t_f = E2 M1|S|128|C|on|f|- (set C, lane limiters, 128^3; heater "
                   "included for H states), E2 states only (no t_f exists for L4/L7 states). ms per iteration: "
                   "L1 = mean_ms (sum of the four GMRES walls) / count (total iterations); L2 = count_detail."
                   "wall_ms_per_iteration; L3 = mean_ms (outer wall per outer iteration, inner solves included); "
                   "M5/M6 = mean_ms (E2 definition). Same t_f at 64^3 and 128^3 (E2 rule: the only M1 grid)."),
    ("L1", "f1..f4 = the four factors I - gamma_i h J_G in the order gamma_1, conj(gamma_1), gamma_2, conj(gamma_2); "
           "fi_its = iterations of factor i; fi_its_<tol> = iterations to relative residual <tol>; total_its = sum; "
           "total_JG_real = real J_G JVPs (2 per complex matvec, incl. cycle-end applications); wall_s = sum of the "
           "four GMRES walls (warm-ups excluded); true_res_cplx / true_res_real = ||b - T4(-hJ_G)x||/||b|| by Horner "
           "on the complex x / on Re x; im_over_re = ||Im x||/||Re x||. E2T4_* = the direct-T4 row copied by the "
           "module into count_detail.E2_direct_T4 (E2 M5 c_<rhs>); for L4/L7 rows (no E2 row) the E4 row "
           "<L>|M5|S|N|G|on|c_<rhs>|m is used and E2T4_source says which."),
    ("L2", "its, matvecs (incl. cycle-end / restart true-residual applications), JG_real_per_solve (x2 for the "
           "complex factors), wall per solve mean/std/min over 10 timed solves (ms), wall per matvec / per iteration "
           "= mean wall / matvecs, / its (ms), true_res = ||b - A x||/||b|| recomputed, solver, tol, complex."),
    ("L3", "l3_kind = variant without the rhs (unprec; fprec_<tol> = FGMRES(30), primary; prec_<tol> = plain "
           "right-preconditioned GMRES(30), comparison); method = count_detail.method; outer_its = count (its_converged if ok, else its); outer_its_<tol> = outer iterations to <tol>; "
           "unprec: JE_apps = operator applications, JG_real = 7 x that (module convention), wall_s = GMRES total "
           "wall; prec: inner_tol, total_inner_its (during the outer solve), n_Minv (M^-1 applications), JG_real / "
           "JE_apps during the solve and incl. the final x = M^-1 y, wall_s = total wall incl. the final x, "
           "true_res_x = ||b - A0 x||/||b||, true_res_composite = GMRES's own residual of A0 M^-1 y = b, "
           "inner_not_ok = inner solves not ok, max_im_over_re = max ||Im||/||Re|| over M^-1 applications."),
    ("M4", "M4a power_JG: lam_abs/lam_re/lam_im, lam_over_lambda_diff; zL rows: z_abs = h |lambda|; Arnoldi rows: "
           "max_abs_ritz (max over the 10 largest), n_moved (of 10, k60 vs k40, rel 1e-3); zN/zC rows: z_abs = max "
           "over the 10 largest Ritz values x h."),
    ("M5_M6", "E2 (iii-a)/(iii-b) columns: its_<tol>, count, n_J_apps (n_jvp_or_JG_applications), ms/it = mean_ms, "
              "total_s, true_res (true_final_residual), op_route (operator_mode)."),
    ("STATE", "state build row: verified, t, h_RK3, dx, lambda_diff, lambda_ac, ratio, max_mach, roles (L4 output "
              "roles from setup/L4_outputs.json), stepper_pass_basis, failures."),
    ("CHK", "chk_pass = count_detail.pass; chk_numbers = every scalar in count_detail (key=value; nested keys "
            "joined by '.')."),
    ("L6", "long format: case, k, t, population, field, u5 = ||u^(5)||, u4 = ||u^(4)||, Lu4 = ||L u^(4)||, "
           "u5_minus_Lu4 = ||u^(5) - L u^(4)||, L5u = ||L^5 u|| (E3 rms norm per field; L = J_G at u_ref(t_k)); "
           "identity_abs = || (u5 - Lu4) - stored difference ||_2 (L003 check)."),
])


# ------------------------------------------------------------------------------------------------ io helpers
def write_atomic(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=1, default=str) + "\n")


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def num(x):
    try:
        if x is None or isinstance(x, bool):
            return None
        v = float(x)
        return v if math.isfinite(v) else None      # L016(a): a non-finite input never enters a computed number
    except Exception:
        return None


def fmt(v, f="%.4g"):
    """Markdown cell: numbers %.4g, None -> '-', bool yes/no, lists joined by '/'."""
    if v is None or v == "":
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "non-finite(%r)" % v
        return f % v
    if isinstance(v, (list, tuple)):
        return "/".join(fmt(x, f) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, separators=(",", ":"), default=str)
    return str(v)


def csv_cell(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "%.10g" % v
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, separators=(",", ":"), default=str)
    return str(v)


def md_table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(c).replace("|", "/") for c in r) + " |")
    return "\n".join(out)


def cd_of(row):
    cd = (row or {}).get("count_detail")
    if isinstance(cd, str):
        try:
            return json.loads(cd)
        except Exception:
            return {}
    return cd or {}


def find_all(o, key):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                out.append(v)
            out += find_all(v, key)
    elif isinstance(o, list):
        for v in o:
            out += find_all(v, key)
    return out


def op_route(extra):
    modes = {m for m in find_all(extra or {}, "operator_mode") if isinstance(m, str)}
    for m in ("jvp_fallback_solve_oom", "jvp_fallback_arnoldi_oom", "jvp_fallback", "jvp_forced", "linearize"):
        if m in modes:
            return m
    return sorted(modes)[0] if modes else None


def flat_scalars(d, prefix=""):
    out = []
    if isinstance(d, dict):
        for k, v in d.items():
            out += flat_scalars(v, "%s%s." % (prefix, k))
    elif isinstance(d, (list, tuple)):
        if all(not isinstance(x, (dict, list, tuple)) for x in d):
            out.append((prefix[:-1], "[" + ",".join(csv_cell(x) for x in d) + "]"))
        else:
            for i, v in enumerate(d):
                out += flat_scalars(v, "%s%d." % (prefix, i))
    else:
        out.append((prefix[:-1], d))
    return out


# ------------------------------------------------------------------------------------------------ stores
class Stores:
    """E4 entries (this results store), E2 entries (read-only), state metas; all loaded once."""

    def __init__(self):
        self.e4 = {}
        self.unreadable = []
        for L in P.LAUNCHES:
            for p in sorted(glob.glob(os.path.join(P.RESULTS_DIR, L, "entries", "*.json"))):
                r = load_json(p)
                if r is None or "row" not in r:
                    self.unreadable.append(p)
                    continue
                self.e4[r["row"]["entry_id"]] = r
        self._e2 = {}
        self._meta = {}
        self.states = P.all_states()

    def e2(self, eid):
        if eid not in self._e2:
            self._e2[eid] = load_json(P.e2_entry_path(eid))
        return self._e2[eid]

    def e2_row(self, eid):
        r = self.e2(eid)
        return r["row"] if r else None

    def e4_row(self, eid):
        r = self.e4.get(eid)
        return r["row"] if r else None

    def e2_by(self, pred):
        """All E2 rows satisfying pred(row) (scans the E2 store once; used for M9 whose ids contain ':' '/')."""
        if not hasattr(self, "_e2_all"):
            self._e2_all = []
            for p in sorted(glob.glob(os.path.join(P.E2_ENTRIES, "*.json"))):
                r = load_json(p)
                if r and "row" in r:
                    self._e2_all.append(r)
        return [r for r in self._e2_all if pred(r["row"])]

    def meta(self, state, grid):
        k = (state, int(grid))
        if k not in self._meta:
            try:
                self._meta[k] = load_json(P.state_files(state, int(grid))["meta"])
            except Exception:
                self._meta[k] = None
        return self._meta[k]

    def h_rk3(self, state, grid):
        m = self.meta(state, grid)
        return num(m.get("h_RK3")) if m else None

    def lam_JG(self, launch, state, grid):
        """(|lambda_max(J_G)|, source entry id) for z_L."""
        if state in E2_STATES:
            eid = "M4|%s|%d|G|on|power_JG|-" % (state, int(grid))
            r = self.e2_row(eid)
        else:
            L = launch if launch in ("L4", "L7") else self.launch_of_state(state)
            eid = "%s|M4|%s|%d|G|on|power_JG|-" % (L, state, int(grid))
            r = self.e4_row(eid)
        if not r or r.get("status") != "ok":
            return None, eid
        return num(cd_of(r).get("abs")), eid

    def launch_of_state(self, state):
        if state in P.L7_STATES:
            return "L7"
        return "L4"

    def t_f(self, state):
        """(t_f ms, entry id): E2 M1 f, set C, lane limiters (on), 128^3; None for non-E2 states."""
        if state not in E2_STATES:
            return None, None
        eid = "M1|%s|128|C|on|f|-" % state
        r = self.e2_row(eid)
        if r and r.get("status") == "ok" and num(r.get("mean_ms")):
            return num(r["mean_ms"]), eid
        return None, eid


# ------------------------------------------------------------------------------------------------ column builders
def l1_cols(row, cd, S, launch):
    c = OrderedDict()
    fits = cd.get("factor_its") or [None] * 4
    for i in range(4):
        c["f%d_its" % (i + 1)] = fits[i] if i < len(fits) else None
    for t in THR:
        v = cd.get("factor_its_" + t) or [None] * 4
        for i in range(4):
            c["f%d_its_%s" % (i + 1, t)] = v[i] if i < len(v) else None
    c["factor_status"] = cd.get("factor_status")
    c["total_its"] = cd.get("total_its")
    c["total_JG_real"] = cd.get("total_JG_real_applications")
    c["wall_s"] = cd.get("wall_s")
    c["peak_GB"] = row.get("peak_mem_GB")
    c["true_res_cplx"] = cd.get("true_residual_T4_horner_complex_x")
    c["true_res_real"] = cd.get("true_residual_T4_horner_real_x")
    c["im_over_re"] = cd.get("imag_over_real_x")
    e2 = cd.get("E2_direct_T4")
    src = "E2 " + e2["entry_id"] if e2 else None
    if not e2 and row.get("status") is not None:
        # L4/L7 states: the direct-T4 count is the E4 M5 c row of the same launch
        rhs = str(row.get("variant", "")).split("_")[-1]
        eid = "%s|M5|%s|%s|G|on|c_%s|%s" % (launch, row.get("state"), row.get("grid"), rhs, row.get("h_mult"))
        r = S.e4_row(eid)
        if r:
            d = cd_of(r)
            e2 = {"status": r.get("status"), "count": r.get("count"), "its_converged": d.get("its_converged"),
                  "true_final_residual": d.get("true_final_residual")}
            for t in THR:
                e2["its_" + t] = d.get("its_" + t)
            src = "E4 " + eid
    e2 = e2 or {}
    c["E2T4_its_converged"] = e2.get("its_converged")
    for t in THR:
        c["E2T4_its_" + t] = e2.get("its_" + t)
    c["E2T4_status"] = e2.get("status")
    c["E2T4_true_res"] = e2.get("true_final_residual")
    c["E2T4_source"] = src
    return c


def l2_cols(row, cd):
    c = OrderedDict()
    c["op"] = str(row.get("variant", "")).split("_")[0]
    for k, n in (("its", "its"), ("matvecs", "matvecs"), ("JG_real_per_solve", "JG_real_applications_per_solve"),
                 ("wall_ms_mean", "wall_ms_per_solve_mean"), ("wall_ms_std", "wall_ms_per_solve_std"),
                 ("wall_ms_min", "wall_ms_per_solve_min"), ("wall_ms_per_matvec", "wall_ms_per_matvec"),
                 ("wall_ms_per_it", "wall_ms_per_iteration"), ("true_res", "true_final_residual")):
        c[k] = cd.get(n)
    for t in THR:
        c["its_" + t] = cd.get("its_" + t)
    c["peak_GB"] = row.get("peak_mem_GB")
    c["solver"] = cd.get("solver")
    c["tol"] = cd.get("tol")
    c["complex"] = cd.get("complex")
    c["counts_identical_over_repeats"] = cd.get("counts_identical_over_repeats")
    return c


def l3_cols(row, cd, extra):
    c = OrderedDict()
    v = str(row.get("variant", ""))
    prec = "inner_tol" in cd
    c["l3_kind"] = v.rsplit("_", 1)[0]          # unprec | fprec_<tol> (FGMRES) | prec_<tol> (plain right-prec) | checks
    c["method"] = cd.get("method")
    c["rhs"] = v.rsplit("_", 1)[-1]
    c["outer_its"] = row.get("count")
    for t in THR:
        c["outer_its_" + t] = cd.get("its_" + t)
    c["inner_tol"] = cd.get("inner_tol")
    c["total_inner_its"] = cd.get("total_inner_its")
    c["n_Minv"] = cd.get("n_Minv_applications")
    if prec:
        c["JG_real"] = cd.get("JG_real_applications")
        c["JE_apps"] = cd.get("JE_applications")
        c["JG_real_incl_final_x"] = cd.get("JG_real_applications_incl_final_x")
        c["JE_apps_incl_final_x"] = cd.get("JE_applications_incl_final_x")
        c["wall_s"] = cd.get("total_wall_s_incl_final_x")
    else:
        # L = 0 check: the heat operator is the zero function, so the COUNTED J_G applications (0) are reported, not
        # the 7-per-application convention of the unpreconditioned rows (sub-agent A open item 4)
        c["JG_real"] = cd.get("JG_applications_counted") if "L0_" in str(row.get("variant")) else cd.get("JG_applications")
        c["JE_apps"] = cd.get("JE_applications")
        c["JG_real_incl_final_x"] = None
        c["JE_apps_incl_final_x"] = None
        c["wall_s"] = cd.get("total_wall_s")
    c["true_res_x"] = cd.get("true_final_residual_x")
    c["true_res_composite"] = cd.get("true_final_residual_composite")
    c["inner_not_ok"] = cd.get("inner_not_ok")
    c["max_im_over_re"] = cd.get("max_imag_over_real_Minv")
    c["op_route_E"] = op_route((extra or {}).get("operator_E"))
    return c


def m4_cols(row, cd):
    c = OrderedDict()
    v = str(row.get("variant", ""))
    c["lam_abs"] = cd.get("abs")
    c["lam_re"] = cd.get("lambda_re")
    c["lam_im"] = cd.get("lambda_im")
    c["lam_over_lambda_diff"] = cd.get("ratio_abs_over_lambda_diff")
    z = cd.get("z_abs")
    if z is None:
        z = cd.get("z_abs_max")
    c["z_abs"] = z
    top = cd.get("top10")
    c["max_abs_ritz"] = max((x[0] ** 2 + x[1] ** 2) ** 0.5 for x in top) if top else None
    mv = cd.get("moved_vs_40")
    c["n_moved"] = sum(1 for x in mv if x) if mv else None
    c["m4_kind"] = v.split("_")[0] if not v.startswith("arnoldi") else "_".join(v.split("_")[:3])
    return c


def m56_cols(row, cd, extra):
    c = OrderedDict()
    for t in THR:
        c["its_" + t] = cd.get("its_" + t)
    c["its_converged"] = cd.get("its_converged")
    c["n_J_apps"] = cd.get("n_jvp_or_JG_applications")
    c["total_s"] = cd.get("total_wall_s")
    c["true_res"] = cd.get("true_final_residual")
    c["op_route"] = op_route(extra)
    return c


def state_cols(row, cd, extra, S):
    c = OrderedDict()
    for k in ("verified", "t", "h_RK3", "dx", "lambda_diff", "lambda_ac", "ratio", "max_mach"):
        c[k] = cd.get(k)
    info = S.states.get(row.get("state"), {})
    c["roles"] = info.get("roles")
    spb = (extra or {}).get("stepper_pass_basis")
    c["stepper_pass_basis"] = spb
    c["failures"] = cd.get("failures")
    return c


def chk_cols(row, cd):
    c = OrderedDict()
    c["chk_pass"] = cd.get("pass")
    c["chk_numbers"] = "; ".join("%s=%s" % (k, csv_cell(v)) for k, v in flat_scalars(cd) if k != "pass")
    return c


# ------------------------------------------------------------------------------------------------ assembly
def _derived(row, S, launch):
    """z_L and ratio_to_f for one row (definitions above)."""
    out = {}
    m, s, n, hm = row.get("measurement"), row.get("state"), row.get("grid"), row.get("h_mult")
    if launch != "L6" and m != "STATE" and n not in (None, "-") and num(hm) is not None:
        lam, lid = S.lam_JG(launch, s, n)
        h = S.h_rk3(s, n) if s in S.states else None
        if lam is not None and h is not None:
            out["z_L"] = num(hm) * h * lam
            out["z_L_ref"] = lid
    tf, tid = S.t_f(s)
    if tf and row.get("status") not in (None, "pending"):
        cd = cd_of(row)
        mpi = None
        if m == "L1" and num(row.get("mean_ms")) and num(row.get("count")):
            mpi = num(row["mean_ms"]) / num(row["count"])
        elif m == "L2":
            mpi = num(cd.get("wall_ms_per_iteration"))
        elif m in ("L3", "M5", "M6") or (m == "CHK" and launch == "L3"):
            mpi = num(row.get("mean_ms"))
        if mpi is not None:
            out["ratio_to_f"] = mpi / tf
            out["ratio_ref"] = tid
    return out


def launch_rows(L, plan_entries, S):
    """Rows (OrderedDicts) of one launch in plan order + unplanned; each with base + new columns and a 'kind'."""
    rows = []
    seen = set()
    order = [e for e in plan_entries if e["launch"] == L]
    for e in order:
        seen.add(e["entry_id"])
    extra_ids = sorted(eid for eid in S.e4 if eid.split("|")[0] == L and eid not in seen)
    for eid, e in [(e["entry_id"], e) for e in order] + [(x, None) for x in extra_ids]:
        rec = S.e4.get(eid)
        if rec:
            row = dict(rec["row"])
            extra = rec.get("extra") or {}
        else:
            row = {k: e[k] for k in ("state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult")}
            row["entry_id"] = eid
            row["status"] = "pending"
            extra = {}
        row["unplanned"] = e is None
        row.update(_derived(row, S, L))
        rows.append((row, extra))
    return rows


def expand(L, row, extra, S):
    cd = cd_of(row)
    m = row.get("measurement")
    cols = OrderedDict()
    if m == "L1":
        cols.update(l1_cols(row, cd, S, L))
    elif m == "L2":
        cols.update(l2_cols(row, cd))
    elif m == "L3":
        cols.update(l3_cols(row, cd, extra))
    elif m == "M4":
        cols.update(m4_cols(row, cd))
    elif m in ("M5", "M6"):
        cols.update(m56_cols(row, cd, extra))
    elif m == "STATE":
        cols.update(state_cols(row, cd, extra, S))
    elif m == "CHK":
        cols.update(chk_cols(row, cd))
        if L == "L3":
            cols.update(l3_cols(row, cd, extra))
    return cols


def l6_long(rows):
    out = []
    for row, extra in rows:
        cd = cd_of(row)
        base = OrderedDict(case=row.get("state"), k=row.get("h_mult"), t=cd.get("t"), status=row.get("status"),
                           entry_id=row.get("entry_id"), identity_abs=cd.get("identity_check_abs"),
                           finite=cd.get("finite"))
        norms = cd.get("norms") or {}
        if not norms:
            r = OrderedDict(base)
            r.update(population=None, field=None, u5=None, u4=None, Lu4=None, u5_minus_Lu4=None, L5u=None)
            out.append(r)
            continue
        for pop, flds in norms.items():
            for fld, q in flds.items():
                r = OrderedDict(base)
                r.update(population=pop, field=fld, u5=q.get("u5"), u4=q.get("u4"), Lu4=q.get("Lu4"),
                         u5_minus_Lu4=q.get("u5_minus_Lu4"), L5u=q.get("L5u"))
                out.append(r)
    return out


L6_COLS = ["case", "k", "t", "population", "field", "u5", "u4", "Lu4", "u5_minus_Lu4", "L5u", "identity_abs",
           "finite", "status", "entry_id"]

# markdown column subsets per measurement kind (the CSV carries every column)
MD_COLS = {
    "L1": ["state", "grid", "variant", "h_mult", "z_L", "f1_its", "f2_its", "f3_its", "f4_its", "total_its",
           "total_JG_real", "wall_s", "peak_GB", "true_res_cplx", "true_res_real", "im_over_re", "E2T4_its_converged",
           "E2T4_its_1e-12", "E2T4_status", "E2T4_true_res", "ratio_to_f", "status"],
    "L1_thr": ["state", "grid", "variant", "h_mult"] + ["f%d_its_%s" % (i, t) for i in range(1, 5) for t in THR] +
              ["E2T4_its_%s" % t for t in THR],
    "L2": ["state", "grid", "op", "solver", "tol", "h_mult", "z_L", "its", "matvecs", "JG_real_per_solve",
           "wall_ms_mean", "wall_ms_std", "wall_ms_min", "wall_ms_per_matvec", "wall_ms_per_it", "true_res",
           "peak_GB", "complex", "ratio_to_f", "status"],
    "L3": ["state", "grid", "l3_kind", "method", "rhs", "h_mult", "z_L", "outer_its", "outer_its_1e-6", "outer_its_1e-8",
           "outer_its_1e-10", "outer_its_1e-12", "inner_tol", "total_inner_its", "n_Minv", "JG_real", "JE_apps",
           "JG_real_incl_final_x", "JE_apps_incl_final_x", "wall_s", "mean_ms", "true_res_x", "true_res_composite",
           "inner_not_ok", "max_im_over_re", "peak_mem_GB", "ratio_to_f", "op_route_E", "status"],
    "M4": ["state", "grid", "term_set", "variant", "h_mult", "count", "lam_abs", "lam_re", "lam_im",
           "lam_over_lambda_diff", "z_abs", "max_abs_ritz", "n_moved", "mean_ms", "peak_mem_GB", "status"],
    "M5": ["state", "grid", "variant", "h_mult", "z_L", "its_1e-6", "its_1e-8", "its_1e-10", "its_1e-12", "count",
           "n_J_apps", "mean_ms", "total_s", "true_res", "peak_mem_GB", "ratio_to_f", "op_route", "status"],
    "STATE": ["state", "grid", "verified", "t", "h_RK3", "dx", "lambda_diff", "lambda_ac", "ratio", "max_mach",
              "roles", "stepper_pass_basis", "mean_ms", "status"],
    "CHK": ["state", "grid", "term_set", "variant", "h_mult", "count", "chk_pass", "chk_numbers", "status"],
}
MD_COLS["M6"] = MD_COLS["M5"]
MD_SECTIONS = [("STATE", "State builds"), ("CHK", "Checks (CHK)"), ("M4", "M4 eigenvalues"),
               ("M5", "M5 conduction operators (a, b, c)"), ("M6", "M6 full-Jacobian operators (AM4, BDF4; stable "
                                                                  "tangent)"),
               ("L1", "L1 T4 by four shifted solves"), ("L1_thr", "L1 factor iterations to each threshold"),
               ("L2", "L2 cheaper Krylov iterations"), ("L3", "L3 GMRES on A0 (unpreconditioned / right-"
                                                               "preconditioned)")]


def assemble():
    plan = build_plan()
    planned = [e for g in plan for e in g["entries"]]
    S = Stores()
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary = OrderedDict()
    tables = OrderedDict()
    for L in P.LAUNCHES:
        if L == "L5":
            continue
        rows = launch_rows(L, planned, S)
        d = os.path.join(P.RESULTS_DIR, L)
        st_counts = OrderedDict()
        for row, _ in rows:
            st = row.get("status") or "pending"
            if row.get("measurement") == "CHK" and st == "ok" and cd_of(row).get("pass") is not True:
                st = "ok(check_FAILED)"
            k = st.split(":")[0] if st.startswith("error") else st
            st_counts[k] = st_counts.get(k, 0) + 1
        if L == "L6":
            long = l6_long(rows)
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(L6_COLS)
            for r in long:
                w.writerow([csv_cell(r.get(c)) for c in L6_COLS])
            write_atomic(os.path.join(d, "table.csv"), buf.getvalue())
            md = ["# E4 L6 table (long format)", "", "Assembled %s from `%s`. Status counts: %s." % (
                stamp, P.RESULTS_NAME, json.dumps(st_counts)), "", DEFINITIONS["L6"], "",
                md_table(L6_COLS, [[r.get(c) for c in L6_COLS] for r in long])]
            write_atomic(os.path.join(d, "table.md"), "\n".join(md) + "\n")
            tables[L] = {"long": long}
        else:
            full = []
            colset = OrderedDict((c, None) for c in BASE_COLS)
            for row, extra in rows:
                x = expand(L, row, extra, S)
                r = OrderedDict((c, row.get(c)) for c in BASE_COLS)
                r.update(x)
                r["unplanned"] = row.get("unplanned")
                r["z_L_ref"] = row.get("z_L_ref")
                r["ratio_ref"] = row.get("ratio_ref")
                r["_kind"] = row.get("measurement")
                for c in x:
                    colset.setdefault(c, None)
                full.append(r)
            cols = list(colset) + ["unplanned", "z_L_ref", "ratio_ref"]
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(cols)
            for r in full:
                w.writerow([csv_cell(r.get(c)) for c in cols])
            write_atomic(os.path.join(d, "table.csv"), buf.getvalue())
            md = ["# E4 %s table" % L, "", "Assembled %s from `%s`. Rows %d (planned %d, unplanned %d). Status "
                  "counts: %s." % (stamp, P.RESULTS_NAME, len(full), sum(1 for r in full if not r["unplanned"]),
                                   sum(1 for r in full if r["unplanned"]), json.dumps(st_counts)), "",
                  "Every column (incl. those not shown here) is in table.csv; definitions in table_definitions.json.",
                  ""]
            for kind, title in MD_SECTIONS:
                base_kind = "L1" if kind == "L1_thr" else kind
                sel = [r for r in full if r["_kind"] == base_kind]
                if not sel:
                    continue
                hc = MD_COLS[kind]
                md += ["## %s" % title, "", md_table(hc, [[r.get(c) for c in hc] for r in sel]), ""]
            write_atomic(os.path.join(d, "table.md"), "\n".join(md) + "\n")
            tables[L] = {"rows": full, "cols": cols}
        write_json(os.path.join(d, "table_definitions.json"), {"assembled_utc": stamp, "definitions": DEFINITIONS})
        summary[L] = {"rows": len(rows), "status_counts": st_counts}
    return {"assembled_utc": stamp, "results_dir": P.RESULTS_DIR, "launches": summary,
            "unreadable": S.unreadable}, tables, S


if __name__ == "__main__":
    s, _t, _S = assemble()
    print("== e4_assemble: %s" % json.dumps(s), flush=True)
