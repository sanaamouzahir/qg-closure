"""E31 tables module (lane R; spec section 4.4, ORDERS "Shared infrastructure", Amendments 1 and 2).

Tables A, B, C per (case, reconstruction) from result entries ONLY (results/<lane>/entries/*.json of every lane, plus
results/<lane>/rescore/*.json for states scored after their run).  Never mixes reconstructions: every cell carries the
reconstruction its entry recorded (ours: recon_arm / live_stencil; comparators: recon.class), and a table is built
from cells of one reconstruction; a cell whose reconstruction cannot be read is refused (listed, not used).
Conventions (E27 code/o1_cost_equal.py): log-log interpolation between ADJACENT completed cells of a curve (sorted by
error), never extrapolation; cells with fewer than 5 steps at dt excluded from curves; where a comparator lies outside
our curve the entry reads "outside the curve: comparator error e, cost f".  Pair orders: J1 (p = ln(e2/e1)/ln(M2/M1);
the lowest available pairs where a ladder has no M = 1, labelled).  Reference check (spec section 3): R = e(h)/e(h/2)
(RK3 at h and h/2, both vs the h/4 reference), p = log2(R - 1), e_ref = e(h/2)/(2^p - 1); every error printed with e_ref;
errors below 10 e_ref marked reference-limited (RL); p <= 0.5 -> errors printed with the flag "ref not converged".
Errors at a common end time: T = the case's window (spec section 1; the hot bump: equal time per cell, 31 M dt_cond, and
pair orders at the largest common time where both cells have an error).  Cost = whole simulation t0 -> T, start
included (ours: ramp + steps up to T; RK3: f_calls_cum / wall_cum_s at T; split: cumulative f and wall at T, with
f_heat calls and the wall-ratio f-equivalent beside).
Every ladder row also carries deferred_passes (Amendment 2), the f-law verdict, n_p, n_K, heat-CG per M^-1, start f.
    python e31_tables.py            -> report/stage0_tables.md   (+ report/stage0_cells.json, the normalized cells)
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
RES = os.path.join(E31, "results")
OUT = os.path.join(E31, "report", "stage0_tables.md")
OUTJ = os.path.join(E31, "report", "stage0_cells.json")
sys.path.insert(0, HERE)
import e31_run as R  # noqa: E402  (pure python at import)

CASEMAP = {"TGV128": "TGVL_128", "TGV64": "TGVL_64"}
RECON_NAME = {"UPWIND5": "linear upwind-5", "WENO5Z": "WENO5-Z"}
MIN_STEPS = 5


def g(x, fmt="%.3g"):
    return fmt % x if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else "—"


def mkey(M):
    return float(M)


def period2_tail(gg):
    """Period-2 residual tail test on a pass history |G_0|, |G_1|, ...: the last three differences alternate in sign
    and the last residual is above half the one two passes earlier.  None when the history has fewer than 4 entries
    (too short to test: no verdict), else True / False.  (Fix 2026-10-13: the old inline test indexed gg[len(gg)] and
    raised IndexError on ORCD.)"""
    if len(gg) < 4:
        return None
    n = len(gg)
    alt = all((gg[i + 1] - gg[i]) * (gg[i + 2] - gg[i + 1]) < 0 for i in range(n - 4, n - 2))
    return bool(alt and gg[-1] > 0.5 * gg[-3])


def window_T(case):
    cs = R.CASES31[case]
    return cs["K"]


def cint(c):
    try:
        x = float(str(c).replace("p", "."))
    except ValueError:
        return None
    return int(round(x)) if abs(x - round(x)) < 1e-9 else x


# ------------------------------------------------------------------------------------------------ loading
def load_entries():
    out = []
    for p in sorted(glob.glob(os.path.join(RES, "*", "entries", "*.json"))):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        d["_path"] = os.path.relpath(p, E31)
        d["_lane_dir"] = p.split(os.sep)[-3]
        if d["_lane_dir"].lower().endswith("smoke") or d.get("entry_id", "").startswith(("SMOKE", "IDCHK")):
            continue                                  # wiring-only runs never enter a table
        out.append(d)
    return out


def rescore(lane, eid):
    p = os.path.join(RES, lane, "rescore", eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return {}
    r = json.load(open(p))
    out = {}
    for k, v in (r.get("errs") or {}).items():
        tag, c = k.split("@")
        if tag in ("u", "lastgood"):                  # the same saved state under either tag
            out[cint(c)] = v
    return out


def recon_of(row):
    for k in ("recon_arm",):
        if row.get(k):
            return row[k]
    rc = row.get("recon")
    if isinstance(rc, dict) and rc.get("class"):
        return "WENO5Z" if "WENO" in rc["class"].upper() else ("UPWIND5" if "UPWIND" in rc["class"].upper() else None)
    return None


CONTRA = []
NONFINITE = []                                        # L016: non-finite metrics met by a reducer -- listed, never ranked


def nonfinite(where):
    """L016: record a non-finite metric loudly (stderr + report section), once per site."""
    if where not in NONFINITE:
        NONFINITE.append(where)
        print("L016 NON-FINITE METRIC: " + where, file=sys.stderr)


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def errkey(p):
    """Sort key on p["err"]: finite values ascending, non-finite last (a NaN must never sort as the best)."""
    e = p["err"]
    return (0, e) if math.isfinite(e) else (1, 0.0)
LIMCELLS = []           # '+lim' FD cells (lane K, blast): never table rows, read only for the E36 instrument table


class LimCell(Exception):
    """'+lim' cells: diagnostic duplicates of the production cell (limiter instruments), never table rows."""


def merge_errs(a, b, where):
    """In-run errors a, rescored b: identical where both exist (else a STOP, logged as a contradiction)."""
    out = dict(a)
    for c, e in b.items():
        if c in out and out[c] is not None:
            if abs(out[c] - e) > 1e-12 * max(abs(e), 1e-300):
                CONTRA.append("%s: in-run err %r vs rescored %r at c = %s" % (where, out[c], e, c))
        else:
            out[c] = e
    return out


WRES_ARMS = ("fw", "fwh", "fwr_p", "fwr_n", "fwr_fix")


def wres_arm_of(opts):
    """The Newton-on-WENO arm of an id (E36 1b: +fw / +fwh; WRES: +fwr_p / +fwr_n / +fwr_fix / +sweno<k>), or None.
    Cells with an arm are kept out of the E36 base tables, the verdict table and the Stage-1 tables (they are not the
    base); they are tabulated in tables_wres.md."""
    a = [o for o in opts if o in WRES_ARMS or R.sweno_k(o) is not None]
    return a[0] if a else None


def wres_summary(row, ss, st):
    """Per-cell WRES instruments from the step records: ||G_live|| / ||G0|| (max, median, last accepted step), live vs
    frozen weights (max), the +fwr_fix pass, and the +sweno f change at u0."""
    recs = [x for x in (st.get("ramp_steps") or []) + list(ss)]
    gl = [(x.get("fwr") or {}).get("G_live_over_G0") for x in recs]
    gl = [v for v in gl if v is not None]
    acc = [x for x in ss if not x.get("failed")]
    last = (acc[-1].get("fwr") or {}).get("G_live_over_G0") if acc else None
    wv = [(x.get("fwr") or {}).get("w_live_vs_frozen_max") for x in recs]
    wv = [v for v in wv if v is not None]
    fx = [((x.get("fwr") or {}).get("fix") or {}).get("G_live_end_over_G0") for x in recs]
    fx = [v for v in fx if v is not None]
    wi = (row.get("e36") or {}).get("wres") or {}
    return {"G_live_over_G0_max": max(gl) if gl else None,
            "G_live_over_G0_median": sorted(gl)[len(gl) // 2] if gl else None,
            "G_live_over_G0_last_accepted": last, "n_steps_with_record": len(gl),
            "w_live_vs_frozen_max": max(wv) if wv else None,
            "fix_G_live_end_over_G0_max": max(fx) if fx else None,
            "sweno_f_u0_rel_change": wi.get("f_u0_rel_change_vs_stock"), "sweno_delta_w": wi.get("delta_w"),
            "f_frozen_at_own_weights_rel": wi.get("f_frozen_at_own_weights_rel")}


def ours_cell(d):
    row = d["row"]
    eid = d["entry_id"]
    kind, case, M, mode = R.parse(eid)
    ss = row.get("steps") or []
    st = row.get("start") or {}
    t = row.get("totals") or {}
    errs = {}
    for k, v in (row.get("errs") or {}).items():
        if v is not None:
            errs[cint(k)] = v
    errs = merge_errs(errs, rescore(d["_lane_dir"], eid), eid)
    opts = eid.split("|")[3].split("+")[1:]
    if "lim" in opts:
        raise LimCell(eid)
    start = next((o for o in ("oracle", "ts1", "ts2", "hermite", "herm2") if o in opts), row.get("starter_opt") or "ramp")
    wset = "pe_run" if "perun" in opts else (row.get("weight_set") or "pe_pfloor")
    meth = {"OURS": "ours", "TIGHT": "ours-tight", "ONE": "ours-one"}[kind]
    if meth == "ours" and "conv" in opts:
        meth = "ours-conv"                            # ruling 8: converged solve (dconv), scheme-order columns
    c = {"e36": ("e36" in opts) or ("xtan" in opts) or ("xslope" in opts), "lin36": "lin" in opts,
         "mech": "mech" in opts, "wres_arm": wres_arm_of(opts), "start": start, "set": wset, "provisional": row.get("provisional"), "src": d["_path"], "eid": eid, "method": meth,
         "case": case, "recon": recon_of(row), "M": M, "mode": mode, "status": row.get("status"),
         "completed": bool(row.get("completed")), "errs": errs, "dt": row.get("dt")}
    if kind == "OURS" and row.get("status") != "not_run:superseded_by_conv":
        c.update(steps_done=t.get("steps_done"), steps_planned=t.get("steps_planned"), ramp_steps=t.get("ramp_steps"),
                 f_start=t.get("f_start"), wall_start=t.get("wall_start_s"), fail_clause=row.get("fail_clause"),
                 failed_at=row.get("failed_at_step"), last_valid=row.get("last_valid"),
                 acfl=row.get("acoustic_cfl_max"), passes=t.get("passes"), inner=t.get("inner_its"),
                 heat_cg_per_Minv=t.get("heat_cg_per_Minv"), clauses=t.get("clauses"),
                 f_law=(t.get("f_law") or {}), deferred=sum(R.deferred_of(s) or 0 for s in ss),
                 deferred_ramp=sum(R.deferred_of(s) or 0 for s in st.get("ramp_steps") or []),
                 end_units=row.get("end_units"), f_total=t.get("f_total"), wall_total=t.get("wall_total_s"))
        cum = {}
        f, w = float(t.get("f_start") or 0), float(t.get("wall_start_s") or 0.0)
        cum[cint(M)] = (f, w)
        for s in ss:
            f += float(s.get("n_f") or 0)
            w += float(s.get("wall_s") or 0.0)
            cum[cint(s["j"] * M)] = (f, w)
        c["cost_at"] = cum
        c["solve"] = "conv" if "conv" in opts else "production"
        e36b = row.get("e36") or {}
        c["e36acc"], c["tcost"] = e36b.get("accounting"), e36b.get("tangent_cost")
        c["e36_cells_cum"] = None
        if c["e36"]:
            fam = R.CASES31[case]["fam"]
            unit = c["tcost"] or {}
            tt, tf = unit.get("t_jvp_median_s"), unit.get("t_f_median_s")
            acc = c["e36acc"] or {}
            rs_ = st.get("ramp_steps") or []
            f0 = 2 if st.get("f_calls_ts1_hist") else 0
            feq = f0 + sum(R.fd_equiv(x, fam, True, False) for x in rs_)
            ftrue = int(st.get("f_start") or 0)
            ntan = int(acc.get("true_tangents") or 0) - sum(int(x.get("n_tan") or 0) for x in ss)
            w = float(st.get("wall_start_s") or 0.0)
            cum = {cint(M): (feq, w, ftrue, ntan)}
            j0 = ss[0]["j"] if ss else None
            for x in ss:
                feq += R.fd_equiv(x, fam, False, x["j"] == j0)
                ftrue += int(x.get("n_f") or 0)
                ntan += int(x.get("n_tan") or 0)
                w += float(x.get("wall_s") or 0.0)
                cum[cint(x["j"] * M)] = (feq, w, ftrue, ntan)
            out_ = {}
            for k_, (fe, wt, ft, nt) in cum.items():
                weq = (wt - nt * tt + (fe - ft) * tf) if (tt is not None and tf is not None) else None
                out_[k_] = {"f_eq": fe, "w_eq": weq, "f_true": ft, "tan_true": nt, "w_true": wt}
            c["e36_cells_cum"] = out_
        c["diagnostic_arm"] = [o for o in opts if o in ("hermconv", "rampie", "jvp", "allst")] or None
        if c["wres_arm"]:
            c["wres"] = wres_summary(row, ss, st)
        hs = st.get("hermite_step") or st.get("trial_step") or {}
        first = (st.get("ramp_steps") or [None])[0] or hs or (ss[0] if ss else {})
        c["start_info"] = {"starter": st.get("starter"), "f_start": t.get("f_start"), "wall_start": t.get("wall_start_s"),
                           "fallback_fired": st.get("fallback_fired"), "fallback_clause": st.get("fallback_clause"),
                           "step1_passes": (first or {}).get("passes"), "step1_clause": (first or {}).get("stop_fired"),
                           "err_first_checkpoint": (st.get("err") if st.get("err") is not None else
                                                    next((x.get("err") for x in ss if x.get("err") is not None), None))}

        def smin(x, tag):
            gl = x.get("G_norms_true") or []
            return {"tag": tag, "j": x.get("j"), "clause": x.get("stop_fired"), "passes": x.get("passes"),
                    "deferred": R.deferred_of(x), "e_est": x.get("e_raw_final"), "G0": x.get("G0"),
                    "inner1": (x.get("inner_its_per_pass") or [None])[0], "inner": x.get("inner_its_per_pass"),
                    "G1_over_G0": (gl[1] / gl[0]) if len(gl) > 1 and gl[0] else None, "n_f": x.get("n_f"),
                    "acfl": x.get("acoustic_cfl"), "err": x.get("err"), "failed": x.get("failed"),
                    "lim_flips_last": (x.get("instr") or {}).get("lim_flips_last"),
                    "weno_moves_last": (x.get("instr") or {}).get("weno_moves_last"),
                    "lim_flips_total": (x.get("instr") or {}).get("lim_flips_total"),
                    "G_norms": x.get("G_norms_true"), "n_tan": x.get("n_tan"), "wall": x.get("wall_s"),
                    "nonfinite": x.get("nonfinite_events"),
                    "weno_moves_total": (x.get("instr") or {}).get("weno_moves_total"),
                    "lim_iter": x.get("limiter_per_iterate")}
        c["steps_min"] = ([smin(x, "ramp %d" % (i + 1)) for i, x in enumerate(st.get("ramp_steps") or [])]
                          + [smin(x, "step %d" % x["j"]) for x in ss])
    elif kind == "TIGHT":
        c["n_not_reached"] = row.get("n_not_reached")
        c["steps_done"] = sum(1 for r in row.get("steps") or [] if str(r.get("tag", "")).startswith("step"))
    else:
        c["err_one"] = row.get("err_one_step")
        c["deferred"] = row.get("deferred_passes", R.deferred_of(row.get("step") or {}))
        st1 = row.get("step") or {}
        c["one_f"], c["one_wall"] = st1.get("n_f"), st1.get("wall_s")
    return c


def comp_cells(d):
    """Comparator entries of lanes DH / DS / K (E26-derived rows)."""
    row = d["row"]
    eid = d["entry_id"]
    p = eid.split("|")
    tok = p[0]
    if len(p) < 2:
        return []
    key = p[1][:-5] if p[1].endswith(".json") else p[1]
    suffix = None
    for sfx in ("_lin", "_wz"):
        if key.endswith(sfx):
            key, suffix = key[: -len(sfx)], sfx
    case = CASEMAP.get(key, key)
    if case not in R.CASES31:
        return []
    rec = recon_of(row)
    if suffix is not None:                            # lane K / DS arm keys: the stored field decides, asserted
        want = {"_lin": "UPWIND5", "_wz": "WENO5Z"}[suffix]
        assert rec == want, ("arm suffix vs stored reconstruction", eid, suffix, rec)
    base = {"src": d["_path"], "eid": eid, "case": case, "recon": rec, "status": row.get("status")}
    rows = row.get("rows") or []
    errs = {cint(k): v for k, v in (row.get("errs") or {}).items() if v is not None}
    if tok in ("RK3", "RK3L") and len(p) >= 3:
        M = float(p[2][1:].replace("p", "."))
        cost = {cint(r["c"]): (r.get("f_calls_cum"), r.get("wall_cum_s")) for r in rows if "c" in r}
        unstable = row.get("status") not in ("ok",)
        return [dict(base, method="RK3", M=M, errs=errs, cost_at=cost, completed=bool(row.get("completed",
                     row.get("status") == "ok")), failed=unstable,
                     acfl=(max([r.get("cfl_ac") or 0 for r in rows] or [0]) or row.get("acoustic_cfl_at_t0")),
                     steps_done=max([r.get("steps_cum") or r.get("j") or 0 for r in rows] or [0]))]
    if tok == "RK3" and len(p) == 2:          # E26-style RK3 at h (lanes that kept the old id)
        cost = {cint(r["c"]): (r.get("f_calls_cum"), r.get("wall_cum_s")) for r in rows if "c" in r}
        return [dict(base, method="RK3", M=1.0, errs=errs, cost_at=cost, completed=row.get("status") == "ok",
                     failed=row.get("status") != "ok")]
    if tok == "RK3H":
        cost = {cint(r["c"]): (r.get("f_calls_cum"), r.get("wall_cum_s")) for r in rows if "c" in r}
        return [dict(base, method="RK3", M=0.5, errs=errs, cost_at=cost, completed=row.get("status") == "ok",
                     failed=row.get("status") != "ok")]
    if tok in ("SPL", "SPLF"):
        if tok == "SPL":
            M = float(p[2][1:].replace("p", "."))
        else:                                         # own largest step: mean step over the window (lanes K, DS)
            M = (row.get("mean_dt_over_h") or row.get("dt_over_h") or row.get("M")
                 or (row.get("dt") / row["h_rk3"] if row.get("dt") and row.get("h_rk3") else None))
        cost = {}
        ratio = row.get("t_fheat_over_t_f") or row.get("t_fheat_over_t_f_measured")
        acc = [0.0, 0.0, 0.0]
        for r in rows:
            if "c" not in r and r.get("hit_checkpoint") is not None:
                r = dict(r, c=r["hit_checkpoint"])
            if "c" not in r:                              # SPLF steps between checkpoints: accumulate only
                raw = r.get("raw") or {}
                acc[0] += float(raw.get("f_calls") or 0)
                acc[1] += float(r.get("wall_s") or 0.0)
                acc[2] += float(raw.get("fheat_calls") or 0)
                continue
            if r.get("cum"):                                  # lanes DH / DS: cumulative counters per row
                cost[cint(r["c"])] = (r["cum"].get("f_calls"), r["cum"].get("wall_s"), r["cum"].get("fheat_calls"),
                                      r["cum"].get("f_equiv_by_wall_ratio"))
            else:                                             # lane K: per-interval raw counts, accumulated here
                raw = r.get("raw") or {}
                acc[0] += float(raw.get("f_calls") or 0)
                acc[1] += float(r.get("wall_s") or 0.0)
                acc[2] += float(raw.get("fheat_calls") or 0)
                cost[cint(r["c"])] = (acc[0], acc[1], acc[2], acc[0] + acc[2] * ratio if ratio else None)
        st = str(row.get("status"))
        return [dict(base, method="split" if tok == "SPL" else "split own max", M=M, errs=errs, cost_at=cost,
                     completed=bool(row.get("completed", st == "ok")), failed=(st not in ("ok",) and
                                                                               not st.startswith("not_run")),
                     not_run=st.startswith("not_run"), acfl=row.get("cfl_ac_at_t0") or row.get("acoustic_cfl_at_t0"),
                     steps_done=len([r for r in rows if r.get("finite")]))]
    if tok == "ONE":
        out = []
        if row.get("cells"):                          # lane DS: one entry per case, a cell per M with rk3 / split
            for cc in row["cells"]:
                for k_, lab in (("rk3", "one:rk3"), ("split", "one:spl")):
                    x = cc.get(k_) or {}
                    if x.get("err") is not None:
                        out.append(dict(base, method=lab, M=float(cc["M"]), err_one=x["err"],
                                        f=x.get("f_calls") or (x.get("raw") or {}).get("f_calls"), wall=x.get("wall_s")))
            return out
        if len(p) >= 4 and p[2].startswith("x") and row.get("err") is not None:     # lane K: one entry per (M, method)
            lab = "one:spl" if p[3].startswith("spl") else "one:rk3"
            return [dict(base, method=lab, M=float(p[2][1:].replace("p", ".")), err_one=row["err"],
                         f=row.get("f_calls"), wall=row.get("wall_s"))]
        meth = row.get("method_one") or (p[3] if len(p) > 3 else None)
        for r in rows:
            if r.get("err") is None:
                continue
            lab = {"rk3": "one:rk3", "split": "one:spl", "rk3h": "one:rk3h"}.get(str(meth), "one:" + str(meth))
            out.append(dict(base, method=lab, M=float(r["M"]), err_one=r["err"],
                            f=r.get("f_calls") or (r.get("raw") or {}).get("f_calls"), wall=r.get("wall_s")))
        if not rows and row.get("errs"):
            for M, e in row["errs"].items():
                out.append(dict(base, method="one:" + str(meth), M=float(M), err_one=e))
        return out
    return []


def collect():
    ours, comp, refused = [], [], []
    ents = load_entries()
    scan_h8(ents)
    for d in ents:
        row = d.get("row") or {}
        eid = d.get("entry_id", "")
        tok = eid.split("|")[0]
        try:
            if str(row.get("status", "")).startswith("not_run:superseded"):
                continue
            if row.get("kind") in ("OURS", "TIGHT", "ONE") and tok in ("OURS", "TIGHT", "ONE"):
                try:
                    c = ours_cell(d)
                except LimCell:
                    LIMCELLS.append(d)
                    continue
                (ours if c["recon"] else refused).append(c)
            elif tok in ("RK3", "RK3L", "RK3H", "SPL", "SPLF", "ONE"):
                for c in comp_cells(d):
                    (comp if c["recon"] else refused).append(c)
        except Exception as ex:                       # an unreadable entry is listed, never silently dropped
            refused.append({"src": d.get("_path"), "eid": eid, "why": "%s: %s" % (type(ex).__name__, ex)})
    return ours, comp, refused


# ------------------------------------------------------------------------------------------------ reference check
def refcheck(comp, case, recon, T):
    r1 = [c for c in comp if c["method"] == "RK3" and c["M"] == 1.0 and c["case"] == case and c["recon"] == recon]
    r2 = [c for c in comp if c["method"] == "RK3" and c["M"] == 0.5 and c["case"] == case and c["recon"] == recon]
    if not r1 or not r2:
        return {"T": T, "status": "pending (RK3 h and/or h/2 entry not yet recorded)"}
    e1, e2 = r1[0]["errs"].get(T), r2[0]["errs"].get(T)
    if e1 is None or e2 is None:
        return {"T": T, "status": "pending: missing RK3 error at T", "e_h": e1, "e_h2": e2}
    Rr = e1 / e2 if e2 > 0 else float("nan")
    p = math.log2(Rr - 1.0) if Rr > 1.0 else float("nan")
    eref = e2 / (2.0 ** p - 1.0) if (p == p and p > 0) else None
    out = {"T": T, "e_h": e1, "e_h2": e2, "R": Rr, "p": p, "e_ref": eref,
           "status": "converged" if (p == p and p > 0.5) else "NOT converged (p <= 0.5)"}
    if not (p == p and p > 0.5):                      # spec section 3: no e_ref from a non-converged check; the
        out["e_ref_formal"] = eref                    # h/8 bar (|u_h/4 - u_h/8| at T) where the lane ran h/8
        out["e_ref"] = None
        b = H8BAR.get((case, recon, T))
        if b is not None:
            out["e_ref"] = b[0]
            out["e_ref_kind"] = "h/8 bar: |u(h/4) - u(h/8)| at T (%s)" % b[1]
    return out


H8BAR = {}
REFCHK_ROWS = {}        # (case, recon) -> {c: row} from the reference lanes' REFCHK entries (hot bump: per-cell times)


def scan_h8(entries):
    """h/8 runs of the reference lanes (DS REF8, K RK3E, DH REFCHK8): the error of the h/4 reference against the h/8
    run at each checkpoint, keyed (case, reconstruction, c)."""
    for d in entries:
        eid = d.get("entry_id", "")
        p = eid.split("|")
        if p[0] == "REFCHK" and len(p) >= 2:
            key = p[1][:-5] if p[1].endswith(".json") else p[1]
            row = d.get("row") or {}
            REFCHK_ROWS[(CASEMAP.get(key, key), recon_of(row) or "UPWIND5")] = {
                cint(r["c"]): r for r in row.get("rows") or [] if r.get("c") is not None}
            continue
        if p[0] not in ("REF8", "RK3E", "REFCHK8") or len(p) < 2:
            continue
        row = d.get("row") or {}
        key = p[1][:-5] if p[1].endswith(".json") else p[1]
        for sfx in ("_lin", "_wz"):
            if key.endswith(sfx):
                key = key[: -len(sfx)]
        case = CASEMAP.get(key, key)
        rec = recon_of(row) or "UPWIND5"
        for r in row.get("rows") or []:
            v = r.get("err_h4_vs_h8", r.get("e8_h4", r.get("e_h4_vs8")))
            if v is not None and r.get("c") is not None:
                H8BAR[(case, rec, cint(r["c"]))] = (v, d["_path"])


def efmt(e, rc):
    if e is None:
        return "—"
    s = g(e)
    er = rc.get("e_ref")
    if er:
        s += " (e_ref %s%s)" % (g(er), ", RL" if e < 10 * er else "")
    elif rc.get("status", "").startswith("NOT"):
        s += " (ref not converged)"
    return s


# ------------------------------------------------------------------------------------------------ curves
def interp(P, x):
    """P = [(x_i, y_i)] IN LADDER ORDER (increasing M): log-log interpolation between ADJACENT rungs of the curve
    (E27 o1_cost_equal convention); never extrapolation.  The cost along a ladder is not monotone in M (passes grow
    near a ceiling), so a value can be bracketed by more than one adjacent pair: the smallest interpolated y is
    returned (the cheapest cost at a given error, the smallest error at a given cost).  None outside the curve."""
    Q = [(a, b) for a, b in P if a and b and a > 0 and b > 0]
    cands = [b for a, b in Q if a == x]
    for (x1, y1), (x2, y2) in zip(Q, Q[1:]):
        if min(x1, x2) <= x <= max(x1, x2) and x1 != x2:
            t = (math.log(x) - math.log(x1)) / (math.log(x2) - math.log(x1))
            cands.append(math.exp(math.log(y1) + t * (math.log(y2) - math.log(y1))))
    return min(cands) if cands else None


def at_T(c, T):
    e = c["errs"].get(T)
    cost = (c.get("cost_at") or {}).get(T)
    return e, cost


def curve(cells, T):
    pts = []
    for c in cells:
        if not c.get("completed"):
            continue
        if c["method"].startswith("ours") and (c.get("steps_done") or 0) < MIN_STEPS:
            continue
        e, cost = at_T(c, T)
        if e is None or not cost or not cost[0]:
            continue
        if isnum(e) and not math.isfinite(e):
            nonfinite("curve: %s err %r at T = %s" % (c.get("eid", c["label"]), e, T))
        pts.append({"label": c["label"], "M": c.get("M") or 0.0, "err": e, "f": float(cost[0]),
                    "w": float(cost[1] or 0) or None,
                    "fheat": cost[2] if len(cost) > 2 else None, "feq": cost[3] if len(cost) > 3 else None})
    return sorted(pts, key=lambda p: p["M"])                     # ladder order (interp brackets adjacent rungs)


# ------------------------------------------------------------------------------------------------ tables
def rc_at(case, recon, c):
    """Reference check at time c from the lane's REFCHK rows (hot bump: every cell has its own end)."""
    r = (REFCHK_ROWS.get((case, recon)) or {}).get(c)
    if not r:
        return {"status": "pending (no reference check at t = %s)" % c}
    p = r.get("p")
    if p is not None and p == p and p > 0.5:
        return {"e_ref": r.get("e_ref"), "p": p, "status": "converged"}
    return {"status": "NOT converged (p <= 0.5)", "p": p}


def hot_table(case, recon, ours, comp):
    """Hot bump: each cell ends at its own time 31 M dt_cond, so comparisons are per cell at equal TIME (as E27
    o1_cost_equal.py): ours, the split at the same M and RK3 at h, all at t = 31 M, with that time's e_ref."""
    L = ["| M | end t (Δt_cond) | ours: error, f, wall s | split same M: error, f, wall s (f_heat) | RK3 at h: error, "
         "f, wall s | e_ref (p) at t | ours f ÷ split f / wall ÷ wall |", "|---|---|---|---|---|---|---|"]
    o = {c["M"]: c for c in ours if c["method"] == "ours"}
    lad = set(R.CASES31[case]["ladder"]) | set(o)
    sp = {c["M"]: c for c in comp if c["method"] == "split" and c["M"] in lad}
    rk = next((c for c in comp if c["method"] == "RK3" and c["M"] == 1.0), None)
    for M in sorted(set(o) | set(sp)):
        T = int(31 * M)
        rc = rc_at(case, recon, T)
        oc = o.get(M)
        oe = oc["errs"].get(T) if oc and oc["completed"] else None
        ocost = (oc.get("cost_at") or {}).get(T) if oc else None
        sc = sp.get(M)
        se = sc["errs"].get(T) if sc else None
        scost = (sc.get("cost_at") or {}).get(T) if sc else None
        re_ = rk["errs"].get(T) if rk else None
        rcost = (rk.get("cost_at") or {}).get(T) if rk else None
        rat = ("%.2f / %.2f" % (ocost[0] / scost[0], ocost[1] / scost[1])) if (ocost and scost and scost[0] and
                                                                              scost[1]) else "—"
        L.append("| %g | %d | %s, %s, %s | %s, %s, %s (%s) | %s, %s, %s | %s (%s) | %s |" % (
            M, T, g(oe) if oe is not None else (oc["status"] if oc else "—"), g(ocost[0], "%.0f") if ocost else "—",
            g(ocost[1], "%.1f") if ocost else "—", g(se), g(scost[0], "%.0f") if scost else "—",
            g(scost[1], "%.1f") if scost else "—", g(scost[2], "%.0f") if scost and len(scost) > 2 else "—",
            g(re_), g(rcost[0], "%.0f") if rcost else "—", g(rcost[1], "%.1f") if rcost else "—",
            g(rc.get("e_ref")), g(rc.get("p"), "%.2f") if rc.get("p") is not None else rc["status"], rat))
    return L


def table_A(case, recon, ours, comp):
    L = ["| scheme | largest completed (M, Δt, steps at Δt) | smallest failed (M, clause / instability) | acoustic CFL at "
         "the ceiling | note |", "|---|---|---|---|---|"]
    h = R.CASES31[case]["h_spec"]
    o = sorted([c for c in ours if c["method"] == "ours"], key=lambda c: (c["M"], c["mode"] != "ext"))
    byM = {}
    for c in o:
        byM.setdefault(c["M"], c)                     # extended window preferred where both exist
        if c["mode"] == "ext":
            byM[c["M"]] = c
    ok = [c for M, c in sorted(byM.items()) if c["completed"] and (c.get("steps_done") or 0) >= MIN_STEPS]
    short = [c for M, c in sorted(byM.items()) if c["completed"] and (c.get("steps_done") or 0) < MIN_STEPS]
    bad = [c for M, c in sorted(byM.items()) if not c["completed"]]
    if byM:
        top = ok[-1] if ok else None
        fail = next((c for c in bad if top is None or c["M"] > top["M"]), None)
        note = []
        if top and not fail:
            note.append("lower bound (no failed rung above)")
        if short:
            note.append("completed with < 5 steps (not counted): " + ", ".join("%g×" % c["M"] for c in short))
        if fail and top and fail["M"] / top["M"] > 1.25:
            note.append("bracket %g → %g× wider than 1.25: bisection due" % (top["M"], fail["M"]))
        L.append("| ours | %s | %s | %s | %s |" % (
            "%g×, %s, %s" % (top["M"], g(top["M"] * h), top.get("steps_done")) if top else "none",
            "%g×, step %s: %s" % (fail["M"], fail.get("failed_at") or "ramp", fail.get("fail_clause")) if fail else "—",
            g(top.get("acfl")) if top else "—", "; ".join(note)))
    for meth in ("RK3", "split"):
        cs = sorted([c for c in comp if c["method"] == meth and (c["M"] or 0) >= 1.0], key=lambda c: c["M"])
        if not cs:
            L.append("| %s | (no entries yet) | | | |" % meth)
            continue
        okc = [c for c in cs if c.get("completed")]
        top = okc[-1] if okc else None
        fail = next((c for c in cs if c.get("failed") and (top is None or c["M"] > top["M"])), None)
        own = [c for c in comp if c["method"] == "split own max"] if meth == "split" else []
        note = "own max: %s" % ", ".join("%s× (%s)" % (g(c["M"]), c["status"]) for c in own) if own else ""
        if top and not fail:
            note = (note + "; " if note else "") + "lower bound"
        L.append("| %s | %s | %s | %s | %s |" % (meth, "%g×, %s, %s" % (top["M"], g(top["M"] * h), top.get("steps_done"))
                                                 if top else "none", "%g× (%s)" % (fail["M"], fail["status"]) if fail
                                                 else "—", g(top.get("acfl")) if top else "—", note))
    return L


def pair_orders(cells, T, pairs):
    out = []
    by = {c["M"]: c for c in cells}
    for M1, M2 in pairs:
        a, b = by.get(M1), by.get(M2)
        if not a or not b:
            continue
        common = sorted(set(k for k, v in a["errs"].items() if v) & set(k for k, v in b["errs"].items() if v))
        tc = T if T in common else (common[-1] if common else None)
        if tc is None:
            out.append((M1, M2, None, None, None, None))
            continue
        e1, e2 = a["errs"][tc], b["errs"][tc]
        out.append((M1, M2, tc, e1, e2, math.log(e2 / e1) / math.log(M2 / M1)))
    return out


def j1_pairs(ladder):
    if 1 in ladder:
        want = [(1, 2), (2, 5), (5, 10)]
        return [(a, b) for a, b in want if a in ladder and b in ladder], "J1 pairs 1→2, 2→5, 5→10"
    lo = sorted(ladder)[:4]
    return list(zip(lo, lo[1:])), "lowest available pairs (no M = 1 on this ladder; J1)"


def table_B(case, recon, ours, comp, rc, T):
    ladder = R.CASES31[case]["ladder"]
    pairs, lab = j1_pairs(ladder)
    L = ["Pairs: %s; p = ln(e2/e1)/ln(M2/M1) at the common time (T unless stated)." % lab, "",
         "| scheme | pair | time | e(M1) | e(M2) | order |", "|---|---|---|---|---|---|"]
    for meth, cells in (("ours (production)", [c for c in ours if c["method"] == "ours" and c["completed"]]),
                        ("ours (converged solve, ruling 8)", [c for c in ours if c["method"] == "ours-conv"
                                                              and c["completed"]]),
                        ("split", [c for c in comp if c["method"] == "split" and c.get("completed")])):
        by = {}
        for c in cells:
            by.setdefault(c["M"], c)
        for M1, M2, tc, e1, e2, p in pair_orders(list(by.values()), T, pairs):
            L.append("| %s | %g→%g | %s | %s | %s | %s |" % (meth, M1, M2, tc if tc is not None else "—", efmt(e1, rc),
                                                         efmt(e2, rc), g(p, "%.2f")))
    r = {c["M"]: c for c in comp if c["method"] == "RK3"}
    for M1, M2, lab2 in ((0.5, 1.0, "h/2→h"), (1.0, 2.0, "h→2h")):
        if M1 in r and M2 in r and r[M1]["errs"].get(T) and r[M2]["errs"].get(T):
            e1, e2 = r[M1]["errs"][T], r[M2]["errs"][T]
            L.append("| RK3 | %s | %s | %s | %s | %s |" % (lab2, T, efmt(e1, rc), efmt(e2, rc),
                                                        g(math.log2(e2 / e1), "%.2f")))
    return L


def table_C(case, recon, ours, comp, rc, T):
    oc = [c for c in ours if c["method"] == "ours"]
    by = {}
    for c in sorted(oc, key=lambda c: c["mode"] == "ext"):
        c["label"] = "ours %g×%s" % (c["M"], " (ext)" if c["mode"] == "ext" else "")
        by[c["M"]] = c                                         # one cell per M (ext preferred)
    ocv = curve(list(by.values()), T)
    comps = []
    for c in comp:
        if (c["method"] in ("RK3", "split") and (c["M"] or 0) >= 1.0) or c["method"] == "split own max":
            c["label"] = "%s %s×" % (c["method"], g(c["M"]))
            comps.append(c)
    rk = curve([c for c in comps if c["method"] == "RK3"], T)
    sp = curve([c for c in comps if c["method"].startswith("split")], T)
    L = ["Our curve at T = %s: %s" % (T, "; ".join("%s: e %s, f %d, wall %s s" % (p["label"], efmt(p["err"], rc),
                                                                                  p["f"], g(p["w"], "%.1f"))
                                                   for p in sorted(ocv, key=errkey)) or "none yet"), "",
         "**C1 — cost at the same error (whole simulation).** Ours at each comparator cell's error:", "",
         "| comparator | its error | its f / wall (f_heat, f-equiv) | ours f / wall at that error | ratio f / wall |",
         "|---|---|---|---|---|"]
    for p in rk + sp:
        of = interp([(q["err"], q["f"]) for q in ocv], p["err"])
        ow = interp([(q["err"], q["w"]) for q in ocv], p["err"])
        extra = " (%s, %s)" % (g(p["fheat"], "%.0f"), g(p["feq"], "%.0f")) if p.get("fheat") is not None else ""
        if of is None:
            L.append("| %s | %s | %d / %s%s | outside the curve: comparator error %s, cost %d | — |" % (
                p["label"], efmt(p["err"], rc), p["f"], g(p["w"], "%.1f"), extra, g(p["err"]), p["f"]))
        else:
            L.append("| %s | %s | %d / %s%s | %.0f / %s | %.2f / %s |" % (
                p["label"], efmt(p["err"], rc), p["f"], g(p["w"], "%.1f"), extra, of, g(ow, "%.1f"), of / p["f"],
                g(ow / p["w"] if (ow and p["w"]) else None, "%.2f")))
    L += ["", "Comparators at each of our errors:", "", "| our cell | our error | our f / wall | RK3 f / wall at it | "
          "split f / wall at it | ratio vs RK3 | ratio vs split |", "|---|---|---|---|---|---|---|"]
    for q in sorted(ocv, key=errkey):
        cells = []
        for cv in (rk, sp):
            f_ = interp([(p["err"], p["f"]) for p in cv], q["err"])
            w_ = interp([(p["err"], p["w"]) for p in cv], q["err"])
            cells.append((f_, w_))
        L.append("| %s | %s | %d / %s | %s | %s | %s | %s |" % (
            q["label"], efmt(q["err"], rc), q["f"], g(q["w"], "%.1f"),
            *(("%.0f / %s" % (f_, g(w_, "%.1f"))) if f_ else "outside the curve" for f_, w_ in cells),
            *(("%.2f / %s" % (q["f"] / f_, g(q["w"] / w_ if (w_ and q["w"]) else None, "%.2f"))) if f_ else "—"
              for f_, w_ in cells)))
    L += ["", "**C2 — error at the same cost.** Our error at each comparator cell's f (and wall), and the comparator's at "
          "each of ours:", "", "| at | cost f / wall | our error at that f / at that wall | comparator error |",
          "|---|---|---|---|"]
    for p in rk + sp:
        ef = interp([(q["f"], q["err"]) for q in ocv], p["f"])
        ew = interp([(q["w"], q["err"]) for q in ocv if q["w"]], p["w"]) if p["w"] else None
        L.append("| %s | %d / %s | %s / %s | %s |" % (p["label"], p["f"], g(p["w"], "%.1f"),
                                                     efmt(ef, rc) if ef else "outside the curve",
                                                     efmt(ew, rc) if ew else "outside the curve", efmt(p["err"], rc)))
    for q in sorted(ocv, key=lambda q: q["f"]):
        cs = []
        for cv in (rk, sp):
            cs.append(interp([(p["f"], p["err"]) for p in cv], q["f"]))
        L.append("| %s | %d / %s | %s | RK3 %s; split %s |" % (q["label"], q["f"], g(q["w"], "%.1f"), efmt(q["err"], rc),
                                                             efmt(cs[0], rc) if cs[0] else "outside the curve",
                                                             efmt(cs[1], rc) if cs[1] else "outside the curve"))
    L += ["", "**C3 — same Δt.** End error at T for each common M (RK3 at M = 1 only), and the one-step error from "
          "t_s = t0 + 100 units (oracle history):", "", "| M | ours | split | RK3 | ours one-step | split one-step | "
          "RK3 one-step (M substeps) |", "|---|---|---|---|---|---|---|"]
    Ms = sorted(set(R.CASES31[case]["ladder"]))
    one = {}
    for c in ours:
        if c["method"] == "ours-one" and c.get("err_one") is not None:
            one[("ours", c["M"])] = c["err_one"]
    for c in comp:
        if c["method"].startswith("one:"):
            k = {"one:spl": "split", "one:rk3": "RK3"}.get(c["method"], c["method"])
            one[(k, c["M"])] = c["err_one"]
    spl = {c["M"]: c for c in comp if c["method"] == "split"}
    rk1 = next((c for c in comp if c["method"] == "RK3" and c["M"] == 1.0), None)
    for M in Ms:
        oe = by.get(M, {}).get("errs", {}).get(T) if by.get(M) else None
        se = spl[M]["errs"].get(T) if M in spl else None
        re_ = rk1["errs"].get(T) if (rk1 and M == 1) else None
        L.append("| %g | %s | %s | %s | %s | %s | %s |" % (M, efmt(oe, rc), efmt(se, rc), efmt(re_, rc) if M == 1 else "",
                                                        efmt(one.get(("ours", M)), rc), efmt(one.get(("split", M)), rc),
                                                        efmt(one.get(("RK3", M)), rc)))
    return L


def ladder_table(case, recon, ours, rc, T):
    L = ["| cell | status | steps (ramp) | error at T | clauses | n_p | n_K | deferred (ramp) | acoustic CFL | heat-CG / M⁻¹ | "
         "start f | f to T | wall to T s | f-law | fail / last valid |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted([c for c in ours if c["method"] == "ours"], key=lambda c: (c["M"], c["mode"])):
        cost = (c.get("cost_at") or {}).get(T)
        fl = c.get("f_law") or {}
        lv = c.get("last_valid") or {}
        L.append("| %g× %s | %s | %s/%s (%s) | %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s/%s | %s |" % (
            c["M"], c["mode"], c["status"], c.get("steps_done"), c.get("steps_planned"), c.get("ramp_steps"),
            efmt(c["errs"].get(T), rc), json.dumps(c.get("clauses") or {}).replace("|", "/"), c.get("passes"),
            c.get("inner"), c.get("deferred"), c.get("deferred_ramp"), g(c.get("acfl"), "%.3g"),
            g(c.get("heat_cg_per_Minv"), "%.1f"),
            c.get("f_start"), g(cost[0], "%.0f") if cost else "—", g(cost[1], "%.1f") if cost else "—",
            fl.get("held"), fl.get("checked"),
            ("%s at step %s; last valid t = %s units (err %s)" % (c.get("fail_clause"), c.get("failed_at"),
                                                                lv.get("c"), g(lv.get("err") if lv.get("err") is not None
                                                                               else c["errs"].get(cint(lv.get("c"))))))
             if not c["completed"]
            else ""))
    for c in sorted([c for c in ours if c["method"] == "ours-conv"], key=lambda c: c["M"]):
        L.append("| %g× conv | %s | %s/%s | %s | %s | %s | %s | %s | | | %s | | | %s/%s | %s |" % (
            c["M"], c["status"], c.get("steps_done"), c.get("steps_planned"), efmt(c["errs"].get(T), rc),
            json.dumps(c.get("clauses") or {}).replace("|", "/"), c.get("passes"), c.get("inner"), c.get("deferred"),
            c.get("f_start"), (c.get("f_law") or {}).get("held"), (c.get("f_law") or {}).get("checked"),
            c.get("fail_clause") or ""))
    return L


def start_columns(o, T, ladder):
    """Ruling 6 (Stage 1): per candidate cell r = e_cand / e_oracle at T, and
    p_start = ln[(e_cand - e_or)|_M2 / (e_cand - e_or)|_M1] / ln(M2/M1) with M2 = 2M where that rung exists (log2),
    else the next rung of the ladder (labelled)."""
    cells = [c for c in o if c["method"] == "ours" and c["completed"] and c.get("set", "pe_pfloor") == "pe_pfloor"]
    orc = {}
    for c in cells:
        if c["start"] == "oracle":
            orc[c["M"]] = c
    if not orc:
        return []
    L = ["| start | M | e_cand | e_oracle | r = e_cand/e_oracle | pair for p_start | p_start |",
         "|---|---|---|---|---|---|---|"]
    starts = sorted(set(c["start"] for c in cells) - {"oracle"})
    for s_ in starts:
        cand = {c["M"]: c for c in cells if c["start"] == s_}
        Ms = sorted(cand)
        for M in Ms:
            ec, eo = cand[M]["errs"].get(T), (orc.get(M) or {}).get("errs", {}).get(T)
            r = ec / eo if (ec is not None and eo) else None
            M2 = 2 * M if (2 * M in cand and 2 * M in orc) else next((m for m in Ms if m > M and m in orc), None)
            p, lab = None, "—"
            if M2 is not None and ec is not None and eo is not None:
                ec2, eo2 = cand[M2]["errs"].get(T), orc[M2]["errs"].get(T)
                d1, d2 = (ec - eo), ((ec2 - eo2) if (ec2 is not None and eo2 is not None) else None)
                if d2 is not None and d1 > 0 and d2 > 0:
                    p = math.log(d2 / d1) / math.log(M2 / M)
                lab = "%g→%g%s" % (M, M2, "" if M2 == 2 * M else " (not 2M: ln(ratio)/ln(M2/M1))")
            L.append("| %s | %g | %s | %s | %s | %s | %s |" % (s_, M, g(ec), g(eo), g(r, "%.4f"), lab, g(p, "%.2f")))
    return L


def recheck_43b(cells):
    """Spec 4.3(b), from the logs, no reruns: (1) e_est on the first four steps at dt vs the following four -- a jump
    by more than 10x between consecutive steps flags the uniform-spacing formula; (2) first step at dt vs the second --
    inner iterations per pass more than 2x higher, or |G_1|/|G0| more than 10x worse, flags the kept space."""
    out = []
    for c in sorted(cells, key=lambda c: (list(R.CASES31).index(c["case"]), c["recon"], c["M"], c["mode"])):
        st = [x for x in c.get("steps_min") or [] if x["tag"].startswith("step")]
        flags = []
        es = [x["e_est"] for x in st[:8]]
        for a, b, x in zip(es, es[1:], st[1:8]):
            if a and b and (b / a > 10 or a / b > 10):
                flags.append("e_est jump %.3g -> %.3g at %s" % (a, b, x["tag"]))
        if len(st) >= 2:
            s1, s2 = st[0], st[1]
            i1 = sum(s1["inner"] or []) / max(len(s1["inner"] or []), 1)
            i2 = sum(s2["inner"] or []) / max(len(s2["inner"] or []), 1)
            if i2 > 0 and i1 > 2 * i2:
                flags.append("inner/pass %.1f vs %.1f" % (i1, i2))
            g1, g2 = s1["G1_over_G0"], s2["G1_over_G0"]
            bad = [x["tag"] for x, v in ((s1, g1), (s2, g2)) if isnum(v) and not math.isfinite(v)]
            if bad:                                    # L016: a NaN ratio is a flag, never a silent pass
                flags.append("non-finite |G1|/|G0| at %s" % ", ".join(bad))
                nonfinite("4.3(b): %s |G1|/|G0| non-finite at %s" % (c["eid"], ", ".join(bad)))
            elif g1 and g2 and g1 > 10 * g2:  # lesson-ok: L016 finite here (non-finite branch above); 0/None = not recorded
                flags.append("|G1|/|G0| %.2e vs %.2e" % (g1, g2))
        out.append((c, flags, st[:2]))
    return out


def step_tables(cells):
    L = ["# E31 Stage 0 — per-step columns of every cell (spec §4.4 [2.2]; generated by code/e31_tables.py)", ""]
    for c in sorted(cells, key=lambda c: (list(R.CASES31).index(c["case"]), c["recon"], c["M"], c["mode"])):
        L += ["## %s %s — %g× %s (%s)" % (R.CASES31[c["case"]]["name"], RECON_NAME.get(c["recon"], c["recon"]), c["M"],
                                         c["mode"], c["status"]),
              "deferred passes: %s (ramp %s); acoustic CFL of the rung: %s" % (c.get("deferred"), c.get("deferred_ramp"),
                                                                         g(c.get("acfl"))), "",
              "| step | clause | passes | deferred | e_est | ‖G0‖ | inner (1st pass) | ‖G1‖/‖G0‖ | n_f |",
              "|---|---|---|---|---|---|---|---|---|"]
        for x in c.get("steps_min") or []:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (x["tag"], x["clause"], x["passes"], x["deferred"],
                                                                     g(x["e_est"]), g(x["G0"]), x["inner1"],
                                                                     g(x["G1_over_G0"]), x["n_f"]))
        L.append("")
    return L


def ceilings(case, o, cm):
    """Table A values per scheme (same rule as table_A): returns {scheme: dict}."""
    out = {}
    byM = {}
    for c in sorted([c for c in o if c["method"] == "ours"], key=lambda c: (c["M"], c["mode"] != "ext")):
        byM.setdefault(c["M"], c)
        if c["mode"] == "ext":
            byM[c["M"]] = c
    ok = [c for M, c in sorted(byM.items()) if c["completed"] and (c.get("steps_done") or 0) >= MIN_STEPS]
    top = ok[-1] if ok else None
    fail = next((c for M, c in sorted(byM.items()) if not c["completed"] and (top is None or M > top["M"])), None)
    lowfail = [c for M, c in sorted(byM.items()) if not c["completed"] and top is not None and M < top["M"]]
    out["ours"] = {"top": top, "fail": fail, "lowfail": lowfail}
    for meth in ("RK3", "split"):
        cs = sorted([c for c in cm if c["method"] == meth and (c["M"] or 0) >= 1.0], key=lambda c: c["M"])
        okc = [c for c in cs if c.get("completed")]
        t = okc[-1] if okc else None
        f = next((c for c in cs if c.get("failed") and (t is None or c["M"] > t["M"])), None)
        out[meth] = {"top": t, "fail": f, "n": len(cs)}
    out["split"]["own"] = [c for c in cm if c["method"] == "split own max"]
    return out


def summary_md(ours, comp):
    """Stage-0 summary tables for report/stage0.md (same data as stage0_tables.md, one row per case x arm)."""
    keys = sorted(set((c["case"], c["recon"]) for c in ours + comp if c.get("recon")),
                  key=lambda k: (list(R.CASES31).index(k[0]), k[1]))
    A = ["| case | arm | ours: ceiling M (Δt, steps) | ours: next rung failing (clause) | acoustic CFL at ceiling | "
         "ours: lower rungs failing | RK3 ceiling | split ceiling (own max) |", "|---|---|---|---|---|---|---|---|"]
    B = ["| case | arm | e_ref at T | ours production pair orders | ours converged-solve pair orders | split pair orders | "
         "RK3 h/2→h, h→2h |", "|---|---|---|---|---|---|---|"]
    C = ["| case | arm | ours error at T (best / at ceiling) | RK3 at h: error, f | split at lowest rung: error, f | "
         "ours f at the split's error, ratio | C2: ours error at RK3's f / at the split's f | C2: split error at our "
         "f (each of our cells: M → split e / ours e) | C3 one-step at the lowest common M: ours / split / RK3 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for case, recon in keys:
        h = R.CASES31[case]["h_spec"]
        o = [c for c in ours if c["case"] == case and c["recon"] == recon and c.get("start", "ramp") == "ramp"
             and c.get("set", "pe_pfloor") == "pe_pfloor" and not c.get("e36")]
        cm = [c for c in comp if c["case"] == case and c["recon"] == recon]
        T = window_T(case) if case != "HOT_64" else None
        rc = refcheck(cm, case, recon, T) if T else {"status": "per cell (hot bump)"}
        ce = ceilings(case, o, cm)
        t, f = ce["ours"]["top"], ce["ours"]["fail"]
        arm = RECON_NAME.get(recon, recon)
        rk3t = ce["RK3"]
        if rk3t["top"]:
            rk3s = "%g×" % rk3t["top"]["M"] + (" (%g× fails)" % rk3t["fail"]["M"] if rk3t["fail"] else " (lower bound)")
        else:
            rk3s = "none" if rk3t["n"] else "pending"
        spt = ce["split"]
        sps = ("%g×" % spt["top"]["M"]) if spt["top"] else ("none" if spt["n"] else "pending")
        if spt["own"]:
            sps += " (own max %s)" % ", ".join(("%.1f×" % c["M"]) + ("" if c.get("status") == "ok" else
                                                                  " %s" % str(c.get("status")).replace("_", " "))
                                               for c in spt["own"] if c.get("M"))
        A.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            case, arm, ("%g× (%s, %s)" % (t["M"], g(t["M"] * h), t.get("steps_done"))) if t else "none ≥ 5 steps",
            ("%g× (step %s: %s)" % (f["M"], f.get("failed_at") or "ramp", f.get("fail_clause"))) if f else
            ("lower bound" if t else "—"), g(t.get("acfl")) if t else "—",
            ", ".join("%g×" % c["M"] for c in ce["ours"]["lowfail"]) or "—", rk3s, sps))
        if not T:
            continue
        ladder = R.CASES31[case]["ladder"]
        pairs, lab = j1_pairs(ladder)

        def po(meth):
            cells = {}
            for c in (o if meth.startswith("ours") else cm):
                if c["method"] == meth and c.get("completed"):
                    cells.setdefault(c["M"], c)
            r = pair_orders(list(cells.values()), T, pairs)
            return "; ".join("%g→%g %s" % (a, b, g(pp, "%.2f")) for a, b, tc, e1, e2, pp in r) or "—"
        rk = {c["M"]: c for c in cm if c["method"] == "RK3"}
        rko = []
        for a, b, l2 in ((0.5, 1.0, "h/2→h"), (1.0, 2.0, "h→2h")):
            if a in rk and b in rk and rk[a]["errs"].get(T) and rk[b]["errs"].get(T):
                rko.append("%s %.2f" % (l2, math.log2(rk[b]["errs"][T] / rk[a]["errs"][T])))
        if rc.get("e_ref"):
            erf = g(rc["e_ref"]) + (" (h/8 bar; p %.2f)" % rc["p"] if rc.get("e_ref_kind") else " (p %.2f)" % rc["p"])
        else:
            erf = rc.get("status")
        B.append("| %s | %s | %s | %s | %s | %s | %s |" % (case, arm, erf, po("ours"), po("ours-conv"), po("split"),
                                                         "; ".join(rko) or "—"))
        oc = {}
        for c in sorted([c for c in o if c["method"] == "ours"], key=lambda c: c["mode"] == "ext"):
            oc[c["M"]] = c
        pts = []
        for M, c in sorted(oc.items()):
            if c["completed"] and (c.get("steps_done") or 0) >= MIN_STEPS and c["errs"].get(T) and \
                    (c.get("cost_at") or {}).get(T):
                pts.append({"M": M, "err": c["errs"][T], "f": c["cost_at"][T][0]})
        for p_ in pts:
            if isnum(p_["err"]) and not math.isfinite(p_["err"]):
                nonfinite("summary C: %s %s ours %g× err %r at T = %s" % (case, arm, p_["M"], p_["err"], T))
        best = min((p_ for p_ in pts if math.isfinite(p_["err"])), key=lambda p_: p_["err"],  # lesson-ok: L016 finite filter
                   default=None)
        r1 = rk.get(1.0)
        sp = sorted([c for c in cm if c["method"] == "split" and c.get("completed")], key=lambda c: c["M"])
        s0 = sp[0] if sp else None
        s0e, s0c = (at_T(s0, T) if s0 else (None, None))
        of = interp([(p["err"], p["f"]) for p in pts], s0e) if s0e else None
        one = {}
        for c in o:
            if c["method"] == "ours-one" and c.get("err_one") is not None and "conv" not in c["eid"]:
                one[("o", c["M"])] = c["err_one"]
        for c in cm:
            if c["method"] in ("one:spl", "one:rk3"):
                one[(c["method"], c["M"])] = c["err_one"]
        Ms = sorted(M for (k, M) in one if k == "o")
        m1 = next((M for M in Ms if ("one:spl", M) in one or ("one:rk3", M) in one), None)
        cc = t["errs"].get(T) if t else None
        spc = []
        for c in sp:
            e_, k_ = at_T(c, T)
            if e_ and k_ and k_[0]:
                spc.append((k_[0], e_))
        rkf = ((r1.get("cost_at") or {}).get(T) or [None])[0] if r1 else None
        e_at_rk = interp([(p["f"], p["err"]) for p in pts], rkf) if rkf else None
        e_at_sp = interp([(p["f"], p["err"]) for p in pts], s0c[0]) if (s0c and s0c[0]) else None
        c2b = []
        for p_ in pts:
            se_ = interp(spc, p_["f"])
            c2b.append("%g→%s" % (p_["M"], ("%.3g" % (se_ / p_["err"])) if se_ else "out"))
        C.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            case, arm, ("%s at %g× / %s at %g×" % (g(best["err"]), best["M"], g(cc), t["M"])) if (best and t)  # lesson-ok: L016 best is a dict or None
            else "—",
            ("%s, %s" % (g(r1["errs"].get(T)), g(((r1.get("cost_at") or {}).get(T) or [None])[0], "%.0f")))
            if r1 else "pending",
            ("%g×: %s, %s" % (s0["M"], g(s0e), g(s0c[0], "%.0f") if s0c else "—")) if s0 else "pending",
            ("%.0f, %.2f" % (of, of / s0c[0])) if (of and s0c and s0c[0]) else ("outside the curve" if s0 else "—"),
            "%s / %s" % (g(e_at_rk) if e_at_rk else "out", g(e_at_sp) if e_at_sp else "out"),
            "; ".join(c2b) or "—",
            ("%g×: %s / %s / %s" % (m1, g(one.get(("o", m1))), g(one.get(("one:spl", m1))),
                                    g(one.get(("one:rk3", m1))))) if m1 else "—"))
    return A, B, C


START_ORDER = ("ramp", "ts1", "ts2", "hermite", "herm2", "oracle")


def stage1_base_of(c):
    """'fd' (Table-1 FD products) or 'exact' (E36 base: +e36, not the +lin confound arm, not +mech); None = neither
    (a +lin / +mech / partial-switch cell: never in a Stage-1 table)."""
    if c.get("wres_arm"):
        return None
    # cheap-win arms (+e1f1 / +e1f03 / +fftpc, WINS lane) are not the ramp counterpart: none locked (verdict 29d), so
    # they never enter a Stage-1 table (2026-10-15 judge fix: a +e1f03 cell had been read as the 10x ramp row).
    wopts = (c.get("eid") or "").split("|")[-1].split("+")[1:]
    if any(o.startswith("e1f") or o == "fftpc" for o in wopts):
        return None
    if not c.get("e36"):
        return "fd"
    if c.get("lin36") or c.get("mech") or "+e36" not in (c.get("eid") or ""):
        return None
    return "exact"


def stage1_md(ours, comp, base="fd"):
    """Stage 1 (spec section 5; rulings 6, 16): per (case, reconstruction) and candidate start, production solve:
    Table A (ceiling), Table B (pair orders), C1 headline, and the section-5.3 columns per cell: start f, start wall,
    r = e_cand / e_oracle and p_start (ruling 6), error at the first checkpoint after the start, step-1 passes and
    clause, Hermite fallback fired with its clause.  The ramp rows ARE the Stage-0 cells (FD base) / the E36 batch
    cells (exact base).  base = 'fd' | 'exact' (E31 v2.4 5.0): ONE base per table, never mixed in a row (every cell of
    the table, ramp and oracle included, passes stage1_base_of(c) == base)."""
    assert base in ("fd", "exact"), base
    ours = [c for c in ours if stage1_base_of(c) == base]
    keys = sorted(set((c["case"], c["recon"]) for c in ours if c.get("recon") and c.get("start") != "ramp"),
                  key=lambda k: (list(R.CASES31).index(k[0]), k[1]))
    L = ["# E31 Stage 1 — the start, %s (generated by code/e31_tables.py from result entries only)" % (
         "FD-product base (Table 1)" if base == "fd" else
         "EXACT-PRODUCT base (E36 §1: +e36; trimmed Stage 1 of E31 v2.4 §5.0)"), "",
         "Candidates against Stage 0 (ramp) and the oracle (exact history from the reference states at t0 and t0 + Δt). "
         "r = e_cand / e_oracle and p_start = ln[(e_cand − e_oracle)|M2 / (e_cand − e_oracle)|M1] / ln(M2/M1) "
         "(log2 when M2 = 2M; otherwise the pair is printed). Production solve unless marked; the oracle's "
         "converged-solve cells are listed separately.", ""]
    for case, recon in keys:
        T = window_T(case) if case != "HOT_64" else None
        cm = [c for c in comp if c["case"] == case and c["recon"] == recon]
        rc = refcheck(cm, case, recon, T) if T else {"status": "hot bump: per-cell times"}
        allc = [c for c in ours if c["case"] == case and c["recon"] == recon and c["method"] in ("ours", "ours-conv")
                and c.get("set", "pe_pfloor") == "pe_pfloor" and not c.get("diagnostic_arm")]
        assert all(stage1_base_of(c) == base for c in allc), "Stage-1 table mixes bases"
        L += ["## %s — %s" % (R.CASES31[case]["name"], RECON_NAME.get(recon, recon)), "",
              "Reference check: %s" % "; ".join("%s %s" % (k, g(v) if isinstance(v, float) else v)
                                                for k, v in rc.items()), ""]

        def end_err(c):
            Tc = T if T else int(31 * c["M"])
            return c["errs"].get(Tc), Tc
        orc = {c["M"]: c for c in allc if c.get("start") == "oracle" and c["method"] == "ours" and c["completed"]}
        orcv = {c["M"]: c for c in allc if c.get("start") == "oracle" and c["method"] == "ours-conv" and c["completed"]}
        L += ["| start | M (mode) | status | steps | error at T | e_oracle (production / converged) | r | p_start (pair) | "
              "start f | start wall s | err at 1st checkpoint | step 1: passes, clause | fallback |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for st_ in START_ORDER:
            cells = sorted([c for c in allc if c.get("start", "ramp") == st_ and c["method"] == "ours"],
                           key=lambda c: (c["M"], c["mode"]))
            byM = {}
            for c in cells:
                if c["mode"] == "ext" or c["M"] not in byM:
                    byM[c["M"]] = c
            Ms = sorted(byM)
            for M in Ms:
                c = byM[M]
                e, Tc = end_err(c)
                eo = end_err(orc[M])[0] if M in orc else None
                eov = end_err(orcv[M])[0] if M in orcv else None
                r = (e / eo) if (e is not None and eo) else None
                M2 = 2 * M if (2 * M in byM and 2 * M in orc) else next((m for m in Ms if m > M and m in orc), None)
                pst, lab = None, "—"
                if st_ != "oracle" and M2 is not None and e is not None and eo is not None and \
                        (T or int(31 * M2) == Tc):
                    e2 = end_err(byM[M2])[0]
                    eo2 = end_err(orc[M2])[0]
                    if e2 is not None and eo2 is not None and e - eo > 0 and e2 - eo2 > 0:
                        pst = math.log((e2 - eo2) / (e - eo)) / math.log(M2 / M)
                    lab = "%g→%g%s" % (M, M2, "" if M2 == 2 * M else " (non-doubling)")
                si = c.get("start_info") or {}
                L.append("| %s | %g× (%s) | %s | %s/%s | %s | %s / %s | %s | %s (%s) | %s | %s | %s | %s, %s | %s |" % (
                    st_, M, c["mode"], c["status"], c.get("steps_done"), c.get("steps_planned"), efmt(e, rc), g(eo),
                    g(eov), g(r, "%.4f"), g(pst, "%.2f"), lab, si.get("f_start"), g(si.get("wall_start"), "%.2f"),
                    g(si.get("err_first_checkpoint")), si.get("step1_passes"), si.get("step1_clause"),
                    ("fired (%s)" % si.get("fallback_clause")) if si.get("fallback_fired") else
                    ("no" if st_ in ("hermite", "herm2") else "—")))
        L.append("")
        L += ["Table A per start (ceiling, ≥ 5 steps, next rung failing):", "",
              "| start | ceiling M (steps) | next rung failing (clause) | acoustic CFL at ceiling |", "|---|---|---|---|"]
        for st_ in START_ORDER:
            o = [c for c in allc if c.get("start", "ramp") == st_]
            if not o:
                continue
            ce = ceilings(case, o, cm)["ours"]
            t, f = ce["top"], ce["fail"]
            L.append("| %s | %s | %s | %s |" % (st_, ("%g× (%s)" % (t["M"], t.get("steps_done"))) if t else "none",
                                               ("%g× (step %s: %s)" % (f["M"], f.get("failed_at") or "start",
                                                                       f.get("fail_clause"))) if f else
                                               ("lower bound" if t else "—"), g(t.get("acfl")) if t else "—"))
        if T:
            pairs, lab = j1_pairs(R.CASES31[case]["ladder"])
            L += ["", "Table B per start (%s):" % lab, "", "| start | pair orders |", "|---|---|"]
            for st_ in START_ORDER:
                for meth in ("ours", "ours-conv"):
                    o = {}
                    for c in allc:
                        if c.get("start", "ramp") == st_ and c["method"] == meth and c["completed"]:
                            o.setdefault(c["M"], c)
                    if not o:
                        continue
                    r_ = pair_orders(list(o.values()), T, pairs)
                    L.append("| %s%s | %s |" % (st_, " (converged)" if meth == "ours-conv" else "",
                                               "; ".join("%g→%g %s" % (a, b, g(pp, "%.2f")) for a, b, tc, e1, e2, pp
                                                         in r_) or "—"))
        L.append("")
    return L


E36DIR = os.path.join(os.path.dirname(E31), "E36_exact_product_variant")


def e36_verdict(ours):
    """E36 v1.3 section 5.4 add-on verdict table, from result entries only, applied PROVISIONALLY (standing release
    of 13 Oct 14:06): an arm whose criterion is met reads 'drop (provisional)', otherwise 'held'; held arms stay held,
    nothing is deleted.  Criteria evaluated on the E36 production / converged cells (+e36, not +lin, not +mech)."""
    e = [c for c in ours if c.get("e36") and not c.get("mech") and c["method"] in ("ours", "ours-conv")
         and not c.get("wres_arm")]
    weno = [c for c in e if c["recon"] == "WENO5Z" and not c.get("lin36")]
    L = ["# E36 — add-on verdict table (spec §5.4; generated by code/e31_tables.py from result entries only)", "",
         "Applied provisionally (standing release, Sanaa 13 Oct 14:06): held arms stay held, nothing is deleted; "
         "Sanaa confirms on reading. Cells counted: %d E36 cells (%d on WENO5-Z)." % (len(e), len(weno)), "",
         "| add-on | motivating defect | criterion (§5.4) | measured | verdict |", "|---|---|---|---|---|"]
    L.append("| E33 T3b (item 3 off), T3c, E35 R6 / M1 (lagged slope), E33 T5 (item 5 on S, K); improvement-queue item 3 / "
             "item 5 runs | FD product and slope cost | not applicable under exact products | — | superseded by exact "
             "products (running FD-record cells finish; no new starts) |")
    orders = {}
    for case in ("TGVL_128", "TGVL_64", "TGVm_64"):
        cells = {c["M"]: c for c in e if c["case"] == case and c["method"] == "ours-conv" and c["completed"]}
        T = window_T(case)
        po = pair_orders(list(cells.values()), T, [(2, 5), (5, 10)])
        orders[case] = [pp for a, b, tc, e1, e2, pp in po]
    have = all(len(v) == 2 and all(x is not None for x in v) for v in orders.values())
    ok = have and all(x >= 3.5 for v in orders.values() for x in v)
    L.append("| E31 §4.6(a) ε arms, E35 M9 | FD slope error | converged pairs 2→5, 5→10 ≥ 3.5 on TGV 128³ / 64³ / P3 "
             "| %s | %s |" % ("; ".join("%s %s" % (k, ", ".join(g(x, "%.2f") for x in v) or "pending")
                                         for k, v in orders.items()),
                              "drop (provisional)" if ok else ("held" if have else "pending")))
    acc_steps = [x for c in weno for x in (c.get("steps_min") or []) if not x.get("failed")
                 and x.get("lim_flips_last") is not None]
    flips = sum(1 for x in acc_steps if (x.get("lim_flips_last") or 0) > 0)
    p2 = p2_short = 0
    for c in weno:
        for x in c.get("steps_min") or []:
            t = period2_tail([v for v in (x.get("G_norms") or []) if v])
            if t is None:
                p2_short += 1                         # too short to test: no verdict either way
            elif t:
                p2 += 1
    L.append("| E35 R9 (step halving on a cycle), R10 (small-δ limiter + exact products), the frozen-mask idea, E33 T1's "
             "limiter-cycle classification | the limiter cycle | no residual cycle on any WENO case: mask flips between "
             "iterates = 0 on accepted steps, no period-2 residual | accepted WENO steps with instruments: %d; with mask "
             "flips at the last iterate: %d; period-2 residual tails: %d (too short to test: %d) | %s |" % (
                 len(acc_steps), flips, p2, p2_short, "pending" if not acc_steps else
                 ("drop (provisional)" if flips == 0 and p2 == 0 else "held")))
    kc = [c for c in e if c["case"] in ("BLOBcm_64", "B2_64") and not c.get("lin36")]
    kfloor = sum(1 for c in kc for x in c.get("steps_min") or [] if str(x.get("clause") or "").startswith(("S0_floor",
                                                                                                         "FAIL_floor")))
    L.append("| the K-family guard c = 10⁻² | FD / switch floors on K | the K residual floors are gone | K cells: %d; floor "
             "clauses: %d | %s |" % (len(kc), kfloor, "pending" if not kc else
                                     ("floors gone: follow-on arm c = 10⁻³ (not in E36)" if kfloor == 0 else "held")))
    wh = {c["M"]: c for c in weno if c["case"] == "Q1a_128" and c["method"] == "ours"}
    w10, w20 = wh.get(10), wh.get(20)
    st = ("10×: %s, 20×: %s" % (w10["status"] if w10 else "pending", w20["status"] if w20 else "pending"))
    L.append("| linear weights on the weak heater | FD under WENO on H | the weak heater completes 10× and 20× under "
             "WENO5-Z | %s | %s |" % (st, "pending" if not (w10 and w20) else
                                      ("drop (provisional): WENO5-Z on the weak heater" if (w10["completed"] and
                                                                                             w20["completed"]) else
                                       "held")))
    L.append("| E33 T1's WENO weight-switch count | FD across switches | — | — | kept as an instrument |")
    L += ["", "Kept whatever E36 shows (§5.4): the predictor's positivity arms (E33 T4a/T4b, E35 R3), the chord rebuild "
          "question (E33 T3a, E35 R4), the stop-rule arms (E33 T2), stall2g, the heat block and E34, the acoustic work, "
          "Stages 1–2 (now on this base), Stage 4, the non-FD cost arms of E35."]
    return L


def e36_cost_at(c, T, eq=True):
    cc = (c.get("e36_cells_cum") or {}).get(T)
    if not cc:
        return None
    return (cc["f_eq"], cc["w_eq"]) if eq else (cc["f_true"], cc["w_true"])


def e36_tables(ours, comp):
    """E36 v1.3 section 4 / 7: per case and reconstruction arm, the exact-product variant against the FD-variant
    Stage 0 (same case; FD rows of the same reconstruction where they exist, else the Stage-0 reconstruction) and the
    comparators under the case's E36 reconstruction.  Four cost columns (true f, true tangents, true wall with
    t_tan / t_f; FD-equivalent f and wall); C1 / C2 in FD-equivalent terms (true beside); C3 same-dt end errors; the
    instrument table (E36 vs FD side by side); the +lin vs WENO5-Z vs FD differences on the slab and the weak heater.
    From result entries only."""
    e = [c for c in ours if c.get("e36") and c["method"] in ("ours", "ours-conv") and c.get("start", "ramp") == "ramp"
         and not c.get("wres_arm")]
    fd = [c for c in ours if not c.get("e36") and c["method"] in ("ours", "ours-conv")
          and c.get("start", "ramp") == "ramp" and c.get("set", "pe_pfloor") == "pe_pfloor"]
    L = ["# E36 — Tables A, B, C, instruments (generated by code/e31_tables.py from result entries only)", "",
         "Exact-product variant (+e36: chord by the exact tangent ×2 per vector, exact slope, items 3/5 off) against the "
         "FD-variant Stage 0. Cost columns: true f / true tangents / true wall (t_tan/t_f measured per cell); FD-"
         "equivalent f = the family's Table-1 law on the run's own n_p, n_K; FD-equivalent wall = W_true − n_tan·t_tan "
         "+ (f_eq − f_true)·t_f. Comparisons with the FD variant and the comparators use the FD-equivalent pair; the "
         "true pair is reported, not judged (§3, §5.3).", ""]
    keys = []
    for c in e:
        k = (c["case"], c["recon"], bool(c.get("lin36")), bool(c.get("mech")))
        if k not in keys:
            keys.append(k)
    keys.sort(key=lambda k: (list(R.CASES31).index(k[0]), k[1], k[2], k[3]))
    for case, recon, lin, mech in keys:
        T = window_T(case) if case != "HOT_64" else None
        o = [c for c in e if c["case"] == case and c["recon"] == recon and bool(c.get("lin36")) == lin
             and bool(c.get("mech")) == mech]
        cm = [c for c in comp if c["case"] == case and c["recon"] == recon]
        fdr = [c for c in fd if c["case"] == case and c["recon"] == recon] or \
              [c for c in fd if c["case"] == case and c["recon"] == "UPWIND5"]
        fdrec = fdr[0]["recon"] if fdr else None
        rc = refcheck(cm, case, recon, T) if T else {"status": "hot bump: per-cell times"}
        arm = "%s + exact products%s%s" % (RECON_NAME.get(recon, recon), " (confound arm +lin)" if lin else "",
                                           " (mechanism cell)" if mech else "")
        L += ["## %s — %s" % (R.CASES31[case]["name"], arm), "",
              "FD-variant rows compared: %s. Reference check (%s): %s" % (
                  RECON_NAME.get(fdrec, fdrec) if fdrec else "none", RECON_NAME.get(recon, recon),
                  "; ".join("%s %s" % (k, g(v) if isinstance(v, float) else v) for k, v in rc.items())), ""]
        L += ["| cell | status | steps (ramp) | error at T | clauses | n_p | n_K | deferred | acoustic CFL | true f | "
              "true tangents | true wall s | t_tan/t_f | FD-eq f | FD-eq wall s | f-law |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(o, key=lambda c: (c["method"], c["M"], c["mode"])):
            a = c.get("e36acc") or {}
            fl = c.get("f_law") or {}
            Tc = T if T else int(31 * c["M"])
            L.append("| %g× %s%s | %s | %s/%s (%s) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s/%s |" % (
                c["M"], c["mode"], " conv" if c["method"] == "ours-conv" else "", c["status"], c.get("steps_done"),
                c.get("steps_planned"), c.get("ramp_steps"), efmt(c["errs"].get(Tc), rc),
                json.dumps(c.get("clauses") or {}).replace("|", "/"), c.get("passes"), c.get("inner"),
                c.get("deferred"), g(c.get("acfl")), a.get("true_f"), a.get("true_tangents"),
                g(a.get("true_wall_s"), "%.1f"), g(a.get("t_tan_over_t_f"), "%.2f"), a.get("fd_equiv_f"),
                g(a.get("fd_equiv_wall_s"), "%.1f"), fl.get("held"), fl.get("checked")))
        L.append("")
        ce_e = ceilings(case, [c for c in o if c["method"] == "ours"], cm)
        ce_f = ceilings(case, [c for c in fdr if c["method"] == "ours"], cm) if fdr else None
        L += ["**Table A** — largest admissible Δt (≥ 5 steps, next rung failing):", "",
              "| scheme | ceiling M (steps) | next rung failing (clause) | acoustic CFL at ceiling |", "|---|---|---|---|"]
        for lab, ce in (("exact products", ce_e["ours"]), ("FD variant (Stage 0, %s)" % RECON_NAME.get(fdrec, "—"),
                                                           ce_f["ours"] if ce_f else None)):
            if not ce:
                L.append("| %s | — | — | — |" % lab)
                continue
            t, f = ce["top"], ce["fail"]
            L.append("| %s | %s | %s | %s |" % (lab, ("%g× (%s)" % (t["M"], t.get("steps_done"))) if t else "none",
                                               ("%g× (step %s: %s)" % (f["M"], f.get("failed_at") or "start",
                                                                       f.get("fail_clause"))) if f else
                                               ("lower bound" if t else "—"), g(t.get("acfl")) if t else "—"))
        for meth in ("RK3", "split"):
            t = ce_e[meth]["top"]
            L.append("| %s (%s) | %s | %s | %s |" % (meth, RECON_NAME.get(recon, recon), ("%g×" % t["M"]) if t else
                                                    ("none" if ce_e[meth]["n"] else "pending"),
                                                    ("%g×" % ce_e[meth]["fail"]["M"]) if ce_e[meth]["fail"] else
                                                    ("lower bound" if t else "—"), "—"))
        L.append("")
        if T:
            pairs, lab = j1_pairs(R.CASES31[case]["ladder"])
            L += ["**Table B** — pair orders (%s) at T:" % lab, "", "| variant | production | converged |", "|---|---|---|"]
            for name, src in (("exact products", o), ("FD variant", fdr)):
                row_ = []
                for meth in ("ours", "ours-conv"):
                    cells = {}
                    for c in src:
                        if c["method"] == meth and c["completed"]:
                            cells.setdefault(c["M"], c)
                    r_ = pair_orders(list(cells.values()), T, pairs)
                    row_.append("; ".join("%g→%g %s" % (a_, b_, g(pp, "%.2f")) for a_, b_, tc, e1, e2, pp in r_) or "—")
                L.append("| %s | %s | %s |" % (name, row_[0], row_[1]))
            L.append("")
            byM = {}
            for c in sorted([c for c in o if c["method"] == "ours"], key=lambda c: c["mode"] == "ext"):
                byM[c["M"]] = c
            pts_eq, pts_tr = [], []
            for M, c in sorted(byM.items()):
                if c["completed"] and (c.get("steps_done") or 0) >= MIN_STEPS and c["errs"].get(T):
                    ce_ = e36_cost_at(c, T, True)
                    ct_ = e36_cost_at(c, T, False)
                    if ce_ and ce_[0]:
                        pts_eq.append({"M": M, "err": c["errs"][T], "f": ce_[0], "w": ce_[1]})
                    if ct_ and ct_[0]:
                        pts_tr.append({"M": M, "err": c["errs"][T], "f": ct_[0], "w": ct_[1]})
            fdc = {}
            for c in sorted([c for c in fdr if c["method"] == "ours"], key=lambda c: c["mode"] == "ext"):
                fdc[c["M"]] = dict(c, label="FD %g×" % c["M"])
            fdcurve = curve(list(fdc.values()), T)
            comps = []
            for c in cm:
                if (c["method"] in ("RK3", "split") and (c["M"] or 0) >= 1.0) or c["method"] == "split own max":
                    comps.append(dict(c, label="%s %s×" % (c["method"], g(c["M"]))))
            ccurve = curve(comps, T)
            L += ["**Table C1 / C2** — at each comparator / FD-variant cell's error, the exact variant's FD-equivalent "
                  "f and wall (true f beside); at its f, the exact variant's error:", "",
                  "| comparator cell | its error | its f / wall | exact: FD-eq f / wall at that error (true f) | ratio "
                  "FD-eq f / wall | exact error at its f (FD-eq) |", "|---|---|---|---|---|---|"]
            for p_ in fdcurve + ccurve:
                fe = interp([(q["err"], q["f"]) for q in pts_eq], p_["err"])
                we = interp([(q["err"], q["w"]) for q in pts_eq if q["w"]], p_["err"])
                ft = interp([(q["err"], q["f"]) for q in pts_tr], p_["err"])
                ee = interp([(q["f"], q["err"]) for q in pts_eq], p_["f"])
                L.append("| %s | %s | %d / %s | %s | %s | %s |" % (
                    p_["label"], efmt(p_["err"], rc), p_["f"], g(p_["w"], "%.1f"),
                    ("%.0f / %s (%.0f)" % (fe, g(we, "%.1f"), ft or 0)) if fe else "outside the curve",
                    ("%.2f / %s" % (fe / p_["f"], g(we / p_["w"] if (we and p_["w"]) else None, "%.2f"))) if fe else "—",
                    efmt(ee, rc) if ee else "outside the curve"))
            L += ["", "**Table C3** — same Δt, end error at T:", "", "| M | exact | FD variant | split | RK3 |",
                  "|---|---|---|---|---|"]
            spl = {c["M"]: c for c in cm if c["method"] == "split"}
            rk1 = next((c for c in cm if c["method"] == "RK3" and c["M"] == 1.0), None)
            for M in sorted(set(byM) | set(fdc)):
                L.append("| %g | %s | %s | %s | %s |" % (
                    M, efmt(byM[M]["errs"].get(T), rc) if M in byM else "—",
                    efmt(fdc[M]["errs"].get(T), rc) if M in fdc else "—",
                    efmt(spl[M]["errs"].get(T), rc) if M in spl else "—",
                    efmt(rk1["errs"].get(T), rc) if (rk1 and M == 1) else ""))
            L.append("")
        # instrument table
        L += ["**Instruments** — per cell (exact variant; the FD side from the FD cells' records where they exist):", "",
              "| cell | iterates instrumented | mask flips (total) | accepted steps with flips at the last iterate | WENO "
              "weight moves > 0.1 (total) | non-finite events | passes | inner | deferred |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(o, key=lambda c: (c["method"], c["M"])):
            st = [x for x in c.get("steps_min") or []]
            nit = sum(len(x.get("lim_iter") or []) for x in st) or None
            L.append("| exact %g× %s%s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                c["M"], c["mode"], " conv" if c["method"] == "ours-conv" else "",
                sum(1 for x in st if x.get("lim_flips_total") is not None) or "—",
                sum(int(x.get("lim_flips_total") or 0) for x in st),
                sum(1 for x in st if not x.get("failed") and (x.get("lim_flips_last") or 0) > 0),
                sum(int(x.get("weno_moves_total") or 0) for x in st)
                if any(x.get("weno_moves_total") is not None for x in st) else "—",
                sum(int(x.get("nonfinite") or 0) for x in st), c.get("passes"), c.get("inner"), c.get("deferred")))
        for d in LIMCELLS:
            r_ = d.get("row") or {}
            eid = d.get("entry_id", "")
            if eid.split("|")[1:2] != [case] or recon_of(r_) != recon:
                continue
            ss_ = r_.get("steps") or []
            fl_ = sum(int(it.get("lim_new", 0)) + int(it.get("lim_released", 0)) for x in ss_
                      for it in (x.get("limiter_per_iterate") or []))
            L.append("| FD %s (+lim record) | %d | %d | — | — | — | %s | %s | — |" % (
                eid.split("|")[2], sum(len(x.get("limiter_per_iterate") or []) for x in ss_), fl_,
                sum(int(x.get("passes") or 0) for x in ss_),
                sum(sum(int(v or 0) for v in (x.get("inner_its_per_pass") or [])) for x in ss_)))
        for c in sorted([c for c in fdr if c["method"] == "ours"], key=lambda c: c["M"]):
            L.append("| FD %g× %s | — | — | — | — | %s | %s | %s | %s |" % (
                c["M"], c["mode"], sum(1 for x in c.get("steps_min") or [] if str(x.get("clause") or "").startswith(
                    "nonfinite")), c.get("passes"), c.get("inner"), c.get("deferred")))
        L.append("")
    # slab / weak heater: reconstruction vs product effect
    L += ["## Slab and weak heater — reconstruction effect and product effect (§2.1 [1.3])", "",
          "Product effect = linear + exact against the FD variant (linear); reconstruction effect = WENO5-Z + exact "
          "against linear + exact. Errors at T against each arm's own reference (efmt); f in FD-equivalent terms.", "",
          "| case | M | FD (linear): error, f | linear + exact: error, FD-eq f | WENO5-Z + exact: error, FD-eq f | "
          "product effect (err ratio, f ratio) | reconstruction effect (err ratio, f ratio) |",
          "|---|---|---|---|---|---|---|"]
    for case in ("SLABprm_64", "Q1a_128"):
        T = window_T(case)
        F_ = {c["M"]: c for c in fd if c["case"] == case and c["recon"] == "UPWIND5" and c["method"] == "ours"}
        Lx = {c["M"]: c for c in e if c["case"] == case and c.get("lin36") and c["method"] == "ours"}
        W_ = {c["M"]: c for c in e if c["case"] == case and c["recon"] == "WENO5Z" and c["method"] == "ours"}
        for M in sorted(set(F_) | set(Lx) | set(W_)):
            def ev(c, eq):
                if not c:
                    return None, None
                er = c["errs"].get(T) if c["completed"] else None
                if eq:
                    k = e36_cost_at(c, T, True)
                else:
                    k = (c.get("cost_at") or {}).get(T)
                return er, (k[0] if k else None)
            fe, ff = ev(F_.get(M), False)
            le, lf = ev(Lx.get(M), True)
            we, wf = ev(W_.get(M), True)

            def rat(a, b):
                return ("%.3g" % (a / b)) if (a and b) else "—"
            L.append("| %s | %g | %s, %s | %s, %s | %s, %s | %s, %s | %s, %s |" % (
                case, M, g(fe) if fe else (F_[M]["status"] if M in F_ else "—"), g(ff, "%.0f"),
                g(le) if le else (Lx[M]["status"] if M in Lx else "—"), g(lf, "%.0f"),
                g(we) if we else (W_[M]["status"] if M in W_ else "—"), g(wf, "%.0f"),
                rat(le, fe), rat(lf, ff), rat(we, le), rat(wf, lf)))
    L.append("")
    return L


def wres_tables(ours):
    """WRES (rulings R-a / R-b): per (case, rung, mode) the exact base cell (+weno5z+e36[+mech]) and every Newton-on-
    WENO arm of the same rung side by side: status, steps done / planned, failure step and clause, error at T (with
    the base's), FD-equivalent f and wall at the end of the run (the wall reported per ruling R-a), and the
    residual-consistency cost ||G_live|| / ||G0|| (+fwr) or the f change at u0 (+sweno).  From result entries only."""
    e = [c for c in ours if c.get("e36") and c["method"] == "ours" and c.get("recon") == "WENO5Z"
         and c.get("start", "ramp") == "ramp"]
    groups = {}
    for c in e:
        p4 = c["eid"].split("|")
        base_eid = "|".join(p4[:3] + ["+".join(o for o in p4[3].split("+") if o not in WRES_ARMS
                                               and R.sweno_k(o) is None)])
        groups.setdefault(base_eid, []).append(c)
    keys = sorted((k for k, v in groups.items() if any(x.get("wres_arm") for x in v)),
                  key=lambda k: (list(R.CASES31).index(k.split("|")[1]), float(k.split("|")[2][1:].replace("p", "."))))
    L = ["# E36 / E31 WRES — WENO residual trials (generated by code/e31_tables.py from result entries only)", "",
         "Exact base +weno5z+e36 (ruling R-a: wall reported as FD-equivalent). Arms, one change each against the base "
         "cell of the same rung: +fw / +fwh (E36 1b: weights / + HLLC speeds frozen in the Newton tangent only), "
         "+fwr_p / +fwr_n (weights frozen in the residual, slope and chord within a step, from u^P / u_n), +fwr_fix "
         "(+fwr_p and one live-weight correction pass), +sweno<k> (smoothed weights, delta_w = 10^-k, residual and "
         "tangent). G_live/G0 = the live-weight residual at the accepted state over the step's G0 (diagnostic, not "
         "charged): max / median / last accepted step.", ""]
    if not keys:
        return L + ["(no WRES cells recorded yet)"]
    L += ["| base cell | arm | status | steps (done / planned) | failed at, clause | err at T (base) | FD-eq f | "
          "FD-eq wall s | G_live/G0 max / median / last | weights live vs frozen max | fix: G_live/G0 after | "
          "sweno: f change at u0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        cs = sorted(groups[k], key=lambda c: (c.get("wres_arm") is not None, str(c.get("wres_arm"))))
        case = k.split("|")[1]
        T = window_T(case)
        base = next((c for c in cs if not c.get("wres_arm")), None)
        eb = base["errs"].get(T) if base else None
        for c in cs:
            acc = c.get("e36acc") or {}
            w = c.get("wres") or {}
            et = c["errs"].get(T)
            fa = ("%s, %s" % (c.get("failed_at"), c.get("fail_clause"))) if (c.get("failed_at") or
                                                                           c.get("fail_clause")) else "—"
            L.append("| %s | %s | %s | %s / %s | %s | %s (%s) | %s | %s | %s / %s / %s | %s | %s | %s |" % (
                k.replace("|", " "), c.get("wres_arm") or "base", c["status"], c.get("steps_done"),
                c.get("steps_planned"), fa, g(et), g(eb), acc.get("fd_equiv_f"), g(acc.get("fd_equiv_wall_s")),
                g(w.get("G_live_over_G0_max")), g(w.get("G_live_over_G0_median")),
                g(w.get("G_live_over_G0_last_accepted")), g(w.get("w_live_vs_frozen_max")),
                g(w.get("fix_G_live_end_over_G0_max")), g(w.get("sweno_f_u0_rel_change"))))
    return L


def main():
    ours, comp, refused = collect()
    L = ["# E31 Stage 0 — Tables A, B, C (generated by code/e31_tables.py from result entries only)", "",
         "Every table is per (case, reconstruction); no comparison crosses reconstructions. Errors carry the case's "
         "e_ref (RL = below 10 e_ref, reference-limited). Interpolation only (log-log between adjacent completed "
         "cells); cells with fewer than 5 steps at Δt are excluded from curves. Deviations from Table 1 and declared "
         "interpretations: see report/stage0.md.", ""]
    if CONTRA:
        L += ["**CONTRADICTIONS (STOP):**", ""] + ["- " + x for x in CONTRA] + [""]
    keys = sorted(set((c["case"], c["recon"]) for c in ours + comp if c.get("recon")),
                  key=lambda k: (list(R.CASES31).index(k[0]), k[1]))
    for case, recon in keys:
        o = [c for c in ours if c["case"] == case and c["recon"] == recon]
        cm = [c for c in comp if c["case"] == case and c["recon"] == recon]
        assert all(c["recon"] == recon for c in o + cm)
        T = window_T(case)
        if case == "HOT_64":
            T = None
        rc = refcheck(cm, case, recon, T) if T else {"status": "hot bump: per-cell times"}
        L += ["## %s — %s" % (R.CASES31[case]["name"], RECON_NAME.get(recon, recon)), "",
              "Window T = %s units (spec §1). Reference check: %s" % (
                  T, "; ".join("%s %s" % (k, g(v) if isinstance(v, float) else v) for k, v in rc.items())), ""]
        if T is None:
            L += ["Hot bump: errors at each cell's own end (31 M Δt_cond); pair orders at the largest common time.", ""]
            Tc = None
        else:
            Tc = T
        L += ["### Ladder (ours)", ""] + ladder_table(case, recon, o, rc, Tc if Tc else -1) + [""]
        sc = start_columns(o, Tc, R.CASES31[case]["ladder"]) if Tc else []
        if sc:
            L += ["### Start vs oracle (ruling 6)", ""] + sc + [""]
        o = [c for c in o if c.get("start", "ramp") == "ramp" and c.get("set", "pe_pfloor") == "pe_pfloor"
             and not c.get("e36")]
        #                                                  Tables A-C of Stage 0: ramp start, pe_pfloor only
        L += ["### Table A — largest admissible Δt", ""] + table_A(case, recon, o, cm) + [""]
        L += ["### Table B — order", ""] + table_B(case, recon, o, cm, rc, Tc if Tc else -1) + [""]
        if Tc:
            L += ["### Table C — cost and error", ""] + table_C(case, recon, o, cm, rc, Tc) + [""]
        else:
            L += ["### Table C — equal time per cell (hot bump)", ""] + hot_table(case, recon, o, cm) + [""]
    prod = [c for c in ours if c["method"] in ("ours", "ours-conv") and c.get("steps_min") is not None
            and c.get("start", "ramp") == "ramp" and c.get("set", "pe_pfloor") == "pe_pfloor" and not c.get("e36")]
    rc43 = recheck_43b(prod)
    L += ["## §4.3(b) ramp-cell re-check (from the logs)", "",
          "| cell | first two Δt steps: inner per pass; ‖G1‖/‖G0‖ | flags |", "|---|---|---|"]
    for c, flags, s2 in rc43:
        L.append("| %s | %s | %s |" % (c["eid"].replace("|", " "),
                                               "; ".join("%s: %s, %s" % (x["tag"], x["inner"], g(x["G1_over_G0"]))
                                                         for x in s2) or "—", "; ".join(flags) or "none"))
    L.append("")
    if NONFINITE:
        L += ["## NON-FINITE METRICS (L016 -- STOP: listed, never ranked)", ""] + ["- " + x for x in NONFINITE] + [""]
    open(os.path.join(E31, "report", "stage0_steps.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(step_tables(prod)) + "\n")
    if refused:
        L += ["## Refused cells (reconstruction unreadable or entry unreadable)", ""] + [
            "- %s %s" % (c.get("src"), c.get("why", "no reconstruction recorded")) for c in refused] + [""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    open(os.path.join(E31, "report", "stage1_tables.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(stage1_md(ours, comp, "fd")) + "\n")
    open(os.path.join(E31, "report", "stage1_tables_exact.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(stage1_md(ours, comp, "exact")) + "\n")
    os.makedirs(os.path.join(E36DIR, "report"), exist_ok=True)
    open(os.path.join(E36DIR, "report", "tables_e36.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(e36_tables(ours, comp)) + "\n")
    open(os.path.join(E36DIR, "report", "verdict_table.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(e36_verdict(ours)) + "\n")
    open(os.path.join(E36DIR, "report", "tables_wres.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(wres_tables(ours)) + "\n")
    A, B, C = summary_md(ours, comp)
    open(os.path.join(E31, "report", "stage0_summary_tables.md"), "w", encoding="utf-8", newline="\n").write(
        "\n".join(["## Table A — largest admissible Δt (summary)", ""] + A + ["", "## Table B — order (summary)", ""]
                  + B + ["", "## Table C — cost and error (summary)", ""] + C) + "\n")
    dj = {"ours": ours, "comparators": comp, "refused": refused, "contradictions": CONTRA}
    if NONFINITE:
        dj["nonfinite_L016"] = NONFINITE
    json.dump(dj, open(OUTJ, "w"), indent=0, default=str)
    print("written", OUT, "cells: ours %d, comparators %d, refused %d, contradictions %d" % (
        len(ours), len(comp), len(refused), len(CONTRA)))


if __name__ == "__main__":
    main()
