"""E2 assembler: results/entries/*.json (+ e2_plan) -> results.csv, results.json, eigs.json, checks.json, env.json.

Pure python + numpy.  NO jax: safe on the ORCD login node; at the end also run via run_py_cpu.slurm.
Read-only on the entry files (never overwritten); every output file is rebuilt from scratch.

    python e2_assemble.py [--results results] [--grid-override N]

--grid-override N (dev stores only): the plan is regridded like e2_worker.py --grid-override, so dev entries
recorded on another grid line up with the plan.  Recorded entries that are not in the (regridded) plan are
appended after the planned rows and flagged "unplanned" in results.json.

Derived columns (filled here, never by the modules; definitions also in results.json["assembly"]["definitions"]):
  ratio_to_f
    M1, M2 : mean_ms / mean_ms of the M1 "f" row of set C, same state, same grid, limiter setting = the row's
             setting for C/E/A, the lane setting for G/V (G/V are measured only with the lane setting).
             For H states the reference f(C) INCLUDES the heater (decision 5 reference t_f).
    M5, M6 : mean_ms (wall per GMRES iteration, ms) / t_f(C, lane limiters, same state), where t_f is the M1 "f"
             row at the row's grid if one exists, else at 128^3 (TIMING_GRID; the only M1 grid of the plan,
             so every production M5/M6 row at 64^3 AND 128^3 uses the 128^3 t_f).
    M7     : mean_ms (total Newton wall, ms) / the same t_f.
    M8     : mean_ms / t_f(C, lane limiters) of H1 at 128^3 (the M8 state vector; grid rule as M5).
    M3, M4, M9: None.
  z_L (M5, M6, M7 rows): h_mult * h_RK3 * |lambda_max(J_G)|, |lambda_max(J_G)| = count_detail["abs"] of the M4
    "power_JG" row of the same state and grid, h_RK3 from states/<state>_<N>/output/state.json (None when the
    power_JG row is missing or not ok).  M4 rows keep the z_L the module wrote.
"""
import argparse
import csv
import glob
import io
import json
import os
import sys
from collections import OrderedDict
from datetime import datetime, timezone

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=None, help="results store (default: $E2_RESULTS_DIR or results)")
ap.add_argument("--grid-override", type=int, default=None)
if __name__ == "__main__":
    A = ap.parse_args()
    if A.results:
        os.environ["E2_RESULTS_DIR"] = A.results
else:
    A = ap.parse_args([])

from e2_paths import RESULTS_DIR, ENTRIES_DIR, STATES, STATE_ORDER, GRIDS, TIMING_GRID, state_files  # noqa: E402
from e2_plan import build_plan  # noqa: E402
import e2_results as RS  # noqa: E402

DEFINITIONS = {
    "ratio_to_f_M1_M2": "mean_ms / mean_ms(M1 'f', set C, same state+grid, limiters = row's for C/E/A, lane for G/V)",
    "ratio_to_f_M5_M6": "wall per GMRES iteration (ms) / t_f(C, lane limiters, same state; row grid if an M1 row "
                        "exists there, else 128^3)",
    "ratio_to_f_M7": "total Newton wall (ms) / t_f(C, lane limiters, same state; grid rule as M5)",
    "ratio_to_f_M8": "mean_ms / t_f(C, lane limiters) of H1 (128^3; grid rule as M5)",
    "z_L_M5_M6_M7": "h_mult * h_RK3 * |lambda_max(J_G)| (M4 power_JG, same state and grid)",
}


def _regrid(e, n):
    e = dict(e)
    if e["grid"] != "-" and e["measurement"] != "M9":     # M9 grids are the archived runs' own grids
        e["grid"] = n
    e["entry_id"] = "|".join(str(e[k]) for k in ("measurement", "state", "grid", "term_set", "limiters", "variant",
                                                  "h_mult"))
    return e


def load_entries():
    recs = {}
    for p in sorted(glob.glob(os.path.join(ENTRIES_DIR, "*.json"))):
        try:
            with open(p) as fh:
                r = json.load(fh)
            recs[r["row"]["entry_id"]] = r
        except Exception as exc:
            recs["__unreadable__" + os.path.basename(p)] = {"unreadable": str(exc), "file": p}
    return recs


def _state_meta(state, grid):
    try:
        with open(state_files(state, grid)["meta"]) as fh:
            return json.load(fh)
    except Exception:
        return None


def _num(x):
    try:
        return None if x is None else float(x)
    except Exception:
        return None


def _find_key(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def _find_all(o, key, path=""):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                out.append((path + "." + k, v))
            out += _find_all(v, key, path + "." + k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out += _find_all(v, key, "%s[%d]" % (path, i))
    return out


def assemble(grid_override=None):
    plan = build_plan()
    planned = [e for g in plan for e in g["entries"]]
    if grid_override is not None:
        uniq = OrderedDict()                                  # 64 and 128 groups collapse onto one grid
        for e in planned:
            e = _regrid(e, grid_override)
            uniq.setdefault(e["entry_id"], e)
        planned = list(uniq.values())
    recs = load_entries()
    rows_by_id = {k: r["row"] for k, r in recs.items() if "row" in r}

    def row_of(measurement, state, grid, ts, lim, variant, h="-"):
        eid = "|".join(str(x) for x in (measurement, state, grid, ts, lim, variant, h))
        return rows_by_id.get(eid)

    lane_lim = {s: STATES[s]["limiters"] for s in STATES}

    def tf_ref(state, grid, lim):
        r = row_of("M1", state, grid, "C", lim, "f")
        if r and r.get("status") == "ok" and r.get("mean_ms"):
            return float(r["mean_ms"]), r["entry_id"]
        return None, None

    def tf_lane(state, grid):
        g = grid if row_of("M1", state, grid, "C", lane_lim.get(state), "f") else TIMING_GRID
        return tf_ref(state, g, lane_lim.get(state))

    def lam_JG(state, grid):
        r = row_of("M4", state, grid, "G", lane_lim.get(state), "power_JG")
        if not r or r.get("status") != "ok":
            return None, None
        cd = r.get("count_detail") or {}
        if isinstance(cd, str):
            cd = json.loads(cd)
        v = _num(cd.get("abs"))
        return v, r["entry_id"]

    hrk3 = {}
    smeta = {}
    for s in STATE_ORDER:
        for n in GRIDS + ((grid_override,) if grid_override and grid_override not in GRIDS else ()):
            m = _state_meta(s, n)
            smeta["%s_%d" % (s, n)] = m
            if m is not None and m.get("h_RK3") is not None:
                hrk3[(s, n)] = float(m["h_RK3"])

    derived = {}
    for eid, r in rows_by_id.items():
        m, s, n = r["measurement"], r["state"], r["grid"]
        d = {}
        if r.get("mean_ms") is not None and m in ("M1", "M2"):
            lim = r["limiters"] if r["term_set"] in ("C", "E", "A") else lane_lim.get(s)
            ref, rid = tf_ref(s, n, lim)
            if ref:
                d = {"ratio_to_f": float(r["mean_ms"]) / ref, "ratio_ref": rid}
        elif r.get("mean_ms") is not None and m in ("M5", "M6", "M7", "M8"):
            ss = "H1" if m == "M8" else s
            ref, rid = tf_lane(ss, n if n != "-" else TIMING_GRID)
            if ref:
                d = {"ratio_to_f": float(r["mean_ms"]) / ref, "ratio_ref": rid}
        if m in ("M5", "M6", "M7"):
            lam, lid = lam_JG(s, n)
            h = hrk3.get((s, n))
            try:
                hm = float(r["h_mult"])
            except Exception:
                hm = None
            if lam is not None and h is not None and hm is not None:
                d.update({"z_L": hm * h * lam, "z_L_ref": lid, "z_L_h_RK3": h})
        if d:
            derived[eid] = d

    # ---- results.csv (rebuilt; plan order; pending for unrecorded) + unplanned records ----
    out_rows, seen = [], set()
    for e in planned:
        eid = e["entry_id"]
        seen.add(eid)
        if eid in rows_by_id:
            row = dict(rows_by_id[eid])
            row.update({k: v for k, v in derived.get(eid, {}).items() if k in ("ratio_to_f", "z_L")})
        else:
            row = {c: None for c in RS.CSV_COLUMNS}
            for k in ("state", "grid", "term_set", "limiters", "measurement", "variant", "h_mult", "entry_id"):
                row[k] = e[k]
            row["status"] = "pending"
        out_rows.append(row)
    unplanned = [eid for eid in rows_by_id if eid not in seen]
    for eid in sorted(unplanned):
        row = dict(rows_by_id[eid])
        row.update({k: v for k, v in derived.get(eid, {}).items() if k in ("ratio_to_f", "z_L")})
        out_rows.append(row)
    buf = io.StringIO()
    buf.write(",".join(RS.CSV_COLUMNS) + "\n")
    for row in out_rows:
        buf.write(RS.csv_line(row))
    _write(os.path.join(RESULTS_DIR, "results.csv"), buf.getvalue())

    # ---- results.json ----
    finished = sorted(r["row"]["finished_utc"] for r in recs.values() if "row" in r and r["row"].get("finished_utc"))
    status_counts = {}
    for row in out_rows:
        st = row.get("status") or "pending"
        key = st.split(":")[0] if st.startswith("error") else st
        status_counts[key] = status_counts.get(key, 0) + 1
    RJ = OrderedDict()
    RJ["assembly"] = {"assembled_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "results_dir": RESULTS_DIR, "grid_override": grid_override, "n_planned": len(planned),
                      "n_recorded": len(rows_by_id), "n_planned_recorded": len(planned) - sum(
                          1 for r in out_rows[:len(planned)] if r.get("status") == "pending"),
                      "unplanned_recorded": sorted(unplanned), "status_counts": status_counts,
                      "unreadable": [v for k, v in recs.items() if k.startswith("__unreadable__")],
                      "definitions": DEFINITIONS, "first_finished_utc": finished[0] if finished else None,
                      "last_finished_utc": finished[-1] if finished else None}
    RJ["entries"] = []
    for row in out_rows:
        eid = row["entry_id"]
        rec = recs.get(eid)
        RJ["entries"].append({"entry_id": eid, "row": row, "derived": derived.get(eid),
                              "planned": eid in seen,
                              "entry": rec.get("entry") if rec else None,
                              "extra": rec.get("extra") if rec else None})
    RJ["plan"] = [{"gid": g["gid"], "measurement": g["measurement"], "device": g["device"], "params": g["params"],
                   "entries": [e["entry_id"] for e in g["entries"]]} for g in plan]
    _write_json(os.path.join(RESULTS_DIR, "results.json"), RJ)

    # ---- eigs.json ----
    EJ = OrderedDict()
    for s in STATE_ORDER:
        for n in sorted(set(GRIDS) | ({grid_override} if grid_override else set())):
            sid = "%s_%d" % (s, n)
            m4 = [recs[eid] for eid, r in rows_by_id.items() if r["measurement"] == "M4" and r["state"] == s
                  and r["grid"] == n]
            meta = smeta.get(sid)
            q = (meta or {}).get("quantities") or {}
            if not m4 and meta is None:
                continue
            ld, la = _num(_find_key(q, "lambda_diff")), _num(_find_key(q, "lambda_ac"))
            e = {"state": s, "grid": n, "t": (meta or {}).get("t"), "h_RK3": (meta or {}).get("h_RK3"),
                 "formula": {"lambda_diff": ld, "lambda_ac": la, "ratio": _num(q.get("ratio")), "dx": q.get("dx"),
                             "max_alpha_cv": q.get("max_alpha_cv"), "max_vmag_plus_c": q.get("max_vmag_plus_c"),
                             "max_mach": q.get("max_mach"),
                             "definition": "lambda_diff = 12 max[kappa/(rho c_v)]/dx^2, lambda_ac = 3 max(|v|+c)/dx "
                                           "(states/<id>/output/state.json quantities)"},
                 "entries": {r["row"]["variant"] + ("" if r["row"]["h_mult"] == "-" else "_h%s" % r["row"]["h_mult"]):
                             {"row": r["row"], "extra": r["extra"]} for r in m4}}
            ratios = {}
            pj = e["entries"].get("power_JG")
            if pj and pj["row"].get("status") == "ok":
                a = _num((pj["row"].get("count_detail") or {}).get("abs"))
                ratios["absJG_over_lambda_diff"] = a / ld if (a and ld) else None
                ratios["absJG_over_lambda_ac"] = a / la if (a and la) else None
            for tag, key in (("JE", "arnoldi_JE_60"), ("JC", "arnoldi_JC_60")):
                ar = e["entries"].get(key)
                if ar and isinstance((ar["row"].get("count_detail") or {}), dict):
                    cd = ar["row"]["count_detail"]
                    rv = cd.get("ritz_top10") or cd.get("top10") or next(
                        (v for v in cd.values() if isinstance(v, list) and v and isinstance(v[0], list)), None)
                    if rv:
                        amax = max((x[0] ** 2 + x[1] ** 2) ** 0.5 for x in rv)
                        ratios["max_abs_ritz_%s_over_lambda_ac" % tag] = amax / la if la else None
                        ratios["max_abs_ritz_%s_over_lambda_diff" % tag] = amax / ld if ld else None
                        ratios["max_abs_im_ritz_%s_over_lambda_ac" % tag] = (max(abs(x[1]) for x in rv) / la
                                                                             if la else None)
            e["measured_over_formula"] = ratios
            e["z_tables"] = {k: v["row"].get("count_detail") for k, v in e["entries"].items()
                             if k.split("_h")[0] in ("zL", "zN", "zC")}
            EJ[sid] = e
    _write_json(os.path.join(RESULTS_DIR, "eigs.json"), EJ)

    # ---- checks.json ----
    CJ = OrderedDict()
    CJ["M3"] = [{"entry_id": eid, "row": recs[eid]["row"], "extra": recs[eid]["extra"]}
                for eid, r in rows_by_id.items() if r["measurement"] == "M3"]
    CJ["M5_jax_scipy_validation"] = [{"entry_id": eid, "row": recs[eid]["row"], "extra": recs[eid]["extra"]}
                                     for eid, r in rows_by_id.items() if "validate" in str(r.get("variant"))]
    CJ["M1_f_ref_continuity"] = [{"entry_id": eid,
                                  "rel_l2": (recs[eid]["extra"] or {}).get("f_ref_rel_l2_vs_builder_f_C_lane"),
                                  "status": r["status"]}
                                 for eid, r in rows_by_id.items() if r["measurement"] == "M1"
                                 and "f_ref_rel_l2_vs_builder_f_C_lane" in (recs[eid]["extra"] or {})]
    CJ["states"] = OrderedDict()
    for sid, m in smeta.items():
        if m is None:
            continue
        CJ["states"][sid] = {"verified": m.get("verified"), "verified_note": m.get("verified_note"),
                             "failures": m.get("failures"), "checks": m.get("checks"),
                             "h_RK3_sources": m.get("h_RK3_sources"), "limiters": m.get("limiters"),
                             "u_sha256": m.get("u_sha256")}
    _write_json(os.path.join(RESULTS_DIR, "checks.json"), CJ)

    # ---- env.json ----
    envs = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "env_records", "*.json"))):
        try:
            with open(p) as fh:
                envs[os.path.basename(p)[:-5]] = json.load(fh)
        except Exception:
            pass
    keys = ("jax", "jaxlib", "jaxfluids", "jaxfluids_commit", "python_short", "device_kind", "nvidia_smi",
            "x64_enabled", "numpy", "jax_cuda_plugin")
    union = {}
    for k in keys:
        vals = sorted({json.dumps(v.get(k), sort_keys=True) for v in envs.values()})
        union[k] = [json.loads(x) for x in vals]
    EV = OrderedDict()
    EV["summary"] = {k: (v[0] if len(v) == 1 else v) for k, v in union.items()}
    EV["distinct_values_per_key"] = {k: len(v) for k, v in union.items()}
    EV["hostnames"] = sorted({v.get("hostname") for v in envs.values() if v.get("hostname")})
    EV["python_full"] = sorted({v.get("python") for v in envs.values() if v.get("python")})
    EV["start_utc"] = finished[0] if finished else None
    EV["end_utc"] = finished[-1] if finished else None
    EV["start_end_definition"] = "first / last finished_utc over all recorded entries"
    EV["n_env_records"] = len(envs)
    EV["records"] = envs
    _write_json(os.path.join(RESULTS_DIR, "env.json"), EV)
    return {"n_planned": len(planned), "n_recorded": len(rows_by_id), "status_counts": status_counts,
            "unplanned": len(unplanned)}


def _write(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, p)


def _write_json(p, obj):
    _write(p, json.dumps(obj, indent=1, default=str, allow_nan=True) + "\n")


if __name__ == "__main__":
    r = assemble(A.grid_override)
    print("== e2_assemble: %s -> %s" % (json.dumps(r), RESULTS_DIR), flush=True)
