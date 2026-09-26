"""E2 M9: explicit TVD-RK3 baseline per candidate lane from the ARCHIVED P2 runs (no new runs).

Pure python + numpy + csv.  Must NOT import jax (CPU group, login-safe logic; runs in a Slurm CPU job).
Read-only: every file is opened for reading inside experiments/P2_point_explosion/cases/<case>/runs/<run>/.

One entry per (lane, run) of e2_plan.M9_LANES (variant "rk3_baseline:<case>/<run>").  Three table families
exist in the archive (identified by the files present, never by lane name):
  F1  tables/steps.csv (+ wall_steps.csv, timing.json, diagnostics.csv, summary.json, setup/run_meta.json,
      setup/chain_state.json when restart-chained): Q10, Q1, C3_mu1em6.  steps.csv carries binding_next per step
      (run_pilot.py StepRecorder: binding = argmin over acoustic, viscous, heat_cp of the next-step limits).
  F2  tables/step_log.csv (wall_their_s = JAX-Fluids "WALL CLOCK TIMESTEP"), tables/run_summary.json,
      diagnostics.csv: C03, C03_mu1em6.  No per-step binding column.
  F3  tables/step_history.csv (wall_step_s = JAX-Fluids "WALL CLOCK TIMESTEP"), timing.json, run_meta.json,
      diagnostics.csv: S.  No per-step binding column.
Row (brief "Row semantics", M9): mean_ms = wall per RK3 step (mean over steps >= 10, the lanes' convention,
std/min over the same steps); count = RK3 steps to the run's horizon; count_detail = t_end, total walls,
wall_per_f_ms (= wall per step / 3: TVD-RK3 = 3 f per step), binding counts; extra = per-output binding,
lambda_diff/lambda_ac and max-Mach histories with the column definitions, hardware, consistency checks.
"""
import csv
import glob
import json
import os
import re
from collections import Counter

import numpy as np

import e2_results as RS
from e2_paths import P2_CASES

T_CMP = 1.1          # common horizon of the Q10 128^3 run: also report steps to t <= 1.1 for every run
STEP_MIN = 10        # wall-per-step convention of the lanes (timing.json "wall_step_s_mean_step_ge10")

# definitions of the diagnostics.csv columns per family (L014: cited from the lanes' own code/json)
DEF_F1 = "from tables/summary.json['conventions'] of the run (copied verbatim into extra['definitions'])"
DEF_F2 = {"lambda_diff_cv": "12*max(kappa0 T^3/(rho c_v))/dx^2",
          "lambda_diff_cp": "12*max(kappa0 T^3/(rho c_p))/dx^2",
          "lambda_ac": "3*max over cells of (|v|+c)/dx, |v| = velocity MAGNITUDE",
          "ratio_cv": "lambda_diff_cv / lambda_ac", "max_mach": "max over cells of |v|/c (magnitude)",
          "binding": "argmin of the field dt limits (acoustic CFL dx/max(sum_i|v_i|+3c), viscous, heat_cp) "
                     "computed from the h5 fields at the output",
          "source": "code/diagnostics.py rates() l.121-132, limits() l.111-118, l.274 (C03 run code)"}
DEF_F3 = {"lambda_diff_cv": "12*max(alpha_cv)/dx^2, alpha_cv = kappa/(rho c_v)",
          "lambda_diff_cp": "12*max(alpha_cp)/dx^2",
          "lambda_ac": "3*max over cells of (|v|+c)/dx, |v| = velocity MAGNITUDE",
          "ac_sum_max": "max over cells of sum_i|v_i| + 3c (the stepper's acoustic quantity)",
          "ratio_diff_cv_over_ac": "lambda_diff_cv / lambda_ac", "mach_max": "max over cells of |v|/c",
          "binding": "argmin of the field dt limits from the h5 fields (dt_formula = min(acoustic, viscous, "
                     "heat_cp))",
          "source": "code/diagnostics.py l.308-320, l.343 (S run code); summary.json dt_rule"}


def _load_json(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return None


def _f(x):
    try:
        v = float(x)
    except Exception:
        return None
    return v if np.isfinite(v) else (None if np.isnan(v) else v)


def _read_csv(p):
    with open(p, newline="") as fh:
        r = csv.reader(fh)
        hdr = next(r)
        rows = [row for row in r if len(row) == len(hdr)]     # a torn last line of a killed job is skipped
    return hdr, rows


def _col(hdr, rows, name, conv=float):
    i = hdr.index(name)
    return [conv(r[i]) for r in rows]


def _hardware(rdir):
    """GPU name lines ("NVIDIA <name>, driver, memory" from nvidia-smi in the lanes' job logs), per log file."""
    out = {}
    for p in sorted(glob.glob(os.path.join(rdir, "logs", "*.log")))[:40]:
        try:
            with open(p, errors="replace") as fh:
                for i, line in enumerate(fh):
                    if i > 400:
                        break
                    if re.match(r"^NVIDIA ", line) or re.search(r"\b(L40S|H200|H100|A100)\b", line):
                        out[os.path.basename(p)] = line.strip()[:200]
                        break
        except Exception:
            continue
    return out


def _wall_stats(steps, walls):
    """steps/walls parallel lists; stats over steps >= STEP_MIN (finite walls only)."""
    w = np.array([x for s, x in zip(steps, walls) if s >= STEP_MIN and x is not None and np.isfinite(x)])
    wall_all = np.array([x for x in walls if x is not None and np.isfinite(x)])
    return {"mean_s": float(w.mean()) if w.size else None, "std_s": float(w.std()) if w.size else None,
            "min_s": float(w.min()) if w.size else None, "n_ge10": int(w.size),
            "sum_all_s": float(wall_all.sum()) if wall_all.size else None, "n_all": int(wall_all.size),
            "sum_ge10_s": float(w.sum()) if w.size else None}


def _match_rows(ts_steps, t_out):
    """index of the step row ending at output time t_out (|t_s - t_k| <= 1e-12 max(1, t_k)), else None."""
    arr = np.asarray(ts_steps)
    j = int(np.argmin(np.abs(arr - t_out)))
    return j if abs(arr[j] - t_out) <= 1e-12 * max(1.0, abs(t_out)) else None


def _history(hdr, rows, cols):
    out = []
    for r in rows:
        d = {}
        for c in cols:
            if c in hdr:
                v = r[hdr.index(c)]
                d[c] = _f(v) if c not in ("binding", "binding_field", "binding_next_steps", "status") else v
        out.append(d)
    return out


def _rel(a, b):
    if a is None or b is None:
        return None
    return abs(a - b) / max(abs(b), 1e-300)


def baseline_one(case, run):
    rdir = os.path.join(P2_CASES, case, "runs", run)
    tab, setup = os.path.join(rdir, "tables"), os.path.join(rdir, "setup")
    ex = {"run_dir": rdir, "files_read": [], "consistency": {}}
    timing = _load_json(os.path.join(tab, "timing.json"))
    meta = _load_json(os.path.join(setup, "run_meta.json"))
    rsum = _load_json(os.path.join(tab, "run_summary.json"))
    summ = _load_json(os.path.join(tab, "summary.json"))
    chain = _load_json(os.path.join(setup, "chain_state.json"))
    for n, o in (("tables/timing.json", timing), ("setup/run_meta.json", meta), ("tables/run_summary.json", rsum),
                 ("tables/summary.json", summ), ("setup/chain_state.json", chain)):
        if o is not None:
            ex["files_read"].append(n)

    # ---- per-step table -------------------------------------------------------------------------------
    binding_steps = None
    if os.path.exists(os.path.join(tab, "steps.csv")):
        fam = "F1"
        hdr, rows = _read_csv(os.path.join(tab, "steps.csv"))
        ex["files_read"].append("tables/steps.csv")
        steps, ts = _col(hdr, rows, "step", int), _col(hdr, rows, "t")
        binding_steps = _col(hdr, rows, "binding_next", str)
        wmap = {}
        if os.path.exists(os.path.join(tab, "wall_steps.csv")):
            wh, wr = _read_csv(os.path.join(tab, "wall_steps.csv"))
            ex["files_read"].append("tables/wall_steps.csv")
            wmap = {int(r[0]): float(r[1]) for r in wr}
        walls = [wmap.get(s) for s in steps]
        ex["wall_source"] = "tables/wall_steps.csv (JAX-Fluids output.log WALL CLOCK TIMESTEP per step)"
    elif os.path.exists(os.path.join(tab, "step_log.csv")):
        fam = "F2"
        hdr, rows = _read_csv(os.path.join(tab, "step_log.csv"))
        ex["files_read"].append("tables/step_log.csv")
        steps, ts = _col(hdr, rows, "step", int), _col(hdr, rows, "t")
        walls = _col(hdr, rows, "wall_their_s", _f)
        ex["wall_source"] = "tables/step_log.csv wall_their_s (JAX-Fluids WALL CLOCK TIMESTEP per step)"
    elif os.path.exists(os.path.join(tab, "step_history.csv")):
        fam = "F3"
        hdr, rows = _read_csv(os.path.join(tab, "step_history.csv"))
        ex["files_read"].append("tables/step_history.csv")
        steps, ts = _col(hdr, rows, "step", int), _col(hdr, rows, "t")
        walls = _col(hdr, rows, "wall_step_s", _f)
        ex["wall_source"] = "tables/step_history.csv wall_step_s (JAX-Fluids WALL CLOCK TIMESTEP per step)"
    else:
        raise FileNotFoundError("no steps.csv / step_log.csv / step_history.csv in %s" % tab)
    ex["family"] = fam
    n_steps, t_end = len(steps), ts[-1]
    assert steps == list(range(1, n_steps + 1)), "step column is not 1..n (gaps or duplicates)"
    assert all(np.isfinite(ts)) and all(b > a for a, b in zip(ts, ts[1:])), "t not finite / not increasing"
    # steps needed to first reach t >= T_CMP (None if the run ends before T_CMP)
    n_to_cmp = next((s for s, t in zip(steps, ts) if t >= T_CMP * (1 - 1e-12)), None)
    ws = _wall_stats(steps, walls)

    # ---- total walls ------------------------------------------------------------------------------------
    wall_sim = None
    for o, k in ((meta, "wall_simulate_s"), (timing, "wall_simulate_s"), (rsum, "simulate_wall_s")):
        if o and o.get(k) is not None:
            wall_sim = float(o[k])
            ex["wall_simulate_source"] = k
            break
    seg = None
    if chain and chain.get("segments"):
        segs = chain["segments"]
        seg = []
        for j, s in enumerate(segs):   # segment j owns stitched steps (offset_j, offset_{j+1}] (run_pilot.py)
            hi = segs[j + 1]["step_offset"] if j + 1 < len(segs) else np.inf
            sw = [w for st, w in zip(steps, walls) if s["step_offset"] < st <= hi and st >= STEP_MIN
                  and w is not None]
            seg.append({"k": s["k"], "job": s.get("job"), "host": s.get("host"), "step_offset": s["step_offset"],
                        "t_start": s.get("t_start"), "n_steps_segment_run": s.get("n_steps_segment"),
                        "n_stitched_steps_owned": int(sum(1 for st in steps if s["step_offset"] < st <= hi)),
                        "wall_simulate_s": s.get("wall_simulate_s"),
                        "wall_per_step_mean_ms_ge10": float(np.mean(sw)) * 1e3 if sw else None})
        rec = sum(max(0, (s.get("n_steps_segment") or 0) - (segs[j + 1]["step_offset"] - s["step_offset"]))
                  for j, s in enumerate(segs[:-1]))
        ex["segments"] = seg
        ex["n_steps_recomputed_after_restarts"] = int(rec)
        ex["note_total_wall"] = ("wall_simulate_s sums the segments' simulate walls INCLUDING the recomputed steps "
                                 "after each restart; sum_of_step_walls covers the stitched steps only")

    # ---- consistency with the run's own metadata (L003) ---------------------------------------------------
    C = ex["consistency"]
    for name, o, kn, kt in (("timing.json", timing, "n_steps", "t_final"), ("run_meta.json", meta, "n_steps", "t_final"),
                            ("run_summary.json", rsum, "n_steps", "t_final")):
        if o and o.get(kn) is not None:
            C["n_steps_vs_" + name] = {"file": int(o[kn]), "table": n_steps, "equal": int(o[kn]) == n_steps}
        if o and o.get(kt) is not None:
            C["t_end_vs_" + name] = {"file": float(o[kt]), "table": t_end, "rel": _rel(t_end, float(o[kt]))}
    ref_w = None
    if timing and timing.get("wall_step_s_mean_step_ge10") is not None:
        ref_w = ("timing.json wall_step_s_mean_step_ge10", float(timing["wall_step_s_mean_step_ge10"]))
    elif rsum and rsum.get("wall_step_their_mean_excl_first2_s") is not None:
        ref_w = ("run_summary.json wall_step_their_mean_excl_first2_s (steps >= 3)",
                 float(rsum["wall_step_their_mean_excl_first2_s"]))
    if ref_w and ws["mean_s"] is not None:
        C["wall_mean_vs_file"] = {"file_key": ref_w[0], "file": ref_w[1], "recomputed_ge10": ws["mean_s"],
                                  "rel": _rel(ws["mean_s"], ref_w[1])}
    bad = [k for k, v in C.items() if (k.startswith("n_steps") and not v["equal"])
           or (k.startswith("t_end") and (v["rel"] is None or v["rel"] > 1e-12))]
    if "wall_mean_vs_file" in C and C["wall_mean_vs_file"]["file_key"].startswith("timing.json") \
            and (C["wall_mean_vs_file"]["rel"] or 0) > 1e-9:
        bad.append("wall_mean_vs_file")

    # ---- per-output histories ------------------------------------------------------------------------------
    dh, dr = _read_csv(os.path.join(tab, "diagnostics.csv"))
    ex["files_read"].append("tables/diagnostics.csv")
    t_out = _col(dh, dr, "t")
    per_out = []
    if fam == "F1":
        cols = ["t", "lambda_diff_cv", "lambda_diff_cp", "lambda_ac_3vmag", "lambda_ac_axissum",
                "ratio_cv_over_ac_3vmag", "ratio_cp_over_ac_3vmag", "ratio_cv_over_ac_axissum", "max_mach",
                "binding_field", "binding_next_steps", "dt_next_steps"]
        hist = _history(dh, dr, cols)
        lim0 = (meta or {}).get("limits_t0") or {}
        for h in hist:
            tk = h["t"]
            j = _match_rows(ts, tk) if tk > 0 else None
            if tk == 0.0 and lim0:
                b = min(("acoustic", "viscous", "heat_cp"), key=lambda q: lim0.get(q, np.inf))
                src = "run_meta limits_t0 argmin(acoustic, viscous, heat_cp)"
            elif j is not None:
                b, src = binding_steps[j], "steps.csv binding_next of the row ending at t_k (row %d)" % steps[j]
            else:
                b, src = None, "no steps.csv row at t_k"
            h["binding_steps_csv"] = b
            h["binding_source"] = src
            h["binding_agrees_field"] = (b == h.get("binding_field")) if b is not None else None
            per_out.append(h)
        ex["definitions"] = (summ or {}).get("conventions")
        ex["definitions_note"] = DEF_F1
        ex["primary_ratio_column"] = "ratio_cv_over_ac_3vmag (lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx)"
    elif fam == "F2":
        cols = ["t", "lambda_diff_cv", "lambda_diff_cp", "lambda_ac", "ratio_cv", "ratio_cp", "max_mach", "binding",
                "dt_next_logged", "cum_steps"]
        per_out = _history(dh, dr, cols)
        ex["definitions"] = DEF_F2
        ex["primary_ratio_column"] = "ratio_cv (lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx)"
    else:
        cols = ["t", "lambda_diff_cv", "lambda_diff_cp", "lambda_ac", "ratio_diff_cv_over_ac", "ac_sum_max",
                "mach_max", "binding", "dt_next_after_output", "steps_cum", "status"]
        per_out = _history(dh, dr, cols)
        ex["definitions"] = DEF_F3
        ex["primary_ratio_column"] = "ratio_diff_cv_over_ac (lambda_diff with c_v; lambda_ac = 3 max(|v|+c)/dx)"
    ex["per_output"] = per_out
    ex["n_outputs"] = len(per_out)

    # ---- binding counts over all steps ---------------------------------------------------------------------
    if binding_steps is not None:
        bc = dict(Counter(binding_steps))
        trans = [(steps[i], ts[i], binding_steps[i - 1], binding_steps[i]) for i in range(1, n_steps)
                 if binding_steps[i] != binding_steps[i - 1]]
        ex["binding_transitions"] = trans[:200]
        ex["n_binding_transitions"] = len(trans)
        bsrc = "steps.csv binding_next, every step"
    else:
        bc = None
        bsrc = "not available: no per-step binding column in this run's step table (%s)" % fam
    per_out_bind = Counter(h.get("binding_steps_csv", h.get("binding")) for h in per_out)

    hw = _hardware(rdir)
    ex["hardware"] = {"gpu_lines_in_logs": hw,
                      "timing_json_device": (timing or {}).get("device"),
                      "run_meta_devices": (meta or {}).get("devices") or (rsum or {}).get("devices"),
                      "hosts": sorted({s.get("host") for s in (chain or {}).get("segments", []) if s.get("host")})
                      or None,
                      "jax": (meta or {}).get("jax") or (rsum or {}).get("jax")}
    names = {v.split(",")[0].strip() for v in hw.values()}
    ex["hardware"]["gpu_names"] = sorted(names)
    tf = None
    if timing and timing.get("t_f_ms_mean") is not None:
        tf = {"t_f_ms_mean": timing["t_f_ms_mean"], "t_f_ms_std": timing.get("t_f_ms_std"),
              "snapshot_t": timing.get("snapshot_t"), "excludes_source": timing.get("t_f_excludes_source")}
    elif rsum and rsum.get("t_f"):
        tf = {"t_f_ms_mean": rsum["t_f"].get("mean_ms"), "t_f_ms_std": rsum["t_f"].get("std_ms"),
              "snapshot_t": rsum["t_f"].get("t_snapshot")}
    ex["run_t_f"] = tf
    ex["wall_stats"] = ws

    mean_ms = None if ws["mean_s"] is None else ws["mean_s"] * 1e3
    cd = {"t_end": t_end, "family": fam, "total_wall_simulate_s": wall_sim,
          "sum_step_walls_s": ws["sum_all_s"], "n_wall_rows": ws["n_all"],
          "wall_per_step_ms_mean_ge10": mean_ms,
          "wall_per_f_ms": None if mean_ms is None else mean_ms / 3.0,
          "n_steps_to_reach_t%.1f" % T_CMP: n_to_cmp,
          "binding_counts_all_steps": bc, "binding_counts_source": bsrc,
          "binding_at_outputs_counts": dict(per_out_bind),
          "gpu": ",".join(sorted(names)) or None}
    if seg:
        cd["wall_per_step_ms_per_segment"] = {str(s["k"]): s["wall_per_step_mean_ms_ge10"] for s in seg}
    row = {"mean_ms": mean_ms, "std_ms": None if ws["std_s"] is None else ws["std_s"] * 1e3,
           "min_ms": None if ws["min_s"] is None else ws["min_s"] * 1e3, "count": n_steps, "count_detail": cd,
           "status": "ok" if not bad else "error:inconsistent:%s" % ",".join(bad)}
    return row, ex


def run_group(group, entries, ctx):
    for e in entries:
        v = e["variant"]
        assert v.startswith("rk3_baseline:"), v
        case, run = v.split(":", 1)[1].split("/")
        try:
            row, ex = baseline_one(case, run)
        except Exception as exc:  # a failed entry is a result (spec 2)
            import traceback
            row = {"status": "error:%s:%s" % (type(exc).__name__, str(exc).replace("\n", " ")[:300])}
            ex = {"traceback": traceback.format_exc()[-2000:]}
        ex["lane"], ex["case"], ex["run"] = e["state"], case, run
        RS.record_entry(e, row, ex)
        print("== M9 %s %s: %s steps=%s wall/step=%s ms" % (e["state"], run, row["status"], row.get("count"),
                                                             row.get("mean_ms")), flush=True)
