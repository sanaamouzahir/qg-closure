"""pa_wall.py -- the wall and the steps a run SPENT, summed over every segment (Sanaa 16 Dec 2026, fix of
docs/HERM_WALL_AUDIT_20261216.md).  Reader only: no writer and no existing file is changed.

Why: pa_run.child_herm (and hm_c0_run.child, the ht_* arms) open a new seg_XX for every process start (requeue);
seg_XX/end.json wall_s and n_steps cover THAT segment only, and the run-level end.json is a copy of the LAST segment's
end.  A requeued run's cost is the sum over segments; read it only through run_wall().

run_wall(task_dir) -> dict
  wall_s_all_segments      sum of seg_*/end.json wall_s; a segment with no end.json falls back on the sum of its
                           steps.jsonl per-step walls ("wall_s" HERM rows, "wall" HERMES rows), else on the span
                           start.json -> last steps.jsonl write; listed in segments_wall_from_steps / _from_span
  steps_wall_sum_dedup_s   sum of per-step walls with the redone rows dropped (= the delivered "sum of step walls"
                           tables, hm_resumes / extra.py rule); steps_wall_sum_all_s keeps them
  n_steps_all_segments     full steps over every segment (start-ramp rows excluded), redone steps INCLUDED (wall
                           spent goes with steps spent); n_steps_redone = full rows whose end time is past the next
                           segment's t0 (hm_resumes 6810e082 rule); n_steps_unique = all - redone
  s_per_step_all_segments  wall_s_all_segments / n_steps_all_segments (never from the run end.json)
  wall_s_last_segment      the run end.json wall_s, labelled: LAST SEGMENT ONLY (kept for comparison)
  segments, wall_by_gpu    per segment job / restart / GPU (log/gpu_<job>_<restart>.txt of this RUN and of every
                           sibling RUN of the campaign: run folders were moved between RUNs)
  reference legs (no seg_*, pa_run.child_ref): wall_s_lower_bound from the series.jsonl resets (sum over processes of
                           the last logged wall), labelled LOWER BOUND
  check                    machine check (L003 / second-occurrence rule):
                             C1  sum of per-step walls / sum of segment end.json walls in [0.95, 1.01] (segments that
                                 have both); no such segment -> ok None + reason (flagged, never a silent pass)
                             C2  each segment wall <= the Slurm ElapsedRaw of its attempt (sacct dump given)
                             C3  segment list continuity: names seg_00.. without gaps, first segment not resumed,
                                 each t0 <= previous segment's t_reached, the run end.json = the last segment's end,
                                 per-segment full rows = end.json n_steps where both exist
                             C4  every segment has a wall (else wall_complete False)
                           ok False -> WallCheckError when strict (default)

CLI:  python pa_wall.py TASK_DIR [TASK_DIR ...] [--sacct FILE] [--no-strict] [--json]   (rc 3 on a failed check)
stdlib only."""
import argparse
import calendar
import glob
import json
import math
import os
import re
import sys
import time

CHECK_LO, CHECK_HI = 0.95, 1.01
SACCT_TOL_S = 5.0
T_TOL = 1e-9
LAST_SEG_LABEL = "run end.json wall_s = LAST SEGMENT ONLY (not the run's cost)"
LOWER_BOUND_LABEL = "lower bound (time after each process's last output not counted)"


class WallCheckError(RuntimeError):
    pass


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fnum(x):
    """float(x) if x is a finite number (or a numeric string), else None"""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def rjson(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def rows_of(p):
    """steps.jsonl rows; a line cut by a kill is skipped and counted"""
    out, bad = [], 0
    with open(p) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except ValueError:
                bad += 1
    return out, bad


def norm_row(r):
    """(fmt, ramp, t_end, wall) of one steps.jsonl row -- hm_resumes 6810e082 norm() rule for ramp / t_end"""
    if "row" in r:                                              # HERMES (hm_c0_run child)
        ramp = r.get("row") == "start"
        t0, dt = fnum(r.get("t")), fnum(r.get("dt"))
        t_end = None if t0 is None else t0 + (0.0 if (ramp or dt is None) else dt)
        return "hermes", ramp, t_end, fnum(r.get("wall"))
    ramp = str(r.get("kind") or "").startswith("start") or r.get("start") is not None
    w = fnum(r.get("wall_s"))
    if w is None:
        w = fnum(r.get("wall"))
    return "herm", ramp, fnum(r.get("t")), w


def ts_utc(u):
    try:
        return float(calendar.timegm(time.strptime(u, "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ records
def read_segment(sd):
    """one seg_XX folder -> record dict (the raw facts; no sums)"""
    st = rjson(os.path.join(sd, "start.json"))
    en = rjson(os.path.join(sd, "end.json")) if os.path.isfile(os.path.join(sd, "end.json")) else None
    p = os.path.join(sd, "steps.jsonl")
    rows, bad, mt = None, 0, None
    if os.path.isfile(p):
        rows, bad = rows_of(p)
        mt = os.path.getmtime(p)
    ps = os.path.join(sd, "start.json")
    return dict(seg=os.path.basename(sd), start=st or {}, end=en, rows=rows, bad_lines=bad, steps_mtime=mt,
                start_mtime=(os.path.getmtime(ps) if os.path.isfile(ps) else None))


def gpu_map(dirs):
    """{(job, restart): GPU name} from gpu_<job>_<restart>.txt in the given log folders"""
    out = {}
    for dd in dirs:
        for p in glob.glob(os.path.join(dd, "gpu_*_*.txt")):
            m = re.match(r"gpu_(\d+|x)_(\d+)\.txt$", os.path.basename(p))
            if not m:
                continue
            try:
                with open(p) as fh:
                    txt = fh.read().strip()
            except OSError:
                continue
            if txt:
                out[(m.group(1), int(m.group(2)))] = txt.splitlines()[0].split(",")[0].strip()
    return out


def default_log_dirs(task_dir):
    """RUN/log for task RUN/runs/<case>/<task>, plus every sibling RUN's log/ (tasks were moved between RUNs)"""
    run = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(task_dir))))
    out = [os.path.join(run, "log")]
    camp = os.path.dirname(run)
    out += [p for p in sorted(glob.glob(os.path.join(camp, "*", "log"))) if p not in out]
    return [p for p in out if os.path.isdir(p)]


def read_sacct(path):
    """sacct dump 'JobID|Partition|State|Start|End|ElapsedRaw|NodeList' (header line first) ->
    {job: [attempts sorted by End]}; attempt index = SLURM_RESTART_COUNT (the audit's matching)"""
    A = {}
    with open(path) as fh:
        lines = fh.read().splitlines()
    for ln in lines[1:]:
        f = ln.split("|")
        if len(f) < 7:
            continue
        A.setdefault(f[0], []).append(dict(state=f[2], start=f[3], end=f[4], el=fnum(f[5])))
    for j in A:
        A[j].sort(key=lambda x: x["end"])
    return A


# ------------------------------------------------------------------------------------------------ core
def wall_from_records(segs, run_end=None, gpus=None, sacct=None, label=""):
    """the sums + the machine check from segment records (read_segment dicts, in seg order)"""
    gpus = gpus or {}
    fails, notes = [], []
    out_segs = []
    n_seg = len(segs)
    for i, s in enumerate(segs):
        st, en, rows = s["start"], s["end"], s["rows"]
        t_next = fnum(segs[i + 1]["start"].get("t0")) if i + 1 < n_seg else None
        full = redone = 0
        steps_wall, steps_wall_n, nrows, redone_wall = 0.0, 0, 0, 0.0
        fmt = None
        if rows is not None:
            for r in rows:
                fmt, ramp, t_end, w = norm_row(r)
                nrows += 1
                past = t_next is not None and t_end is not None and t_end > t_next + T_TOL
                if w is not None:
                    steps_wall += w
                    steps_wall_n += 1
                    if past:
                        redone_wall += w
                if ramp:
                    continue
                full += 1
                if past:
                    redone += 1
        en_w = fnum((en or {}).get("wall_s"))
        en_n = fnum((en or {}).get("n_steps"))
        if en_w is not None:
            wall, src = en_w, "end.json wall_s"
        elif rows is not None and nrows > 0 and steps_wall_n == nrows:
            wall, src = steps_wall, "steps.jsonl per-step sum (no end.json)"
        else:
            t_s = ts_utc(st.get("utc")) if st.get("utc") else None
            if t_s is None:
                t_s = s.get("start_mtime")
            mt = s.get("steps_mtime")
            if finite(t_s) and finite(mt) and mt >= t_s:
                wall, src = mt - t_s, "span start -> last steps.jsonl write (no end.json, no per-step walls)"
            else:
                wall, src = None, None
        if rows is not None:
            n, n_src = full, "steps.jsonl full rows"
            if en_n is not None and int(en_n) != full:
                fails.append("C3 %s%s: end.json n_steps %d != steps.jsonl full rows %d" % (label, s["seg"], en_n, full))
        elif en_n is not None:
            n, n_src = int(en_n), "end.json n_steps"
        else:
            n, n_src = None, None
        job = st.get("job")
        rsv = fnum(st.get("restart"))
        rs = 0 if rsv is None else int(rsv)
        out_segs.append(dict(seg=s["seg"], job=job, restart=rs, t0=fnum(st.get("t0")), k0=st.get("k0"),
                             resumed=st.get("resumed"), status=(en or {}).get("status"),
                             t_reached=fnum((en or {}).get("t_reached")), wall_s=wall, wall_source=src,
                             end_json_wall_s=en_w, steps_wall_sum_s=(steps_wall if steps_wall_n > 0 else None),
                             steps_rows=nrows, steps_rows_with_wall=steps_wall_n, bad_lines=s.get("bad_lines", 0),
                             steps_wall_redone_s=(redone_wall if steps_wall_n > 0 else None),
                             n_steps=n, n_steps_source=n_src, n_steps_redone=redone, fmt=fmt,
                             gpu=gpus.get((str(job), rs), "not logged")))
    # ---- sums
    walls = [x["wall_s"] for x in out_segs]
    known = [w for w in walls if w is not None]
    complete = len(known) == n_seg and n_seg > 0
    wall_all = sum(known) if len(known) > 0 else None
    steps = [x["n_steps"] for x in out_segs if x["n_steps"] is not None]
    n_all = sum(steps) if len(steps) == n_seg and n_seg > 0 else None
    n_red = sum(x["n_steps_redone"] for x in out_segs)
    if not complete:
        fails.append("C4 %s: %d of %d segments have no wall (end.json, per-step walls and span all missing): %s" % (
            label, n_seg - len(known), n_seg, [x["seg"] for x in out_segs if x["wall_s"] is None]))
    by_gpu = {}
    for x in out_segs:
        g = by_gpu.setdefault(x["gpu"], dict(wall_s=0.0, n_steps=0, segments=0))
        g["segments"] += 1
        if x["wall_s"] is not None:
            g["wall_s"] += x["wall_s"]
        if x["n_steps"] is not None:
            g["n_steps"] += x["n_steps"]
    # ---- C1 per-step walls vs segment walls
    both = [x for x in out_segs if x["end_json_wall_s"] is not None and x["steps_wall_sum_s"] is not None
            and x["steps_rows_with_wall"] == x["steps_rows"]]
    ratio = None
    if len(both) > 0:
        den = sum(x["end_json_wall_s"] for x in both)
        num = sum(x["steps_wall_sum_s"] for x in both)
        ratio = num / den if den > 0 else None
        if ratio is None or not (CHECK_LO <= ratio <= CHECK_HI):
            fails.append("C1 %s: sum per-step walls / sum segment walls = %s outside [%.2f, %.2f]" % (
                label, ratio, CHECK_LO, CHECK_HI))
        for x in both:
            r1 = x["steps_wall_sum_s"] / x["end_json_wall_s"] if x["end_json_wall_s"] > 0 else None
            x["steps_over_seg_ratio"] = r1
            if r1 is None or r1 > CHECK_HI:
                fails.append("C1 %s%s: per-step walls %.1f s > %.2f x segment wall %.1f s" % (
                    label, x["seg"], x["steps_wall_sum_s"], CHECK_HI, x["end_json_wall_s"]))
    else:
        notes.append("C1 not checkable: no segment has both an end.json wall and per-step walls")
    # ---- C2 sacct
    if sacct is not None:
        for x, s in zip(out_segs, segs):
            att = sacct.get(str(x["job"]), [])
            el = att[x["restart"]]["el"] if x["restart"] < len(att) else None
            if x["wall_s"] is None:
                continue
            if el is not None and el > 0:
                x["sacct_elapsed_s"] = el
                if x["wall_s"] > el + SACCT_TOL_S:
                    fails.append("C2 %s%s: wall %.0f s > Slurm elapsed %.0f s (job %s attempt %d)" % (
                        label, x["seg"], x["wall_s"], el, x["job"], x["restart"]))
            else:
                t_s = ts_utc(s["start"].get("utc")) if s["start"].get("utc") else s.get("start_mtime")
                t_e = ts_utc((s["end"] or {}).get("utc"))
                if finite(t_s) and finite(t_e):
                    x["sacct_elapsed_s"] = None
                    x["span_check_s"] = t_e - t_s
                    if x["wall_s"] > (t_e - t_s) + SACCT_TOL_S:
                        fails.append("C2 %s%s: wall %.0f s > start->end span %.0f s (sacct has no elapsed)" % (
                            label, x["seg"], x["wall_s"], t_e - t_s))
                else:
                    notes.append("C2 %s%s: no sacct elapsed and no start/end times -- not checked" % (label, x["seg"]))
    # ---- C3 continuity
    for i, x in enumerate(out_segs):
        if x["seg"] != "seg_%02d" % i:
            fails.append("C3 %s: segment %d is %s (expected seg_%02d): segment list has a gap or was truncated" % (
                label, i, x["seg"], i))
            break
    if n_seg > 0 and bool(out_segs[0]["resumed"]):
        fails.append("C3 %s: first segment %s is a resumed segment: earlier segments missing" % (label, out_segs[0]["seg"]))
    for a, b in zip(out_segs[:-1], out_segs[1:]):
        if a["t_reached"] is not None and b["t0"] is not None and b["t0"] > a["t_reached"] + T_TOL:
            fails.append("C3 %s: %s starts at t %.6g after %s reached t %.6g: a segment is missing" % (
                label, b["seg"], b["t0"], a["seg"], a["t_reached"]))
    last_w = fnum((run_end or {}).get("wall_s"))
    if run_end is not None and n_seg > 0:
        le = out_segs[-1]
        if last_w is not None and le["end_json_wall_s"] is not None and abs(last_w - le["end_json_wall_s"]) > 1e-6:
            fails.append("C3 %s: run end.json wall_s %.3f != last segment %s wall %.3f: segment list truncated" % (
                label, last_w, le["seg"], le["end_json_wall_s"]))
        if last_w is not None and le["end_json_wall_s"] is None:
            fails.append("C3 %s: run end.json exists but the last segment %s has no end.json" % (label, le["seg"]))
    ok = False if len(fails) > 0 else (None if ratio is None else True)    # None = C1 not checkable (flagged in notes)
    sw = [x for x in out_segs if x["steps_wall_sum_s"] is not None and x["steps_rows_with_wall"] == x["steps_rows"]]
    sw_all = sum(x["steps_wall_sum_s"] for x in sw) if len(sw) == n_seg and n_seg > 0 else None
    sw_red = sum(x["steps_wall_redone_s"] for x in sw) if sw_all is not None else None
    return dict(kind="segmented", n_segments=n_seg, segments=out_segs,
                wall_s_all_segments=wall_all, wall_complete=complete,
                n_steps_all_segments=n_all, n_steps_redone=n_red,
                n_steps_unique=(n_all - n_red if n_all is not None else None),
                s_per_step_all_segments=(wall_all / n_all if (wall_all is not None and n_all is not None and n_all > 0
                                                              and complete) else None),
                segments_wall_from_steps=[x["seg"] for x in out_segs if (x["wall_source"] or "").startswith("steps")],
                segments_wall_from_span=[x["seg"] for x in out_segs if (x["wall_source"] or "").startswith("span")],
                segments_wall_unknown=[x["seg"] for x in out_segs if x["wall_s"] is None],
                wall_s_last_segment=last_w, wall_s_last_segment_label=LAST_SEG_LABEL,
                n_steps_last_segment=fnum((run_end or {}).get("n_steps")),
                ratio_all_over_last=(wall_all / last_w if (wall_all is not None and last_w is not None and last_w > 0)
                                     else None),
                steps_wall_sum_all_s=sw_all, steps_wall_redone_s=sw_red,
                steps_wall_sum_dedup_s=(sw_all - sw_red if sw_all is not None else None),
                wall_by_gpu=by_gpu,
                check=dict(ok=ok, steps_over_seg_ratio=ratio, bounds=[CHECK_LO, CHECK_HI], failures=fails, notes=notes))


def series_lower_bound(p):
    """sum over processes of the last series.jsonl wall (a decrease of wall = a new process)"""
    tot, last, n_proc = 0.0, None, 0
    with open(p) as fh:
        for ln in fh:
            try:
                w = fnum(json.loads(ln).get("wall"))
            except ValueError:
                continue
            if w is None:
                continue
            if last is None:
                n_proc = 1
            elif w < last:
                tot += last
                n_proc += 1
            last = w
    return (tot + last if last is not None else None), n_proc


def run_wall(task_dir, sacct=None, log_dirs=None, strict=True):
    """the wall/steps a run spent, over every segment (see the module doc).  sacct: path of a sacct dump or the
    read_sacct dict.  strict: raise WallCheckError when the machine check fails."""
    task_dir = os.path.abspath(task_dir)
    if isinstance(sacct, str):
        sacct = read_sacct(sacct)
    gpus = gpu_map(default_log_dirs(task_dir) if log_dirs is None else log_dirs)
    run_end = rjson(os.path.join(task_dir, "end.json")) if os.path.isfile(os.path.join(task_dir, "end.json")) else None
    segdirs = sorted(d for d in glob.glob(os.path.join(task_dir, "seg_*")) if os.path.isdir(d))
    if len(segdirs) == 0:
        ser = os.path.join(task_dir, "series.jsonl")
        lb, n_proc = series_lower_bound(ser) if os.path.isfile(ser) else (None, 0)
        res = dict(kind=("reference_leg" if (run_end is not None and "wall_segment_s" in run_end) or lb is not None
                         else "empty"), task_dir=task_dir, n_segments=0,
                   wall_s_lower_bound=lb, wall_s_lower_bound_label=LOWER_BOUND_LABEL, n_processes_in_series=n_proc,
                   wall_segment_s_last_process=fnum((run_end or {}).get("wall_segment_s")),
                   wall_s_all_segments=None, n_steps_all_segments=None, s_per_step_all_segments=None,
                   check=dict(ok=None, failures=[], notes=["no seg_* folders: reference leg or empty; only a "
                                                            "series.jsonl lower bound exists"]))
        if lb is None:
            res["check"]["notes"].append("no series.jsonl walls: no wall at all")
        return res
    res = wall_from_records([read_segment(d) for d in segdirs], run_end=run_end, gpus=gpus, sacct=sacct,
                            label=os.path.basename(task_dir) + "/")
    res["task_dir"] = task_dir
    if strict and res["check"]["ok"] is False:
        raise WallCheckError("pa_wall %s: %s" % (task_dir, "; ".join(res["check"]["failures"])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="+")
    ap.add_argument("--sacct")
    ap.add_argument("--no-strict", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rc = 0
    for t in a.task:
        try:
            r = run_wall(t, sacct=a.sacct, strict=not a.no_strict)
        except WallCheckError as ex:
            print("CHECK FAILED  %s" % ex)
            rc = 3
            continue
        if r["check"]["ok"] is False:
            rc = 3
        if a.json:
            print(json.dumps(r, default=str))
            continue
        if r["kind"] != "segmented":
            print("%s  %s  wall >= %s s (%s)" % (t, r["kind"], r.get("wall_s_lower_bound"), LOWER_BOUND_LABEL))
            continue
        print("%s  segments %d  wall all segments %.0f s (%.2f h)  steps %s (redone %d)  s/step %s  last-seg end.json "
              "%s s  check %s %s" % (t, r["n_segments"], r["wall_s_all_segments"] or float("nan"),
                                     (r["wall_s_all_segments"] or float("nan")) / 3600.0, r["n_steps_all_segments"],
                                     r["n_steps_redone"], r["s_per_step_all_segments"], r["wall_s_last_segment"],
                                     r["check"]["ok"], r["check"]["failures"] + r["check"]["notes"]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
