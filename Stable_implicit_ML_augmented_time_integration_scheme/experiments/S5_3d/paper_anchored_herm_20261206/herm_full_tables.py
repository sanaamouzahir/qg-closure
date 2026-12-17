"""herm_full_tables.py -- Sanaa 14 Dec: for every HERM campaign, one table per case of EVERYTHING recorded.
Read-only on the campaign folders; stdlib only (python >= 3.6).  Every column is built from the real record files.

Sources per task (a task = one run folder: rung<r> / ref_h / ref_h2 / a hermLOCKED <arm>/<N>/<variant>):
  meta.json, end.json, series.jsonl / lambda.jsonl, seg_XX/{start.json, end.json, steps.jsonl},
  hl_records/{steps.csv, passes.csv, pieces.csv, start.csv, runs.csv (ledger_counts), checks.json},
  hermLOCKED task files {row.json, summary.json, errors.csv, steps.csv, passes.csv, pieces.csv, solves.csv, ...},
  campaign files {scaled.json, smoke/<case>/verify.json + measure.json, report/errors_2d.json | errors_3d.json}.
Requeue dedup (paper-anchored segments): rows of seg i with t > t0 of seg i+1 were computed twice and are dropped,
  and so are their passes / pieces rows.
Per-step fields: mean / min / max / total over the counted steps.  Categorical fields: value counts.
dtype-aware (L022): a field is numeric only if EVERY non-empty value parses as a number (bool counted as 0/1 and
  reported as true-count); anything else is categorical.
Pass-count undercount (rec.py:269, herm_hermes 5266fe57; incident 13 Dec): a piece that ends with
  'LinAlgError: SVD did not converge in Linear Least Squares' is recorded with one pass too few in hl_records.
  Column undercount_svd_pieces counts them; passes_total_hl carries a dagger (column passes_total_hl_dagger) and
  passes_total_StepRecord = passes_total_hl + undercount_svd_pieces.
Usage: python herm_full_tables.py OUT_DIR ROOT_SPEC [ROOT_SPEC ...]
  ROOT_SPEC = pa:<campaign folder>  (paper-anchored layout runs/<case>/<task>/seg_XX/hl_records)
            | hl:<campaign folder>  (hermLOCKED layout <arm>/<case>/<N>/<variant>/hl_records; arms 'hermes*' skipped)
"""
import csv
import glob
import json
import math
import os
import sys

csv.field_size_limit(1 << 30)
SVD = "SVD did not converge"
NOT_READ = ("hermLOCKED 1-D (ran on mseas, not on ORCD; no ORCD copy); campaign_2d_1, campaign_3d_1, campaign_3d_B1 "
            "(empty: no runs); every HERMES arm (hermes_* in hermLOCKED 3-D; hermes_c0 / hermes_c1v1: not HERM); "
            "smoke / dry / identity runs (not campaign runs); hl_rec.json (raw recorder dump: every field in it is "
            "already in the hl_records csv tables); ledger_by_step.json (per-step split of runs.csv ledger_counts, "
            "which is read)")
EXPECTED = ["err_t2", "err_t4", "err_t6", "err_t8", "floor_t4", "floor_t8",
            "D_diffusive_dt_rho_Lheat", "cdl_candidate_diffusive_D", "cdl_candidate_acoustic_cfl",
            "hl.steps.passes.mean", "hl.steps.passes_pieces.mean", "hl.passes.full.q.mean",
            "passes_per_step_incl_pieces", "passes_in_full_attempts_total", "passes_in_pieces_total",
            "wall_per_step_s", "fallback_pct"]


def rjson(p):
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def rjl(p):
    out = []
    if os.path.isfile(p):
        with open(p, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    return out


def rcsv(p):
    if not os.path.isfile(p):
        return None
    with open(p, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh))


def num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s == "":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x


def flat(d, pre, out):
    """scalar leaves of a json object; lists of scalars as json text; nested dicts dotted."""
    if isinstance(d, dict):
        for k, v in d.items():
            flat(v, "%s.%s" % (pre, k) if pre else str(k), out)
    elif isinstance(d, list):
        if all(not isinstance(x, (dict, list)) for x in d):
            out[pre] = json.dumps(d)
        else:
            out[pre] = json.dumps(d)[:2000]
    else:
        out[pre] = d


def agg(rows, pre, out, skip=()):
    """per-column aggregate of a list of dict rows (dtype-aware)."""
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    for c in cols:
        if c in skip:
            continue
        vals = [r.get(c) for r in rows]
        vals = [v for v in vals if v is not None and not (isinstance(v, str) and v.strip() == "")]
        if not vals:
            out["%s%s" % (pre, c)] = ""
            continue
        bools = [v for v in vals if isinstance(v, bool) or (isinstance(v, str) and v in ("True", "False", "true", "false"))]
        if len(bools) == len(vals):
            out["%s%s.true_count" % (pre, c)] = sum(1 for v in bools if v in (True, "True", "true"))
            out["%s%s.n" % (pre, c)] = len(vals)
            continue
        xs = [num(v) for v in vals]
        if all(x is not None for x in xs):
            fin = [x for x in xs if math.isfinite(x)]
            if fin:
                out["%s%s.mean" % (pre, c)] = sum(fin) / len(fin)
                out["%s%s.min" % (pre, c)] = min(fin)
                out["%s%s.max" % (pre, c)] = max(fin)
                out["%s%s.total" % (pre, c)] = sum(fin)
            out["%s%s.n" % (pre, c)] = len(xs)
            if len(fin) < len(xs):
                out["%s%s.nonfinite" % (pre, c)] = len(xs) - len(fin)
            continue
        cnt = {}
        for v in vals:
            k = v if isinstance(v, str) else json.dumps(v)
            k = k[:80]
            cnt[k] = cnt.get(k, 0) + 1
        top = sorted(cnt.items(), key=lambda kv: -kv[1])
        out["%s%s.counts" % (pre, c)] = "; ".join("%s: %d" % kv for kv in top[:8]) + (
            "; (+%d more values)" % (len(top) - 8) if len(top) > 8 else "")


def tval(r):
    return num(r.get("t"))


def hl_block(hl_dirs, cut_t, out):
    """hl_records over a task's segments; cut_t[i] = t0 of the next segment (dedup) or None."""
    steps, passes, pieces, starts, runs = [], [], [], [], []
    led = {}
    for i, h in enumerate(hl_dirs):
        c = cut_t[i]
        st = rcsv(os.path.join(h, "steps.csv")) or []
        drop = set()
        for r in st:
            t = tval(r)
            if c is not None and t is not None and t > c + 1e-12:
                drop.add(r.get("step"))
            else:
                steps.append(r)
        for r in rcsv(os.path.join(h, "passes.csv")) or []:
            if r.get("step") not in drop:
                passes.append(r)
        for r in rcsv(os.path.join(h, "pieces.csv")) or []:
            if r.get("step") not in drop:
                pieces.append(r)
        starts += rcsv(os.path.join(h, "start.csv")) or []
        for r in rcsv(os.path.join(h, "runs.csv")) or []:
            runs.append(r)
            try:
                for k, v in (json.loads(r.get("ledger_counts") or "{}") or {}).items():
                    led[k] = led.get(k, 0) + (num(v) or 0)
            except ValueError:
                pass
        ch = rjson(os.path.join(h, "checks.json"))
        if ch is not None:
            flat(ch, "hl.checks.seg%02d" % i, out)
    agg(steps, "hl.steps.", out, skip=("run",))
    for kind in ("full", "piece", "start"):
        agg([r for r in passes if r.get("kind") == kind], "hl.passes.%s." % kind, out, skip=("run", "kind"))
        out["hl.passes.%s.rows" % kind] = sum(1 for r in passes if r.get("kind") == kind)
    agg(pieces, "hl.pieces.", out, skip=("run",))
    agg(starts, "hl.start.", out, skip=("run",))
    agg(runs, "hl.runs.", out, skip=("ledger_counts",))
    for k in sorted(led):
        out["ledger.%s.total" % k] = led[k]
    n = len(steps)
    p_full = sum(num(r.get("passes")) or 0 for r in steps)
    p_pc = sum(num(r.get("passes_pieces")) or 0 for r in steps)
    svd = sum(1 for r in pieces if SVD in (r.get("reason") or ""))
    fb = sum(1 for r in steps if (r.get("outcome") or "").startswith("fallback") or (num(r.get("pieces")) or 0) > 0)
    out.update(counted_steps_dedup=n, passes_in_full_attempts_total=p_full, passes_in_pieces_total=p_pc,
               passes_total_hl=p_full + p_pc, undercount_svd_pieces=svd,
               passes_total_hl_dagger=("† undercount: %d SVD pieces" % svd) if svd else "",
               passes_total_StepRecord=p_full + p_pc + svd,
               passes_per_step_incl_pieces=(p_full + p_pc) / n if n else "",
               passes_per_step_StepRecord=(p_full + p_pc + svd) / n if n else "",
               passes_full_per_step=p_full / n if n else "", passes_pieces_per_step=p_pc / n if n else "",
               fallback_steps=fb, fallback_pct=100.0 * fb / n if n else "",
               f_plus_f_fd_total=led.get("f", 0) + led.get("f_fd", 0) if led else "")
    return n


def pa_task(td, case, label, camp, cfiles):
    out = dict(campaign=camp, case=case, task=label, layout="paper-anchored", path=td)
    m = rjson(os.path.join(td, "meta.json")) or {}
    flat({k: v for k, v in m.items() if k != "info"}, "meta", out)
    if "info" in m:
        flat(m["info"], "meta.info", out)
    flat(rjson(os.path.join(td, "end.json")) or {}, "end", out)
    for f in ("ckpt.json", "witness.json"):
        flat(rjson(os.path.join(td, f)) or {}, f.split(".")[0], out)
    agg(rjl(os.path.join(td, "series.jsonl")), "series.", out)
    agg(rjl(os.path.join(td, "lambda.jsonl")), "lambda.", out)
    segs = sorted(glob.glob(os.path.join(td, "seg_*")))
    t0s = [num((rjson(os.path.join(s, "start.json")) or {}).get("t0")) for s in segs]
    cut = [t0s[i + 1] if i + 1 < len(segs) else None for i in range(len(segs))]
    out["segments"] = len(segs)
    out["segments_resumed"] = sum(1 for s in segs if (rjson(os.path.join(s, "start.json")) or {}).get("resumed"))
    sj, wall = [], []
    for i, s in enumerate(segs):
        st = rjson(os.path.join(s, "start.json")) or {}
        flat(st, "seg%02d.start" % i, out)
        flat(rjson(os.path.join(s, "end.json")) or {}, "seg%02d.end" % i, out)
        for r in rjl(os.path.join(s, "steps.jsonl")):
            t = num(r.get("t"))
            if cut[i] is not None and t is not None and t > cut[i] + 1e-12:
                continue
            sj.append(r)
    counted = [r for r in sj if r.get("kind") not in ("start_ramp1d", "start")]
    agg(counted, "steps_jsonl.", out)
    agg([r for r in sj if r.get("kind") in ("start_ramp1d", "start")], "steps_jsonl.start.", out)
    w = [num(r.get("wall_s")) for r in counted if num(r.get("wall_s")) is not None]
    out["wall_per_step_s"] = sum(w) / len(w) if w else ""
    hl = [os.path.join(s, "hl_records") for s in segs if os.path.isdir(os.path.join(s, "hl_records"))]
    out["segments_with_hl_records"] = len(hl)
    cut_hl = [cut[i] for i, s in enumerate(segs) if os.path.isdir(os.path.join(s, "hl_records"))]
    if hl:
        hl_block(hl, cut_hl, out)
    case_common(out, case, label, cfiles, m)
    return out


def case_common(out, case, label, cfiles, m):
    ver, scaled, errs = cfiles.get("verify", {}).get(case), cfiles.get("scaled", {}), cfiles.get("errors", [])
    r = int(label[4:]) if label.startswith("rung") and label[4:].isdigit() else None
    if ver:
        flat({k: v for k, v in ver.items() if k not in ("herm",)}, "verify", out)
        if "herm" in ver:
            flat(ver["herm"], "verify.smoke_herm", out)
        dpr = ver.get("D_per_rung") or []
        if r is not None and r < len(dpr):
            out["D_diffusive_dt_rho_Lheat"] = dpr[r]
    if isinstance(scaled, dict) and case in scaled:
        flat(scaled[case], "scaled", out)
    meas = cfiles.get("measure", {}).get(case)
    if meas:
        flat(meas, "measure", out)
    out["cdl_candidate_diffusive_D"] = out.get("D_diffusive_dt_rho_Lheat", "")
    out["cdl_candidate_acoustic_cfl"] = m.get("cfl", m.get("acoustic_cfl_u0", ""))
    for e in errs:
        if e.get("case") != case or "t" not in e:
            continue
        t = "%g" % float(e["t"])
        er = e.get("rung")
        if (er == r and r is not None) or (er == "ref_floor" and label == "ref_h") or (str(er) == label):
            if "rel_l2" in e:
                out["err_t%s" % t] = e["rel_l2"]
            if "floor" in e:
                out["floor_t%s" % t] = e["floor"]
            for k, v in e.items():
                if k not in ("case", "t", "rung", "rel_l2", "floor"):
                    out["err_t%s.%s" % (t, k)] = v if not isinstance(v, (dict, list)) else json.dumps(v)


def hlk_task(td, case, label, camp):
    out = dict(campaign=camp, case=case, task=label, layout="hermLOCKED", path=td)
    for f in ("row.json", "summary.json", "solves_k_check.json"):
        flat(rjson(os.path.join(td, f)) or {}, f.split(".")[0], out)
    for f in sorted(glob.glob(os.path.join(td, "*.csv"))):
        name = os.path.basename(f)[:-4]
        rows = rcsv(f) or []
        if name == "errors":
            for i, r in enumerate(rows):
                for k, v in r.items():
                    out["errors.row%d.%s" % (i, k)] = v
            continue
        agg(rows, "task.%s." % name, out, skip=("arm", "case", "N"))
    m = rjson(os.path.join(td, "row.json")) or {}
    out["wall_per_step_s"] = ""
    hl_block([os.path.join(td, "hl_records")], [None], out)
    if os.path.isdir(os.path.join(td, "hl_records_v2")):
        tmp = {}
        hl_block([os.path.join(td, "hl_records_v2")], [None], tmp)
        for k, v in tmp.items():
            out["hl2." + (k[3:] if k.startswith("hl.") else k)] = v
    out["cdl_candidate_diffusive_D"] = ""
    out["cdl_candidate_acoustic_cfl"] = m.get("acoustic_cfl_u0", "")
    if "dt" in m and "h_rk3" in m:
        out["dt_over_h_rk3"] = num(m["dt"]) / num(m["h_rk3"]) if num(m["h_rk3"]) else ""
    return out


def campaign_files(root):
    cf = {"verify": {}, "measure": {}, "scaled": rjson(os.path.join(root, "scaled.json")) or {}, "errors": []}
    for v in glob.glob(os.path.join(root, "smoke", "*", "verify.json")):
        cf["verify"][os.path.basename(os.path.dirname(v))] = rjson(v) or {}
    for v in glob.glob(os.path.join(root, "smoke", "*", "measure.json")):
        cf["measure"][os.path.basename(os.path.dirname(v))] = rjson(v) or {}
    for e in ("errors_2d.json", "errors_3d.json"):
        cf["errors"] += [x for x in (rjson(os.path.join(root, "report", e)) or []) if isinstance(x, dict)]
    return cf


def fmt(v):
    if v is None or v == "":
        return ""
    if isinstance(v, float):
        return "%.6g" % v
    s = str(v).replace("|", "/").replace("\n", " ")
    return s[:200]


def main(argv):
    outd, specs = argv[0], argv[1:]
    os.makedirs(outd, exist_ok=True)
    rows, covered = [], []
    for sp in specs:
        kind, root = sp.split(":", 1)
        camp = os.path.basename(root.rstrip("/")) if kind == "pa" else "hermlocked3d/" + os.path.basename(root.rstrip("/"))
        if kind == "pa":
            cf = campaign_files(root)
            for cd in sorted(glob.glob(os.path.join(root, "runs", "*"))):
                for td in sorted(glob.glob(os.path.join(cd, "*"))):
                    if os.path.isdir(td):
                        rows.append(pa_task(td, os.path.basename(cd), os.path.basename(td), camp, cf))
                        print("task", camp, os.path.basename(cd), os.path.basename(td), flush=True)
        else:
            for arm in sorted(glob.glob(os.path.join(root, "*"))):
                if os.path.basename(arm).lower().startswith("hermes"):
                    continue
                for h in sorted(glob.glob(os.path.join(arm, "*", "*", "*", "hl_records"))):
                    td = os.path.dirname(h)
                    p = td[len(arm) + 1:].split(os.sep)
                    rows.append(hlk_task(td, p[0], "%s/%s/%s" % (os.path.basename(arm), p[1], p[2]), camp))
                    print("task", camp, p[0], rows[-1]["task"], flush=True)
        covered.append("%s (%s)" % (camp, kind))
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    for k in EXPECTED:
        if k not in cols:
            cols.append(k)
    with open(os.path.join(outd, "HERM_FULL_TABLES_all_columns.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    cases = {}
    for r in rows:
        cases.setdefault((r["campaign"], r["case"]), []).append(r)
    index = []
    for (camp, case), rs in sorted(cases.items()):
        name = "%s__%s.md" % (camp.replace("/", "_"), case)
        filled = [c for c in cols if any(fmt(r.get(c)) != "" for r in rs)]
        empty = [c for c in cols if c not in filled]
        L = ["# HERM full record table: %s, case %s" % (camp, case), "",
             "Every field recorded for this case (rows = fields, columns = tasks; the all-columns csv has rows = tasks).",
             "Per-step fields are mean / min / max / total over the counted steps (requeue duplicates dropped);",
             "categorical fields are value counts.  `cdl`: not a recorded field name; the two candidates are",
             "cdl_candidate_diffusive_D (D = dt x rho(L_heat), the diffusive CFL) and cdl_candidate_acoustic_cfl.",
             "† passes_total_hl undercounts by one per SVD-failed piece (rec.py:269); passes_total_StepRecord is beside it.",
             "hl2.*: the hermLOCKED re-derived tables hl_records_v2 (same columns as hl_records; values may differ).", ""]
        L.append("| field | " + " | ".join(r["task"] for r in rs) + " |")
        L.append("|---|" + "---|" * len(rs))
        L.append("| sources NOT read (why) | " + " | ".join([NOT_READ] + [""] * (len(rs) - 1)) + " |")
        for c in filled:
            L.append("| %s | " % c + " | ".join(fmt(r.get(c)) for r in rs) + " |")
        L += ["", "## Not recorded for this case (%d fields recorded elsewhere or expected, empty here)" % len(empty), ""]
        L += ["- %s" % c for c in empty]
        with open(os.path.join(outd, name), "w", encoding="utf-8") as fh:
            fh.write("\n".join(L) + "\n")
        index.append(dict(campaign=camp, case=case, md=name, tasks=[r["task"] for r in rs], fields_recorded=len(filled),
                          not_recorded=empty))
    json.dump(dict(covered=covered, n_tasks=len(rows), n_columns=len(cols), cases=index),
              open(os.path.join(outd, "INDEX.json"), "w", encoding="utf-8"), indent=1)
    print("covered:", covered, "tasks", len(rows), "columns", len(cols), "cases", len(index))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
