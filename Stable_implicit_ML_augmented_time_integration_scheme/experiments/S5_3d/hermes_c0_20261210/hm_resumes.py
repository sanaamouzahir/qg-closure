"""hm_resumes.py -- resume boundaries of a self-requeued run, reconstructed from its segment logs (post only, additive;
coordinator 11 Dec).  Both the HERM C0 campaign run (pa_run child_herm: seg_XX/start.json + steps.jsonl with STEP_KEYS
rows, kind start_ramp1d / three_step, t = END of the step) and the HERMES C0 run (hm_c0_run child: seg_XX/start.json +
steps.jsonl rows row=start/step, t = START of the step, dt) resume the same way: from the rolling 0.1 checkpoint with
the start ramp (no predictor history).  So at every resume boundary:
  ramp rows       the start-ramp record(s) of a resumed segment (the restart ramp, not a locked step)
  superseded      rows of segment i whose step ENDS after segment i+1's restart time t0: they were computed, then thrown
                  away by the resume and computed again (a plain concatenation counts them twice)
  post window     the first W full steps after a resumed ramp (W = --window, default 5): flagged so tables can drop them
Writes, per task folder, into --out/<label>/: resumes.json (per segment: index, resumed, t0, k0, job, restart, rows,
ramp rows with t, superseded count and t range, post-window t) and steps.csv (every row: seg, t_end, ramp, superseded,
post_index, npass, fallback, f), and one table: steps / passes per step / fallback % / f for
  as_logged (every row, as earlier summaries counted), dedup (superseded removed), dedup_no_ramp (also the resumed ramps),
  dedup_no_ramp_no_window (also the post-resume window).
ONE DEFINITION for HERM and HERMES rows (incident 11 Dec, RECONCILE_HERM_C0.md):
  passes of a step = EVERY pass the step made after the start: the accepted full attempt + rejected full attempts +
                     fallback pieces (HERMES: StepRecord.n_passes = len(rec.passes), every pass event of the step; HERM:
                     hl_records/steps.csv passes + passes_pieces of the same step -- NOT pa_run's steps.jsonl npass,
                     which is the accepted attempt only)
  f of a step      = f + f_fd ledger calls, every bucket (one pass = one f + one FD J.f = one f_fd; HERMES: the step
                     ledger; HERM: hl_records/ledger_by_step.json -- NOT pa_run's steps.jsonl n_f, which is f only)
  A HERM segment without hl_records/steps.csv + ledger_by_step.json is an error (never a silent second definition).
Usage: python hm_resumes.py --task DIR --label NAME --out DIR [--window 5]   (several --task/--label pairs allowed)"""
import argparse
import csv
import glob
import json
import os


def rjson(p):
    with open(p) as fh:
        return json.load(fh)


def rows_of(p):
    out = []
    with open(p) as fh:
        for line in fh:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                        # a line cut by a kill
    return out


def f_all(led):
    return sum(int(n) for op, n in (led or {}).items()
               if op in ("f", "f_fd") or op.endswith("|f") or op.endswith("|f_fd"))


def herm_side(seg):
    """HERM (pa_run) segment: per-step all-pass counts and f + f_fd from the segment's hl_records tables"""
    hd = os.path.join(seg, "hl_records")
    sp, lp = os.path.join(hd, "steps.csv"), os.path.join(hd, "ledger_by_step.json")
    if not (os.path.isfile(sp) and os.path.isfile(lp)):
        raise RuntimeError("HERM segment %s has no hl_records steps.csv + ledger_by_step.json" % seg)
    with open(sp) as fh:
        st = list(csv.DictReader(fh))
    L = rjson(lp)
    steps = L["steps"]
    led = [json.loads(steps[str(i)]) if isinstance(steps[str(i)], str) else steps[str(i)] for i in range(len(steps))]
    start = json.loads(L["start"]) if isinstance(L["start"], str) else L["start"]
    return [int(x["passes"] or 0) + int(x["passes_pieces"] or 0) for x in st], [f_all(x) for x in led], f_all(start)


def norm(r):
    """one row -> (fmt, ramp, full, t_end, npass, fallback, f); HERM npass / f are replaced in one() from hl_records"""
    if "row" in r:                                          # HERMES (hm_c0_run child; StepRecord.as_row + k, row)
        ramp = r.get("row") == "start"
        t0, dt = r.get("t"), r.get("dt")
        t_end = None if t0 is None else float(t0) + (0.0 if ramp or dt is None else float(dt))
        npass = r.get("n_passes")
        fb = r.get("decision") == "fallback"
        return "hermes", ramp, (not ramp), t_end, npass, fb, f_all(r.get("ledger"))
    ramp = str(r.get("kind") or "").startswith("start") or r.get("start") is not None
    return ("herm", ramp, (not ramp), None if r.get("t") is None else float(r["t"]), r.get("npass"),
            bool(r.get("substep_fallback")), int(r.get("n_f") or 0))


def table(rows):
    full = [x for x in rows if x["full"]]
    n = len(full)
    p = sum(int(x["npass"] or 0) for x in full)
    fb = sum(1 for x in full if x["fallback"])
    return dict(steps=n, ramp_rows=sum(1 for x in rows if x["ramp"]), passes=p,
                passes_per_step=(p / n if n else None), fallback_steps=fb, fallback_pct=(100.0 * fb / n if n else None),
                f=sum(int(x["f"]) for x in rows))


def one(task, label, out, window):
    segs = sorted(glob.glob(os.path.join(task, "seg_*")))
    info, allrows = [], []
    starts = [rjson(os.path.join(s, "start.json")) if os.path.isfile(os.path.join(s, "start.json")) else {} for s in segs]
    for i, s in enumerate(segs):
        st = starts[i]
        t_next = float(starts[i + 1]["t0"]) if i + 1 < len(segs) and "t0" in starts[i + 1] else None
        p = os.path.join(s, "steps.jsonl")
        raw = rows_of(p) if os.path.isfile(p) else []
        resumed = bool(st.get("resumed"))
        post_i, seen_ramp = 0, False
        rows = []
        hs, i_full = None, 0
        if raw and "row" not in raw[0]:
            hs = herm_side(s)
            if len(hs[0]) != sum(1 for r in raw if not norm(r)[1]) or len(hs[1]) != len(hs[0]):
                raise RuntimeError("HERM segment %s: steps.jsonl and hl_records step counts differ" % s)
        for r in raw:
            fmt, ramp, full, t_end, npass, fb, f = norm(r)
            if hs is not None:
                if ramp:
                    npass, f = None, hs[2]
                else:
                    npass, f = hs[0][i_full], hs[1][i_full]
                    i_full += 1
            sup = bool(t_next is not None and t_end is not None and t_end > t_next + 1e-9)
            pi = None
            if ramp:
                seen_ramp = True
            elif resumed and seen_ramp and post_i < window:
                post_i += 1
                pi = post_i
            rows.append(dict(seg=i, t_end=t_end, ramp=ramp, full=full, superseded=sup, post_index=pi, npass=npass,
                             fallback=fb, f=f, resumed_seg=resumed))
        sup_rows = [x for x in rows if x["superseded"]]
        info.append(dict(seg=i, folder=os.path.basename(s), resumed=resumed, t0=st.get("t0"), k0=st.get("k0"),
                         job=st.get("job"), restart=st.get("restart"), rows=len(rows),
                         ramp_rows=[dict(t_end=x["t_end"], f=x["f"]) for x in rows if x["ramp"]],
                         superseded=len(sup_rows),
                         superseded_t=([sup_rows[0]["t_end"], sup_rows[-1]["t_end"]] if sup_rows else None),
                         post_window_t=[x["t_end"] for x in rows if x["post_index"]]))
        allrows += rows
    dedup = [x for x in allrows if not x["superseded"]]
    no_ramp = [x for x in dedup if not (x["ramp"] and x["resumed_seg"])]
    no_win = [x for x in no_ramp if not x["post_index"]]
    tabs = dict(as_logged=table(allrows), dedup=table(dedup), dedup_no_ramp=table(no_ramp),
                dedup_no_ramp_no_window=table(no_win))
    d = os.path.join(out, label)
    os.makedirs(d, exist_ok=True)
    res = dict(task=os.path.abspath(task), label=label, window=window, n_segments=len(segs),
               definition="passes = every pass after the start (accepted + rejected full attempts + pieces); "
                          "f = f + f_fd ledger calls incl. the start (RECONCILE_HERM_C0.md)",
               n_resumes=sum(1 for x in info if x["resumed"]), segments=info, tables=tabs,
               note="ramp rows of the FIRST segment (t = 0 start) are kept in every table; only resumed ramps are dropped")
    with open(os.path.join(d, "resumes.json"), "w", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    keys = ("seg", "t_end", "ramp", "superseded", "post_index", "npass", "fallback", "f")
    with open(os.path.join(d, "steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(keys)
        for x in allrows:
            w.writerow([x[k] for k in keys])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", action="append", required=True)
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=5)
    a = ap.parse_args(argv)
    if len(a.task) != len(a.label):
        raise SystemExit("one --label per --task")
    summ = {}
    for t, l in zip(a.task, a.label):
        r = one(t, l, a.out, a.window)
        summ[l] = dict(n_resumes=r["n_resumes"], **{k: v for k, v in r["tables"].items()})
    with open(os.path.join(a.out, "resumes_summary.json"), "w", newline="\n") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
