"""ht_extract_c0.py -- HERM per-pass rows of a REUSED pa_run HERM run (the paper-anchored campaign's C0 rungs 0..3,
campaign_2d_2, job 32038445; HERM there ran WITHOUT ht_run's pass recorder) from its own records: every
runs/C0/rung<i>/seg_XX/hl_records/hl_rec.json (hermlocked_rec, written by pa_run.write_records) -> the SAME columns as
ht_run's ht_passes.csv (att, t1, h, attempt, k, nd, nD, q, q_d, q_D, q_gate, fired, nc_l2raw, act, test, phi_pre) + the
step columns (step, step_t, outcome, wall_s from that segment's steps.jsonl).  No jax, no numpy.
Mapping (hl_rec.attempts = the full-step attempts in order, one per ht 'begin' event):
  att = attempt index + 1 (per segment, as ht's recorder per process); t1, h = the attempt's; attempt = 'main' (the locked
  v3 scheme makes one attempt per full step, no retry; ht's recorder reads 'main'); per pass k, nd = d (= the |d_k| the
  stop read), q = raw_rate (the stop rate), fired 0; act on the deciding pass = 'stop' (attempt ok) | 'reject' (not ok),
  test = the pass's test; one end row per attempt: k -1, act 'end', test = the deciding test (else the v3 reason).
  HERM-only columns nD, q_d, q_D, q_gate, nc_l2raw, phi_pre stay empty (as ht's HERM rows).
    python ht_extract_c0.py seg --seg SEGDIR [--out CSV]            one segment -> CSV (default SEGDIR/ht_passes_extracted.csv)
    python ht_extract_c0.py run --run RUNGDIR [--out CSV]           every seg_XX of a rung (seg column added)
    python ht_extract_c0.py compare --a CSV --b CSV                  equal on the HERM columns (full-step rows; ht_passes.csv
                                                                     also holds piece rows since 7 Dec)? exit 0 yes, 1 no"""
import argparse
import csv
import glob
import json
import os
import sys

PASS_COLS = ["att", "t1", "h", "attempt", "k", "nd", "nD", "q", "q_d", "q_D", "q_gate", "fired", "nc_l2raw", "act", "test",
             "phi_pre"]
STEP_COLS = ["step", "step_t", "outcome", "wall_s"]
HERM_COLS = ["att", "t1", "h", "attempt", "k", "nd", "q", "fired", "act", "test"]


def fmt(v):
    return "%.10g" % v if isinstance(v, float) else ("" if v is None else v)


def seg_rows(seg):
    rec = json.load(open(os.path.join(seg, "hl_records", "hl_rec.json"), encoding="utf-8"))["rec"]
    walls = {}
    sj = os.path.join(seg, "steps.jsonl")
    if os.path.isfile(sj):
        for line in open(sj):
            r = json.loads(line)
            if r.get("t") is not None and r.get("kind") != "start_ramp1d":
                walls[repr(float(r["t"]))] = r.get("wall_s")
    step_of = {}
    for s in rec.get("steps", []):
        for ai in s.get("atts", []):
            step_of[ai] = s
    rows = []
    for n, a in enumerate(rec.get("attempts", [])):
        s = step_of.get(n) or {}
        base = dict(att=n + 1, t1=float(a["t1"]), h=float(a["h"]), attempt="main", step=s.get("step"),
                    step_t=(None if s.get("t") is None else float(s["t"])), outcome=s.get("outcome"),
                    wall_s=walls.get(repr(float(s["t"]))) if s.get("t") is not None else None)
        ps = a.get("passes") or []
        dec = None
        for i, p in enumerate(ps):
            r = dict(base, k=int(p["k"]), nd=(None if p.get("d") is None else float(p["d"])),
                     q=(None if p.get("raw_rate") is None else float(p["raw_rate"])), fired=0)
            if p.get("test") is not None:
                r["act"] = "stop" if a.get("ok") else "reject"
                r["test"] = p["test"]
                dec = p["test"]
            rows.append(r)
        rows.append(dict(base, k=-1, act="end", test=(dec if dec is not None else (a.get("v3_reason") or a.get("reason"))),
                         fired=0, q=None))
    return rows


def write(rows, path, extra=()):
    cols = PASS_COLS + STEP_COLS + list(extra)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    return path


def compare(pa, pb, cols=HERM_COLS):
    full = lambda r: (r.get("kind") or "full") == "full"           # noqa: E731  ht_passes.csv carries piece rows too
    A = [r for r in csv.DictReader(open(pa, newline="")) if full(r)]
    B = [r for r in csv.DictReader(open(pb, newline="")) if full(r)]
    diff = []
    if len(A) != len(B):
        diff.append("rows %d != %d" % (len(A), len(B)))
    for i, (x, y) in enumerate(zip(A, B)):
        for c in cols:
            if (x.get(c) or "") != (y.get(c) or ""):
                diff.append("row %d col %s: %r != %r" % (i, c, x.get(c), y.get(c)))
    return dict(rows_a=len(A), rows_b=len(B), cols=cols, n_diff=len(diff), diff=diff[:20])


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("seg")
    s.add_argument("--seg", required=True)
    s.add_argument("--out", default=None)
    r = sp.add_parser("run")
    r.add_argument("--run", required=True)
    r.add_argument("--out", default=None)
    c = sp.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "seg":
        rows = seg_rows(a.seg)
        p = write(rows, a.out or os.path.join(a.seg, "ht_passes_extracted.csv"))
        print("%d rows -> %s" % (len(rows), p))
        return 0
    if a.cmd == "run":
        rows = []
        for seg in sorted(glob.glob(os.path.join(a.run, "seg_*"))):
            if os.path.isfile(os.path.join(seg, "hl_records", "hl_rec.json")):
                rows += [dict(r, seg=os.path.basename(seg)) for r in seg_rows(seg)]
        p = write(rows, a.out or os.path.join(a.run, "ht_passes_extracted.csv"), extra=("seg",))
        print("%d rows -> %s" % (len(rows), p))
        return 0
    res = compare(a.a, a.b)
    print(json.dumps(res, indent=1))
    return 0 if res["n_diff"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
