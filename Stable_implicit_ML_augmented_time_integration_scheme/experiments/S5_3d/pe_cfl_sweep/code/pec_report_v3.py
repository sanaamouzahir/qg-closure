"""pec_report_v3.py -- ADDITIVE fix of the sweep's tables (incident 13 Nov; pec_report.py is NOT edited).

What pec_report.py got wrong on g10p rows (job 28922344: every q_map blank, every rejection count 0, every verdict
'net needed'):
  1. the per-pass rate of a g10p full attempt is stored as 'clean_rate' (and 'raw_rate'), not 'q_phi_uncapped' /
     'q_phi' / 'rate_tested' / 'q_D' (the g10 / g10s keys pec_report reads) -> q per pass kind and q_map were empty;
  2. g10p counts a rejected full attempt in the step's fallback reason ('StepFail: v3: the attempt was rejected
     (rate_gt1) ...'), not in counters['n_reject_rate_gt1'] (0 on every g10p row) -> rejections read 0.
This wrapper re-binds pec_report.attempt_q (the same rule, the g10p key added: q = clean_rate, else raw_rate, else the
old keys) and wraps cell_of so the rejection counts come from the steps (rate > 1: a fallback reason with 'rate_gt1';
pass cap: with 'cap'; counter values kept beside them as counter_*), then recomputes both verdicts.  Every other column,
file and rule is pec_report's.  Output: <out>/tables_v3/ by default (the old tables stay as written).
GATE (machine check, 2nd-occurrence rule): exit 3 when cells exist and EVERY q_map is blank (a key mismatch again).
    python -B pec_report_v3.py --out OUT [--out OUT2] --case-root CR --price-root PR [--tables DIR] [--final]"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import pec_report as PR  # noqa: E402

Q_KEYS = ("clean_rate", "raw_rate", "q_phi_uncapped", "q_phi", "rate_tested", "q_D")
RULE = ("q = clean_rate (g10p), else raw_rate, else q_phi_uncapped / q_phi / rate_tested / q_D; rejections: a step whose "
        "fallback reason contains 'rate_gt1' (rate > 1) or 'cap' (pass cap) -- g10p records them there")


def q_of(p):
    for k in Q_KEYS:
        v = p.get(k)
        if PR.fin(v):
            return float(v)
    return None


def attempt_q_v3(row):
    """pec_report.attempt_q with the g10p rate key"""
    import statistics as st
    q1, q2, qmap_att, qp = [], [], [], []
    for s in row.get("steps_detail") or []:
        for at in s.get("attempts") or []:
            v = []
            for p in at.get("passes") or []:
                k = int(p.get("k") or 0)
                q = q_of(p)
                if k < 1 or q is None:
                    continue
                (q1 if k == 1 else q2).append(q)
                v.append(q)
            if v:
                qmap_att.append(st.median(v))
        for pc in s.get("pieces") or []:
            for g in pc.get("gate") or []:
                try:
                    k, q = int(g[0]), g[1]
                except (TypeError, ValueError, IndexError):
                    continue
                if k >= 1 and PR.fin(q):
                    qp.append(float(q))
            if not pc.get("gate"):
                for q in pc.get("rates") or []:
                    if PR.fin(q):
                        qp.append(float(q))
    return q1, q2, qmap_att, qp


def step_rejections(row):
    rgt = cap = fb = 0
    for s in row.get("steps_detail") or []:
        r_ = " ".join(str(s.get(k) or "") for k in ("fallback_reason", "attempt_reason"))
        if s.get("fell_back"):
            fb += 1
        if "rate_gt1" in r_:
            rgt += 1
        elif "cap" in r_.lower():
            cap += 1
    return rgt, cap, fb


_CELL = PR.cell_of


def cell_of_v3(r, rec, ref, price_root, tables, write_detail=True, outs=None, recs=None):
    c = _CELL(r, rec, ref, price_root, tables, write_detail, outs, recs)
    rgt, cap, fb = step_rejections(r)
    c.update(counter_reject_rate_gt1_as_stored=c.get("rejections_rate_gt1"),
             counter_reject_cap_as_stored=c.get("rejections_pass_cap"),
             rejections_rate_gt1=max(rgt, int(c.get("rejections_rate_gt1") or 0)),
             rejections_pass_cap=max(cap, int(c.get("rejections_pass_cap") or 0)),
             fallback_steps_v3=fb, fallback_frac_v3=(fb / c["n_steps"]) if c.get("n_steps") else None,
             rejection_rate_per_step=(max(rgt, int(c.get("rejections_rate_gt1") or 0)) / c["n_steps"])
             if c.get("n_steps") else None, report_v3_rule=RULE)
    c.update(PR.verdicts(c))
    return c


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tables" not in argv:
        o = argv[argv.index("--out") + 1]
        argv += ["--tables", os.path.join(o, "tables_v3")]
    PR.attempt_q = attempt_q_v3
    PR.cell_of = cell_of_v3
    rc = PR.main(argv)
    import csv
    t = argv[argv.index("--tables") + 1]
    p = os.path.join(t, "cells_all_columns.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8"))) if os.path.exists(p) else []
    if rows and not any(PR.fin(x.get("q_map")) for x in rows):
        print("[pec_report_v3] GATE FAIL: %d cells, every q_map blank (rate key mismatch)" % len(rows), flush=True)
        return 3
    nh = sum(1 for x in rows if x.get("verdict_strict") == "HERM enough")
    print("[pec_report_v3] %d cells, q_map present on %d, strict 'HERM enough' %d -> %s" % (
        len(rows), sum(1 for x in rows if PR.fin(x.get("q_map"))), nh, t), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
