"""cs_report.py -- the conduction-sweep tables over kappa0 (no jax), AFTER wp_report5b.py + wp_report6.py ran on this run
(report/runs_all.csv, report/equal_error_envelope.csv, report/pareto_fronts.csv of the new cases).  Joins the endpoint
records (staged copies under RUN/inputs/, sha-listed at staging), every row labelled:
  TGV 0.05 / KH 0.003   wp16 run_1 HERM + HERMES rows and envelope ('endpoint: wp16 run_1 (the parent case)')
  TGV 1.242             the old conduction Taylor-Green HERM rows (g10s stop rule, no HERMES; eps + wall only, never
                        priced on V2 here) ('endpoint: TGC_64, older g10s rule, no HERMES')
  KH 1.242              'not run'
Every NEW kappa0 row carries outside_net_training = True (the round-5 champion was trained on KHr_64 / TGVL_64 only).
Outputs (report/): kappa_runs.csv (one row per run, every flow / kappa0), kappa_envelope.csv (cost at equal error on the
Pareto lower envelope, both norms, HERMES / HERM, measured net price HEADLINE, arithmetic UNRELIABLE beside),
qprobe.csv joined with kappa0 (q_probe_kappa.csv), summary_kappa.md.
    python -B cs_report.py --out RUN"""
import argparse
import csv
import glob
import json
import os

import cs_case as CC

COLS = ("flow", "kappa0", "case", "source", "outside_net_training", "arm", "N", "dt_over_h_rk3", "completed", "status",
        "eps_scheme", "eps_rel_l2", "C_measured_nn", "C_arith_nn", "passes_per_step", "full_rejected", "n_full_attempts",
        "n_pieces", "net_calls", "wall_s", "wall_process_run_s", "rc", "flags", "dir")
ARITH = "C_arith_nn = arithmetic net price (UNRELIABLE: axpy slope fitted on launch-floor timings)"


def rcsv(p):
    try:
        return list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    except OSError:
        return []


def wcsv(p, rows, cols):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def kappa_of(case):
    if case in CC.CASES:
        return CC.CASES[case]["flow"], CC.CASES[case]["kappa0"], True, "new (this job)"
    if case == "KHr_64":
        return "KH", 0.003, False, "endpoint: wp16 run_1 (the parent case, kappa0 3e-3)"
    if case == "TGVL_64":
        return "TGV", 0.05, False, "endpoint: wp16 run_1 (the parent case, kappa0 0.05)"
    if case == "TGC_64":
        return "TGV", 1.242, True, "endpoint: TGC_64 old record (older g10s stop rule, no HERMES; not priced on V2)"
    return None, None, None, "?"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    R = os.path.join(a.out, "report")
    I = os.path.join(a.out, "inputs")
    rows = []
    for src, p in (("new", os.path.join(R, "runs_all.csv")), ("wp16", os.path.join(I, "wp16_runs_all.csv"))):
        for r in rcsv(p):
            if r.get("arm") not in ("HERM", "HERMES"):
                continue
            fl, k, out_, lab = kappa_of(r["case"])
            if fl is None:
                continue
            rows.append(dict(r, flow=fl, kappa0=k, outside_net_training=out_ if r["arm"] == "HERMES" else "",
                             source=lab))
    for p in sorted(glob.glob(os.path.join(I, "tgc_g10s", "TGC_64_N*.json"))):
        r = json.load(open(p))
        rows.append(dict(flow="TGV", kappa0=1.242, case="TGC_64", source=kappa_of("TGC_64")[3], arm="HERM (g10s)",
                         N=r.get("N"), dt_over_h_rk3=r.get("dt_over_h_rk3"), completed=r.get("completed"),
                         status=r.get("status"), eps_scheme=r.get("err_T_scheme_norm"), eps_rel_l2=r.get("err_T_rel_l2"),
                         wall_s=r.get("wall_single_s"), flags="g10s stop rule (older than g10p); no HERMES", dir=p))
    for fl, k in (("KH", 1.242),):
        rows.append(dict(flow=fl, kappa0=k, case="-", source="not run", arm="-", status="not run"))
    rows.sort(key=lambda r: (r["flow"], float(r["kappa0"]), r.get("arm") or "", int(float(r.get("N") or 0))))
    wcsv(os.path.join(R, "kappa_runs.csv"), rows, COLS)
    env = []
    for src, p in (("new", os.path.join(R, "equal_error_envelope.csv")),
                   ("wp16", os.path.join(I, "wp16_equal_error_envelope.csv"))):
        for e in rcsv(p):
            fl, k, out_, lab = kappa_of(e.get("case"))
            if fl is None:
                continue
            env.append(dict(e, flow=fl, kappa0=k, outside_net_training=out_, source=lab))
    env.sort(key=lambda e: (e["flow"], float(e["kappa0"])))
    ecols = ["flow", "kappa0", "source", "outside_net_training"] + [c for c in (list(env[0].keys()) if env else [])
                                                                    if c not in ("flow", "kappa0", "source",
                                                                                 "outside_net_training")]
    wcsv(os.path.join(R, "kappa_envelope.csv"), env, ecols)
    q = []
    for r in rcsv(os.path.join(R, "qprobe.csv")):
        fl, k, _o, _l = kappa_of(r["case"])
        q.append(dict(r, flow=fl, kappa0=k))
    q.sort(key=lambda r: (r["flow"] or "", float(r["kappa0"] or 0), int(r["N"]), r["which"], int(r["depth"])))
    if q:
        wcsv(os.path.join(R, "q_probe_kappa.csv"), q, ["flow", "kappa0"] + [c for c in q[0] if c not in ("flow", "kappa0")])
    md = ["# Conduction-strength sweep: HERM vs HERMES over kappa0", "",
          "Every new kappa0 is OUTSIDE the net's training range (round-5 champion trained on KHr_64 / TGVL_64 only).",
          "Costs: V2 component table of each case, f-equivalents, start + bookkeeping excluded; headline = MEASURED net "
          "price (nzm projection included). %s, shown beside only." % ARITH, "",
          "## Runs (every flow, kappa0, arm, N)", "",
          "| flow | kappa0 | arm | N | dt/h | eps scheme | eps rel l2 | C measured | C arith (UNRELIABLE) | passes/step |"
          " full rej | pieces | net calls | source |", "|" + "---|" * 14]
    def g(v):
        try:
            return "%.3g" % float(v)
        except (TypeError, ValueError):
            return "-" if v in (None, "") else str(v)
    for r in rows:
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["flow"], r["kappa0"], r.get("arm"), r.get("N", "-"), g(r.get("dt_over_h_rk3")), g(r.get("eps_scheme")),
            g(r.get("eps_rel_l2")), g(r.get("C_measured_nn")), g(r.get("C_arith_nn")), g(r.get("passes_per_step")),
            r.get("full_rejected", "-"), r.get("n_pieces", "-"), r.get("net_calls", "-"), r["source"]))
    with open(os.path.join(R, "summary_kappa.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("[cs_report] %d run rows, %d envelope rows, %d q rows -> %s" % (len(rows), len(env), len(q), R), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
