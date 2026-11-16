"""wp_runtable.py -- ONE per-run table per flow (Sanaa 16 Nov): every run of HERM, HERMES and each comparator family at
every N, from the stored records of the work-precision run folder and the report's runs_all.csv (wp_report5b output:
costs are read from there, never re-derived).  Writes report/runs_table_<case>.csv and .md.  Missing = 'not recorded'.

Definitions (HERM / HERMES; from passes.csv / pieces.csv / steps.csv / summary.json of each run):
  full acc / rej        summary n_full_attempts - full_attempts_rejected / full_attempts_rejected
  dt/2 ... dt/16        pieces.csv rows by h/dt: accepted (ok True) / rejected (ok False)
  passes                steps.csv passes_total per step: mean, max; total = summary passes_total
  q_k                   passes.csv column q_phi over FULL-step passes (kind full): median, max
  rho                   passes.csv column q_D (contraction rate |D_k|/|D_k-1| as applied) over FULL-step passes
  at stop               pass rows with a stop: median D (the update norm = the error estimate the stop reads),
                        median floor_thr (the stop-test threshold), median theta_val; stop kinds counted
  gate skips            sum of passes.csv g1_net_skipped (HERM: no net -> 'n/a (no net)')
  pass-cap hits         summary n_reject_cap
  max halving depth     max pieces.csv depth + 1 (1 = dt/2)
Comparators (N<k>.json + N<k>_solves_k.csv): steps, stages = f evaluations (ledger f) and per step, shifted solves =
ledger solve_r + solve_c, GMRES its = ledger gmres_it_r + gmres_it_c (total), per solve mean / max from the solves_k
records (k + nA_r0, the quantity the ledger check sums), stability flag from <family>/<case>/stability.json (explicit RK).
Usage: wp_runtable.py --out RUN"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import sys

NR = "not recorded"
CASES = ("KHr_64", "TGVL_64")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def rj(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def rcsv(p):
    try:
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return None


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def mx(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def g(x, f="%.4g"):
    if x is None:
        return NR
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f % x


def solver_detail(d):
    out = {}
    sm = rj(os.path.join(d, "summary.json")) or {}
    ps = rcsv(os.path.join(d, "passes.csv"))
    pc = rcsv(os.path.join(d, "pieces.csv"))
    st = rcsv(os.path.join(d, "steps.csv"))
    nfa, nfr = sm.get("n_full_attempts"), sm.get("full_attempts_rejected")
    out["full_accepted"] = (nfa - nfr) if isinstance(nfa, int) and isinstance(nfr, int) else NR
    out["full_rejected"] = nfr if nfr is not None else NR
    for j in range(1, 5):
        out["dt/%d_acc" % 2 ** j] = out["dt/%d_rej" % 2 ** j] = NR if pc is None else 0
    deeper = 0
    if pc is not None:
        for r in pc:
            h = fnum(r.get("h_over_dt"))
            j = int(round(-math.log2(h))) if h else None
            k = "dt/%d" % 2 ** j if j else None
            ok = str(r.get("ok")) == "True"
            if k and j <= 4:
                out[k + ("_acc" if ok else "_rej")] += 1
            else:
                deeper += 1
        out["max_halving_depth"] = (max(int(r["depth"]) for r in pc) + 1) if pc else 0
    else:
        out["max_halving_depth"] = NR
    out["pieces_deeper_than_dt/16"] = deeper if pc is not None else NR
    if st is not None:
        pt = [fnum(r.get("passes_total")) for r in st]
        out["passes_mean_per_step"] = (sum(x for x in pt if x is not None) / len(pt)) if pt else None
        out["passes_max_per_step"] = mx(pt)
    else:
        out["passes_mean_per_step"] = out["passes_max_per_step"] = NR
    out["passes_total"] = sm.get("passes_total", NR)
    if ps is not None:
        full = [r for r in ps if r.get("kind") == "full"]
        qk = [fnum(r.get("q_phi")) for r in full]
        rho = [fnum(r.get("q_D")) for r in full]
        out["q_k_median_full"], out["q_k_max_full"] = med(qk), mx(qk)
        out["rho_median_full"], out["rho_max_full"] = med(rho), mx(rho)
        stp = [r for r in ps if r.get("stop") not in ("", None, "0", "False", "None")]
        out["D_at_stop_median"] = med([fnum(r.get("D")) for r in stp])
        out["stop_threshold_at_stop_median"] = med([fnum(r.get("floor_thr")) for r in stp])
        out["theta_val_at_stop_median"] = med([fnum(r.get("theta_val")) for r in stp])
        kinds = {}
        for r in stp:
            kinds[r["stop"]] = kinds.get(r["stop"], 0) + 1
        out["stop_kinds"] = json.dumps(kinds, sort_keys=True)
        sk = [r.get("g1_net_skipped") for r in ps]
        out["gate_skips"] = sum(int(x) for x in sk if x not in ("", None)) if any(x not in ("", None) for x in sk) \
            else "n/a (no net)"
    else:
        for k in ("q_k_median_full", "q_k_max_full", "rho_median_full", "rho_max_full", "D_at_stop_median",
                  "stop_threshold_at_stop_median", "theta_val_at_stop_median", "stop_kinds", "gate_skips"):
            out[k] = NR
    out["net_calls"] = sm.get("net_calls", NR)
    out["gate_opens"] = sm.get("gate_opens", NR)
    m = None
    try:
        m = re.search(r'"n_reject_cap"\s*:\s*(\d+)', open(os.path.join(d, "summary.json")).read())
    except OSError:
        pass
    out["pass_cap_hits"] = int(m.group(1)) if m else NR
    return out


def cmp_detail(d, N, stab):
    out = {}
    rw = rj(os.path.join(d, "N%05d.json" % N)) or {}
    led = rw.get("ledger") or {}
    steps = rw.get("steps")
    out["steps"] = steps if steps is not None else NR
    nf = led.get("f")
    out["stages_f_evals"] = nf if nf is not None else NR
    out["stages_per_step"] = (nf / steps) if (nf is not None and steps) else NR
    if led:
        out["shifted_solves"] = int(led.get("solve_r", 0)) + int(led.get("solve_c", 0))
        out["gmres_its_total"] = int(led.get("gmres_it_r", 0)) + int(led.get("gmres_it_c", 0))
    else:
        out["shifted_solves"] = out["gmres_its_total"] = NR
    rs = rcsv(os.path.join(d, "N%05d_solves_k.csv" % N))
    if rs:
        its = [int(r["k"]) + int(r["nA_r0"]) for r in rs if r.get("phase", "run") == "run"]
        out["gmres_its_mean_per_solve"] = (sum(its) / len(its)) if its else None
        out["gmres_its_max_per_solve"] = max(its) if its else None
        out["gmres_its_total_records"] = sum(its)
    else:
        out["gmres_its_mean_per_solve"] = out["gmres_its_max_per_solve"] = out["gmres_its_total_records"] = \
            (NR if out["shifted_solves"] not in (0,) else "n/a (no solves)")
    if stab:
        ns = stab.get("N_star")
        out["stability_flag"] = ("below the stability limit N* = %s" % ns) if (ns and N < ns) else \
            ("at/above the stability limit N* = %s" % ns)
    else:
        out["stability_flag"] = "n/a (implicit)" if led.get("solve_r") or led.get("solve_c") else NR
    out["broke_reason"] = rw.get("broke_reason") or ""
    return out


BASE = ("case", "arm", "N", "dt", "finished", "status", "eps_scheme", "eps_rel_l2", "C_feq_measured_headline",
        "C_feq_arith_UNRELIABLE", "C_nn_axpy_rate_estimate (not a convention)", "wall_s", "source", "old_row_flag",
        "solves_k_check", "solves_k_repaired")
SOLV = ("full_accepted", "full_rejected", "dt/2_acc", "dt/2_rej", "dt/4_acc", "dt/4_rej", "dt/8_acc", "dt/8_rej",
        "dt/16_acc", "dt/16_rej", "pieces_deeper_than_dt/16", "passes_mean_per_step", "passes_max_per_step",
        "passes_total", "q_k_median_full", "q_k_max_full", "rho_median_full", "rho_max_full", "D_at_stop_median",
        "stop_threshold_at_stop_median", "theta_val_at_stop_median", "stop_kinds", "net_calls", "gate_opens",
        "gate_skips", "pass_cap_hits", "max_halving_depth")
CMPC = ("steps", "stages_f_evals", "stages_per_step", "shifted_solves", "gmres_its_total", "gmres_its_total_records",
        "gmres_its_mean_per_solve", "gmres_its_max_per_solve", "stability_flag", "broke_reason")


def build(out):
    R = os.path.join(out, "report")
    allr = rcsv(os.path.join(R, "runs_all.csv")) or []
    for case in CASES:
        rows = []
        for r in allr:
            if r.get("case") != case:
                continue
            arm = r.get("arm")
            N = int(float(r["N"]))
            old = str(r.get("old")) == "True"
            fin = str(r.get("completed")) == "True"
            row = dict(case=case, arm=arm, N=N, dt=fnum(r.get("dt")), finished="finished" if fin else "diverged/broke",
                       status=r.get("status") or NR, eps_scheme=fnum(r.get("eps_scheme")),
                       eps_rel_l2=fnum(r.get("eps_rel_l2")), C_feq_measured_headline=fnum(r.get("C_measured_nn")),
                       C_feq_arith_UNRELIABLE=fnum(r.get("C_arith_nn")) if arm == "HERMES" else "= measured (no net)",
                       wall_s=fnum(r.get("wall_s")), source=r.get("source") or NR,
                       old_row_flag=(r.get("cost_label") if old else ""),
                       solves_k_check=r.get("solves_k_check") or NR, solves_k_repaired=r.get("solves_k_repaired") or "")
            row["C_nn_axpy_rate_estimate (not a convention)"] = fnum(r.get("C_nn_axpy_rate_estimate (not a convention)")) \
                if arm == "HERMES" else ""
            if arm in ("HERM", "HERMES"):
                row.update(solver_detail(r["dir"]) if r.get("dir") else {k: NR for k in SOLV})
            elif old:
                row.update({k: NR for k in CMPC})
            else:
                d = os.path.join(out, "cmp", "%s__%s" % (r["scheme"], r["variant"]), case)
                row.update(cmp_detail(d, N, rj(os.path.join(d, "stability.json"))))
            rows.append(row)
        order = {"HERM": 0, "HERMES": 1}
        rows.sort(key=lambda x: (order.get(x["arm"], 2), x["arm"], x["N"], x["source"]))
        cols = list(BASE) + list(SOLV) + list(CMPC)
        with open(os.path.join(R, "runs_table_%s.csv" % case), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, restval="")
            w.writeheader()
            for x in rows:
                w.writerow({k: (NR if x.get(k) is None else x.get(k, "")) for k in cols})
        L = ["# Per-run table, %s" % case, "",
             "Cost headline: f-eq with the MEASURED net price (zero-mean projection included). Arithmetic column: "
             "UNRELIABLE (axpy slope fitted on launch-floor timings). Missing fields: '%s'. Definitions: wp_runtable.py "
             "docstring." % NR, ""]
        for title, arms, extra in (("HERM / HERMES", ("HERM", "HERMES"), SOLV), ("Comparators", None, CMPC)):
            sel = [x for x in rows if (x["arm"] in arms if arms else x["arm"] not in ("HERM", "HERMES"))]
            cs = [c for c in BASE if c not in ("case",)] + list(extra)
            L += ["## " + title, "", "| " + " | ".join(cs) + " |", "|" + "---|" * len(cs)]
            for x in sel:
                L.append("| " + " | ".join(g(x.get(c)).replace("|", "/") for c in cs) + " |")
            L.append("")
        with open(os.path.join(R, "runs_table_%s.md" % case), "w") as fh:
            fh.write("\n".join(L) + "\n")
        print("[wp_runtable] %s: %d rows (%d HERM/HERMES) -> %s" % (
            case, len(rows), sum(1 for x in rows if x["arm"] in ("HERM", "HERMES")), R))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    sys.exit(build(ap.parse_args().out))
