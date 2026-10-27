"""nnj_table.py -- the tables of the 3-D NN1 + NN2 job (numpy-free except medians; no jax).  Every table is per (case x dt)
first; aggregates only as footnotes.  Step sizes as absolute dt.

    python -B nnj_table.py --out OUT --models MODELS     -> OUT/md/tables/RESULTS.md (+ json/tables/results.json)
"""
import argparse
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
WORDS = {"KHm_64": "Kelvin–Helmholtz variant", "SLABprm_64": "slab with pressure", "HOT_64": "hot conduction bump",
         "TGVm_64": "Taylor–Green variant", "KHr_64": "Kelvin–Helmholtz", "TGVL_64": "Taylor–Green",
         "H1_64": "strong heater", "Q1a_64": "weak heater", "TGV16": "Taylor–Green 16^3 (wiring)"}
TEST = ("KHr_64", "TGVL_64", "H1_64", "Q1a_64")
ARMS = ("base", "nn1", "nn2", "nn1nn2", "nn2newton", "nn2offline")
ARM_SHORT = {"base": "base (1-D rules, no net)", "nn1": "+ learned start", "nn2": "+ pass correction (in-loop)",
             "nn1nn2": "+ learned start + pass correction", "nn2newton": "+ pass correction, Newton-increment target",
             "nn2offline": "+ pass correction, exact target, offline", "rk3": "RK3", "ark3": "ARK3"}
H = {"KHr_64": 3.834593551573516e-4}


def g(x, f="%.3g"):
    if x is None:
        return "-"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(x):
        return str(x)
    return f % x


def med(v):
    v = sorted(float(x) for x in v if x is not None and math.isfinite(float(x)))
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def pct(v, p):
    v = sorted(float(x) for x in v if x is not None and math.isfinite(float(x)))
    if not v:
        return None
    return v[min(len(v) - 1, int(math.ceil(p * len(v))) - 1)]


def cells(out):
    R = {}
    for p in glob.glob(os.path.join(out, "json", "cells", "*", "*.json")):
        if p.endswith((".error.json", ".skipped.json")):
            continue
        d = json.load(open(p))
        R[(d["case"], d["arm"], float(d["M"]))] = d
    return R


def errors(out):
    E = []
    for p in glob.glob(os.path.join(out, "json", "cells", "*", "*.error.json")):
        d = json.load(open(p))
        E.append((d.get("case"), d.get("arm"), d.get("M"), d.get("error", "")[:200]))
    return E


def passes_of(d):
    """every pass record of the accepted and rejected attempts of a cell: list of (step index, attempt, pass dict)"""
    out = []
    for i, st in enumerate(d.get("steps_log") or []):
        for at in st.get("attempts") or []:
            for p in at.get("passes") or []:
                out.append((i, at.get("attempt"), at.get("reason"), p))
    return out


def stable_ladder(R, case, arm, key="Cmeas"):
    out = []
    for (c, a, M), d in R.items():
        if c == case and a == arm and d.get("stable") and d.get("err_T") and d.get(key):
            out.append((M, float(d["err_T"]), float(d[key])))
    return sorted(out)


def cost_at(lad, e):
    pts = sorted((x[1], x[2]) for x in lad)
    for (e1, w1), (e2, w2) in zip(pts, pts[1:]):
        if e1 <= e <= e2 and e1 > 0 and e2 > e1:
            t = (math.log(e) - math.log(e1)) / (math.log(e2) - math.log(e1))
            return math.exp(math.log(w1) + t * (math.log(w2) - math.log(w1)))
    for e1, w1 in pts:
        if abs(e1 - e) <= 1e-12 * max(e, 1e-300):
            return w1
    return None


def main(out, models):
    R = cells(out)
    L = ["# 3-D learned start (NN1) and learned pass correction (NN2) — results per case x dt", "",
         "Scheme: the three-step order-5 scheme with the 1-D adopted rules (slow-pass threshold and stop cap 0.98, no refresh "
         "recompute, a pass rate > 1 rejects the attempt, the 4th slow pass rejects, the 60-pass cap rejects, retry from the "
         "quintic or the cubic Hermite start with the operators built there, then sub-steps; floor on |D_k| after the net; "
         "plain-Picard stop test before the net; net only when the Picard secant q_Φ > 0.2; stop F(q_D)|D_k| ≤ 0.1 e_prev, "
         "F(q) = q/(1−q), q ≤ 0.98, e_prev = the exact embedded estimate) plus the 3-D first-step allowance. Warm-started "
         "shifted solves. Every shifted solve (data, targets, all arms, ARK3) by the scheme's own GMRES + multigrid at "
         "relative residual 1e-12 (no banded / direct solve exists at 64³).",
         "Cost: C = Σ counts × measured unit prices ÷ price of one f, feature builds (input channels and their κ / speed "
         "fields) EXCLUDED and shown apart; nets at their measured GPU time; 'C arith' = the same with the nets at the 1-D "
         "arithmetic price (MAC + tanh per cell × N³ × axpy price per point). Plain wall = median timed run.", ""]
    # ---- 1. per case x dt, every arm
    L += ["## 1. Every cell: per test case and dt", ""]
    hdr = ("| dt | method | stable | error at T | error / base | C | C arith | C features (excl.) | wall (s) | passes/step "
           "| sub-step fallbacks | retries | rejections (rate>1 / slow / cap / diverged) | net passes | gate off | plain-Picard stops |")
    for c in TEST:
        rows = sorted([(M, a, d) for (cc, a, M), d in R.items() if cc == c], key=lambda x: (x[0], x[1]))
        if not rows:
            continue
        L += ["### %s" % WORDS.get(c, c), "", hdr, "|" + "---|" * 16]
        for M, a, d in rows:
            b = R.get((c, "base", M))
            ratio = (float(d["err_T"]) / float(b["err_T"])) if (b and b.get("err_T") and d.get("err_T")) else None
            ct = d.get("counters") or {}
            pps = [x for x in (d.get("passes_per_step") or []) if x is not None]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s / %s | %s | %s | %s |" % (
                g(d.get("dt"), "%.4g"), ARM_SHORT.get(a, a), d.get("stable"), g(d.get("err_T")), g(ratio, "%.2f"),
                g(d.get("Cmeas"), "%.4g"), g(d.get("C_arith"), "%.4g"), g(d.get("C_features_excluded"), "%.3g"),
                g(d.get("wall_s"), "%.3g"), g(sum(pps) / len(pps) if pps else None, "%.2f"), d.get("nsubfb", "-"),
                ct.get("n_retry", "-"), ct.get("n_reject_rate_gt1", "-"), ct.get("n_reject_slow", "-"),
                ct.get("n_reject_cap", "-"), ct.get("n_reject_diverged", "-"), ct.get("n_net_pass", "-"),
                ct.get("n_gate_off", "-"), ct.get("n_phi_first", "-")))
        L.append("")
    # ---- 2. per-pass q tables
    L += ["## 2. Pass rates per test case, dt and arm (every pass of every attempt, rejected ones included)", "",
          "q_Φ = the Picard secant min(1, |d_k − d_{k−1} + D_{k−1}| / |D_{k−1}|); q_D = |D_k| / |D_{k−1}| (the stop / rate-test "
          "rate). 'rej. pass q' = the rate measured on the pass that rejected an attempt.", ""]
    L += ["| case | dt | arm | passes | median q_Φ | median q_D | p90 q_D | fraction q_D > 0.98 | median q_D by pass index 1..6 "
          "| rejected attempts: reason (rate) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in TEST:
        for (cc, a, M), d in sorted(R.items(), key=lambda kv: (kv[0][2], kv[0][1])):
            if cc != c or a in ("rk3", "ark3"):
                continue
            P = passes_of(d)
            qd = [p.get("q_D") for _, _, _, p in P if p.get("k", 0) > 0]
            qp = [p.get("q_phi") for _, _, _, p in P if p.get("k", 0) > 0]
            byk = []
            for k in range(1, 7):
                byk.append(g(med([p.get("q_D") for _, _, _, p in P if p.get("k") == k]), "%.2f"))
            rej = []
            for st in d.get("steps_log") or []:
                for at in st.get("attempts") or []:
                    if at.get("reason"):
                        last = (at.get("passes") or [{}])[-1]
                        rej.append("%s (%s)" % (at["reason"], g(last.get("rate_tested"), "%.2f")))
            fr = (sum(1 for x in qd if x is not None and x > 0.98) / len(qd)) if qd else None
            L.append("| %s | %s | %s | %d | %s | %s | %s | %s | %s | %s |" % (
                WORDS.get(c, c), g(d.get("dt"), "%.4g"), ARM_SHORT.get(a, a), len(P), g(med(qp), "%.3f"),
                g(med(qd), "%.3f"), g(pct(qd, 0.9), "%.3f"), g(fr, "%.2f"), " ".join(byk),
                "; ".join(rej[:6]) + (" (+%d)" % (len(rej) - 6) if len(rej) > 6 else "")))
    L.append("")
    # ---- 3. cost at equal error vs base
    L += ["## 3. Cost at equal error against the base arm (arm's C interpolated at base's error, log-log along the arm's own "
          "stable ladder; < 1 = cheaper)", "", "| case | dt (base rung) | base error | " + " | ".join(ARM_SHORT[a] for a in ARMS[1:]) + " |",
          "|---|---|---|" + "---|" * (len(ARMS) - 1)]
    for c in TEST:
        lads = {a: stable_ladder(R, c, a) for a in ARMS}
        for M, e, cb in lads["base"]:
            cellsr = []
            for a in ARMS[1:]:
                w = cost_at(lads[a], e)
                cellsr.append(g(w / cb, "%.2f") if w else "not bracketed")
            dt = R[(c, "base", M)].get("dt")
            L.append("| %s | %s | %s | %s |" % (WORDS.get(c, c), g(dt, "%.4g"), g(e), " | ".join(cellsr)))
    L.append("")
    # ---- 4. cost to tolerance
    taus = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    L += ["## 4. Cost to reach a tolerance: the cheapest stable run with error at T ≤ τ (C, and its dt)", "",
          "| case | method | " + " | ".join("error ≤ %.0e" % t for t in taus) + " |", "|---|---|" + "---|" * len(taus)]
    for c in TEST:
        for a in ARMS + ("rk3", "ark3"):
            lad = stable_ladder(R, c, a)
            if not lad:
                continue
            cl = []
            for t in taus:
                ok = [x for x in lad if x[1] <= t]
                b = min(ok, key=lambda x: x[2]) if ok else None
                cl.append("%s (dt %s)" % (g(b[2], "%.4g"), g(R[(c, a, b[0])].get("dt"), "%.3g")) if b else "-")
            L.append("| %s | %s | %s |" % (WORDS.get(c, c), ARM_SHORT.get(a, a), " | ".join(cl)))
    L.append("")
    # ---- 5. a-priori
    L += ["## 5. A-priori tables (val / test samples)", ""]
    for p in sorted(glob.glob(os.path.join(out, "json", "apriori", "*.json"))):
        d = json.load(open(p))
        L += ["### %s" % os.path.basename(p), "", "| " + " | ".join(k for k in (d.get("cells") or [{}])[0].keys()) + " |",
              "|" + "---|" * len((d.get("cells") or [{}])[0])]
        for r in d.get("cells") or []:
            L.append("| " + " | ".join(g(v) if isinstance(v, float) else str(v) for v in r.values()) + " |")
        L.append("")
    ph = []
    for p in sorted(glob.glob(os.path.join(out, "json", "apriori_phi", "*.json"))):
        ph += json.load(open(p)).get("rows", [])
    if ph:
        L += ["### first-pass / post-pass residual checks (one Picard map evaluation per sample)", "",
              "| net | case | dt | n | median ρ (NN1) | median first-pass ratio (NN1) | median post-pass residual ratio (NN2) "
              "| median ε (NN2) |", "|---|---|---|---|---|---|---|---|"]
        keys = sorted(set((r["net"], r["case"], round(float(r["dt"]), 12)) for r in ph))
        for net, c, dt in keys:
            rr = [r for r in ph if (r["net"], r["case"], round(float(r["dt"]), 12)) == (net, c, dt)]
            L.append("| %s | %s | %.4g | %d | %s | %s | %s | %s |" % (
                net, WORDS.get(c, c), dt, len(rr), g(med([r.get("rho") for r in rr])),
                g(med([r.get("first_pass_ratio") for r in rr])), g(med([r.get("post_pass_residual_ratio") for r in rr])),
                g(med([r.get("eps") for r in rr]))))
        L.append("")
    # ---- 6. data + training summaries
    L += ["## 6. Data and training", ""]
    for p in sorted(glob.glob(os.path.join(out, "json", "data", "steps_*.jsonl"))):
        rows = [json.loads(x) for x in open(p) if x.strip()]
        by = {}
        for r in rows:
            by.setdefault(round(float(r["dt"]), 12), []).append(r)
        c = os.path.basename(p)[6:-6]
        L += ["### data: %s" % WORDS.get(c, c), "", "| dt | steps | ok | median acoustic CFL | median diffusion number | "
              "fixed points by Newton–Krylov | median |u_R − u*| | median Picard q (pass 1) |", "|---|---|---|---|---|---|---|---|"]
        for dt, rr in sorted(by.items()):
            L.append("| %.4g | %d | %d | %s | %s | %d | %s | %s |" % (
                dt, len(rr), sum(1 for r in rr if r.get("status") == "ok"), g(med([r.get("acoustic_cfl") for r in rr])),
                g(med([r.get("diffusion_number") for r in rr])), sum(1 for r in rr if (r.get("fp_newton") or 0) > 0),
                g(med([r.get("eR") for r in rr])), g(med([r.get("q_picard_1") for r in rr]), "%.3f")))
        L.append("")
    for d in sorted(glob.glob(os.path.join(models or "", "*", "manifest.json"))):
        m = json.load(open(d))
        L.append("- net %s: target %s, loss %s, steps %s, best val %s at step %s, plateau %s, extended %s, MAC/cell %s, "
                 "parameters %s" % (m.get("name"), m.get("target"), m.get("loss"), m.get("steps_run"), g(m.get("best_val")),
                                    m.get("best_step"), m.get("plateau"), m.get("extended"), m.get("macs_per_point"),
                                    m.get("params")))
    L.append("")
    E = errors(out)
    if E:
        L += ["## Cells that raised an error", ""] + ["- %s %s M=%s: %s" % e for e in E] + [""]
    st = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "status", "*.json")))
    L += ["## Stage markers", "", ", ".join(st), ""]
    p = os.path.join(out, "md", "tables", "RESULTS.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("saved", p)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    sys.exit(main(a.out, a.models))
