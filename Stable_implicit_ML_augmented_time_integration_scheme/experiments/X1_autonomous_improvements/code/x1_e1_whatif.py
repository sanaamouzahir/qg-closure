"""X1 offline what-if: the E1 acceptance factor (Table 1: accept when s_hat <= 0.1 e_est, guard |G_k| <= c |G0|).

Reads the recorded E31 Stage-0 OURS cells (results/R and results/S entries of E31, read-only) and asks, for each
accepted scheme step and each factor F in {0.3, 1, 3}: would E1 with s_hat <= F e_raw (and the guard unchanged) have
accepted at an EARLIER pass j < k?  Up to pass j the iterates are identical (the rule only truncates), so the pass /
f saving of THIS step is exact; what changes afterwards (the next step starts from a different u_{n+1}) is not
captured -- that needs a run (x1_run.py e1f<F>).
f saved per step (spec f-count law, this step's own c_v): 2 (k - j) + c_v * sum_{i=j+1..k} n_K,i.
Skipped update: the first skipped Newton update d_{j+1} (recorded) relative to e_raw at pass j.
Output: results/e1_whatif.json and a table on stdout.  Pure python (no jax).
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
X1 = os.path.dirname(HERE)
E31R = os.path.join(os.path.dirname(X1), "E31_lock_scheme", "results")
CV = {"H": 1, "S": 2, "K": 2}
FACS = (0.3, 1.0, 3.0)


def analyse_step(s, cv, c_guard):
    lg = s.get("e1_log") or []
    k = int(s.get("passes") or 0)
    nk = s.get("inner_its_per_pass") or []
    out = {}
    for F in FACS:
        jacc = None
        for j in range(2, k):                          # E1 needs rho (pass >= 2); pass k accepted in the base
            p = lg[j] if j < len(lg) else None
            if not p:
                break
            sh, e, gg = p.get("s_hat"), p.get("e_raw"), p.get("G_over_G0")
            if sh is None or e is None or gg is None or not math.isfinite(sh) or not (e > 0):
                continue
            if sh <= F * e and gg <= c_guard:
                jacc = j
                break
        if jacc is None:
            out[F] = {"pass_saved": 0, "f_saved": 0}
        else:
            fsv = 2 * (k - jacc) + cv * sum(int(x or 0) for x in nk[jacc:k])
            dn = lg[jacc + 1].get("d") if jacc + 1 < len(lg) else None
            out[F] = {"pass_saved": k - jacc, "f_saved": fsv, "accept_pass": jacc,
                      "skipped_d_over_e": (dn / lg[jacc]["e_raw"]) if dn is not None else None}
    return out


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(E31R, "[RS]", "entries", "OURS__*__base.json"))):
        d = json.load(open(p))
        r = d["row"]
        case = r.get("case")
        fam = r.get("family")
        if not r.get("steps") or fam not in CV:
            continue
        cv = CV[fam]
        cg = (r.get("table1") or {}).get("guard_c") or 1e-3
        steps = [s for s in r["steps"] if s.get("status") == "ok" and not s.get("failed")]
        f_steps = sum(int(s.get("n_f") or 0) for s in steps)
        f_total = (r.get("totals") or {}).get("f_total")
        agg = {F: {"pass_saved": 0, "f_saved": 0, "steps_changed": 0, "skipped": []} for F in FACS}
        for s in steps:
            a = analyse_step(s, cv, cg)
            for F in FACS:
                agg[F]["pass_saved"] += a[F]["pass_saved"]
                agg[F]["f_saved"] += a[F]["f_saved"]
                if a[F]["pass_saved"]:
                    agg[F]["steps_changed"] += 1
                    if a[F].get("skipped_d_over_e") is not None:
                        agg[F]["skipped"].append(a[F]["skipped_d_over_e"])
        row = {"entry": d["entry_id"], "case": case, "family": fam, "M": r.get("M"), "steps": len(steps),
               "f_steps": f_steps, "f_total": f_total, "passes": sum(int(s.get("passes") or 0) for s in steps)}
        for F in FACS:
            sk = sorted(agg[F]["skipped"])
            row["F%g" % F] = {"steps_changed": agg[F]["steps_changed"], "pass_saved": agg[F]["pass_saved"],
                              "f_saved": agg[F]["f_saved"],
                              "f_saved_frac_of_total": agg[F]["f_saved"] / f_total if f_total else None,
                              "skipped_d_over_e_median": sk[len(sk) // 2] if sk else None,
                              "skipped_d_over_e_max": sk[-1] if sk else None}
        rows.append(row)
    out = os.path.join(X1, "results", "e1_whatif.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump({"what": __doc__, "source": "E31 results/{R,S}/entries/OURS__*__base.json", "rows": rows}, fh,
                  indent=1)
    print("%-30s %5s %6s | %-28s | %-28s | %-28s" % ("cell", "steps", "f_tot", "F=0.3 chg/f_saved%/dskip_med",
                                                   "F=1 chg/f_saved%/dskip_med", "F=3 chg/f_saved%/dskip_med"))
    for r in rows:
        cols = []
        for F in FACS:
            x = r["F%g" % F]
            cols.append("%3d %5.1f%% %8s" % (x["steps_changed"], 100 * (x["f_saved_frac_of_total"] or 0),
                                              ("%.2g" % x["skipped_d_over_e_median"]) if x["skipped_d_over_e_median"]
                                              is not None else "-"))
        print("%-30s %5d %6s | %-28s | %-28s | %-28s" % (r["entry"][6:], r["steps"], r["f_total"], *cols))


if __name__ == "__main__":
    main()
