"""il2_report2.py -- round 5+ scorecard, one row per (flow, dt, net), HERM from the SAME job; nothing pooled.  Stdlib.
    python il2_report2.py --run RUN --out OUT
Columns (Sanaa 14-15 Nov): cost head f-eq (net forward included: C_nn) and / HERM; cost / comparator ('not recorded':
the recost component table S5_3d_recost covers TGC_64 only, no KHr_64 / TGVL_64 cell); eps_T scheme norm and rel-l2 and
/ HERM; full-step rejections; RESCUES (full steps HERM rejects that the net accepts; run rescue = HERM did not complete,
the net did); passes per step and / HERM; STALL (pass-cap mentions in fail / reject reasons, pieces at halving depth
>= 3 and 4 (0-based depth >= 2 / >= 3), max passes in an accepted solve, completed); low-k (|k| < 16) momentum error at T
(rho_u, rho_v, rho_w; each relative to its field's reference norm) and / the parent's."""
import argparse
import csv
import glob
import json
import math
import os

BASE = {"KHr_64": 80, "TGVL_64": 65}


def load(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def lowk(r):
    pf = ((r or {}).get("err_T_fields_bands") or {}).get("per_field") or {}
    if not pf:
        return None
    return math.sqrt(sum(sum(x * x for x in ((pf.get(f) or {}).get("bands") or [])[:4]) for f in ("rho_u", "rho_v", "rho_w")))


def stall(s):
    dh = s.get("piece_depth_hist") or {}
    d3 = sum(v for k, v in dh.items() if int(k) >= 2)
    d4 = sum(v for k, v in dh.items() if int(k) >= 3)
    rs = (json.dumps(s.get("piece_fail_reasons") or {}) + json.dumps(s.get("full_attempt_reject_reasons") or {})).lower()
    mp = max([x for x in ((s.get("piece_passes") or {}).get("max"), (s.get("passes_accepted_full_attempts") or {}).get("max"))
              if x is not None] or [0])
    return rs.count("cap"), d3, d4, mp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    for f in glob.glob(os.path.join(a.run, "eval", "*", "runs", "*", "N*", "*", "summary.json")):
        label = f.split(os.sep)[-6]
        s = load(f)
        if s is None:
            continue
        R[(s["case"], int(s["N"]), label)] = (s, load(f.replace("summary.json", "row.json")))
    for f in glob.glob(os.path.join(a.run, "eval", "*", "*.rc")):            # runs that left no summary
        label = f.split(os.sep)[-2]
        b = os.path.basename(f)[:-3]
        case, N = b.rsplit("_N", 1)
        if (case, int(N), label) not in R:
            with open(f) as fh:
                R[(case, int(N), label)] = (dict(case=case, N=int(N), completed=False, rc=fh.read().strip()), None)
    labels = sorted({k[2] for k in R if k[2] not in ("HERM", "parent")})
    out = []
    for case in sorted({k[0] for k in R}):
        for N in sorted({k[1] for k in R if k[0] == case}):
            H = (R.get((case, N, "HERM")) or (None, None))[0]
            P = R.get((case, N, "parent"), (None, None))
            plk = lowk(P[1])
            hok = bool(H is not None and H.get("completed"))
            for lab in ["HERM", "parent"] + labels:
                if (case, N, lab) not in R:
                    continue
                s, r = R[(case, N, lab)]
                comp = bool(s.get("completed"))
                row = dict(flow=case, N=N, dt_over_base="%.3g" % (BASE.get(case, N) / N), net=lab, completed=comp,
                           rc=s.get("rc"), broke_reason=s.get("broke_reason"),
                           run_rescue=(bool(H is not None and not hok and comp) if lab != "HERM" else None))
                if comp:
                    c = s["cost"]["cost_head"]
                    cap, d3, d4, mp = stall(s)
                    lk = lowk(r)
                    row.update(cost_feq_head=round(c), C_nn=round(s["cost"].get("C_nn_arith") or 0),
                               cost_vs_HERM=(round(c / H["cost"]["cost_head"], 3) if hok else None),
                               cost_vs_comparator="not recorded",
                               eps_T_scheme=s["err_T_scheme_norm"],
                               eps_scheme_vs_HERM=(round(s["err_T_scheme_norm"] / H["err_T_scheme_norm"], 3) if hok else None),
                               eps_T_rel_l2=s["err_T_rel_l2"],
                               eps_rel_vs_HERM=(round(s["err_T_rel_l2"] / H["err_T_rel_l2"], 3) if hok else None),
                               full_rejected=s.get("full_attempts_rejected"),
                               rescued_full=((H.get("full_attempts_rejected") or 0) - (s.get("full_attempts_rejected") or 0)
                                             if hok and lab != "HERM" else None),
                               passes_per_step=round(s.get("passes_per_step") or 0, 3),
                               passes_vs_HERM=(round(s["passes_per_step"] / H["passes_per_step"], 3) if hok else None),
                               stall_cap_mentions=cap, stall_pieces_depth_ge3=d3, stall_pieces_depth4=d4,
                               stall_max_passes_accepted_solve=mp, lowk_mom_err_T=lk,
                               lowk_vs_parent=(round(lk / plk, 3) if lk and plk else None))
                out.append(row)
    cols = []
    for r in out:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(a.out, "scorecard.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print("il2_report2: %d rows -> %s" % (len(out), os.path.join(a.out, "scorecard.csv")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
