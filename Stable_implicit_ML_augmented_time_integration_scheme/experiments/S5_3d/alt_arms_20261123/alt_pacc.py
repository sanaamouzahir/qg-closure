"""alt_pacc.py -- the P_acc follow-up of the alternatives job (main, 23 Nov), CPU, laptop: v2_pacc.pacc (unchanged, the
census's own step classifier, bn_config_v2 classes_alt17) on the fetched per-solve tables.  P_acc(variant, rung) = mean
over the steps BOTH arms accept on their first full attempt of (HERM passes - variant passes - net calls x c_n / c_p).
Net-free variants: no net call.  Oracle starts: one call per step at --cn-over-cp (the case's c_n / c_p, 0.0209 for
Taylor-Green kappa0 0.2), charged as a net would be.  Selection rule (main, 23 Nov): P_acc > 0 on every envelope rung
(--envelope) is required besides the equal-error score.  'Same u_n' = same step index (v2_pacc's caveat).
    python -B alt_pacc.py --variant NAME=DIR ... --herm DIR ... --out alt_pacc.csv
DIR = a folder holding .../N<rung>/plain/solves.csv; several --herm folders are searched in order."""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
for _d in (os.path.join(S5, "nn2_inloop1", "benign_v1"), os.path.join(S5, "v2_trainer_20261122")):
    if _d not in sys.path:
        sys.path.insert(1, _d)


def rungs(d):
    out = {}
    for p in glob.glob(os.path.join(d, "**", "N[0-9]*", "plain", "solves.csv"), recursive=True):
        out[int(os.path.basename(os.path.dirname(os.path.dirname(p)))[1:])] = os.path.dirname(p)
    return out


def table(variants, herm_dirs, cn_over_cp, envelope):
    import v2_pacc as P
    cc = json.load(open(os.path.join(S5, "nn2_inloop1", "benign_v1", "bn_config_v2.json")))["classes_alt17"]
    H = {}
    for d in reversed(herm_dirs):
        H.update(rungs(d))
    rows = []
    for name, d in variants:
        calls = 1.0 if name.startswith("aa_u0:") or name.startswith("oracle_u0") else 0.0
        vals = {}
        for N, vd in sorted(rungs(d).items()):
            if N not in H:
                rows.append(dict(variant=name, N=N, P_acc=None, steps_both_accept=0, note="no HERM per-solve table"))
                continue
            r = P.pacc(H[N], vd, 0.0, cc)
            pa = None if r["P_acc"] is None else r["P_acc"] - calls * cn_over_cp
            vals[N] = pa
            rows.append(dict(variant=name, N=N, P_acc=pa, steps_both_accept=r["n_steps_both_accept"],
                             note="1 call per step charged" if calls else ""))
        env = [vals.get(N) for N in envelope]
        rows.append(dict(variant=name, N="envelope %s" % " ".join(str(n) for n in envelope),
                         P_acc=(min(env) if all(v is not None for v in env) else None), steps_both_accept="",
                         note="minimum over the envelope rungs; rule: > 0 -> %s" % (
                             "PASS" if all(v is not None and v > 0 for v in env) else "FAIL")))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--herm", action="append", required=True)
    ap.add_argument("--cn-over-cp", type=float, default=0.0209)
    ap.add_argument("--envelope", default="184,220,260,310,368")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = table([tuple(v.split("=", 1)) for v in a.variant], a.herm, a.cn_over_cp,
                 [int(x) for x in a.envelope.split(",")])
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["variant", "N", "P_acc", "steps_both_accept", "note"])
        w.writeheader()
        w.writerows(rows)
    print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
