"""cs_ladder.py -- the PROPOSED N ladder per sweep case from the q probe (no jax); the coordinator / Sanaa fix the
ladder from report/qprobe.md, this only drafts it.  Rule (spec: errors at T spanning 1e-3 .. 1e-10 for both arms,
including the band where HERM's plain q is about 0.5-1.3):
  base  = wp16's HERM ladder of the flow (KH 20 40 80 160 320 640 1280; TGV 20 33 65 130 260 520 1040): the case keeps
          the parent's physical window, so the same N = the same physical dt, which spanned 1e-3 .. 1e-10 there;
  band  = every probed rung whose FULL-step median q_phi (main steps, start excluded) lies in [Q_LO, Q_HI];
  ladder = base U band, ascending.
    python -B cs_ladder.py --out RUN [--q-lo 0.5 --q-hi 1.3]    -> RUN/ladder_proposed.json (+ printed table)"""
import argparse
import csv
import json
import os

import cs_case as CC

BASE = {"KH": (20, 40, 80, 160, 320, 640, 1280), "TGV": (20, 33, 65, 130, 260, 520, 1040)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--q-lo", type=float, default=0.5)
    ap.add_argument("--q-hi", type=float, default=1.3)
    a = ap.parse_args(argv)
    q = list(csv.DictReader(open(os.path.join(a.out, "report", "qprobe.csv"), newline="")))
    out = {}
    for c, d in CC.CASES.items():
        full = {int(r["N"]): float(r["q_median"]) for r in q if r["case"] == c and r["which"] == "main"
                and r["depth"] == "0" and r["q_median"] not in ("", "None")}
        band = sorted(N for N, v in full.items() if a.q_lo <= v <= a.q_hi)
        Ns = sorted(set(BASE[d["flow"]]) | set(band))
        out[c] = dict(N=Ns, band=band, q_full_median=full, kappa0=d["kappa0"], flow=d["flow"])
        print("%-14s kappa0 %-7g band %s ladder %s" % (c, d["kappa0"], band, Ns))
    json.dump(dict(cases=out, rule=__doc__.split("Rule")[1].split("python")[0].strip(), q_lo=a.q_lo, q_hi=a.q_hi),
              open(os.path.join(a.out, "ladder_proposed.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
