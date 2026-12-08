"""pa_price.py -- the priced work C (f-equivalents) of every HERM run of a family, from the runs' OWN records (no rerun):
the ledger counts of every segment (seg_*/hl_records/runs.csv 'ledger_counts', the hermlocked_rec path) priced by
hermlocked/hl_v2price.WPPrice -- wp16/wp_report.price_run, the kbar form (mean GMRES count per solve), start and
bookkeeping keys excluded, the per-rung quadratic solve fits -- on the case's V2 table from pa_vtable.py.  No jax.
C_spent = every segment's ledger summed (steps redone after a restart included); the start ledger = the 'start|' keys.
    python -B pa_price.py --run RUN --wp WP_OUT --out CSV [--cases A1,A2,...]"""
import argparse
import csv
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(S5, "hermlocked"))


def ledgers(run_dir):
    tot, start, segs = {}, {}, 0
    for p in sorted(glob.glob(os.path.join(run_dir, "seg_*", "hl_records", "runs.csv"))):
        for row in csv.DictReader(open(p)):
            led = json.loads(row["ledger_counts"] or "{}")
            segs += 1
            for k, v in led.items():
                tot[k] = tot.get(k, 0) + int(v)
                if k.startswith("start|"):
                    start[k] = start.get(k, 0) + int(v)
    return tot, start, segs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--wp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default="A1,A2,A3,A4,A5")
    a = ap.parse_args(argv)
    import hl_v2price as V
    rows = []
    for case in a.cases.split(","):
        P = V.WPPrice(a.wp, case=case)
        for i in range(4):
            d = os.path.join(a.run, "runs", case, "rung%d" % i)
            meta = json.load(open(os.path.join(d, "meta.json")))
            N = int(meta["n_steps"])
            tot, start, segs = ledgers(d)
            P.bind(N, None)
            miss = P.missing(V.flat(tot))
            C = P.run_cost(V.flat(tot), V.flat(start)) if not miss else None
            f = sum(v for k, v in tot.items() if k.split("|", 1)[1] == "f") - \
                sum(v for k, v in start.items() if k.split("|", 1)[1] == "f")
            f_fd = sum(v for k, v in tot.items() if k.split("|", 1)[1] == "f_fd") - \
                sum(v for k, v in start.items() if k.split("|", 1)[1] == "f_fd")
            rows.append(dict(case=case, rung=i, cfl=meta["cfl"], dt=meta["dt"], N=N, segments=segs, C_feq=C,
                             f_count_no_start=f, f_fd_count_no_start=f_fd, C_over_f=(C / f if C and f else None), missing=";".join(miss),
                             rule="hl_v2price.WPPrice kbar (wp_report.price_run), start + bookkeeping excluded",
                             table=os.path.join(a.wp, "tables", "%s__main.json" % case)))
            print("%s rung %d N %d: C %s f %d missing %s" % (case, i, N, C, f, miss), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
