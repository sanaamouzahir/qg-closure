"""t1_step_rates.py -- test1_step_rates.csv from test1_records.csv + a census steps.csv only (no record arrays read).
    python t1_step_rates.py --records <run>/test1_records.csv --census <census steps.csv> --out <new folder>
Same rows as t1_run.main (t1_run.step_rates, imported); steps that do not join -> test1_step_rates_missing.csv."""
import argparse
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import t1_run as R  # noqa: E402


def load_records(p):
    out = []
    for r in R.read_csv(p):
        out.append(dict(case=r["case"], N=int(r["N"]), step=int(r["step"]), k=int(r["k"]),
                        first_gate_open=(r["first_gate_open"] == "True"), q_k=R.fnum(r["q_k"]), **{"class": r["class"]}))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--records", required=True)
    p.add_argument("--census", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "test1_step_rates.csv")):
        raise SystemExit("t1_step_rates: %s already has test1_step_rates.csv (never overwrite)" % a.out)
    sr, miss = R.write_step_rates(a.out, load_records(a.records), a.census)
    return 0 if sr else 6


if __name__ == "__main__":
    sys.exit(main())
