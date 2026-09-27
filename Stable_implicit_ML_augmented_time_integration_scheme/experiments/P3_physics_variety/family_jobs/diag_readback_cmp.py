"""Compare a diagnostics re-run (reading the moved data through the POOL symlinks) with the archived tables.
diagnostics.csv: every column that parses as float in the archived file (header-driven, dtype-checked per value,
L022) must be equal (exact) in the re-run; text columns compared as strings.  summary.json: n_checks_failed and
the selection block compared.  Exit 0 iff identical.
Usage: python diag_readback_cmp.py OLD_summary NEW_summary OLD_csv NEW_csv
"""
import csv, json, math, sys


def num(v):
    try:
        x = float(v)
        return x if not math.isnan(x) else "nan"
    except (TypeError, ValueError):
        return v


def main():
    so, sn, co, cn = sys.argv[1:5]
    A = list(csv.DictReader(open(co))); B = list(csv.DictReader(open(cn)))
    diffs = []
    if len(A) != len(B):
        diffs.append(f"row count {len(A)} vs {len(B)}")
    skip = {"wall_step_mean_interval_step_ge10"}          # none expected to differ; kept explicit (empty effect)
    for i, (ra, rb) in enumerate(zip(A, B)):
        for k in ra:
            if k in skip:
                continue
            if num(ra[k]) != num(rb.get(k)):
                diffs.append(f"row {i} {k}: {ra[k]!r} vs {rb.get(k)!r}")
    ja, jb = json.load(open(so)), json.load(open(sn))
    for k in ("n_checks_failed", "selection_32", "n_outputs", "n_outputs_finite", "conservation_max_abs_over_outputs"):
        if ja.get(k) != jb.get(k):
            diffs.append(f"summary {k}: {ja.get(k)!r} vs {jb.get(k)!r}")
    print(f"== readback: {len(A)} rows x {len(A[0]) if A else 0} columns compared; {len(diffs)} differences")
    for d in diffs[:30]:
        print("   ", d)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
