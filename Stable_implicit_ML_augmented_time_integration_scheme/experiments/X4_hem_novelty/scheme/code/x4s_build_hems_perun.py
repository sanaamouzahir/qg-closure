"""HEM-S (one-step Hermite start) numerators for the pe_run denominator, from pe_run's FULL-precision E (the exact
binary values of E27/results/O1/sets/pe_run.json, as Fractions -- never a rounded or decimal-repr E), by Sanaa's exact
construction exact_hem.strict_numerators (bundle_v4, Fraction Gauss-Jordan; asserts consistency and full rank =
uniqueness) with the HEM-S blocks (P 4, EW1 4, EW0 3, EWd0 2, EWd1 3) of hem_coefficients.one_step.  Rounded ONCE to
float64.  Writes ../sets/hems_pe_run_v1.json (with this script's sha256, the inputs' sha256, the 30-digit values).
    python -I x4s_build_hems_perun.py
"""
import hashlib
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
X4 = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.dirname(X4)
BUNDLE = os.path.join(X4, "inputs", "bundle_v4", "zip_novelty_calculations_3")
SETF = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", "pe_run.json")
OUT = os.path.join(HERE, "..", "sets", "hems_pe_run_v1.json")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def dec(f, n=30):
    s = "-" if f < 0 else ""
    f = abs(f)
    ip = f.numerator // f.denominator
    r = f - ip
    digs = []
    for _ in range(n):
        r *= 10
        d = r.numerator // r.denominator
        digs.append(str(d))
        r -= d
    return s + str(ip) + "." + "".join(digs)


def main():
    sys.path.insert(0, BUNDLE)
    import exact_hem as EH
    w = json.load(open(SETF))
    E = [Fr(float(v)) for v in w["E"]]                 # exact binary value of each float64 coefficient
    blocks = [("P", 4, 0, "u"), ("EW1", 4, 1, "N"), ("EW0", 3, 0, "N"), ("EWd0", 2, 0, "Nd"), ("EWd1", 3, 1, "Nd")]
    num = EH.strict_numerators(E, blocks)               # exact; raises if inconsistent or rank-deficient
    assert num["EW1"][0] == Fr(1, 2) and num["EW0"][0] == Fr(1, 2) and num["EWd0"][0] == Fr(1, 12) \
        and num["EWd1"][0] == Fr(-1, 12) and num["P"][0] == 1, "x = 0 values are not Pade(2,2)"
    keymap = {"P": "P", "EW1": "W1", "EW0": "W0", "EWd0": "Wd0", "EWd1": "Wd1"}
    out = {"name": "hems_pe_run_v1", "version": "x4s-v1",
           "form": "E u1 - dt W1 N1 - dt^2 Wd1 Ndot1 = P u0 + dt W0 N0 + dt^2 Wd0 Ndot0",
           "E": [float(v) for v in w["E"]]}
    for k, kk in keymap.items():
        out[kk] = [float(v) for v in num[k]]
    out["exact_30_digits"] = {keymap[k]: [dec(v) for v in num[k]] for k in num}
    out["provenance"] = {"method": "exact_hem.strict_numerators on Fractions of the exact float64 E (unique: full "
                                   "rank, consistent), rounded once", "provisional": False,
                         "generating_script": "X4_hem_novelty/scheme/code/x4s_build_hems_perun.py",
                         "generating_script_sha256": sha(os.path.abspath(__file__)),
                         "exact_hem_sha256": sha(os.path.join(BUNDLE, "exact_hem.py")),
                         "hem_coefficients_sha256": sha(os.path.join(BUNDLE, "hem_coefficients.py")),
                         "pe_run_json_sha256": sha(SETF)}
    lp = json.load(open(os.path.join(EXP, "E31_lock_scheme", "code", "hermite", "hermite_pe_run.json")))
    out["provenance"]["max_abs_diff_vs_laneP_hermite_pe_run"] = max(
        abs(a - b) for k, kk in (("P", "P"), ("W1", "W1"), ("W0", "W0"), ("Wd0", "Wd0"), ("Wd1", "Wd"))
        for a, b in zip(out[k], lp[kk]))
    with open(OUT, "w", newline="\n") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    print("hems_pe_run_v1.json", sha(OUT), "diff vs lane P", out["provenance"]["max_abs_diff_vs_laneP_hermite_pe_run"])


if __name__ == "__main__":
    main()
