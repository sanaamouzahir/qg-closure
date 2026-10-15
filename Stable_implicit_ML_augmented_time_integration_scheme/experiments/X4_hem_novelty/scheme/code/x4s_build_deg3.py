"""Build the degree-3 denominator set pe_deg3 in the runner's set format, and its HEM-S numerators, FROM THE NUMERICS
LANE'S FILE numerics/coef/rHEM2_Edeg3_numerators_v1.json (E on the exact d = 3 family, tau = 0.032761268057629855;
two-step pattern (2,2,1,0,1); HEM-S pattern (2,2,1,0,1)).  Cross-checks: (i) against Sanaa's hem_coefficients.py v3
solver run on the SAME E (must agree to 1e-13); (ii) poles: E(x) = prod (1 - x/p_j), p_j = roots of E, conjugate pair
exact.  Writes ../sets/pe_deg3.json, ../sets/hems_pe_deg3.json and the LF copy ../sets/numerics_lf/<file>.
    python -I x4s_build_deg3.py
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X4 = os.path.abspath(os.path.join(HERE, "..", ".."))
NUMV2 = os.path.join(X4, "numerics", "coef", "rHEM2_Edeg3_numerators_v2.json")   # exact E = [1, -11/16, 5/24, -1/32]
NUMF = NUMV2 if os.path.exists(NUMV2) else os.path.join(X4, "numerics", "coef", "rHEM2_Edeg3_numerators_v1.json")
SRC = os.path.join(X4, "inputs", "novelty_v3")
OUT = os.path.join(HERE, "..", "sets")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    raw = open(NUMF, "rb").read()
    lf = raw.replace(b"\r\n", b"\n")
    lf = lf if lf.endswith(b"\n") else lf + b"\n"
    os.makedirs(os.path.join(OUT, "numerics_lf"), exist_ok=True)
    open(os.path.join(OUT, "numerics_lf", os.path.basename(NUMF)), "wb").write(lf)
    n = json.loads(lf)
    E = [float(v) for v in n["E"]]
    two, hs = n["two_step"], n["HEM_S"]
    sys.path.insert(0, SRC)
    import hem_coefficients as HC
    t2 = HC.two_step(E)
    t1 = HC._solve_strict(E, [("P", 2, 0.0, "u"), ("EW1", 2, 1.0, "N"), ("EW0", 1, 0.0, "N"), ("EWd0", 0, 0.0, "Nd"),
                              ("EWd1", 1, 1.0, "Nd")], order=4)
    dev2 = max(abs(a - b) for k, kk in (("P", "P"), ("W1", "EW1"), ("W0", "EW0"), ("Wm", "EWm"), ("Wd", "EWd"))
               for a, b in zip(two[k], t2[kk]))
    dev1 = max(abs(a - b) for k, kk in (("P", "P"), ("W1", "EW1"), ("W0", "EW0"), ("Wd0", "EWd0"), ("Wd1", "EWd1"))
               for a, b in zip(hs[k], t1[kk]))
    assert dev2 < 1e-13 and dev1 < 1e-13, (dev2, dev1)
    r = np.roots(E[::-1])
    poles = sorted(([float(p.real), float(p.imag)] for p in r), key=lambda z: (z[1] != 0.0, -z[1]))
    for z in poles:
        if abs(z[1]) < 1e-14 * abs(z[0]):
            z[1] = 0.0
    prov = {"source": "numerics/coef/" + os.path.basename(NUMF), "source_sha256": sha(NUMF),
            "crosscheck_hem_coefficients_v3_max_abs": {"two_step": dev2, "hems": dev1},
            "hem_coefficients_v3_sha256": sha(os.path.join(SRC, "hem_coefficients.py")),
            "built_by": "X4 scheme lane x4s_build_deg3.py",
            "provisional": NUMF != NUMV2,
            "provisional_why": None if NUMF == NUMV2 else "v1 (tau = 0.032761...); Sanaa bundle_v4 recommends the exact "
                                                           "E_DEG3_RATIONAL = [1, -11/16, 5/24, -1/32] (numerics v2 pending)"}
    if NUMF == NUMV2:
        assert E == [1.0, -11.0 / 16.0, 5.0 / 24.0, -1.0 / 32.0], ("v2 E is not E_DEG3_RATIONAL", E)
    d = {"name": "pe_deg3", "E": E, "P": two["P"], "Wnp1": two["W1"], "Wn": two["W0"], "Wnm1": two["Wm"],
         "Wd": two["Wd"], "poles": poles, "order": 4,
         "design": "degree-3 denominator E(tau) = 1 - (6 tau + 1/2) x + (4 tau + 1/12) x^2 - tau x^3, tau = %r "
                   "(from %s)" % (-E[3], os.path.basename(NUMF)),
         "provenance": prov}
    h = {"name": "hems_pe_deg3", "form": "E u1 - dt W1 N1 - dt^2 Wd1 Ndot1 = P u0 + dt W0 N0 + dt^2 Wd0 Ndot0",
         "E": E, "P": hs["P"], "W1": hs["W1"], "W0": hs["W0"], "Wd0": hs["Wd0"], "Wd1": hs["Wd1"], "provenance": prov}
    for name, obj in (("pe_deg3", d), ("hems_pe_deg3", h)):
        p = os.path.join(OUT, name + ".json")
        with open(p, "w", newline="\n") as fh:
            json.dump(obj, fh, indent=1)
            fh.write("\n")
        print(name, sha(p))
    print("crosscheck vs hem_coefficients v3 (same E):", dev2, dev1, "poles", poles)


if __name__ == "__main__":
    main()
