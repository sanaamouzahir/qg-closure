"""E8 CPU gate on the weight set (spec: "Gate check before any GPU run").  Laptop, pure python + numpy + decimal.
    python e8_gate.py      -> ../results_local/e8_gate.json, exit 0 on pass, 1 on fail

Checked, on the weights the scheme USES (imported from e8_weights, the production module; lesson L011):
 (1) the four joint moment conditions (E7b report section 7.1), numerators nX = (E W_X)(x), x = dt L:
        R0 = n1 + nn + nm - E psi0,         R1 = -nn - 2 nm + nd + E psi1,
        R2 = (nn + 4 nm)/2 - E psi2,        R3 = (-nn - 8 nm)/6 + E psi3,
     psi_m(x) = sum_j x^j / (j! (m + j + 1) m!)  (exact rational Taylor coefficients), E from e6_weights.json (40 digits),
     Taylor coefficients of R_m to x^7 in 60-digit decimal; residual order = index of the first coefficient with
     |c| > 1e-20 (exact cancellations sit at ~1e-31, the json's digit count).  Required: orders == [5, 3, 3, 2].
 (2) W_d = (EW_d)/E < 0 on x < 0: sign pattern of the EW_d coefficients (-, +, -, +) makes every term negative for
     x < 0 (proof), E(x) = (1 - gamma x)^5 > 0 for x < 0; plus a numeric scan on x = -logspace(-8, 8, 4001).
 (3) x = 0 values n1, nn, nm, nd = 29/48, 5/12, -1/48, -1/8 (to 1e-35).
 (4) independent cross-checks (lesson L008): the E7b-stored residual orders of candidate B; the copy of the json vs the
     E7b original (parsed content; the copy carries one added trailing LF); the EW_d coefficients vs the 40-digit values printed in spec/SPEC.md (agreement to 1e-25
     relative; the spec text and the json differ only beyond digit 30).
 (5) reported, not gated: P - E e^x order (expected 6).
"""
import hashlib
import json
import os
import re
import sys
from decimal import Decimal as Dm, getcontext
from fractions import Fraction as Fr

import numpy as np

import e6_weights as W6
import e8_weights as W8

getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.dirname(HERE)
OUT = os.path.join(E8, "results_local", "e8_gate.json")
E7B_JSON = os.path.join(os.path.dirname(E8), "E7b_implicit_slope_no_top_rung", "results", "e7b_joint_weights.json")
NT = 8                                                  # Taylor coefficients x^0..x^7
TOL0 = Dm("1e-20")


def series(cs):
    return [Dm(c) if not isinstance(c, Dm) else c for c in cs] + [Dm(0)] * (NT - len(cs))


def mul(a, b):
    out = [Dm(0)] * NT
    for i in range(NT):
        for j in range(NT - i):
            out[i + j] += a[i] * b[j]
    return out


def psi(m):
    out = []
    for j in range(NT):
        fr = Fr(1, 1)
        for i in range(2, j + 1):
            fr /= i
        for i in range(2, m + 1):
            fr /= i
        fr /= (m + j + 1)
        out.append(Dm(fr.numerator) / Dm(fr.denominator))
    return out


def order(cs):
    for i, c in enumerate(cs):
        if abs(c) > TOL0:
            return i
    return NT


def main():
    E = series(W6.CODEC["E"])
    P = series(W6.CODEC["P"])
    n1, nn, nm, nd = (series(W8.DEC[k]) for k in ("Wnp1", "Wn", "Wnm1", "Wd"))
    Ep = [mul(E, psi(m)) for m in range(4)]
    R = [[n1[i] + nn[i] + nm[i] - Ep[0][i] for i in range(NT)],
         [-nn[i] - 2 * nm[i] + nd[i] + Ep[1][i] for i in range(NT)],
         [(nn[i] + 4 * nm[i]) / 2 - Ep[2][i] for i in range(NT)],
         [(-nn[i] - 8 * nm[i]) / 6 + Ep[3][i] for i in range(NT)]]
    orders = [order(r) for r in R]
    ex = [Dm(1)]
    for j in range(1, NT):
        ex.append(ex[-1] / j)
    PmE = [P[i] - mul(E, ex)[i] for i in range(NT)]
    ok1 = orders == [5, 3, 3, 2]
    # (2) W_d < 0 on x < 0
    c = [float(x) for x in W8.DEC["Wd"][:4]]
    signs_ok = c[0] < 0 and c[1] > 0 and c[2] < 0 and c[3] > 0
    xs = -np.logspace(-8, 8, 4001)
    Ex = np.polyval(list(W8.ECO)[::-1], xs)
    nd_x = np.polyval(c[::-1], xs)
    Wd_x = nd_x / Ex
    scan_ok = bool(np.all(np.isfinite(Wd_x)) and np.all(Wd_x < 0) and np.all(Ex > 0))
    ok2 = bool(signs_ok and scan_ok)
    # (3) x = 0 values
    want = {"Wnp1": Fr(29, 48), "Wn": Fr(5, 12), "Wnm1": Fr(-1, 48), "Wd": Fr(-1, 8)}
    x0 = {k: str(W8.DEC[k][0]) for k in want}
    ok3 = all(abs(W8.DEC[k][0] - Dm(v.numerator) / Dm(v.denominator)) < Dm("1e-35") for k, v in want.items())
    ok3 = ok3 and W6.CODEC["E"][0] == 1 and W6.CODEC["P"][0] == 1
    # (4) independent cross-checks
    stored_orders = W8.CAND_B.get("residual_orders_m0..3")
    sha_copy = hashlib.sha256(open(W8.BJSON, "rb").read()).hexdigest()
    sha_orig = hashlib.sha256(open(E7B_JSON, "rb").read()).hexdigest() if os.path.exists(E7B_JSON) else None
    spec = open(os.path.join(E8, "spec", "SPEC.md"), encoding="utf-8").read()
    m = re.search(r"-1/8 \+ ([0-9.]+) x\s*-\s*([0-9.]+) x\^2 \+ gamma\^5 x\^3,\s*gamma\^5 = ([0-9.]+)", spec)
    spec_vals = [Dm("-0.125"), Dm(m.group(1)), -Dm(m.group(2)), Dm(m.group(3))] if m else None
    spec_rel = ([float(abs(a - b) / abs(b)) for a, b in zip(W8.DEC["Wd"][:4], spec_vals)] if spec_vals else None)
    # the copy = the E7b file + one trailing LF (deploy requires a final newline): compare the parsed content
    same_content = (json.load(open(E7B_JSON)) == json.load(open(W8.BJSON))) if os.path.exists(E7B_JSON) else None
    ok4 = bool(stored_orders == orders and same_content is not False and spec_rel is not None
               and max(spec_rel) < 1e-25)
    ok = bool(ok1 and ok2 and ok3 and ok4)
    out = {"status": "pass" if ok else "fail",
           "joint_residual_orders_m0..3": orders, "required": [5, 3, 3, 2], "orders_ok": ok1,
           "joint_residual_first_nonzero_coeff": [float(R[mm][orders[mm]]) if orders[mm] < NT else None
                                                  for mm in range(4)],
           "joint_residual_coeffs": [[float(x) for x in r] for r in R],
           "Wd_negative_on_x<0": {"coeff_sign_pattern_-+-+": signs_ok, "scan_x=-logspace(-8,8,4001)": scan_ok,
                                  "max_Wd_on_scan": float(Wd_x.max()), "ok": ok2},
           "x0_values": x0, "x0_ok": ok3,
           "crosscheck": {"E7b_stored_orders_candidate_B": stored_orders, "sha256_copy": sha_copy,
                          "sha256_E7b_original": sha_orig, "parsed_content_equal": same_content, "Wd_vs_SPEC_printed_rel": spec_rel, "ok": ok4},
           "P_minus_E_exp_order": order(PmE), "weights": W8.summary(),
           "method": __doc__}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("status", "joint_residual_orders_m0..3", "joint_residual_first_nonzero_coeff",
                                          "x0_values", "P_minus_E_exp_order")}, indent=1))
    print("W_d<0:", out["Wd_negative_on_x<0"], "\ncrosscheck:", out["crosscheck"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
