"""E8 weights.  Pure python + numpy + decimal (no jax, no sympy, no mpmath: mpmath is not in the ORCD env).

Weight set of the E8 scheme (spec/SPEC.md, user ruling 2026-10-06):
  E, P, EW_{n+1}, EW_n, EW_{n-1}  = today's bounded rational numerators, e6_weights.json (E6b), UNCHANGED
  EW_d                            = option B (E7b report section 7.2):
        -1/8 + 0.11545031737694937 x - 0.03292788357009423 x^2 + gamma^5 x^3
  imported (never retyped) from e7b_joint_weights.json, candidate "B_deg3_running_others" -- a verbatim copy of
  experiments/E7b_implicit_slope_no_top_rung/results/e7b_joint_weights.json (sha256 in PROVENANCE.txt; e8_gate.py
  re-checks the copy against the E7b original when that path exists).
Import-time checks (fail loud; each compares two independently produced artifacts, lesson L008):
  - candidate B's EW_{n+1}, EW_n, EW_{n-1} == e6_weights.json (the stored E6b table) to <= 1e-15 relative
  - candidate B's EW_d x^0..x^2 == e6_weights.json EW_d x^0..x^2 (option B changes only the x^3 coefficient)
  - candidate B's EW_d x^3 == gamma^5 with gamma from e6_weights.json (40-digit decimal), to 1e-30
  - x^4 coefficient of EW_d is exactly 0 (degree 3)
The full gate (joint moment conditions, residual orders [5,3,3,2], W_d < 0 on x < 0, x = 0 values) is e8_gate.py.
"""
import json
import os
from decimal import Decimal as Dm, getcontext

import e6_weights as W6

HERE = os.path.dirname(os.path.abspath(__file__))
BJSON = os.path.join(HERE, "e7b_joint_weights.json")
CAND = "B_deg3_running_others"
getcontext().prec = 60


def _load():
    d = json.load(open(BJSON))
    c = d["candidates"][CAND]
    num = c["numerators"]
    dec = {k: [Dm(x) for x in v] for k, v in num.items()}
    flt = {k: tuple(float(x) for x in v) for k, v in num.items()}
    # 1. unchanged numerators == the stored E6b table (independent artifact: e6_weights.json)
    for k in ("Wnp1", "Wn", "Wnm1"):
        a, b = flt[k], W6.CO[k]
        for i in range(max(len(a), len(b))):
            x = a[i] if i < len(a) else 0.0
            y = b[i] if i < len(b) else 0.0
            assert abs(x - y) <= 1e-15 * max(abs(y), 1e-300) or (x == 0.0 and y == 0.0), (k, i, x, y)
    # 2. option B keeps today's EW_d x^0..x^2
    for i in range(3):
        assert abs(flt["Wd"][i] - W6.CO["Wd"][i]) <= 1e-15 * abs(W6.CO["Wd"][i]), (i, flt["Wd"][i], W6.CO["Wd"][i])
    # 3. x^3 = gamma^5, gamma from e6_weights.json (40 digits)
    g5 = Dm(W6.JSON["gamma"]) ** 5
    assert abs(dec["Wd"][3] - g5) < Dm("1e-30"), (dec["Wd"][3], g5)
    # 4. degree 3
    assert all(x == 0 for x in dec["Wd"][4:]), dec["Wd"]
    assert c.get("joint_conditions_ok") is True and c.get("residual_orders_m0..3") == [5, 3, 3, 2], c.get(
        "residual_orders_m0..3")
    return d, c, dec, flt


JSON_B, CAND_B, DEC, FLT = _load()
GAMMA = W6.GAMMA
ECO, PCO = W6.ECO, W6.PCO                      # E = (1 - gamma x)^5, P = T4(E e^x): unchanged
WNP1 = tuple(FLT["Wnp1"][:5])                  # degree 4
WN = tuple(FLT["Wn"][:3])                      # degree 2 (x^3, x^4 entries of the B json are exact zeros)
WNM1 = tuple(FLT["Wnm1"][:3])                  # degree 2
WD = tuple(FLT["Wd"][:4])                      # option B, degree 3
assert all(x == 0.0 for x in FLT["Wn"][3:]) and all(x == 0.0 for x in FLT["Wnm1"][3:])
L0 = {"Wnp1": (29, 48), "Wn": (5, 12), "Wnm1": (-1, 48), "Wd": (-1, 8)}


def summary():
    return {"source": BJSON, "candidate": CAND, "Wd": [str(x) for x in DEC["Wd"]], "gamma": W6.JSON["gamma"],
            "WD_float": list(WD), "WNP1": list(WNP1), "WN": list(WN), "WNM1": list(WNM1), "E": list(ECO),
            "P": list(PCO)}
