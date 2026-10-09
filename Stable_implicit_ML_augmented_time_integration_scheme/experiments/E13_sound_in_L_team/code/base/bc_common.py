"""E9 parts B and C: shared paths + read-only imports of the production weights/formulas (E8, never edited).
Laptop CPU, numpy only.  Slope in the production code = FD (c = 1e-7), mirrored in the 1D prototype (C4)."""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E9 = os.path.abspath(os.path.join(HERE, "..", ".."))   # E13 copy: this is the E13 folder
EXP = os.path.abspath(os.path.join(E9, ".."))
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")
RES = os.path.join(E9, "results", "base")
os.makedirs(RES, exist_ok=True)
if E8_CODE not in sys.path:
    sys.path.append(E8_CODE)                     # appended, read-only

import e8_weights as W      # noqa: E402  production weights (option-B EW_d), import-time self-checks
import e8_formulas as FM    # noqa: E402  production step algebra (Horner forms, scalar_roots)

GAMMA_W = W.GAMMA


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


PROV = {k: sha(os.path.join(E8_CODE, k)) for k in ("e8_weights.py", "e8_formulas.py", "e6_weights.py",
                                                    "e6_weights.json", "e7b_joint_weights.json")}


def pv(cs, z):
    z = np.asarray(z, dtype=complex)
    acc = np.zeros_like(z) + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def weights(z):
    """R = P/E and W_X = EW_X/E at complex z (production coefficients)."""
    E = pv(W.ECO, z)
    return {"R": pv(W.PCO, z) / E, "Wnp1": pv(W.WNP1, z) / E, "Wn": pv(W.WN, z) / E, "Wnm1": pv(W.WNM1, z) / E,
            "Wd": pv(W.WD, z) / E, "E": E}


def dump(name, obj):
    p = os.path.join(RES, name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    return p
