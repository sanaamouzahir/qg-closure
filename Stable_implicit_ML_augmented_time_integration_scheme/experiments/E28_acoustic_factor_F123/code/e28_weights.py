"""E28: the SWAPPABLE weight set (single source of truth for every E28 stream).

A WeightSet holds: the denominator E(x) (either the repeated pole (1 - gamma x)^5 or a list of distinct, possibly complex
poles p_j with E = prod (1 - x/p_j)), and the numerator polynomials P, EW_{n+1}, EW_n, EW_{n-1}, EW_d (ascending
coefficients, x^0 first).  The inner-operator factor mu(z) = 1 - W_{n+1}(0) z - W_d(0) z^2 is DERIVED from the set's x->0
values (option B: 29/48 and -1/8 -> mu = 1 - (29/48) z + z^2/8, shifts 2.416667 +- 1.469599 i), never hard-coded, so a
new set (E27) that changes W(0) is caught by check().

Default = production option B, loaded READ-ONLY from E8_implicit_slope_first_march/code/e8_weights.py (import-time
self-checks there).  A new set is loaded with WeightSet.from_json(path) where the JSON has keys
  {"name", "gamma" | "poles": [[re, im], ...], "P", "Wnp1", "Wn", "Wnm1", "Wd"}   (ascending coefficients of the
  E-MULTIPLIED numerators EW_k, i.e. the same convention as e8_weights).
Select in any E28 driver with the environment variable E28_WEIGHTS=<path to json> (unset = option B).
float64 / complex128 throughout.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, "..", ".."))
E8_CODE = os.path.join(EXP, "E8_implicit_slope_first_march", "code")


def polyval_asc(cs, z):
    z = np.asarray(z, dtype=complex)
    acc = np.zeros_like(z) + cs[-1]
    for c in cs[-2::-1]:
        acc = acc * z + c
    return acc


def polymat_asc(cs, X, v):
    """sum_k cs[k] X^k v by Horner, X a matrix or a callable v -> X v."""
    mv = X if callable(X) else (lambda w: X @ w)
    acc = cs[-1] * v
    for c in cs[-2::-1]:
        acc = mv(acc) + c * v
    return acc


class WeightSet:
    def __init__(self, name, P, Wnp1, Wn, Wnm1, Wd, gamma=None, poles=None):
        assert (gamma is None) != (poles is None), "give gamma (repeated pole) or poles (distinct), not both"
        self.name = name
        self.P, self.Wnp1, self.Wn, self.Wnm1, self.Wd = (tuple(float(c) for c in a) for a in (P, Wnp1, Wn, Wnm1, Wd))
        self.gamma = None if gamma is None else float(gamma)
        self.poles = None if poles is None else tuple(complex(p) for p in poles)
        # E coefficients (ascending)
        if self.gamma is not None:
            e = np.polynomial.polynomial.polypow([1.0, -self.gamma], 5)
        else:
            e = np.array([1.0 + 0j])
            for p in self.poles:
                e = np.polynomial.polynomial.polymul(e, [1.0, -1.0 / p])
            assert np.max(np.abs(np.imag(e))) < 1e-12, "poles must come in conjugate pairs"
            e = np.real(e)
        self.E = tuple(float(c) for c in e)
        # mu from the x -> 0 values of W = EW/E (E(0) = 1)
        self.a1 = self.Wnp1[0]
        self.a2 = -self.Wd[0]
        self.mu = (1.0, -self.a1, self.a2)              # mu(z) = 1 - a1 z + a2 z^2
        disc = complex(self.a1 ** 2 - 4 * self.a2)
        self.mu_roots = ((self.a1 + np.sqrt(disc)) / (2 * self.a2), (self.a1 - np.sqrt(disc)) / (2 * self.a2))

    @classmethod
    def option_b(cls):
        if E8_CODE not in sys.path:
            sys.path.append(E8_CODE)
        import e8_weights as W8  # noqa: E402  (read-only)
        return cls("optionB", W8.PCO, W8.WNP1, W8.WN, W8.WNM1, W8.WD, gamma=W8.GAMMA)

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        poles = None if "poles" not in d else [complex(a, b) for a, b in d["poles"]]
        return cls(d.get("name", os.path.basename(path)), d["P"], d["Wnp1"], d["Wn"], d["Wnm1"], d["Wd"],
                   gamma=d.get("gamma"), poles=poles)

    @classmethod
    def from_env(cls):
        p = os.environ.get("E28_WEIGHTS")
        return cls.option_b() if not p else cls.from_json(p)

    # scalar evaluations
    def Ex(self, x):
        return polyval_asc(self.E, x)

    def W(self, key, x):
        return polyval_asc(getattr(self, key), x) / self.Ex(x)

    def mu_of(self, z):
        return 1.0 - self.a1 * z + self.a2 * z * z

    def mu_inv_pf(self, z):
        """mu(z)^-1 by partial fractions over the two roots r1, r2 (the two complex-shifted eliminations):
        mu(z) = a2 (z - r1)(z - r2)  ->  1/mu = [1/(z - r1) - 1/(z - r2)] / (a2 (r1 - r2))."""
        r1, r2 = self.mu_roots
        return (1.0 / (z - r1) - 1.0 / (z - r2)) / (self.a2 * (r1 - r2))

    def check(self):
        out = {"name": self.name, "gamma": self.gamma, "poles": None if self.poles is None else
               [[p.real, p.imag] for p in self.poles], "W0": {k: getattr(self, k)[0] for k in
                                                              ("Wnp1", "Wn", "Wnm1", "Wd")},
               "mu": self.mu, "mu_roots": [[r.real, r.imag] for r in self.mu_roots]}
        z = np.linspace(-20, 20, 41) + 1j * np.linspace(-15, 15, 41)[:, None]
        out["pf_err"] = float(np.max(np.abs(self.mu_inv_pf(z) * self.mu_of(z) - 1.0)))
        out["mu_is_optionB"] = bool(abs(self.a1 - 29 / 48) < 1e-14 and abs(self.a2 - 1 / 8) < 1e-14)
        return out


if __name__ == "__main__":
    ws = WeightSet.from_env()
    print(json.dumps(ws.check(), indent=1))
