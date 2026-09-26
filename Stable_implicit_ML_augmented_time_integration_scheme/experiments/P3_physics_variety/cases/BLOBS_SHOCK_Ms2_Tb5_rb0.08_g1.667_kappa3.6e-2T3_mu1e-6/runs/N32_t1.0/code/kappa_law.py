"""P2 lane K1: single source of the conductivity law kappa(T) for every diagnostic (L009).

The case JSON's CUSTOM thermal_conductivity string is the authority (JAX-Fluids evaluates it).
preflight.py, run_pilot.py and diagnostics.py do NOT hard-code the exponent: they parse the string
with parse_kappa() and evaluate kappa0 * T**n with the parsed (kappa0, n).  Accepted forms:
  "lambda T: <kappa0> * T"          -> n = 1   (this lane)
  "lambda T: <kappa0> * T**<int>"   -> n = <int>
Anything else raises (no silent default, L010).  preflight.py additionally checks the parsed law
against JAX-Fluids' own CUSTOM kappa on the IC temperature buffer (independent path, L008).
Pure python (no numpy / jax import): the power works on floats, numpy and jax arrays alike.
"""
import re

_PAT = re.compile(r"lambda T: ([0-9.eE+-]+) \* T(?:\*\*([0-9]+))?")


def parse_kappa(kstr: str):
    """(kappa0, n) from the case-file string; raises ValueError on any other form."""
    m = _PAT.fullmatch(kstr)
    if m is None:
        raise ValueError(f"unrecognised thermal_conductivity law: {kstr!r}")
    return float(m.group(1)), int(m.group(2)) if m.group(2) is not None else 1


def kappa_of(T, kappa0: float, n: int):
    """kappa0 * T**n (same law as the case string parse_kappa() was given)."""
    return kappa0 * T**n
