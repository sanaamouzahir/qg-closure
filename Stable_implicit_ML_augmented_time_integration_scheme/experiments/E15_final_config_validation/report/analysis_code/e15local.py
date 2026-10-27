"""Shared helpers for the E15 FINAL laptop analysis (2026-10-09): read the LOCAL results copy (fetched 2026-10-09)."""
import json, os, math
HERE = os.path.dirname(os.path.abspath(__file__))
E15 = os.path.normpath(os.path.join(HERE, "..", ".."))
RES = os.path.join(E15, "results")
EXP = os.path.normpath(os.path.join(E15, ".."))
E12RES = os.path.join(EXP, "E12_cheap_variant_decisive", "results_orcd_20261008")

def entry(eid, base=RES):
    p = os.path.join(base, "entries", eid.replace("|", "__") + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))

def row(eid, base=RES):
    e = entry(eid, base)
    return None if e is None else e["row"]

def gabs(s):
    """accepted absolute true residual of a step record"""
    return s["G0"] * s["G_final_over_G0"] if s.get("G_final_over_G0") is not None else float("nan")

def fmt(x, f="%.3g"):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f % x

def med(v):
    v = sorted(v)
    n = len(v)
    return float("nan") if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))
