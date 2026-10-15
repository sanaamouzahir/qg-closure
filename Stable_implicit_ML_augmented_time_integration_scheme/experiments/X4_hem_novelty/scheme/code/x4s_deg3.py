"""X4 '+edeg3' (Sanaa 2026-10-15 response, item 2): the degree-3 denominator E_deg3 as a selectable weight set, OFF by
default (imported by e31_run.run_entry only when '+edeg3' is in the id).  ONE change: the set pe_pfloor -> pe_deg3
(E_DEG3 of inputs/novelty_v3/hem_coefficients.py, two-step numerators by its strict-accuracy solver; built by
x4s_build_deg3.py).  Everything downstream follows the set through the existing production path, as for +perun /
+x3r: o1_gpu.install_set swaps W8 and rebuilds the Route-2 heat preconditioner from the set's poles, and
make_mheat_r2 handles 1 real pole + 1 complex-conjugate pair through its existing complex-solve path
(3 factor solves per preconditioner application instead of 5 -- counted as 1 real + 1 complex solve per factor).
select() refuses +edeg3 with +perun / +x3r (alternative denominators), checks the deployed set file is byte-identical
to the lane copy, and returns 'pe_deg3'.  Its HEM-S numerators (+hems) are loaded by x4s_switch.load_hems('pe_deg3').
Pure python at import."""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SET = "pe_deg3"
LANE_COPY = os.path.join(HERE, "..", "sets", SET + ".json")
INFO = {}


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def select(opts, setname, sets_dir):
    assert "edeg3" in opts, opts
    assert "perun" not in opts and "x3r" not in opts, ("+edeg3, +perun and +x3r are alternative denominators", opts)
    dep = os.path.join(sets_dir, SET + ".json")
    assert os.path.exists(dep), ("pe_deg3.json not deployed to the sets directory", dep)
    assert _sha(dep) == _sha(LANE_COPY), "deployed pe_deg3.json differs from the X4 lane copy"
    _p = json.load(open(dep)).get("provenance") or {}
    assert _p.get("source", "").endswith("rHEM2_Edeg3_numerators_v2.json") and json.load(open(dep))["E"] ==         [1.0, -11.0 / 16.0, 5.0 / 24.0, -1.0 / 32.0], ("pe_deg3 must be the exact e = -1/32 set (numerics v2)", _p)
    prov = json.load(open(dep)).get("provenance") or {}
    INFO.update({"set": SET, "replaces": setname, "sha256": _sha(dep), "provisional": bool(prov.get("provisional", True)),
                 "source": prov.get("source"), "source_sha256": prov.get("source_sha256"),
                 "provisional_why": prov.get("provisional_why"),
                 "tau": -json.load(open(dep))["E"][3],
                 "switch_sha256": _sha(os.path.abspath(__file__))})
    return SET
