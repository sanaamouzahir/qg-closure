"""test_pa_guard.py -- the 19 Dec growth-guard fix (pa_guard.guard_ref; job 33655024's false 'broke' on C0 / C2 / C5).
Real initial states, no hand-made fields: the production mesh (pa_spec.case_json's domain, cell centres, the code of
pa_run.ic_check) and the paper's primitives (pa_spec.ic_numpy, the function pa_run.ic_check compares the built u(0)
with), turned into conserved rows by inverting pa_run.prim -- the inversion is verified by pa_run.prim itself.  Row
maxima by pa_ark.rowmax, the guard statistic by the expression of pa_ark.child_ark.  Numpy only (no jax).
Run with S5_CODE_ROOT = a checkout of the tree (default: this tree):   python -I test_pa_guard.py"""
import ast
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SROOT = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.environ["S5_CODE_ROOT"] = SROOT
os.environ["PAB_CUT"] = ""                       # JOB 2 (no family-B cut)
sys.path[:0] = [HERE, os.path.join(SROOT, "experiments", "S5_3d", "paper_anchored_herm_20261206")]
import numpy as np  # noqa: E402
import pa_ark as A  # noqa: E402
import pa_guard as PG  # noqa: E402
P, R = A.P, A.R
OK = []


def check(name, cond, info=""):
    OK.append((name, bool(cond)))
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, info))


def real_u0(cid):
    """the case's conserved u(0) on its production mesh (pa_run.ic_check's mesh, pa_spec.ic_numpy's primitives)"""
    c = P.case(cid)
    dom = P.case_json(cid)["domain"]
    ax = []
    for k in "xyz":
        lo, hi = dom[k]["range"]
        n = dom[k]["cells"]
        ax.append(lo + (np.arange(n) + 0.5) * (hi - lo) / n)
    X, Y, Z = np.meshgrid(ax[0], ax[1], ax[2], indexing="ij")
    w = P.ic_numpy(np, cid, X, Y, Z)
    rho = w["rho"] * np.ones_like(X)
    g = c["gamma"]
    E = w["p"] / (g - 1.0) + 0.5 * rho * (w["u"] ** 2 + w["v"] ** 2 + w["w"] ** 2)
    U = np.stack([rho, rho * w["u"], rho * w["v"], rho * w["w"] * np.ones_like(X), E])
    back = R.prim(np, U, g)                      # the production inverse recovers the paper's primitives
    err = max(float(np.max(np.abs(b - w[k] * np.ones_like(X)))) for b, k in zip(back, ("rho", "u", "v", "w", "p")))
    return U, err, tuple(c["shape"])


def growth_of(U, gref):
    """pa_ark.child_ark's guard statistic, verbatim: gm = rowmax(U); max(gm / max(m0max, 1e-300)), m0max = guard_ref"""
    gm = np.asarray(A.rowmax(np, U))
    return float(np.max(gm / np.maximum(np.asarray(gref), 1e-300)))


def scaled(U, row, f):
    V = U.copy()
    V[row] = V[row] * f
    return V


C_CASES = ("C0", "C2", "C5")
A_CASES = ("A0", "A1", "A2", "A3", "A4", "A5")
U0, M0, REF = {}, {}, {}
for cid in C_CASES + A_CASES:
    U, err, shape = real_u0(cid)
    U0[cid], M0[cid] = U, A.rowmax(np, U)
    REF[cid] = PG.guard_ref(M0[cid])
    check("%s real u(0): production grid %s, pa_run.prim round trip" % (cid, shape),
          U.shape[1:] == shape and err < 1e-12, err)

# 0 the diagnosis reproduces on the real states: C rho v ~0.015 at t 0, A rho w = 0 exactly
for cid in C_CASES:
    check("%s t 0: rho v max ~0.015 (seeded KH mode)" % cid, 0.012 < M0[cid][2] < 0.018, M0[cid])
for cid in A_CASES:
    check("%s t 0: rho w max = 0 exactly" % cid, M0[cid][3] == 0.0, M0[cid])
U = scaled(U0["C0"], 2, 12.0)
old = float(np.max(np.asarray(A.rowmax(np, U)) / np.maximum(np.asarray(M0["C0"]), 1e-300)))
check("C0: the OLD per-row guard trips on rho v x 12 (the false positive)", old > A.GROWTH, old)

# 1 C0 / C2 / C5: physical KH growth of rho v (x 10, x 30 from its t 0 value) does NOT trip
for cid in C_CASES:
    for f in (10.0, 30.0):
        gr = growth_of(scaled(U0[cid], 2, f), REF[cid])
        check("%s: rho v x %g -> no trip" % (cid, f), gr <= A.GROWTH, "growth %.4g ref %s" % (gr, REF[cid]))

# 2 A cases: w growing from 0 (to 0.5 x and 5 x the shared momentum scale) does NOT trip
for cid in A_CASES:
    s = REF[cid][1]
    for f in (0.5, 5.0):
        V = U0[cid].copy()
        V[3] = f * s * np.sin(np.linspace(0.0, 6.0, V[3].size)).reshape(V[3].shape)
        gr = growth_of(V, REF[cid])
        check("%s: rho w from 0 to %g x momentum scale -> no trip" % (cid, f), gr <= A.GROWTH, "growth %.4g" % gr)

# 3 real blow-ups still trip: state x 20; rho u x 11; each row x 20 where the row sets its own scale; a momentum row
#   (rho v in C, rho w in A) above 11 x the shared momentum scale
for cid in C_CASES + A_CASES:
    gr = growth_of(U0[cid] * 20.0, REF[cid])
    check("%s: state x 20 -> trips" % cid, gr > A.GROWTH, "growth %.4g" % gr)
    gr = growth_of(scaled(U0[cid], 1, 11.0), REF[cid])
    check("%s: rho u x 11 -> trips" % cid, gr > A.GROWTH, "growth %.4g" % gr)
    for i in range(5):
        if M0[cid][i] >= REF[cid][i] * (1.0 - 1e-12):
            gr = growth_of(scaled(U0[cid], i, 20.0), REF[cid])
            check("%s: row %d x 20 -> trips" % (cid, i), gr > A.GROWTH, "growth %.4g" % gr)
    i = 2 if cid[0] == "C" else 3
    V = U0[cid].copy()
    V[i] = 0.0
    V[i].flat[0] = 11.0 * REF[cid][1]
    gr = growth_of(V, REF[cid])
    check("%s: momentum row %d at 11 x the shared scale -> trips" % (cid, i), gr > A.GROWTH, "growth %.4g" % gr)

# 4 the machine check: the raw per-row t 0 maxima are refused as the reference; guard_ref passes; degenerate refused
for cid in ("C0", "A1"):
    try:
        PG.check_guard_ref(M0[cid], M0[cid])
        bad = False
    except AssertionError as ex:
        bad = "momentum row" in str(ex) or "below" in str(ex)
    check("%s: check_guard_ref refuses the raw per-row maxima" % cid, bad)
    check("%s: check_guard_ref accepts guard_ref" % cid, PG.check_guard_ref(M0[cid], REF[cid]))
    r = REF[cid]
    check("%s: every ref entry finite and >= 1e-3 x max" % cid,
          all(np.isfinite(r)) and min(r) >= 1e-3 * max(r) * (1 - 1e-12), r)
for bad_in, name in (([0.0] * 5, "all-zero t 0 maxima"), ([1.0, float("nan"), 0.0, 0.0, 1.0], "nan t 0 max"),
                     ([1.0, 1.0], "2 rows")):
    try:
        PG.guard_ref(bad_in)
        refused = False
    except ValueError:
        refused = True
    check("guard_ref refuses %s" % name, refused)
check("1-D / 2-D layouts: 1 and 2 momentum rows share one scale",
      PG.guard_ref([1.0, 0.0, 10.0]) == [1.0, 1e-2, 10.0] and PG.guard_ref([1.0, 2.0, 0.0, 10.0]) == [1.0, 2.0, 2.0, 10.0])

# 5 child_ark uses it: the denominator is guard_ref (AST of the real pa_ark.py), meta.json records ref + rule
src = open(A.__file__, encoding="utf-8").read()
fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "child_ark"][0]
body = ast.get_source_segment(src, fn)
check("child_ark: m0max = guard_ref via PG.apply_to_meta, old per-row denominator gone",
      "PG.apply_to_meta(meta)" in body and "m0max = np.asarray(gref)" in body
      and 'np.asarray(meta["rowmax_t0"])' not in body)
check("child_ark: nonfinite / 1e6 / admissibility checks unchanged",
      'BLOWUP * (1.0 + n0)' in body and "prob.admissible(u1)" in body and "math.isfinite(nu1)" in body)
with tempfile.TemporaryDirectory() as T:
    m0 = os.path.join(T, "meta.json")
    A.wjson(m0, dict(task="ark3:C0:0", rowmax_t0=M0["C0"]))         # as child_ark writes it before the first step
    meta = A.rjson(m0)
    gref, changed = PG.apply_to_meta(meta)
    if changed:
        A.wjson(m0, meta)
    back = A.rjson(m0)
    check("meta.json records guard_ref and GUARD_RULE", changed and back.get("guard_ref") == REF["C0"]
          and back.get("guard_rule") == PG.GUARD_RULE, json.dumps(back)[:300])
    check("resume: second apply changes nothing", PG.apply_to_meta(A.rjson(m0))[1] is False)
    back["guard_ref"] = M0["C0"]
    try:
        PG.apply_to_meta(back)
        refused = False
    except SystemExit:
        refused = True
    check("meta.json with a different guard_ref refused", refused)
print("GUARD_RULE:", PG.GUARD_RULE)
for cid in C_CASES + ("A1",):
    print("%s rowmax_t0 %s guard_ref %s" % (cid, ["%.4g" % x for x in M0[cid]], ["%.4g" % x for x in REF[cid]]))
print("\n%d / %d passed" % (sum(v for _, v in OK), len(OK)))
sys.exit(0 if all(v for _, v in OK) else 1)
