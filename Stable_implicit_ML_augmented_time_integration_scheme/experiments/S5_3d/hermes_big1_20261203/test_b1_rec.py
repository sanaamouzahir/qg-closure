"""test_b1_rec.py -- the record path on ONE REAL record of EACH 3-D source (arm A data_r0, D1 data_d1), fetched byte-exact
from ORCD (sha256 checked), plus the d = 2 slab checks and the d = 1 / d = 2 records of the 1-D / 2-D writers when given.
    B1_INPUTS=<folder> python -B test_b1_rec.py
<folder> holds armA_record_index.csv, d1_record_index.csv, armA_selected_passes_netoff.csv, A-L1.npz, R-1_nn.npz,
armA/{steps,recs}/..., d1/{steps,recs}/... and NN-OOL's offline per-record tables nnool_rec/{A-L1,R-1}.csv (job 31318733).
Optional: B1_REC1D=<data folder of the 1-D writer>, B1_REC2D=<data folder of the 2-D writer> (their record_index.csv)."""
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import b1_n2 as N  # noqa: E402
import b1_rec as B  # noqa: E402

IN = os.environ.get("B1_INPUTS", "")
RES = []
REAL = {"armA": "TGVk0p2_64|123|10|2|netoff|0", "d1": "TGVk0p4_64|123|5|3|netoff|0"}
SHA = {"armA/steps/TGVk0p2_64_N0123_s00010.npz": "f0ff8fa9b5b245d587b3d8017bb8fdbf6528bb6882e5d49f4af1d1f058983764",
       "armA/recs/TGVk0p2_64_N0123_s00010_k02.npz": "967d17dc6f007dd8b73fb031c1d2bb4a8fc7a6c5c27d2cc53dd7f26278a171bd",
       "d1/steps/TGVk0p4_64_N0123_s00005.npz": "865368ce6a42b1f302c544bcec6e8a02854fb5d691ac1173e1068918ac392299",
       "d1/recs/TGVk0p4_64_N0123_s00005_k03.npz": "fa7e1c7dae3c36b2c878e85a176c2dd9abacbddf833b935643521c8fe9a5634c",
       "A-L1.npz": "084780b8e37a4bc0386b611c4e9e3c2b6d49986b8a9efa5743834e4e6e43438f",
       "R-1_nn.npz": "c5d82c477f86aa2fb4d36e0d90419cce4e93a08badf0052eb309b6a3e578b58f"}


def check(name, ok, msg):
    RES.append((name, bool(ok)))
    print("%s %s %s" % ("ok  " if ok else "FAIL", name, msg))


def p(*a):
    return os.path.join(IN, *a)


def t_inputs():
    bad = [k for k, v in SHA.items() if not os.path.exists(p(k)) or B.sha256_file(p(k)) != v]
    check("R0", not bad, "real inputs present, sha256 equal to ORCD's (%d files)%s" % (len(SHA), " BAD %s" % bad if bad else ""))
    return not bad


def t_manifest():
    ia, i1 = B.read_csv(p("armA_record_index.csv")), B.read_csv(p("d1_record_index.csv"))
    rows, skipped = B.manifest3({"armA": ia, "d1": i1})
    cnt = {}
    for r in rows:
        cnt[(r["role"], r["case"], r["split"])] = cnt.get((r["role"], r["case"], r["split"]), 0) + 1
    by_case = {}
    for r in rows:
        by_case[r["case"]] = by_case.get(r["case"], 0) + 1
    want = {"TGVL_64": 662, "TGVk0p1_64": 718, "TGVk0p2_64": 393, "TGVk0p8_64": 673, "TGVk0p252_64": 718,
            "TGVk0p4_64": 390, "KHr_64": 694, "KHk0p0336_64": 693, "KHk0p048_64": 389}
    sel = {(s["case"], s["rung"], s["n"], s["k"]): s["pick"] for s in B.read_csv(p("armA_selected_passes_netoff.csv"))}
    pk = [(r["pick"], sel.get((r["case"], r["rung"], r["n"], r["k"]))) for r in rows if r["source"] == "armA"]
    mism = sum(1 for a, b in pk if a != b)
    check("R1", by_case == want and skipped == {"KHk0p024_64": 144, "TGC_64": 235} and mism == 0 and
          all(r["level"] == "full" for r in rows),
          "manifest: per case %s; skipped %s; pick rule == arm A's sel csv on %d records (%d differ); split counts %s" % (
              by_case, skipped, len(pk), mism, sorted(cnt.items())))
    return rows


def t_records(rows):
    Wa, Wr = B.lin_W(p("A-L1.npz")), B.lin_W(p("R-1_nn.npz"))
    ref = {}
    for nm in ("A-L1", "R-1"):
        for r in B.read_csv(p("nnool_rec", "%s.csv" % nm)):
            if r["rid"] in REAL.values():
                ref[(nm, r["rid"])] = float(r["r"])
    out, worst, ok = [], 0.0, True
    for src, rid in REAL.items():
        m = [r for r in rows if r["rid"] == rid and r["source"] == src][0]
        rec = B.load(p(src), m)                          # index sha256 of the arrays checked inside
        q = B.xy(rec)
        for nm, W in (("A-L1", Wa), ("R-1", Wr)):
            c = q["s"].reshape(5, 1, 1, 1) * B.lin_apply_np(W, q["X"])
            r, _ = B.r_of(q["e"], c, q["w"])
            dev = abs(r - ref[(nm, rid)]) / ref[(nm, rid)]
            worst = max(worst, dev)
            out.append("%s %s r %.10f (NN-OOL %.10f)" % (src, nm, r, ref[(nm, rid)]))
        ok &= rec["dk"].shape == (5, 64, 64, 64) and np.isfinite(q["label_res_over_e"])
        out.append("%s label residual / |e| = %.2e" % (src, q["label_res_over_e"]))
    check("R2", ok and worst <= 1e-9, "one real record per source through the reader: %s; max rel dev vs NN-OOL's per-record r "
          "%.1e (A-L1 and R-1 applied on the reader's float32 inputs)" % ("; ".join(out), worst))
    return Wr


def t_jax(rows, Wr):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    m = [r for r in rows if r["rid"] == REAL["armA"]][0]
    q = B.xy(B.load(p("armA"), m))
    yn = B.lin_apply_np(Wr, q["X"])
    yj = np.asarray(B.lin_apply_jax(Wr, jnp.asarray(q["X"][None])))[0]
    P = [(jnp.asarray(W), jnp.asarray(b)) for W, b in N.init_params(0)]
    y0 = np.asarray(N.forward_jax(P, jnp.asarray(q["X"])))           # zero last layer: N2 = 0 at step 0
    check("R3", float(np.max(np.abs(yn - yj))) <= 1e-12 and float(np.max(np.abs(y0))) == 0.0,
          "R-1 in jax == numpy on the real record (max %.1e); N2 at init = 0 exactly, so LS starts at R-1" % float(
              np.max(np.abs(yn - yj))))


def t_slab():
    keep_tol, B.SLAB_REL_TOL = B.SLAB_REL_TOL, 0.0       # the strict (bitwise) rule is what R4 tests
    try:
        _t_slab()
    finally:
        B.SLAB_REL_TOL = keep_tol


def _t_slab():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(5, 8, 8, 1)) * np.array([1, 1, 1, 0, 1.0]).reshape(5, 1, 1, 1)
    a = np.repeat(base, 5, axis=3)
    v = B.view(a, 2, "u")
    ok = v.shape == (4, 8, 8) and np.array_equal(v, np.delete(base[..., 0], 3, axis=0))
    errs = []
    b = a.copy()
    b[0, 1, 1, 2] += 1e-15
    c = a.copy()
    c[3, 0, 0, :] = 1e-300
    for x in (b, c):
        try:
            B.view(x, 2, "u")
            errs.append("accepted")
        except B.RecordError as ex:
            errs.append(str(ex))
    ok &= errs[0].endswith("not uniform in z (bitwise)") and errs[1].endswith("rho w is not zero (bitwise)")
    ok &= list(B.w_view(np.arange(5.0), 2)) == [0.0, 1.0, 2.0, 4.0]
    check("R4", ok, "d = 2 slab view: (5, N, N, 5) -> (4, N, N); refuses %s" % errs)


def t_other(var, d):
    root = os.environ.get(var, "")
    if not root:
        print("skip %s (no %s)" % ("R5" if d == 1 else "R6", var))
        return
    idx = B.read_csv(os.path.join(root, "record_index.csv"))
    roles = {r["case"]: ("train", "own", 0.0) for r in idx}
    rows, _ = B.manifest_rows(d, idx, "own", roles)
    worst, n = 0.0, 0
    for m in rows[:20]:
        q = B.xy(B.load(root, m))
        ref = B.fnum(m.get("ne") or [r for r in idx if r["rid"] == m["rid"]][0].get("ne"))
        if np.isfinite(ref):                             # d = 2: the index's ne is over the 5-plane slab, 5 fields
            worst = max(worst, abs(q["ne"] * (np.sqrt(5.0) if d == 2 else 1.0) - ref) / ref)
        n += 1
        assert q["X"].shape[:2] == (B.NF[d], 2)
    check("R5" if d == 1 else "R6", n > 0 and worst <= (1e-12 if d == 1 else 1e-2),
          "d = %d writer's records read back: %d records, shapes %s, |e|_S (x sqrt 5 at d = 2: the slab's planes) vs index ne max rel dev %.1e" % (
              d, n, q["X"].shape, worst))


if __name__ == "__main__":
    if not IN or not os.path.isdir(IN):
        print("FAIL B1_INPUTS not set / missing")
        sys.exit(1)
    if t_inputs():
        rows = t_manifest()
        Wr = t_records(rows)
        if "--no-jax" not in sys.argv:
            t_jax(rows, Wr)
    t_slab()
    t_other("B1_REC1D", 1)
    t_other("B1_REC2D", 2)
    bad = [n for n, ok in RES if not ok]
    print("ALL OK" if not bad else "FAILED: %s" % bad)
    sys.exit(0 if not bad else 1)
