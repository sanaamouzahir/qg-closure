"""test_hn_inloop.py -- tiny CPU tests of hn_inloop's own parts against the real modules (no solver run):
LIN in jax == t1_geom.apply_full; the ONE / ALT / zero gate rules; the J3 recorder's Gram-term r_lin == the direct r.
    python test_hn_inloop.py   (JAX_PLATFORMS=cpu, JAX_ENABLE_X64=1)"""
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import hn_inloop as HI  # noqa: E402
import t1_geom as TG  # noqa: E402

NG = 10


def pre_jax():
    """job 31036439: LinCorr imported jax before the solver chain (s5_run asserts it is not).  LazyLinCorr must not; the
    smoke identity of step-limited runs must accept err_T keys absent in both rows (and only that)"""
    had = "jax" in sys.modules
    for m in ("zero", "ONE"):
        HI.LazyLinCorr(np.zeros((5, 190)), np.ones(5), m, 0.5, None)
    assert ("jax" in sys.modules) == had, "LazyLinCorr imported jax at construction"
    print("ok LazyLinCorr builds without importing jax (jax before: %s)" % had)
    rec = dict(passes=dict(identical=True), err_T_rel_l2=dict(identical=False), err_T_scheme_norm=dict(identical=False),
               ok=False)
    assert HI.smoke_errT_absent(rec, {}, {})["ok"]
    assert not HI.smoke_errT_absent(rec, {"err_T_rel_l2": 1.0}, {})["ok"]
    assert not HI.smoke_errT_absent(dict(rec, passes=dict(identical=False)), {}, {})["ok"]
    print("ok smoke err_T absent-in-both rule (narrow)")
    i1_gate_labels()


def _wcsv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def i1_gate_labels():
    """job 31049713: I1 == HERM except the record-only gate columns and 'phi_pre_floor' vs 'floor' (rows as observed in
    j2r1/smoke).  The rule must pass exactly that and fail any other difference"""
    import tempfile
    P = dict(step="2", k="7", d="4.452604394605898e-10", q_phi="0.7357159509362688", gate_open="1", cross_l="",
             test="floor", stop="floor", phi_pre="", wall_pass_s="0.05", rec_s="0.01")
    P1 = dict(P, k="1", test="", stop="", gate_open="0")
    S = dict(step="2", passes_total="8", gate_opens="6", stop="floor", stop_kinds_full='{"floor": 1}', wall_step_s="0.5")
    hp, hs = [P1, P], [S]
    ip = [dict(P1, gate_open="1", cross_l="0", wall_pass_s="0.07"),
          dict(P, cross_l="0", test="phi_pre_floor", stop="phi_pre_floor", phi_pre="phi_pre_floor")]
    i_s = [dict(S, gate_opens="7", stop="phi_pre_floor", stop_kinds_full='{"phi_pre_floor": 1}', wall_step_s="1.2")]
    base = dict(ledger=dict(identical=True), errors=dict(identical=True), ok=False,
                **{"passes.csv": dict(identical=False), "steps.csv": dict(identical=False)})

    def run(ipr, isr, fires=0, rec=base):
        with tempfile.TemporaryDirectory() as t:
            da, db = os.path.join(t, "H"), os.path.join(t, "I")
            os.makedirs(da)
            os.makedirs(db)
            _wcsv(os.path.join(da, "passes.csv"), hp)
            _wcsv(os.path.join(da, "steps.csv"), hs)
            _wcsv(os.path.join(db, "passes.csv"), ipr)
            _wcsv(os.path.join(db, "steps.csv"), isr)
            return HI.smoke_i1_gate_labels(rec, da, db, fires)
    r = run(ip, i_s)
    assert r["ok"] and r["passes.csv"]["raw_diff_cols"] == ["cross_l", "gate_open", "phi_pre", "stop", "test"], r
    assert r["steps.csv"]["raw_diff_cols"] == ["gate_opens", "stop", "stop_kinds_full"], r
    assert not run([ip[0], dict(ip[1], d="4.4526e-10")], i_s)["ok"]                  # a number differs
    assert not run(ip, [dict(i_s[0], passes_total="9")])["ok"]
    assert not run([ip[0], dict(ip[1], test="phi_pre_theta", stop="phi_pre_theta")], i_s)["ok"]   # theta not mapped
    assert not run([ip[0], dict(ip[1], q_phi="0.7", phi_pre="x")], i_s)["ok"]
    assert not run(ip[:1], i_s)["ok"]                                                  # row count
    assert not run(ip, i_s, fires=1)["ok"] and not run(ip, i_s, fires=None)["ok"]   # only when I1 fired 0 times
    assert not run(ip, i_s, rec=dict(base, ledger=dict(identical=False)))["ok"]      # ledger still strict
    print("ok I1 gate-label rule (narrow: record-only gate columns + phi_pre_floor label only)")


def main():
    pre_jax()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rng = np.random.default_rng(1)
    W = rng.normal(size=(5, 190))
    sig = rng.uniform(0.05, 0.1, size=5)
    d, dp = rng.normal(size=(5, NG, NG, NG)), rng.normal(size=(5, NG, NG, NG))
    c = np.asarray(HI.lin_c_fn()(jnp.asarray(W), jnp.asarray(sig), jnp.asarray(d), jnp.asarray(dp)))
    sd = np.max(np.abs(d), axis=(1, 2, 3))
    ref = TG.apply_full(TG.feat_fields(d, dp, sd), W, sig * sd)
    assert np.max(np.abs(c - ref)) <= 1e-10 * np.max(np.abs(ref)), np.max(np.abs(c - ref))
    print("ok LIN jax == t1_geom.apply_full")
    L = HI.LinCorr(W, sig, "ONE", 0.5, None)
    assert not L.gate_open(1, 0.9)                    # G1: k >= 2
    assert L.gate_open(2, 0.9)
    L.fired, L.last_fire = True, 2
    assert not L.gate_open(3, 0.9)                    # ONE: no second fire in the attempt
    assert not L.gate_open(1, 0.9) and L.gate_open(2, 0.9)   # new attempt resets
    assert not L.gate_open(2, 0.45) and not L.gate_open(2, 2.6)   # G3 threshold on min(1, q), G4 upper 2.5
    assert L.gate_open(2, 1.7)                        # min(1, 1.7) = 1 > 0.5
    A = HI.LinCorr(W, sig, "ALT", 0.5, None)
    A.gate_open(1, 0.9)
    assert A.gate_open(2, 0.9)
    A.fired, A.last_fire = True, 2
    assert not A.gate_open(3, 0.9) and A.gate_open(4, 0.9)    # ALT: only after a plain iteration
    Z = HI.LinCorr(W, sig, "zero", 0.5, None)
    assert Z.correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.9, None, 1.0, 1.0)[0] is None
    print("ok gate rules ONE / ALT / zero")

    class _P(object):
        @staticmethod
        def norm(x):
            return float(jnp.sqrt(jnp.sum(x * x)))

    class _S(object):
        p = _P()
    LZ, L1 = HI.LazyLinCorr(W, sig, "ONE", 0.5, None), HI.LinCorr(W, sig, "ONE", 0.5, None)
    cz = LZ.correct(_S(), 2, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.9, None, 1.0, 1.0)[0]
    c1 = L1.correct(_S(), 2, None, jnp.asarray(d), 1.0, dict(d_prev=jnp.asarray(dp)), 0.9, None, 1.0, 1.0)[0]
    assert np.array_equal(np.asarray(cz), np.asarray(c1)) and LZ.cnt == L1.cnt and LZ.fired and LZ.last_fire == 2
    assert HI.LazyLinCorr(W, sig, "zero", 0.5, None).correct(None, 2, None, d, 1.0, dict(d_prev=dp), 0.9, None, 1.0,
                                                            1.0)[0] is None
    print("ok LazyLinCorr == LinCorr bit for bit (ONE fire), zero mode returns None")
    # J3 Gram terms: r(W) from (G, Xe, e2f) == the direct r on the full field
    e = rng.normal(size=(5, NG, NG, NG))
    w = rng.uniform(0.5, 2, size=(5, 1, 1, 1))
    s = sig * sd
    x10 = TG.feat_fields(d, dp, sd)
    X = TG.feats_at(x10, np.arange(e[0].size))
    G, Xe, e2f, w2 = X.T @ X, e.reshape(5, -1) @ X, np.sum(e.reshape(5, -1) ** 2, axis=1), w.reshape(-1) ** 2
    res = sum(w2[f] * (e2f[f] - 2 * s[f] * W[f] @ Xe[f] + s[f] ** 2 * W[f] @ G @ W[f]) for f in range(5))
    r_gram = math.sqrt(res / float(np.sum(w2 * e2f)))
    r_dir = TG.nrm(e - TG.apply_full(x10, W, s), w) / TG.nrm(e, w)
    assert abs(r_gram - r_dir) <= 1e-9 * r_dir, (r_gram, r_dir)
    print("ok J3 Gram r == direct r (%.6g)" % r_dir)
    print("ALL OK")


if __name__ == "__main__":
    main()
