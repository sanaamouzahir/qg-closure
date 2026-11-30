"""hn_inloop.py -- HERMES night J2 (spec v4.1 section 4: in-solver ladder with the closed-form stencil LIN) and J3 (section 5:
plain HERM, geometry of the target at k = 1), ONE packed GPU job.  The solver is the locked twin (lock6) through the
existing paths, unchanged: hl_job10.run_cs (TGVk0p2_64, TGVk0p252_64, KHk0p0336_64) and hl_driver.run (KHr_64), as
benign_v1/bn_lock_run.run dispatches the census twin.  Variants are installed BESIDE the production code exactly as
v2_passes / eq_job do (an instance attribute replaces sch._passes_v3 BEFORE hermlocked.install wraps it, so the exit rule
acts on every variant as on HERM):
  HERM       nothing installed (lock6)
  AA1        eq_passes 'aa:1' (Anderson depth 1, type II, mixing 1; the 22 Nov eqerr arm)
  LIN_ONE_g  eq_passes kind 'corr' with LinCorr: c = s_k (W x) (W = lin_fit 'a', s_k = sigma_L max|d_k|), fired at the
             first iteration k >= 2 with min(1, q_gate) > g and q_gate <= 2.5 (G1-G4 of bn_config_v2 with G3 = g); no
             other fire in that attempt.  Full steps only (G5: pieces run plain, as every in-loop net of the tree).
  LIN_ALT_g  the same gate, fire whenever it holds and the previous iteration was plain
  I1         identity: LinCorr whose correct() returns None (correction forced to zero, gate evaluated) == HERM bit for bit
  K1         J3: eq_passes 'shadow_id' (uncharged shadow u* per full attempt; HERM bit for bit, its own unit test) + a
             record-only pass hook: at k = 1 (and k = 2, the same-run baseline) Q1..Q7 (t1_geom.quantities) from
             (d_k, d_(k-1), u*) and Q8 normal-equation terms (t1_geom.normal_eq_terms: 20,000 seeded points on fit steps
             n % 5 != 0; full-field Gram terms on held steps n % 5 == 0).  No field is stored, only scalars and 190x190
             Gram matrices.
Exit rule: 'on' = lock6 (B 19); 'off' = the rule installed INERT before the lock (hermlocked.install_exit_rule act False:
the lock's own install then skips it; would-be rejects are only logged), cap 60 (rhem3 PASS_CAP).
Every run (all arms): a record-only hook writes rate_trajectories.csv (one row per full-step attempt: q_k per pass, the
stopping pass, the reason, the passes where LIN fired).
Cost: the V2 pricer (hl_job8.checks_of, the case's own table: cs16 sweep10 staged tables; KHr_64 the wp16 item7_r2 staged
tables, read in place).  LIN is charged as its arithmetic: 950 axpy (5 x 190 taps) + 10 scale + 1 norm (max|d_k|) + 1
axpy (D = d + c) per fire, no 'nn' key.
    python hn_inloop.py run --case C --N n --arm ARM --exit on|off --out-root O [--max-steps k] (child)
    python hn_inloop.py all --night NIGHT [--only j2|j3]                                   (driver)"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(CODE)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "nn2_inloop1", "cs16"), os.path.join(S5, "hermlocked"), os.path.join(S5, "eqerr_20261122"),
           os.path.join(S5, "v2_trainer_20261122"), os.path.join(S5, "test1_geometry_20261124"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import hl_job as J  # noqa: E402
import hl_job8 as J8  # noqa: E402
import hl_job10 as J10  # noqa: E402

ARM = "herm_lock6"
SCR = "/orcd/scratch/orcd/010/sanaamz"
PRICE_IN = {"TGVk0p2_64": SCR + "/hermlocked3d/sweep10/inputs/cs16", "TGVk0p252_64": SCR + "/hermlocked3d/sweep10/inputs/cs16",
            "KHk0p0336_64": SCR + "/hermlocked3d/sweep10/inputs/cs16", "KHr_64": SCR + "/hermlocked3d/item7_r2/inputs/wp16"}
SIGMA_PLAN = SCR + "/v2_trainer/armA/train_r0/plan.json"
WP_CASES = ("KHr_64",)
J2_CASES = {"TGVk0p2_64": (147, 156, 165, 175, 184, 200, 220), "TGVk0p252_64": (147, 156, 165, 175, 184, 200, 220),
            "KHr_64": (192, 203, 215, 226, 246, 271, 320), "KHk0p0336_64": (192, 203, 215, 226, 246, 271, 320)}
J2_ARMS = [("HERM", "on"), ("LIN_ONE_g0.5", "on"), ("AA1", "on"), ("LIN_ONE_g0.4", "on"), ("LIN_ONE_g0.6", "on"),
           ("LIN_ALT_g0.5", "on"), ("HERM", "off"), ("AA1", "off"), ("LIN_ONE_g0.5", "off")]
J3_RUNS = [("TGVk0p2_64", 156), ("TGVk0p2_64", 175), ("TGVk0p2_64", 200), ("KHr_64", 215), ("KHr_64", 246),
           ("KHr_64", 271)]
J2_FAST = [(arm, "on", c, N) for arm in ("HERM", "AA1", "LIN_ONE_g0.5")
           for c, Ns in (("TGVk0p2_64", (156, 165, 175)), ("KHr_64", (215, 226, 246))) for N in Ns]   # TO_LANE_003
NVEC = 5 * 64 ** 3
SMOKE_N = {"TGVk0p2_64": 156, "KHr_64": 215}
G_UPPER = 2.5
N_PTS = 20000
SEED = 20261124
K_GEOM = (1, 2)


def _inputs_dir(hl, case):
    return PRICE_IN[case]


J8.inputs_dir = _inputs_dir                               # pricing tables read in place (staged, sha-checked earlier)


def say(m):
    print("[hn_inloop %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def tag_of(arm, ex):
    return "%s_exit%s" % (arm.replace(".", "p"), ex)


# ================================================================================================ LIN in the loop
def lin_c_fn():
    """jitted c = s (W x): x = d / max|d| and d_prev / max|d| (per field) shifted by t1_geom.offsets (periodic rolls)"""
    import jax
    import jax.numpy as jnp
    import t1_geom as TG
    offs = TG.offsets()

    @jax.jit
    def f(W, sigma, d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        x = jnp.concatenate([d / b, dp / b], axis=0)
        c = jnp.zeros_like(d)
        j = 0
        for g in range(10):
            for ax, o in offs:
                xs = x[g] if ax is None else jnp.roll(x[g], -o, axis=ax)
                c = c + W[:, j][:, None, None, None] * xs[None]
                j += 1
        return (sigma * sd)[:, None, None, None] * c
    return f


class LinCorr(object):
    """the LIN parts only, plugged into eq_passes' pass loop (kind 'corr'): gate, fire rule, c, charge"""
    name = "lin"

    def __init__(self, W, sigma, mode, g, rec):
        import jax.numpy as jnp
        self.W, self.sigma = jnp.asarray(W, jnp.float64), jnp.asarray(sigma, jnp.float64)
        self.mode, self.g, self.rec = mode, float(g), rec
        self.fn = lin_c_fn() if mode != "zero" else None
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)

    def gate_open(self, it, qg):
        if it == 1:                                   # first gate evaluation of an attempt: fresh attempt state
            self.fired, self.last_fire = False, None
        if it < 2 or qg is None or not math.isfinite(qg) or not (min(1.0, qg) > self.g and qg <= G_UPPER):
            return False
        if self.mode == "ONE" and self.fired:
            return False
        if self.mode == "ALT" and self.last_fire == it - 1:
            return False
        self.cnt["gate_open"] += 1
        return True

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        if self.mode == "zero":
            return None, dict(identity_zero=True)
        if nv.get("d_prev") is None:
            self.cnt["no_dprev"] += 1
            return None, dict(no_dprev=True)
        c = self.fn(self.W, self.sigma, d, nv["d_prev"])
        self.fired, self.last_fire = True, it
        self.cnt["fires"] += 1
        if self.rec is not None:
            self.rec.note_fire(it, qg, nd, float(sch.p.norm(c)))
        return c, dict(lin=True)

    def charge(self, sch, n):
        sch._V("axpy", n, 950)
        sch._V("scale", n, 10)
        sch._V("norm", n, 1)
        sch._V("axpy", n, 1)


class LazyLinCorr(LinCorr):
    """ADDITIVE fix (job 31036439 smoke): LinCorr.__init__ imports jax (jnp.asarray, lin_c_fn) BEFORE the solver's import
    chain (cs_wire -> ltj -> sfc -> foc -> lowq -> hfa -> a3c -> c3d -> s5_run), and s5_run asserts jax is not yet imported
    (it sets the XLA deterministic flag first): the I1 and LIN arms died at import (AssertionError, rc 1) and wrote no
    row.json.  Here W, sigma stay numpy until the first correct() call, which runs inside the solver loop (jax imported
    by the solver, its flags and x64 set).  Gate rules, fire rule, charge: unchanged (inherited)."""

    def __init__(self, W, sigma, mode, g, rec):           # noqa: super().__init__ not called on purpose (it imports jax)
        self.W, self.sigma = np.asarray(W, np.float64), np.asarray(sigma, np.float64)
        self.mode, self.g, self.rec = mode, float(g), rec
        self.fn, self._ready = None, False
        self.fired, self.last_fire = False, None
        self.cnt = dict(fires=0, gate_open=0, no_dprev=0)

    def _ensure(self):
        if not self._ready:
            import jax.numpy as jnp
            self.W, self.sigma = jnp.asarray(self.W, jnp.float64), jnp.asarray(self.sigma, jnp.float64)
            self.fn = lin_c_fn() if self.mode != "zero" else None
            self._ready = True

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        if self.mode == "zero":
            return None, dict(identity_zero=True)
        self._ensure()
        return LinCorr.correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu)


ERR_T_KEYS = ("err_T_rel_l2", "err_T_scheme_norm")


def smoke_errT_absent(rec, ra, rb):
    """the eq_job rule (eqerr_20261122/eq_job.smoke_errT_absent, job 30106806), copied: two STEP-LIMITED runs reach no T,
    nof writes no err_T_* key, and hl_job.identity_compare (written for full runs) marks an absent key 'not identical'.
    Narrow rule: a key ABSENT IN BOTH rows counts as identical (noted); present in either -> unchanged"""
    rec = dict(rec)
    for k in ERR_T_KEYS:
        if k not in ra and k not in rb:
            rec[k] = dict(identical=True, note="absent in both (step-limited run: no error at T)")
    rec["ok"] = all(v["identical"] for v in rec.values() if isinstance(v, dict))
    return rec


# job 31049713 smoke (j2r1/smoke, I1 vs HERM, TGVk0p2_64 N156, 3 steps, exit on): every column of passes.csv (19 rows) and
# steps.csv (3 rows) is equal except, besides timing, EXACTLY these record-only columns:
#   gate_open / gate_opens (steps; also solves.n_gate_open): the RECORDER's gate (nof_core: crossed = cross_l if given else
#     k < 2); eq_passes' corr loop sends cross_l=False, HERM sends none, so I1's k = 1 pass counts as gate-open (rows 1, 7,
#     12 = k 1 of each step; gate_opens 4/3/6 -> 5/4/7).  Never read by the iteration.
#   cross_l: '' (HERM, no event key) vs 0 (I1, eq_passes hook cross_l=False).  Never read by the iteration.
#   phi_pre + the stop label (passes test/stop, steps stop/stop_kinds_full): row 18 (step 2, k 7, q_gate 0.736 > g 0.5 so
#     the I1 gate was open) stopped as 'phi_pre_floor' in I1 and 'floor' in HERM.  eq_passes tests nd <= floor nu BEFORE
#     the correction; rhem3._v3_decide's first test is the same nd <= floor nu -> ('stop', 'floor'); the exit rule
#     (hermlocked.exit_decide) acts only on (None, None); the update is u + d in both.  Same test, same pass, same iterate.
# 'phi_pre_theta' is NOT mapped: never observed, and for q_gate in (1, 2.5] it can stop where HERM rejects rate_gt1.
I1_GATE_COLS = ("gate_open", "gate_opens", "cross_l", "phi_pre")
I1_LABEL_COLS = ("test", "stop", "stop_kinds_full")
I1_PRE_LABELS = (("phi_pre_floor", "floor"),)


def _i1_norm_rows(rows):
    """rows of passes / steps (timing columns already dropped by cs_erefcmp.rows): drop I1_GATE_COLS; in I1_LABEL_COLS
    only, map 'phi_pre_floor' -> 'floor' (plain strings and json count dicts such as stop_kinds_full)"""
    lab = dict(I1_PRE_LABELS)
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if k in I1_GATE_COLS:
                continue
            if k in I1_LABEL_COLS and isinstance(v, str):
                if v.startswith("{"):
                    try:
                        dct, m = json.loads(v), {}
                        for kk, n in dct.items():
                            kk = lab.get(kk, kk)
                            m[kk] = m.get(kk, 0) + n
                        v = json.dumps(m, sort_keys=True)
                    except ValueError:
                        pass
                else:
                    v = lab.get(v, v)
            o[k] = v
        out.append(o)
    return out


def smoke_i1_gate_labels(rec, da, db, fires):
    """job 31049713 smoke: I1 (correction forced to zero, gate evaluated) had every number of HERM (d_norm, q, Fq_d,
    decision, GMRES, L, ledger, C, errors) but its passes / steps CSVs differ in the gate's record-only columns: gate_open /
    gate_opens (the gate opened; HERM has none), cross_l ('' vs 0) and the stop label of a pass where the open gate's
    pre-test stopped first ('phi_pre_floor' = |d_k| <= floor nu, the same test HERM labels 'floor').
    Narrow rule, ONLY for I1 and ONLY when it fired 0 times: passes.csv / steps.csv count as identical when they are equal
    after dropping I1_GATE_COLS and mapping phi_pre_floor -> floor in I1_LABEL_COLS.  Every other column (all numbers, row counts) must still be
    equal; the raw differences are kept in the record.  Anything else -> unchanged."""
    import cs_erefcmp as EC
    rec = dict(rec)
    if rec.get("ok") or fires != 0:
        if fires != 0:
            rec["i1_gate_labels"] = "not applied: I1 fired %s times" % fires
        return rec
    for f in ("passes.csv", "steps.csv"):
        v = rec.get(f)
        if not isinstance(v, dict) or v.get("identical"):
            continue
        x, y = EC.rows(os.path.join(da, f)), EC.rows(os.path.join(db, f))
        if x is None or y is None or len(x) != len(y):
            continue
        raw = sorted({k for r1, r2 in zip(x, y) for k in set(r1) | set(r2) if r1.get(k) != r2.get(k)})
        if _i1_norm_rows(x) == _i1_norm_rows(y):
            rec[f] = dict(v, identical=True, note="equal after the I1 gate-label rule (record-only columns %s differ "
                          "raw; fires 0)" % raw, raw_diff_cols=raw)
    rec["ok"] = all(v["identical"] for v in rec.values() if isinstance(v, dict))
    return rec


def night_sub(only):
    """output folder name under NIGHT: HN_SUB (a fresh folder for a resubmit; nothing of an earlier folder rewritten),
    else j3 / j2 as before"""
    return os.environ.get("HN_SUB") or ("j3" if only == "j3" else "j2")


# ================================================================================================ record-only hook
class Rec(object):
    """rate trajectories (every run) + J3 geometry at k in K_GEOM (K1 runs).  Never raises into the solver."""

    def __init__(self, geom, sigma, out):
        self.geom, self.sigma, self.out = geom, (None if sigma is None else np.asarray(sigma, np.float64)), out
        self.att, self.rows, self.err, self.rec = None, [], [], None
        self.geo_rows, self.AB, self.held = [], {}, []
        self.sch = None
        self.n_att = 0

    def step(self):
        import v2_rec as VR
        return VR.step_of(self.rec) if self.rec is not None else None

    def note_fire(self, k, qg, nd, nc):
        if self.att is not None:
            self.att["fires"].append(dict(k=int(k), q_gate=float(qg), nd=float(nd), nc=float(nc)))

    def handle(self, s, ev):
        e = ev.get("ev")
        if ev.get("kind") != "full":
            return
        if e == "begin":
            self.n_att += 1
            self.att = dict(step=None, attempt=ev.get("attempt"), h=float(ev["h"]), q=[], nd=[], fires=[], d_prev=None)
            return
        a = self.att
        if a is None:
            return
        if e == "pass":
            if a["step"] is None:
                a["step"] = self.step()
            k = int(ev["k"])
            a["q"].append(ev.get("q"))
            a["nd"].append(float(ev.get("nd_d", ev["nd"])))
            if self.geom and k in K_GEOM:
                self.geometry(s, a, k, ev)
            if self.geom:
                a["d_prev"] = ev["d"]
            return
        if e == "end":
            self.rows.append(dict(step=a["step"], attempt=a["attempt"], h=a["h"], passes=len(a["q"]),
                                  k_stop=len(a["q"]) - 1, ok=bool(ev.get("ok")), reason=ev.get("reason"),
                                  q=json.dumps([None if x is None else float(x) for x in a["q"]]),
                                  nd=json.dumps(a["nd"]), fires=json.dumps(a["fires"]), n_fires=len(a["fires"])))
            self.att = None

    def geometry(self, s, a, k, ev):
        import t1_geom as TG
        us = getattr(s, "_hn_ustar", None)
        row = dict(step=a["step"], attempt=a["attempt"], k=k, q_k=(None if ev.get("q") is None else float(ev["q"])))
        if us is None or a["d_prev"] is None:
            row["skip"] = "no u*" if us is None else "no d_(k-1)"
            self.geo_rows.append(row)
            return
        u, d, dp = (np.asarray(x, np.float64) for x in (ev["u"], ev["d"], a["d_prev"]))
        us = np.asarray(us, np.float64)
        w = np.asarray(s.prob_raw.w, np.float64).reshape(-1, 1, 1, 1)
        if d.ndim != 4 or d.shape[0] != 5:
            row["skip"] = "shape %s" % (d.shape,)
            self.geo_rows.append(row)
            return
        e = us - u - d
        o = TG.quantities(e, d, dp, w)
        TG.derived(o, ("r_1", "r_AA"))
        row.update({c: o[c] for c in ("norm_e", "norm_d", "norm_dprev", "a", "cos_e_d", "cos_d_dprev", "qhat", "h",
                                      "r_1", "r_5", "r_2", "r_10", "r_AA", "r_AA5", "gamma", "a_mono", "rho_AA",
                                      "sav_AA")})
        q = row["q_k"]
        row["band"] = TG.band_of(q) if q is not None else None
        sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
        sk = self.sigma * sd
        x10 = TG.feat_fields(d, dp, sd)
        n = a["step"] if a["step"] is not None else -1
        row["split"] = "held" if n % 5 == 0 else "fit"
        if row["split"] == "fit":
            rng = np.random.default_rng([SEED, k, n, self.n_att])
            P = rng.choice(e[0].size, size=min(N_PTS, e[0].size), replace=False)
            A, b = TG.normal_eq_terms(x10, e, sk, w, P)
            for key in ("k%d_all" % k, "k%d_%s" % (k, row["band"])):
                if row["band"] is None and key.endswith("None"):
                    continue
                if key not in self.AB:
                    self.AB[key] = [np.zeros_like(A), np.zeros_like(b), 0]
                self.AB[key][0] += A
                self.AB[key][1] += b
                self.AB[key][2] += 1
        else:                                         # full-field Gram terms: |e - s(Wx)|_S^2 for any W, later
            X = TG.feats_at(x10, np.arange(e[0].size))
            G = X.T @ X
            ef = e.reshape(5, -1)
            self.held.append(dict(i=len(self.geo_rows), G=G, Xe=ef @ X, e2f=np.einsum("fi,fi->f", ef, ef),
                                  w2=(w.reshape(-1) ** 2), s=sk))
        self.geo_rows.append(row)

    def dump(self, d, meta):
        os.makedirs(d, exist_ok=True)
        if self.rows:
            _wcsv(os.path.join(d, "rate_trajectories.csv"), [dict(meta, **r) for r in self.rows])
        if self.geom:
            _wcsv(os.path.join(d, "k_geometry.csv"), [dict(meta, **r) for r in self.geo_rows] or [dict(meta, empty=1)])
            np.savez(os.path.join(d, "k_geometry_terms.npz"),
                     ab_keys=np.array(list(self.AB.keys())), **{"A_" + k: v[0] for k, v in self.AB.items()},
                     **{"b_" + k: v[1] for k, v in self.AB.items()}, **{"n_" + k: np.array(v[2]) for k, v in self.AB.items()},
                     held_i=np.array([h["i"] for h in self.held], np.int64),
                     held_G=np.array([h["G"] for h in self.held]).reshape(-1, 190, 190),
                     held_Xe=np.array([h["Xe"] for h in self.held]).reshape(-1, 5, 190),
                     held_e2f=np.array([h["e2f"] for h in self.held]).reshape(-1, 5),
                     held_w2=np.array([h["w2"] for h in self.held]).reshape(-1, 5),
                     held_s=np.array([h["s"] for h in self.held]).reshape(-1, 5))
        with open(os.path.join(d, "hn_rec_errors.json"), "w") as fh:
            json.dump(self.err, fh)


def _wcsv(p, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.10g" % v if isinstance(v, float) else v) for k, v in r.items()})


def _rcsv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# ================================================================================================ one run (child)
def run_one(a):
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    import eq_passes as EP
    from integrators.scheme import hermlocked as HL
    arm, ex = a.arm, a.exit
    sigma = np.asarray(json.load(open(SIGMA_PLAN))["meta"]["target_norm"]["sigma"], np.float64)
    rec = Rec(geom=(arm == "K1"), sigma=sigma, out=None)
    lin = None
    if arm.startswith("LIN_") or arm == "I1":
        z = np.load(a.lin)
        W, sigL = np.asarray(z["W_" + a.lin_key]), np.asarray(z["sigma"])
        if arm == "I1":
            mode, g = "zero", 0.5
        else:
            _, mode, gs = arm.split("_")
            g = float(gs[1:])
        lin = LazyLinCorr(W, sigL, mode, g, rec)        # lazy: no jax before the solver's import chain (job 31036439)
    if arm == "AA1":
        EP.declare_aa(K)
    if arm == "K1":
        ss0 = EP.shadow_solve

        def shadow_solve(sch, u0, Sd, setup, G):
            us, info = ss0(sch, u0, Sd, setup, G)
            sch._hn_ustar = us
            return us, info
        EP.shadow_solve = shadow_solve
    built = []

    def install_variant(s):
        if arm == "AA1":
            EP.install(s, "aa:1")
        elif arm == "K1":
            EP.install(s, "shadow_id")
        elif lin is not None:
            EP.install_corr(s, lin)
        if ex == "off":
            HL.install_exit_rule(s, HL.BUDGET, act=False)   # inert; the lock's install then skips the rule
        s.hn_variant = dict(arm=arm, exit=ex)
        return s

    hl0 = HL.patch_nof_core

    def patch_nof_core(K_, flags=None, allow_net=False):
        b0 = K_.build_scheme_class

        def build(orig, cls, R3m, *aa, **kw):
            s = install_variant(b0(orig, cls, R3m, *aa, **kw))
            built.append(s)
            return s
        K_.build_scheme_class = build
        return hl0(K_, flags, allow_net)
    HL.patch_nof_core = patch_nof_core
    inst0 = K.install

    def install_(sch, r, *aa, **kw):
        out = inst0(sch, r, *aa, **kw)
        s = out if out is not None else sch
        rec.rec, rec.sch = r, s
        r0 = s.pass_hook

        def hook(ev):
            if r0 is not None:
                r0(ev)
            try:
                rec.handle(s, ev)
            except Exception as ex_:                 # noqa: BLE001  record only: never breaks the run
                if len(rec.err) < 20:
                    rec.err.append("%s: %s" % (type(ex_).__name__, str(ex_)[:300]))
        s.pass_hook = hook
        return out
    K.install = install_
    if "jax" in sys.modules:                           # machine check (jax-before-s5_run, 2nd+ occurrence): fail loud, early
        raise RuntimeError("hn_inloop run_one: jax imported before the solver chain (s5_run asserts it is not); arm %s"
                           % arm)
    ns = argparse.Namespace(case=a.case, N=int(a.N), arm=ARM, out_root=a.out_root, max_steps=a.max_steps, preset=D.PRESET,
                            flags=None)
    if a.case in WP_CASES:
        D.CASES7.setdefault(a.case, dict(words="%s (census twin, lock6)" % a.case, new=False))
        rc = D.run(ns)
    else:
        J10.CASES10.setdefault(a.case, dict(words="%s (census twin, lock6)" % a.case, rungs=()))
        rc = J10.run_cs(ns)
    d = D.run_folder(a.out_root, ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    meta = dict(case=a.case, N=int(a.N), arm=arm, exit=ex)
    rec.dump(d, meta)
    info = dict(meta, rc=rc, n_schemes=len(built), lin_key=a.lin_key if lin else None, lin_npz=a.lin if lin else None,
                lin_cnt=(lin.cnt if lin else None), exit_installed=bool(built and getattr(built[-1], "r4_exit_installed", 0)),
                eq_cnt=(dict(getattr(built[-1], "eq_cnt", {}) or {}) if built else None), rec_errors=rec.err,
                n_attempts_recorded=len(rec.rows))
    J.wjson(os.path.join(d, "hn_variant.json"), info)
    return rc


# ================================================================================================ LIN price
def time_lin(a):
    """LIN timed ALONE on the card like a network call (TO_LANE_003): the jitted LIN map and the deployed network's
    forward (ml3d.g7.models.forward, dil2t_w8 cin 26, float32, the run time's call) on one 64^3 state, 5 warm-ups then
    the median of 30 blocked calls each.  LIN's price in RHS-evaluation equivalents = (t_LIN / t_N2) x the case's measured
    net price (the price the V2 pricer gives one net call)."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)
    W = jnp.asarray(rng.normal(size=(5, 190)))
    sig = jnp.asarray(rng.uniform(size=5))
    d, dp = (jnp.asarray(rng.normal(size=(5, 64, 64, 64))) for _ in range(2))
    fl = lin_c_fn()
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26, 64, 64, 64)), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))

    def med(f):
        for _ in range(5):
            f().block_until_ready()
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            f().block_until_ready()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    tl, tn = med(lambda: fl(W, sig, d, dp)), med(lambda: fn(P, x))
    out = dict(t_lin_s=tl, t_n2_s=tn, ratio_lin_over_n2=tl / tn, device=str(jax.devices()[0]),
               rule="median of 30 blocked calls after 5 warm-ups, alone on the card")
    J.wjson(os.path.join(a.night, night_sub(a.only), "done", "lin_timing.json"), out)
    say("LIN timing: %s" % out)
    return 0


# ================================================================================================ driver
def child_cmd(a, case, N, arm, ex, root, max_steps=None):
    cmd = [J.PY, "-B", os.path.join(CODE, "hn_inloop.py"), "run", "--case", case, "--N", str(N), "--arm", arm, "--exit", ex,
           "--out-root", root, "--lin", os.path.join(a.night, "lin", "lin_W.npz"), "--lin-key", "a"] + (
        ["--max-steps", str(max_steps)] if max_steps else [])
    import hl_driver as D
    env = J8.case_env8(None, J8.CS16, case, D.who_of(ARM), "hn_%s_%s_N%04d" % (tag_of(arm, ex), case, N))
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    return cmd, env


def attempt_root(base):
    return os.path.join(base, "a%s_%s_%d" % (os.environ.get("SLURM_JOB_ID", "x"), os.environ.get("SLURM_RESTART_COUNT", "0"),
                                             int(time.time() * 1000)))


def run_dir(base, case, N, smoke=False):
    import hl_driver as D
    tries = sorted(glob.glob(os.path.join(base, "a*")))
    dirs = [D.run_folder(t, ARM, case, N) + ("_smoke" if smoke else "") for t in tries]
    ok = [d for d in dirs if os.path.isdir(d) and os.path.exists(os.path.join(d, "hl_records", "runs.csv"))]
    return ok[0] if ok else (dirs[-1] if dirs else None)


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    runs = [("HERM", "on", "TGVk0p2_64"), ("I1", "on", "TGVk0p2_64"), ("LIN_ONE_g0.4", "on", "TGVk0p2_64"),
            ("AA1", "on", "TGVk0p2_64"), ("K1", "on", "TGVk0p2_64"), ("HERM", "off", "TGVk0p2_64"),
            ("HERM", "on", "KHr_64")]
    procs = []
    for arm, ex, case in runs:
        root = attempt_root(os.path.join(H, "smoke", tag_of(arm, ex)))
        cmd, env = child_cmd(a, case, SMOKE_N[case], arm, ex, root, J.SMOKE_STEPS)
        lg = open(os.path.join(H, "log", "smoke_%s_%s.log" % (tag_of(arm, ex), case)), "a")
        procs.append((arm, ex, case, root, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    res, ok, peaks, dirs = dict(tree_commit=J.tree(), runs=[]), True, [], {}
    for arm, ex, case, root, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        import hl_driver as D
        d = D.run_folder(root, ARM, case, SMOKE_N[case]) + "_smoke"
        dirs[(arm, ex, case)] = d
        try:
            r, _ = J8.checks_of(None, case, ARM, SMOKE_N[case], d, rc, True)
        except Exception as ex_:                       # noqa: BLE001
            r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex_).__name__, ex_)], C=None, peak_bytes=None)
        v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
        g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and not r.get("missing") and v.get("exit_installed")
                 and not v.get("rec_errors"))
        if arm == "K1":
            geo = os.path.join(d, "k_geometry.csv")
            gr = _rcsv(geo) if os.path.exists(geo) else []
            g = g and any(x.get("norm_e") not in (None, "") for x in gr)
        res["runs"].append(dict(arm=arm, exit=ex, case=case, rc=rc, C=r.get("C"), ok=g, failed=r.get("failed"),
                                missing=r.get("missing"), peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"),
                                rec_errors=v.get("rec_errors"), dir=d))
        ok = ok and g
        peaks.append(r.get("peak_bytes") or 0)
    base = dirs[("HERM", "on", "TGVk0p2_64")]
    for arm in ("I1", "K1"):
        try:
            db = dirs[(arm, "on", "TGVk0p2_64")]
            idr = smoke_errT_absent(J.identity_compare(base, db), J.rjson(os.path.join(base, "row.json"), {}) or {},
                                    J.rjson(os.path.join(db, "row.json"), {}) or {})
            if arm == "I1":                            # job 31049713: gate record-only labels (narrow, fires 0 only)
                lc = (J.rjson(os.path.join(db, "hn_variant.json"), {}) or {}).get("lin_cnt") or {}
                idr = smoke_i1_gate_labels(idr, base, db, lc.get("fires"))
        except Exception as ex_:                       # noqa: BLE001
            idr = dict(ok=False, why="%s: %s" % (type(ex_).__name__, ex_))
        res["identity_%s_vs_HERM" % arm] = idr
        ok = ok and bool(idr.get("ok"))
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark, res)
    say("smoke: %s" % ("OK" if ok else "STOP"))
    return res


def plan(a, only):
    """TO_LANE_003 order: J2-fast (18 runs), the rest of the J2 ladder, J3 last"""
    P = []
    if only in (None, "j2", "j2fast"):
        P += list(J2_FAST)
    if only in (None, "j2", "j2rest"):
        for arm, ex in J2_ARMS:                        # arm order = priority (exit on, demonstration arms first)
            for c, Ns in J2_CASES.items():
                for N in Ns:
                    if (arm, ex, c, N) not in P and (only != "j2rest" or (arm, ex, c, N) not in J2_FAST):
                        P.append((arm, ex, c, N))
    if only in (None, "j3"):
        P += [("K1", "on", c, N) for c, N in J3_RUNS]
    return P


def runs(a, H, sm, only):
    import cs
    import cs9
    card = cs9.card_mib()
    mf, nproc = J.caps(sm.get("peak_bytes"), card)
    nproc = min(nproc, 9)
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes" % (mf, nproc))
    tasks = []
    for i, (arm, ex, c, N) in enumerate(plan(a, only)):
        base = os.path.join(H, "runs", tag_of(arm, ex))
        cmd, env = child_cmd(a, c, N, arm, ex, attempt_root(base))
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task("hn_%s_%s_N%04d" % (tag_of(arm, ex), c, N), cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: run_dir(base, c, N) is not None and os.path.exists(
                                 os.path.join(run_dir(base, c, N), "hl_records", "runs.csv"))))
    return cs.run_dag(H, tasks, nproc, "hn inloop, %d runs" % len(tasks))


OUT_COLS = ("stem", "M", "N", "dt", "T", "arm", "rule", "status", "C", "eps", "pps", "steps", "fell_back", "net_calls", "q",
            "mode", "gate", "fires", "fires_per_step", "fire_factor_measured", "case", "exit", "ok", "nof",
            "passes_total", "passes_accepted_full", "full_steps_accepted", "passes_per_accepted_full_step",
            "passes_rejected_attempts", "passes_pieces", "full_rejected_exit_rule", "max_passes_full_attempt",
            "err_rel_l2", "err_scheme_norm", "C_rejected_attempts", "C_pieces", "lin_fires_counter", "lin_gate_open",
            "C_lin_ops_per_fire", "net_price", "C_lin_timed_per_fire", "C_LIN_timed", "net_share", "net_share_timed",
            "run")


def price(a, H, only):
    rows = []
    for arm, ex, c, N in plan(a, only):
        base = os.path.join(H, "runs", tag_of(arm, ex))
        d = run_dir(base, c, N)
        row = dict(arm=arm, exit=ex, rule="exit rule %s" % ex.upper(), case=c, N=N, run=d,
                   mode=("ONE" if "_ONE_" in arm else "ALT" if "_ALT_" in arm else ""),
                   gate=(arm.split("_g")[-1] if arm.startswith("LIN_") else ""),
                   fire_factor_measured="not available (no u* in J2 runs)")
        if d is None or not os.path.exists(os.path.join(d, "hl_records", "hl_rec.json")):
            row.update(ok=False, status="no records")
            rows.append(row)
            continue
        sm = J.rjson(os.path.join(d, "summary.json"), {}) or {}
        try:
            r, rr = J8.checks_of(None, c, ARM, N, d, sm.get("rc"), False)
        except Exception as ex_:                       # noqa: BLE001
            r, rr = dict(nof="pricing raised %s: %s" % (type(ex_).__name__, str(ex_)[:200])), None
        rr = rr or {}
        v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
        tr = os.path.join(d, "rate_trajectories.csv")
        fires = sum(int(x["n_fires"]) for x in _rcsv(tr)) if os.path.exists(tr) else None
        row.update({k: rr.get(k) for k in rr if k in OUT_COLS})
        steps = rr.get("counted_steps")
        row.update(ok=bool(J.nof_accept(d, None)[0] and rr.get("C") is not None), nof=r.get("nof"), C=rr.get("C"),
                   eps=rr.get("err_rel_l2"), steps=steps, fell_back=rr.get("steps_fell_back"), q=rr.get("q_k"),
                   net_calls=fires, fires=fires, fires_per_step=(fires / float(steps) if fires is not None and steps else None),
                   pps=(rr.get("passes_total") / float(steps) if rr.get("passes_total") is not None and steps else None),
                   passes_per_accepted_full_step=(rr.get("passes_accepted_full") / float(rr["full_steps_accepted"])
                                                  if rr.get("full_steps_accepted") else None),
                   lin_fires_counter=(v.get("lin_cnt") or {}).get("fires"),
                   lin_gate_open=(v.get("lin_cnt") or {}).get("gate_open"))
        if fires and row.get("C") is not None:
            try:
                P_ = J8.price8(None, c, N, d)
                from integrators.tools import ledger3d as LG
                ops = float(P_({("run", LG.vkey("axpy", NVEC)): 951, ("run", LG.vkey("scale", NVEC)): 10,
                                ("run", LG.vkey("norm", NVEC)): 1}))
                npr = float(getattr(P_, "net_price", float("nan")))
                tm = J.rjson(os.path.join(H, "done", "lin_timing.json"), {}) or {}
                rt = tm.get("ratio_lin_over_n2")
                ax = float(P_({("run", LG.vkey("axpy", NVEC)): 1}))
                row.update(C_lin_ops_per_fire=ops, net_price=npr, net_share=fires * ops / float(row["C"]))
                if rt is not None:
                    pt = rt * npr + ax
                    row.update(C_lin_timed_per_fire=pt, C_LIN_timed=float(row["C"]) - fires * ops + fires * pt,
                               net_share_timed=fires * pt / (float(row["C"]) - fires * ops + fires * pt))
            except Exception as ex_:                   # noqa: BLE001  recorded
                row["nof"] = "%s; LIN price raised %s: %s" % (row.get("nof"), type(ex_).__name__, str(ex_)[:120])
        rows.append(row)
    os.makedirs(os.path.join(H, "report"), exist_ok=True)
    out = os.path.join(H, "report", "inloop_runs%s.csv" % ("" if only in (None, "j2") else "_" + only))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=OUT_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("%.10g" % x if isinstance(x, float) else x) for k, x in r.items()})
    # rate trajectories of every run, one file
    tr = []
    for arm, ex, c, N in plan(a, only):
        d = run_dir(os.path.join(H, "runs", tag_of(arm, ex)), c, N)
        p = d and os.path.join(d, "rate_trajectories.csv")
        if p and os.path.exists(p):
            tr += _rcsv(p)
    if tr:
        _wcsv(os.path.join(H, "report", "rate_trajectories%s.csv" % ("" if only in (None, "j2") else "_" + only)), tr)
    say("price: %d runs, %d ok -> %s" % (len(rows), sum(1 for r in rows if r.get("ok")), out))
    return 0


def k1_tables(a, H):
    """J3: Q8 fitted on the fit steps of the six runs together (per k: all bands; per band), reported on held steps"""
    import t1_geom as TG
    sys.path.insert(0, CODE)
    import hn_common as HC
    recs, AB, held = [], {}, []
    for c, N in J3_RUNS:
        d = run_dir(os.path.join(H, "runs", tag_of("K1", "on")), c, N)
        if d is None or not os.path.exists(os.path.join(d, "k_geometry.csv")):
            continue
        rows = _rcsv(os.path.join(d, "k_geometry.csv"))
        z = np.load(os.path.join(d, "k_geometry_terms.npz"))
        for k in z["ab_keys"]:
            k = str(k)
            if k not in AB:
                AB[k] = [0.0, 0.0, 0]
            AB[k][0] = AB[k][0] + z["A_" + k]
            AB[k][1] = AB[k][1] + z["b_" + k]
            AB[k][2] += int(z["n_" + k])
        off = len(recs)
        recs += rows
        for j, i in enumerate(z["held_i"]):
            held.append((off + int(i), z["held_G"][j], z["held_Xe"][j], z["held_e2f"][j], z["held_w2"][j], z["held_s"][j]))
    Ws = {k: TG.solve_W(v[0], v[1]) for k, v in AB.items() if v[2] > 0}
    for i, G, Xe, e2f, w2, s in held:
        r = recs[i]
        k = int(r["k"])
        ne2 = float(np.sum(w2 * e2f))
        for name, key in (("r_lin", "k%d_all" % k), ("r_lin_band", "k%d_%s" % (k, r.get("band")))):
            W = Ws.get(key)
            if W is None:
                r[name] = ""
                continue
            res = 0.0
            for f in range(5):
                res += w2[f] * (e2f[f] - 2.0 * s[f] * float(W[f] @ Xe[f]) + s[f] ** 2 * float(W[f] @ G @ W[f]))
            r[name] = math.sqrt(max(res, 0.0) / ne2)
    for r in recs:
        for c in ("r_lin", "r_lin_band"):
            r.setdefault(c, "")
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    _wcsv(os.path.join(rep, "k1_geometry.csv"), recs)
    out = []
    for c in sorted({r["case"] for r in recs}):
        for N in sorted({int(r["N"]) for r in recs if r["case"] == c}):
            for k in K_GEOM:
                for b in HC.BANDS:
                    g = [r for r in recs if r["case"] == c and int(r["N"]) == N and int(r["k"]) == k and
                         r.get("norm_e") not in (None, "") and HC.in_band(HC.fnum(r["q_k"]), b)]
                    if not g:
                        continue
                    row = dict(case=c, N=N, k=k, band=b, n=len(g),
                               n_held=sum(1 for r in g if r.get("split") == "held"))
                    for col in ("r_AA", "r_1", "r_10", "qhat", "a", "cos_e_d", "cos_d_dprev", "r_lin", "r_lin_band"):
                        n, q1, md, q3 = HC.quart([HC.fnum(r.get(col)) for r in g])
                        row.update({col + "_q1": q1, col + "_median": md, col + "_q3": q3, col + "_n": n})
                    out.append(row)
    if out:
        _wcsv(os.path.join(rep, "k1_by_band.csv"), out)
    J.wjson(os.path.join(rep, "k1_fitinfo.json"), {k: dict(n_records=v[2]) for k, v in AB.items()})
    say("k1 tables: %d records, %d held, fits %s" % (len(recs), len(held), {k: v[2] for k, v in AB.items()}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "price", "k1", "time"))
    ap.add_argument("--night")
    ap.add_argument("--only", choices=("j2", "j2fast", "j2rest", "j3"))
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on", "off"))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_one(a)
    H = os.path.join(a.night, night_sub(a.only))
    for s in ("log", "done", "report"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "price":
        return price(a, H, a.only)
    if a.cmd == "time":
        return time_lin(a)
    if a.cmd == "k1":
        return k1_tables(a, H)
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke.json"))
        return 5
    if a.only in (None, "j2", "j2fast") and not os.path.exists(os.path.join(H, "done", "lin_timing.json")):
        with open(os.path.join(H, "log", "lin_timing.log"), "a") as lg:
            subprocess.call([J.PY, "-B", os.path.join(CODE, "hn_inloop.py"), "time", "--night", a.night], cwd=J.SI,
                            stdout=lg, stderr=subprocess.STDOUT)
    rc = 0
    if a.only in (None, "j2", "j2fast"):               # J2-fast first, its table written before the rest starts
        rc = max(rc, runs(a, H, sm, "j2fast"))
        price(a, H, "j2fast")
    if a.only in (None, "j2", "j2rest"):
        rc = max(rc, runs(a, H, sm, "j2rest"))
        price(a, H, "j2rest")
        price(a, H, "j2")
    if a.only in (None, "j3"):
        rc = max(rc, runs(a, H, sm, "j3"))
        price(a, H, "j3")
        k1_tables(a, H)
    return rc


if __name__ == "__main__":
    sys.exit(main())
