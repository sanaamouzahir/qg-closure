"""test_n2v2_extra_inputs.py -- the default-off extra-input switches of the NN2 ablation (11 Nov): ml3d/g7/features.py
(extra_spec / extra_check / extra_from_meta / extra_values, pass_channels(extra=...)) and n2v2_data.py (extra_spec_env,
record_dt, extra_of, x_extra).  numpy only; the jax path is checked when jax imports.

  python -B test_n2v2_extra_inputs.py [<records root>]      (records root optional: every record's extras are built)

(1) defaults off: no switch -> None; pass_channels(extra=None) byte-identical to the base commit's pass_channels (git
    show BASE, exec'd), with and without k / piece / dt passed; both files changed by insertions only (+ the signature).
(2) channel counts / names / manifest key per switch; the first 23 channels unchanged byte for byte when extras are on.
(3) record path == run-time path: x_extra(record scalars, stored sd) == pass_channels(..., extra)[23:] cast to float32,
    byte for byte (v3 'dt' and v2 'parent_dt' records; full steps and pieces; k 0..9).
(4) the values themselves (one-hot, log2(k+1)/2, piece flag, log2(h/dt), dscale).
(5) refusals: bad env values, full step with h != dt, piece with h >= dt, no dt, k missing, manifest mismatches."""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import n2v2_data as V  # noqa: E402
from ml3d.g7 import features as F  # noqa: E402

BASE = os.environ.get("N2V2_EXTRA_BASE", "4ff4bdab74ee430bf6ecb226e655feefb92a8ec4")
N_OK = [0, 0]


def check(name, cond):
    N_OK[1] += 1
    N_OK[0] += int(bool(cond))
    print("%s  %s" % ("PASS" if cond else "FAIL", name), flush=True)


def refused(fn, exc=(ValueError, V.InputRefused)):
    try:
        fn()
    except exc as e:
        return str(e) or True
    return False


GAMMA, DX, SH = 1.4, (0.1, 0.1, 0.1), (5, 6, 6, 6)
rng = np.random.default_rng(3)


def state(seed):
    r = np.random.default_rng(seed)
    u = np.empty(SH)
    u[0] = 1.0 + 0.1 * r.random(SH[1:])
    u[1:4] = 0.1 * r.standard_normal((3,) + SH[1:])
    u[4] = 2.5 + 0.1 * r.random(SH[1:])
    return u


u0 = state(1)
cons = (np.array([-1.0, -2.0, 0.5, -0.3]), np.array([0.7, 1.3, 0.4, 0.9]))
TN = {"rule": "dmax", "sigma": [0.3, 0.5, 0.5, 0.6, 0.2]}

# ---- (1) defaults off
check("extra_spec() with every switch off is None", F.extra_spec() is None and F.extra_spec("none", False, False) is None)
check("extra_spec_env({}) is None (no env = off) and explicit off/0/0 is None",
      V.extra_spec_env({}) is None and V.extra_spec_env({"N2V2_EXTRA_K": "off", "N2V2_EXTRA_PIECE": "0",
                                                          "N2V2_EXTRA_DSCALE": "0"}) is None)
IN_GIT = subprocess.run(["git", "-C", HERE, "rev-parse", BASE], capture_output=True, text=True).returncode == 0
if IN_GIT:
    bf = subprocess.run(["git", "-C", HERE, "show", "%s:Stable_implicit_ML_augmented_time_integration_scheme/ml3d/g7/"
                         "features.py" % BASE], capture_output=True, text=True)
    nsf = {"__name__": "features_base"}
    exec(compile(bf.stdout, "features_base", "exec"), nsf)
    same, n = True, 0
    for qq in (0.0, 0.05, 0.5, 0.97, 3.0):
        for prev in (False, True):
            ub = state(100 + int(100 * qq))
            dp, dpp = 1e-3 * rng.standard_normal(SH), (1e-3 * rng.standard_normal(SH) if prev else None)
            kap = 0.02 + 0.01 * rng.random(SH[1:])
            for cs_ in (None, cons):
                for tn in (None, TN):
                    a, sa = nsf["pass_channels"](dp, dpp, ub, u0, kap, GAMMA, 0.1, DX, cs_, rate=qq, xp=np, target_norm=tn)
                    for kw in ({}, dict(extra=None), dict(extra=None, k=3, piece=True, dt=0.2)):
                        b, sb = F.pass_channels(dp, dpp, ub, u0, kap, GAMMA, 0.1, DX, cs_, rate=qq, xp=np, target_norm=tn,
                                                **kw)
                        same &= (a.tobytes() == b.tobytes() and a.shape == b.shape and np.asarray(sa).tobytes() ==
                                 np.asarray(sb).tobytes())
                        n += 1
    check("defaults off: pass_channels == the base commit %s's, byte for byte (%d calls: q, d_prev, consts, target_norm, "
          "extra None with / without k, piece, dt)" % (BASE[:8], n), same)
    for path_, allowed in (("ml3d/g7/features.py", ["-def pass_channels("]), (os.path.join(
            "experiments", "S5_3d", "nn2_retrain_v2", "code", "n2v2_data.py"), [])):
        fd = subprocess.run(["git", "-C", HERE, "diff", "-U0", BASE, "--", os.path.join(V.SI, path_)],
                            capture_output=True, text=True).stdout
        rem = [x for x in fd.split("\n") if x.startswith("-") and not x.startswith("---")]
        check("%s vs %s: insertions only (removed lines %d%s)" % (path_, BASE[:8], len(rem),
                                                                  ", the pass_channels signature" if rem else ""),
              len(rem) == len(allowed) and all(r.startswith(a) for r, a in zip(rem, allowed)))
else:
    print("SKIP byte identity vs the base commit: no git here", flush=True)

# ---- (2) counts, names, manifest
want_n = {}
for km, nk in ((None, 0), ("logk", 1), ("onehot", 4)):
    for pc in (False, True):
        for ds in (False, True):
            sp = F.extra_spec(km, pc, ds)
            want_n[(km, pc, ds)] = nk + 2 * pc + 5 * ds
            if sp is None:
                continue
            ok = (sp["n_extra"] == want_n[(km, pc, ds)] == len(sp["channels"]) and F.extra_check(json.loads(json.dumps(
                sp))) == sp and sp["tag"] == "k=%s|piece=%d|dscale=%d" % (km or "off", pc, ds))
            meta = dict(cin=23 + sp["n_extra"], channels=list(F.N2_CHANNELS) + sp["channels"], extra_inputs=sp)
            ok &= F.extra_from_meta(json.loads(json.dumps(meta))) == sp
            dp = 1e-3 * rng.standard_normal(SH)
            a, _ = F.pass_channels(dp, None, u0 + dp, u0, 0.02 * np.ones(SH[1:]), GAMMA, 0.05, DX, cons, rate=0.5, xp=np)
            b, _ = F.pass_channels(dp, None, u0 + dp, u0, 0.02 * np.ones(SH[1:]), GAMMA, 0.05, DX, cons, rate=0.5, xp=np,
                                   extra=sp, k=3, piece=True, dt=0.1)
            ok &= b.shape == (23 + sp["n_extra"],) + SH[1:] and b[:23].tobytes() == a.tobytes()
            check("switch %s: n_extra %d, cin %d, manifest round trip, first 23 channels byte-identical" % (
                sp["tag"], sp["n_extra"], 23 + sp["n_extra"]), ok)
check("channel counts: k logk 1 / onehot 4, piece 2, dscale 5 (all on: 11 -> cin 34)",
      want_n[("onehot", True, True)] == 11 and want_n[("logk", True, True)] == 8)
check("env -> spec: N2V2_EXTRA_K=onehot PIECE=1 DSCALE=1 == extra_spec('onehot', True, True)",
      V.extra_spec_env({"N2V2_EXTRA_K": "onehot", "N2V2_EXTRA_PIECE": "1", "N2V2_EXTRA_DSCALE": "1"})
      == F.extra_spec("onehot", True, True))

# ---- (3) record path == run-time path
ALL = F.extra_spec("onehot", True, True)
SPECS = [F.extra_spec("logk"), F.extra_spec(None, True), F.extra_spec(None, False, True), ALL,
         F.extra_spec("logk", True, True)]
same, n = True, 0
for dtkey in ("dt", "parent_dt"):
    for kind, h, dt in (("att", 0.2, 0.2), ("piece", 0.1, 0.2), ("piece", 0.05, 0.2), ("piece", 0.056, 0.2)):
        for k in range(0, 10):
            dp = (10.0 ** rng.uniform(-6, -2, 5))[:, None, None, None] * rng.standard_normal(SH)
            ub = u0 + dp
            kap = 0.02 + 0.01 * rng.random(SH[1:])
            _x, sd = F.pass_channels(dp, None, ub, u0, kap, GAMMA, h, DX, None, rate=0.5, xp=np, target_norm=V.UNIT_NORM)
            sc = json.loads(json.dumps({"k": float(k), "v2kind": kind, "h": h, dtkey: dt}))   # stored as JSON scalars
            for sp in SPECS:
                rt, _ = F.pass_channels(dp, None, ub, u0, kap, GAMMA, h, DX, cons, rate=0.5, xp=np, extra=sp, k=k,
                                        piece=(kind == "piece"), dt=dt)
                rec = V.x_extra(sc, sd, sp, SH[1:])
                same &= rec.tobytes() == rt[23:].astype(np.float32).tobytes() and rec.dtype == np.float32
                n += 1
check("record path (x_extra from scalars k, v2kind, h, dt|parent_dt + stored sd) == run-time pass_channels[23:] as "
      "float32, byte for byte (%d cases)" % n, same)

# ---- (4) values
sd = np.array([1e-3, 4e-3, 2e-3, 1e-15, 4e-3])
oh = [V.extra_of({"k": k, "v2kind": "att", "h": 1.0, "dt": 1.0}, sd, F.extra_spec("onehot")).tolist() for k in range(8)]
check("one-hot buckets [k<=2, 3, 4, >=5]: %s" % oh,
      oh == [[1, 0, 0, 0]] * 3 + [[0, 1, 0, 0], [0, 0, 1, 0]] + [[0, 0, 0, 1]] * 3)
lk = [V.extra_of({"k": k, "v2kind": "att", "h": 1.0, "dt": 1.0}, sd, F.extra_spec("logk"))[0] for k in (0, 1, 3, 7)]
check("logk = log2(k+1)/2: %s" % lk, lk == [0.0, 0.5, 1.0, 1.5])
pv = [V.extra_of({"k": 2, "v2kind": kd, "h": h, "dt": 1.0}, sd, F.extra_spec(None, True)).tolist()
      for kd, h in (("att", 1.0), ("piece", 0.5), ("piece", 0.25))]
check("piece block [flag, log2(h/dt)]: full %s, half %s, quarter %s" % tuple(pv),
      pv == [[0.0, 0.0], [1.0, -1.0], [1.0, -2.0]])
dsv = V.extra_of({"k": 2, "v2kind": "att", "h": 1.0, "dt": 1.0}, sd, F.extra_spec(None, False, True))
check("dscale = log10(max(sd_f / max sd, 1e-12)) / 3: %s" % np.round(dsv, 6).tolist(),
      np.allclose(dsv, np.log10([0.25, 1.0, 0.5, 1e-12, 1.0]) / 3.0, rtol=0, atol=1e-15) and dsv[1] == 0.0)

# ---- (5) refusals
R = {
    "env N2V2_EXTRA_K=log": lambda: V.extra_spec_env({"N2V2_EXTRA_K": "log"}),
    "env N2V2_EXTRA_PIECE=yes": lambda: V.extra_spec_env({"N2V2_EXTRA_PIECE": "yes"}),
    "env N2V2_EXTRA_DSCALE=2": lambda: V.extra_spec_env({"N2V2_EXTRA_DSCALE": "2"}),
    "full step with h != dt": lambda: V.extra_of({"k": 2, "v2kind": "att", "h": 0.5, "dt": 1.0}, sd, ALL),
    "piece with h == dt": lambda: V.extra_of({"k": 2, "v2kind": "piece", "h": 1.0, "dt": 1.0}, sd, ALL),
    "no dt / parent_dt": lambda: V.extra_of({"k": 2, "v2kind": "piece", "h": 0.5}, sd, ALL),
    "dt != parent_dt": lambda: V.extra_of({"k": 2, "v2kind": "piece", "h": 0.5, "dt": 1.0, "parent_dt": 2.0}, sd, ALL),
    "unknown v2kind": lambda: V.extra_of({"k": 2, "v2kind": "x", "h": 0.5, "dt": 1.0}, sd, ALL),
    "k missing": lambda: V.extra_of({"v2kind": "att", "h": 1.0, "dt": 1.0}, sd, ALL),
    "run time: piece switch without dt": lambda: F.extra_values(ALL, 2, True, 0.5, None, sd, np),
    "run time: k None": lambda: F.extra_values(ALL, None, False, 1.0, 1.0, sd, np),
    "spec: tampered n_extra": lambda: F.extra_check(dict(ALL, n_extra=10)),
    "spec: wrong version": lambda: F.extra_check(dict(ALL, version="v0")),
    "meta: extra key, cin 23": lambda: F.extra_from_meta(dict(cin=23, extra_inputs=ALL)),
    "meta: no extra key, cin 34": lambda: F.extra_from_meta(dict(cin=34)),
    "meta: channel names mismatch": lambda: F.extra_from_meta(dict(cin=34, extra_inputs=ALL, channels=list(
        F.N2_CHANNELS) + ALL["channels"][::-1])),
}
for k_, fn in R.items():
    check("REFUSED: %s" % k_, refused(fn))
check("meta without the key and cin 23 / no cin: None (the 23-channel nets load as today)",
      F.extra_from_meta(dict(cin=23, channels=list(F.N2_CHANNELS))) is None and F.extra_from_meta({}) is None)

# ---- jax (optional)
try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    dp = 1e-3 * rng.standard_normal(SH)
    a, _ = F.pass_channels(dp, None, u0 + dp, u0, 0.02 * np.ones(SH[1:]), GAMMA, 0.1, DX, cons, rate=0.5, xp=np, extra=ALL,
                           k=3, piece=True, dt=0.2)
    b, _ = F.pass_channels(jnp.asarray(dp), None, jnp.asarray(u0 + dp), jnp.asarray(u0), jnp.asarray(0.02 * np.ones(SH[1:])),
                           GAMMA, 0.1, DX, cons, rate=0.5, extra=ALL, k=3, piece=True, dt=0.2)
    check("jax path (x64) == numpy path for the extras (max abs diff %.3g)" % float(np.max(np.abs(np.asarray(b)[23:] -
                                                                                              a[23:]))),
          np.allclose(np.asarray(b)[23:], a[23:], rtol=1e-14, atol=1e-14) and b.shape == a.shape)
except ImportError:
    print("SKIP jax path: jax not importable here", flush=True)

# ---- real records (optional): every record's extras build, full steps have h == dt
if len(sys.argv) > 1:
    nrec, kinds, bad = 0, {}, []
    for f, sc in V.iter_records(sys.argv[1], [s_ + x for s_ in ("train", "select", "test_rung", "test_both")
                                              for x in ("", "_loop")]):
        with np.load(f, allow_pickle=False) as z:
            sd_ = np.array(z["sd"])
            sh_ = z["x19"].shape[1:]
        try:
            e = V.x_extra(sc, sd_, ALL, sh_)
            kinds[sc["v2kind"]] = kinds.get(sc["v2kind"], 0) + 1
            assert e.shape == (11,) + tuple(sh_) and np.all(np.isfinite(e))
        except (ValueError, V.InputRefused, AssertionError) as ex:
            bad.append("%s: %s" % (f, ex))
        nrec += 1
    check("records root %s: all switches on build for %d records %s (failures %d: %s)" % (
        sys.argv[1], nrec, kinds, len(bad), bad[:3]), nrec > 0 and not bad)

print("%d/%d passed" % tuple(N_OK), flush=True)
sys.exit(0 if N_OK[0] == N_OK[1] else 1)
