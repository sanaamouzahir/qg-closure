"""rc_ckpt.py -- the checkpointed constant-step march of the radiative sweep's own legs (spin-up, reference legs, the RK3
cross-check): integrators/baseline ARK3 / ARK4 warm (or RK3) stepped from k0 to n, the state (u, t, k, the warm-start
stage solutions _ws of the ARK class) saved every CKPT_S seconds of wall and at the end; a resumed leg reloads exactly
that state, so the resumed march equals the uninterrupted one bit for bit (checked in the smoke: test 'restart').
Guards as integrators/baseline/ark3.march (non-finite / blow-up / inadmissible stop the leg; recorded).
Files: <dir>/ckpt.json (k, t, sha of the arrays file, the leg key) + <dir>/ckpt.npz (u, and ws_<i>_<h> per warm entry).
Pure python at import."""
import hashlib
import json
import math
import os
import time

CKPT_S = float(os.environ.get("RC_CKPT_S", "600"))


def _key_s(k):
    return "ws_%d_%s" % (int(k[0]), repr(float(k[1])))


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha_arr(np, a):
    b = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(b.tobytes() + repr(b.shape).encode()).hexdigest()


def save(d, key, k, t, u, ws, np, extra=None):
    os.makedirs(d, exist_ok=True)
    arr = {"u": np.asarray(u)}
    names = {}
    for kk, v in (ws or {}).items():
        nm = _key_s(kk)
        names[nm] = [int(kk[0]), float(kk[1])]
        arr[nm] = np.asarray(v)
    tmp = os.path.join(d, "ckpt.tmp.%d.npz" % os.getpid())
    np.savez(tmp, **arr)
    os.replace(tmp, os.path.join(d, "ckpt.npz"))
    meta = dict(key=key, k=int(k), t=repr(float(t)), sha256=_sha(os.path.join(d, "ckpt.npz")), ws=names,
                utc=time.strftime("%FT%TZ", time.gmtime()), extra=extra or {})
    with open(os.path.join(d, "ckpt.json.tmp"), "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(os.path.join(d, "ckpt.json.tmp"), os.path.join(d, "ckpt.json"))


def load(d, key, np, jnp):
    """(k, t, u, ws, extra) of a matching checkpoint, else None"""
    pj, pz = os.path.join(d, "ckpt.json"), os.path.join(d, "ckpt.npz")
    if not (os.path.isfile(pj) and os.path.isfile(pz)):
        return None
    meta = json.load(open(pj))
    if meta.get("key") != key or _sha(pz) != meta.get("sha256"):
        return None
    z = np.load(pz)
    ws = {(int(v[0]), float(v[1])): jnp.asarray(z[nm]) for nm, v in meta["ws"].items()}
    return int(meta["k"]), float(meta["t"]), jnp.asarray(z["u"]), ws, meta.get("extra") or {}


def march(sch, u0, t0, dt, n, d, key, np, jnp, on_step=None, stop_after=None, guard=1e6, log=None):
    """n constant steps of dt from (u0, t0) with checkpoints in d; sch = an ARK*Warm object (its _ws restored) or any
    object with step(u, t, h).  on_step(k, t, u) after every step (k = 1..n).  stop_after = k: stop there (the smoke's
    interrupted leg).  Returns dict(status, u, t, k, resumed_from, wall_s)"""
    p = sch.p
    r = load(d, key, np, jnp)
    k0, u, t, resumed = 0, u0, float(t0), None
    if r is not None:
        k0, t, u, ws, _x = r
        if hasattr(sch, "_ws"):
            sch._ws = dict(ws)
        resumed = k0
        if log:
            log("rc_ckpt %s: resumed at step %d of %d" % (d, k0, n))
    n0 = p.norm(u0)
    t1 = time.perf_counter()
    last = t1
    status = "ok"
    k = k0
    for k in range(k0 + 1, n + 1):
        u1 = sch.step(u, t, dt)
        nu = p.norm(u1)
        if not math.isfinite(nu):
            status = "nonfinite"
            k -= 1
            break
        if nu > guard * (1.0 + n0):
            status = "blowup"
            k -= 1
            break
        if not p.admissible(u1):
            status = "inadmissible"
            k -= 1
            break
        u, t = u1, float(t0) + k * float(dt)
        if on_step is not None:
            on_step(k, t, u)
        now = time.perf_counter()
        if k < n and now - last >= CKPT_S:
            save(d, key, k, t, u, getattr(sch, "_ws", None), np)
            last = now
        if stop_after is not None and k >= int(stop_after):
            save(d, key, k, t, u, getattr(sch, "_ws", None), np)
            status = "stopped"
            break
    if status == "ok":
        save(d, key, k, t, u, getattr(sch, "_ws", None), np, extra=dict(final=True))
    return dict(status=status, u=u, t=t, k=k, resumed_from=resumed, wall_s=time.perf_counter() - t1)
