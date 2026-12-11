"""hm_exact_resume.py -- EXACT resume for HERM / HERMES (herm_hermes HERMND / HERMESND) across a requeue: PARKED, not
deployed (coordinator 11 Dec: built on the branch for future runs, HERM and HERMES alike; Sanaa decides).

Why: pa_run (HERM C0 campaign) and hm_c0_run (HERMES C0) both resume from a one-level rolling checkpoint by re-running
the start ramp (ramp1d) from the checkpoint state: the quintic predictor history (u, f at n-2, n-1), the step counter and
the scheme's cross-step state are lost, so the steps at each boundary are not the locked scheme's steps.

What: the integrator's own state protocol (HERMND.get_state / set_state, the repo's in-memory restart contract, tested
in tests/interface/contract.py::check_restart) made persistent:
  cap_state(integ)  -> a picklable dict: S (the multistep history: u, uq, um, f, fq, fm, t, ...), first, the scheme's
                       cross-step attributes that are plain data (numbers, strings, numpy / jax arrays, dicts / lists /
                       tuples of these, the scheme's Counters-like objects), the native ledger counts, L / Lpoint when
                       plain, the lock's counters (NDLock.cnt); logs (*_log, records) are cut to their last LOG_KEEP
                       entries; attributes that are not plain (objects holding jitted functions or the scheme itself,
                       e.g. hermes_lock, hooks) are NOT saved: the freshly built integrator's own value is kept and the
                       names are listed in 'skipped'
  put_state(integ, cap) -> restores it into a FRESHLY BUILT integrator of the same case / rung / network (set_state)
  selftest(make, n_a=5, n_b=2) -> the in-job resume test: 7 straight steps vs 5 steps, cap_state -> pickle to bytes ->
                       a NEW integrator -> put_state -> 2 steps; bitwise on every state of the last 2 steps and on the
                       per-step passes / decisions / ledger; any difference = failure (no tolerance)
The test is the authority: whatever 'skipped' holds is acceptable only because the 5+2 = 7 comparison is bitwise.
Declared nondeterminism sources: none (the gate's G2 already requires bitwise reruns on this card)."""
import io
import pickle

import numpy as np

LOG_KEEP = 8
OBJ_OK = ("Counters", "SyncTimer", "RetraceCounter")
JAX = "__jax__"


class NotPlain(Exception):
    pass


def _is_jax(v):
    return type(v).__module__.startswith("jax") and hasattr(v, "dtype") and hasattr(v, "shape")


def plain(v):
    """a picklable deep copy of v made only of plain data (jax arrays -> (JAX, numpy)); NotPlain otherwise"""
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes, np.generic)):
        return v
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            raise NotPlain("object array")
        return v.copy()
    if _is_jax(v):
        return (JAX, np.asarray(v).copy())
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            if not isinstance(k, (str, int, float, bool, tuple)) and k is not None:
                raise NotPlain("dict key %r" % type(k))
            out[k] = plain(x)
        return out
    if isinstance(v, list):
        return [plain(x) for x in v]
    if isinstance(v, tuple):
        if len(v) == 2 and v[0] == JAX:
            raise NotPlain("ambiguous marker")
        return tuple(plain(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return type(v)(plain(x) for x in v)
    if type(v).__name__ in OBJ_OK and hasattr(v, "__dict__"):
        new = object.__new__(type(v))
        new.__dict__.update({k: plain(x) for k, x in v.__dict__.items()})
        return new
    raise NotPlain(type(v).__name__)


def unplain(v, jnp):
    if isinstance(v, tuple) and len(v) == 2 and v[0] == JAX and isinstance(v[1], np.ndarray):
        return jnp.asarray(v[1])
    if isinstance(v, dict):
        return {k: unplain(x, jnp) for k, x in v.items()}
    if isinstance(v, list):
        return [unplain(x, jnp) for x in v]
    if isinstance(v, tuple):
        return tuple(unplain(x, jnp) for x in v)
    if type(v).__name__ in OBJ_OK and hasattr(v, "__dict__"):
        v.__dict__.update({k: unplain(x, jnp) for k, x in v.__dict__.items()})
        return v
    return v


def cap_state(integ):
    st = integ.get_state()
    if st.get("S") is None:
        raise RuntimeError("exact resume: the integrator has not started")
    cap = dict(version=1, first=bool(st["first"]), led=dict(st["led"]), attrs={}, skipped={}, cut_logs=[])
    cap["S"] = plain(dict(st["S"]))
    for k, v in st["attrs"].items():
        if isinstance(v, list) and (k.endswith("_log") or k == "records") and len(v) > LOG_KEEP:
            v = v[-LOG_KEEP:]
            cap["cut_logs"].append(k)
        try:
            cap["attrs"][k] = plain(v)
        except NotPlain as ex:
            cap["skipped"][k] = str(ex)
    for k in ("L", "Lpoint"):
        try:
            cap[k] = plain(st.get(k))
        except NotPlain as ex:
            cap["skipped"][k] = str(ex)
    lock = getattr(integ, "lock", None)
    if lock is not None and isinstance(getattr(lock, "cnt", None), dict):
        cap["lock_cnt"] = dict(lock.cnt)
    return cap


def put_state(integ, cap, jnp):
    sch = integ.scheme
    st = dict(S=unplain(cap["S"], jnp), first=cap["first"],
              attrs={k: unplain(v, jnp) for k, v in cap["attrs"].items()}, led=cap["led"],
              L=(unplain(cap["L"], jnp) if "L" in cap else sch.L),
              Lpoint=(unplain(cap["Lpoint"], jnp) if "Lpoint" in cap else getattr(sch, "Lpoint", None)))
    integ.set_state(st)
    if "lock_cnt" in cap and getattr(integ, "lock", None) is not None:
        integ.lock.cnt.clear()
        integ.lock.cnt.update(cap["lock_cnt"])
    return integ._S["u"], float(integ._S["t"])


def dumps(cap):
    b = io.BytesIO()
    pickle.dump(cap, b, protocol=pickle.HIGHEST_PROTOCOL)
    return b.getvalue()


def loads(b):
    return pickle.loads(b)


def _bits(x):
    x = np.asarray(x)
    return x.dtype.str, x.shape, x.tobytes()


def _rowkey(rec):
    return dict(n_passes=rec.n_passes, decision=rec.decision, ledger=dict(sorted((rec.ledger or {}).items())),
                fired=sum(1 for p in rec.passes if getattr(p, "fired", False)))


def selftest(make, jnp, n_a=5, n_b=2, to_np=np.asarray):
    """make() -> (integ, u0, t0, dt), a fresh integrator each call.  Returns a dict with ok (bitwise) and details."""
    integ, u0, t0, dt = make()
    u, t, _ = integ.start(u0, t0, dt)
    straight = []
    for _ in range(n_a + n_b):
        u, rec = integ.step(u, t, dt)
        t = rec.t + rec.dt
        straight.append((_bits(to_np(u)), _rowkey(rec), t))
    integ, u0, t0, dt = make()
    u, t, _ = integ.start(u0, t0, dt)
    for _ in range(n_a):
        u, rec = integ.step(u, t, dt)
        t = rec.t + rec.dt
    blob = dumps(cap_state(integ))
    cap = loads(blob)
    fresh, _, _, _ = make()
    u, t = put_state(fresh, cap, jnp)
    res = []
    for i in range(n_b):
        u, rec = fresh.step(u, t, dt)
        t = rec.t + rec.dt
        res.append((_bits(to_np(u)), _rowkey(rec), t))
    diffs = []
    for i in range(n_b):
        a, b = straight[n_a + i], res[i]
        if a[0] != b[0]:
            diffs.append(dict(step=n_a + i + 1, what="state bits"))
        if a[1] != b[1]:
            diffs.append(dict(step=n_a + i + 1, what="record", straight=a[1], resumed=b[1]))
        if a[2] != b[2]:
            diffs.append(dict(step=n_a + i + 1, what="t", straight=a[2], resumed=b[2]))
    return dict(ok=not diffs, n_a=n_a, n_b=n_b, diffs=diffs, blob_bytes=len(blob), skipped=cap["skipped"],
                cut_logs=cap["cut_logs"], first=cap["first"])
