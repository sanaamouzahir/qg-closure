"""hm_kh2d_state.py -- exact resume for hm_kh2d_run.py (17 Dec, additive; herm_hermes is not edited).

The full scheme state of a HERMND / HERMESND integrator between two steps, written to disk and restored into a freshly
built integrator, so that a resumed run continues bit for bit (no start ramp):
  integ.__dict__   multistep history _S (u, um, uq, f, fm, fq, Jf, t ...), _first, _tr, _events, the lock objects
  integ._sch       every attribute except the problem / operators / networks / jitted kernels (SKIP): e_prev, rate
                   estimates, per-dt e_ref (_v3_eref), the f cache, counters (cnt, v3cnt, hl_noq ...), the ledger
                   (led: counts, components, bookkeeping), exit log, lock counters (NDLock.cnt, att_fires), the HookLog
                   attempt state; L is rebuilt from the saved Lpoint (p.Lmake) when it does not pickle.
Rules of the walk:
  ledger               REFILLED in place (its counts / components; __slots__ class), never replaced
  dict / list          restored IN PLACE (closures of the installed loops hold the live objects)
  herm_hermes objects  (and this lane's HookLog) walked attribute by attribute, restored into the live object
  functions, methods, modules, classes, jitted kernels: never saved (code, rebuilt by the constructor); the list /
                       dict cells of herm_hermes closures (installed loops' counters) are saved and refilled in place
  everything else      saved by value if it pickles; what does not pickle is listed in the 'skipped' report
One pickle for the whole tree: object identity inside the state (S['u'] is the f-cache key, Lpoint is u ...) survives.
jax arrays travel as numpy (bit-exact) and come back as device arrays (0-d weak-typed scalars stay weak-typed).
Format tag FMT; the writer is atomic (tmp + fsync + os.replace) and returns the file's sha256."""
import functools
import hashlib
import io
import os
import pickle
import types

import numpy as np

FMT = "kh2d_full_v1"
SKIP = frozenset(("p", "prob_raw", "_p", "fields", "pass_net", "est_net", "pred_net", "timer", "retrace", "problem",
                  "sch", "_sch", "fire", "_fire", "gate", "_gate", "layout", "_layout", "labeler", "_trace", "_view",
                  "_kern", "L", "JL", "raw", "inner"))
OWN_MODULES = ("hm_kh2d_run", "__main__")
MAX_DEPTH = 4


def _is_jax(v):
    m = type(v).__module__ or ""
    return (m.startswith("jax") or m.startswith("jaxlib")) and hasattr(v, "shape") and hasattr(v, "dtype")


def _jx(a, weak):
    import jax.numpy as jnp
    if weak and np.ndim(a) == 0:
        return jnp.asarray(a.item())
    return jnp.asarray(a)


class _Pickler(pickle.Pickler):
    def reducer_override(self, obj):
        if _is_jax(obj):
            return _jx, (np.asarray(obj), bool(getattr(obj, "weak_type", False)))
        return NotImplemented


class _Probe(pickle.Pickler):
    """picklability test without copying array bytes"""
    def reducer_override(self, obj):
        if _is_jax(obj) or isinstance(obj, np.ndarray):
            return int, ()
        return NotImplemented


def _picklable(v):
    try:
        _Probe(io.BytesIO(), protocol=4).dump(v)
        return True, None
    except Exception as ex:  # noqa: BLE001
        return False, "%s: %s" % (type(ex).__name__, str(ex)[:120])


def _kind(v):
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        return "val"
    if isinstance(v, (np.ndarray, np.generic)) or _is_jax(v):
        return "val"
    if isinstance(v, (types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.BuiltinMethodType,
                      types.ModuleType, functools.partial, type)):
        return "skip"
    m = type(v).__module__ or ""
    if m.startswith("jax") or m.startswith("jaxlib"):
        return "skip"                                   # jitted kernels, tracers' wrappers ...
    if isinstance(v, dict):
        return "dict"
    if isinstance(v, list):
        return "list"
    if isinstance(v, (tuple, set, frozenset)):
        return "val"
    if (m.startswith("herm_hermes") or m in OWN_MODULES) and (hasattr(v, "__dict__") or _slots(type(v))):
        return "obj"                                    # incl. __slots__ classes (the ledger: REFILLED in place, the
    return "val"                                        # counted problem wrapper keeps charging the same object)


def _slots(cls):
    out = []
    for c in cls.__mro__:
        sl = c.__dict__.get("__slots__", ())
        out += [sl] if isinstance(sl, str) else [x for x in sl if x not in ("__dict__", "__weakref__")]
    return out


def _attrs(obj):
    d = dict(vars(obj)) if hasattr(obj, "__dict__") else {}
    for k in _slots(type(obj)):
        if k not in d and hasattr(obj, k):
            d[k] = getattr(obj, k)
    return d


def _fn(v):
    f = getattr(v, "__func__", v)                     # bound methods: their function
    if isinstance(f, types.FunctionType) and (f.__module__ or "").startswith("herm_hermes"):
        return f
    return None


def _cells(fn, depth, seen):
    """the list / dict cells of a herm_hermes closure (counters the installed loops keep, e.g. the judge attempt
    number), and of the herm_hermes functions it closes over; key = cell index chain"""
    out = {}
    if fn is None or depth > 3 or id(fn) in seen:
        return out
    seen.add(id(fn))
    for i, c in enumerate(fn.__closure__ or ()):
        try:
            v = c.cell_contents
        except ValueError:
            continue
        if isinstance(v, (list, dict)) and _picklable(v)[0]:
            out[(i,)] = v
        else:
            for kk, vv in _cells(_fn(v), depth + 1, seen).items():
                out[(i,) + kk] = vv
    return out


def _cell_get(fn, key):
    for i in key[:-1]:
        fn = _fn(fn.__closure__[i].cell_contents)
        if fn is None:
            return None
    return fn.__closure__[key[-1]].cell_contents if fn.__closure__ and len(fn.__closure__) > key[-1] else None


def _walk(obj, path, seen, skipped, depth):
    out = {}
    for k, v in list(_attrs(obj).items()):
        p = path + "." + k
        if k in SKIP:
            continue
        kd = _kind(v)
        if kd == "skip":
            cl = _cells(_fn(v), 0, set())
            if cl:
                out[k] = ("cells", None, cl)
            continue
        if kd == "obj":
            if id(v) in seen or depth >= MAX_DEPTH:
                continue
            seen.add(id(v))
            out[k] = ("obj", type(v).__name__, _walk(v, p, seen, skipped, depth + 1))
            continue
        ok, why = _picklable(v)
        if not ok:
            skipped.append(dict(path=p, type=type(v).__name__, why=why))
            continue
        out[k] = (kd, None, v)
    return out


def _arrays(v, seen, out):
    """(id, nbytes) of every array reachable in a saved value (each array counted once over the whole tree)"""
    if id(v) in seen:
        return
    seen.add(id(v))
    if isinstance(v, np.ndarray) or _is_jax(v):
        out.append(int(getattr(v, "nbytes", 0) or 0))
    elif isinstance(v, dict):
        for x in v.values():
            _arrays(x, seen, out)
    elif isinstance(v, (list, tuple, set, frozenset)):
        for x in v:
            _arrays(x, seen, out)
    elif hasattr(v, "__dict__") and not isinstance(v, type):
        for x in vars(v).values():
            _arrays(x, seen, out)


def sizes_mb(tree):
    """per saved attribute: MB of arrays first reached through it, and their count (top 20)"""
    seen, rows = set(), []
    for side in ("integ", "sch"):
        for k, (kd, tname, v) in tree[side].items():
            out = []
            _arrays(v, seen, out)
            if out:
                rows.append((side + "." + k, sum(out) / 1e6, len(out)))
    rows.sort(key=lambda r: -r[1])
    return [dict(attr=a, mb=round(m, 3), arrays=n) for a, m, n in rows[:20]]


def capture(integ):
    """the state tree of an integrator between two steps + the report of what was not saved"""
    sch = integ._sch
    seen, skipped = {id(integ), id(sch)}, []
    tree = dict(fmt=FMT, integ=_walk(integ, "integ", seen, skipped, 0), sch=_walk(sch, "sch", seen, skipped, 0))
    okL, whyL = _picklable(getattr(sch, "L", None))
    tree["L"] = ("val", getattr(sch, "L", None)) if okL else ("rebuild", None)
    return tree, dict(skipped=skipped, L=("saved" if okL else "rebuilt from Lpoint (%s)" % whyL), sizes_mb=sizes_mb(tree))


def _restore(obj, saved):
    for k, (kd, tname, v) in saved.items():
        live = getattr(obj, k, None)
        if kd == "cells":
            f = _fn(live)
            for key, val in v.items():
                cur = _cell_get(f, key) if f is not None else None
                if isinstance(cur, dict) and isinstance(val, dict) and cur is not val:
                    cur.clear()
                    cur.update(val)
                elif isinstance(cur, list) and isinstance(val, list) and cur is not val:
                    cur[:] = val
            continue
        if kd == "obj":
            if live is not None and type(live).__name__ == tname:
                _restore(live, v)
            continue
        if kd == "dict" and isinstance(live, dict) and live is not v:
            live.clear()
            live.update(v)
        elif kd == "list" and isinstance(live, list) and live is not v:
            live[:] = v
        else:
            setattr(obj, k, v)


def restore(integ, tree):
    """into a freshly built integrator (same case / arm / flags / network); twice around the L rebuild so the counters
    the rebuild may charge are the saved ones"""
    if tree.get("fmt") != FMT:
        raise ValueError("state format %r != %r" % (tree.get("fmt"), FMT))
    sch = integ._sch
    ph = tree["sch"].get("pass_hook")
    if ph is not None and ph[0] == "cells" and not getattr(sch.pass_hook, "_judge", False):
        # the judge loop wraps pass_hook lazily (first _passes_v3 call); wrap now so its counters can be refilled --
        # the same wrap the next call would do, on the same hook chain
        from herm_hermes.schemes.herm.jax_nd import hermes_judge as HJ
        HJ._wrap_hook(sch)
    _restore(integ, tree["integ"])
    _restore(sch, tree["sch"])
    kdL, L = tree["L"]
    if kdL == "val":
        sch.L = L
    elif getattr(sch, "Lpoint", None) is not None:
        sch.L = sch.p.Lmake(sch.Lpoint)
    _restore(integ, tree["integ"])
    _restore(sch, tree["sch"])
    if hasattr(integ, "_events"):
        integ._events.clear()
    led_ = getattr(getattr(sch, "p", None), "_led", None)
    if led_ is not None and led_ is not sch.led:
        raise RuntimeError("restore: the counted problem charges another ledger than sch.led (ledger replaced, not refilled)")


def dump(path, tree):
    """atomic write; returns sha256 of the file"""
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        _Pickler(fh, protocol=4).dump(tree)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return sha256(path)


def load(path, sha=None):
    if sha is not None and sha256(path) != sha:
        raise ValueError("state file sha mismatch: %s" % path)
    with open(path, "rb") as fh:
        return pickle.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
