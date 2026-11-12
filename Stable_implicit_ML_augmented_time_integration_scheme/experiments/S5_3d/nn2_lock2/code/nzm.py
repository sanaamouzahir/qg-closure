"""nzm.py -- lock 2 (Sanaa 11 Nov): the NN2 pass correction with each field's cell mean removed, as a NET WRAPPER beside
the existing code.  rhem3.py and every existing file are untouched (rhem3 sha 929b91d5); everything here is opt-in, and
nothing changes unless a caller asks for it (default OFF everywhere).

The projection (= the diag recorder's arm C2, 42fbc36d nof_core.FieldOps.remove_mean + install_zero_mean, promoted here
as the ONE shared implementation):
    c_k <- c_k - mean_f(c_k)        per field f (fields on axis 0; a 1-D state is one field), plain cell means,
                                    on the device (xp), applied to the scheme's correction BEFORE D_k = d_k + c_k
charged to the scheme's ledger as one 'norm' (the per-field reductions) + one 'axpy' (the subtraction) of the state
length per net call, exactly as C2.  It wraps the scheme INSTANCE's _nn2_corr (the method every net application of
rhem3 calls: _v3_net full steps + pieces, _passes_g7, _subnet_pass), so it acts at every place the net is applied.

Pieces:
  remove_mean(xp, a)          -> (a - per-field means, the means)          the projection (C2's formula, bit for bit)
  install(sch, ...)           the scheme-instance wrapper (C2's mechanism); arms the guard of a ZeroMeanNet
  ZeroMeanNet(net, stamp)     the loaded net, wrapped: same infer / name (same ledger key nn[<name>]); meta gains
                              net_zero_mean = True.  GUARD: its infer refuses to run unless called through an installed
                              projection, so a zero-mean net can never act unprojected
  stamp_dir(src, dst)         the zero-mean checkpoint: weights.pkl = the SAME parameter arrays re-pickled with two
                              stamp keys (net_zero_mean, zero_mean_parent_weights_sha256) -> its OWN weights sha;
                              manifest = the source's + net_zero_mean True, zero_mean_parent {dir, manifest sha256,
                              weights sha256, framework}, weights_sha256 = the new sha, framework 'jax-g7port+zero_mean'
                              (so EVERY existing loader -- ml3d.g7.models.load_net -- REFUSES it: no unprojected use of
                              a stamped net through old code)
  load_net(d, zero_mean=False) the one loader: zero_mean False = ml3d.g7.models.load_net(d), unchanged (a stamped dir
                              is refused); zero_mean True = a stamped dir only -> ZeroMeanNet
  build_scheme(factory, *a, pass_net=..., **kw)  factory(*a, pass_net=..., **kw), then install() when pass_net is a
                              ZeroMeanNet (anything else: returned untouched)
  project_np(c)               the same projection in numpy for OFFLINE scorers (c in field units, (5, ...) or 1-D)
  activate()                  ENTRY POINTS ONLY (nzm_n2d3.py, nzm_nof.py, nzm_n2v2_evalnets.py): in this process,
                              ml3d.g7.models.load_net loads a stamped dir as a ZeroMeanNet (any other dir: the original
                              loader), and integrators.scheme.rhem3.RHEM3 becomes a subclass whose __init__ calls
                              install() when its pass_net is a ZeroMeanNet (any other net or none: nothing added).
                              No file is edited; the existing drivers run unchanged on top.
  patch_predictor(TR)         the scorer hook: n2v2_train.predictor of a ZeroMeanNet returns the inner net's prediction
                              with each (sample, field)'s mean removed (remove_mean, per sample)

Record stamp: the existing record writers capture the net by its checkpoint DIRECTORY and weights sha
(n2d3_core.net_input -> dict(net=<abs dir>, net_weights_sha256, net_preset, net_name); the in-loop meta.json 'net';
n2v2 combine keys in-loop folders by (net dir, weights sha, stop reads) and REFUSES folders whose sha is not the pinned
parent's; hfa's arm id and nof's pin carry the sha).  A stamped net has its own directory AND its own weights sha, so
every record names it, and combine refuses to mix its folders with the unprojected net's (the shas differ)."""
import hashlib
import json
import os
import pickle
import shutil
import threading

ZM_FRAMEWORK_SUFFIX = "+zero_mean"
_ARMED = threading.local()              # depth > 0: inside an installed projection's call of _nn2_corr
_ACT = {}                               # activate(): the original loader / class and the record


# ------------------------------------------------------------------------------------------------ the projection
def _rows(a):
    nf = int(a.shape[0]) if getattr(a, "ndim", 1) >= 2 else 1
    return a.reshape((nf, -1))


def remove_mean(xp, a):
    """a minus each field's cell mean, and the removed means (device).  = 42fbc36d FieldOps(xp).remove_mean"""
    m = xp.mean(_rows(xp.real(a)), axis=1)
    if getattr(a, "ndim", 1) >= 2:
        return a - m.reshape((m.shape[0],) + (1,) * (a.ndim - 1)), m
    return a - m[0], m


def project_np(c):
    """offline scorers: the projected correction (numpy; fields on axis 0, a 1-D array is one field)"""
    import numpy as np
    return remove_mean(np, np.asarray(c))[0]


def install(sch, xp=None, on_note=None):
    """the scheme-instance wrapper (C2's mechanism, 42fbc36d install_zero_mean): sch._nn2_corr's c_k is returned with
    each field's mean removed; charged sch._V('norm', n) + sch._V('axpy', n), n = c.size.  on_note(removed means,
    corrected c) is record only (the C2 recorder's c_mean_raw / c_mean_after).  Idempotence guard: installing twice
    raises (a second projection would double the charge)."""
    if getattr(sch, "nzm_installed", False):
        raise RuntimeError("nzm.install: the projection is already installed on this scheme")
    xp = xp if xp is not None else sch.p.xp
    corr0 = sch._nn2_corr

    def _nn2_corr(d, *a, **k):
        _ARMED.depth = getattr(_ARMED, "depth", 0) + 1
        try:
            c = corr0(d, *a, **k)
        finally:
            _ARMED.depth -= 1
        c2, m = remove_mean(xp, c)
        n = int(getattr(c, "size", 1))
        sch._V("norm", n)
        sch._V("axpy", n)
        if on_note is not None:
            on_note(m, c2)
        return c2
    sch._nn2_corr = _nn2_corr
    sch.nzm_installed = True
    sch.nof_zero_mean = True            # the C2 recorder's flag name (nof_core reads it)
    return sch


# ------------------------------------------------------------------------------------------------ the wrapped net
class ZeroMeanNet:
    """a loaded pass net, wrapped for lock 2.  infer = the inner net's, but ONLY inside an installed projection (else
    RuntimeError).  meta = the inner meta + net_zero_mean True (+ the stamp); name unchanged, so the ledger key
    nn[<name>] and the locked price table are unchanged."""

    def __init__(self, net, stamp=None):
        self.inner = net
        self.meta = dict(net.meta, net_zero_mean=True)
        if stamp is not None:
            self.meta["zero_mean_parent"] = dict(stamp)

    def infer(self, *x):
        if getattr(_ARMED, "depth", 0) <= 0:
            raise RuntimeError("nzm: a zero-mean net was called outside an installed projection (build the scheme with "
                               "nzm.build_scheme / nzm.install); refused so it can never act unprojected")
        return self.inner.infer(*x)

    def __getattr__(self, k):
        if k == "inner":
            raise AttributeError(k)
        return getattr(self.inner, k)


def build_scheme(factory, *a, **kw):
    """factory(*a, **kw) (e.g. nnj.scheme, rhem3.RHEM3), then the projection installed iff pass_net is a ZeroMeanNet"""
    sch = factory(*a, **kw)
    if isinstance(kw.get("pass_net"), ZeroMeanNet) and not getattr(sch, "nzm_installed", False):
        install(sch)
    return sch


# ------------------------------------------------------------------------------------------------ checkpoints
def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def is_stamped(d):
    """a directory made by stamp_dir (manifest net_zero_mean True + the suffixed framework of its recorded parent)"""
    try:
        with open(os.path.join(d, "manifest.json")) as fh:
            m = json.load(fh)
    except (OSError, ValueError, TypeError):
        return False
    zp = m.get("zero_mean_parent") or {}
    return m.get("net_zero_mean") is True and m.get("framework") == str(zp.get("framework")) + ZM_FRAMEWORK_SUFFIX


def stamp_dir(src, dst):
    """the zero-mean checkpoint of the net in <src> (see the module docstring).  Refuses an existing <dst>, an already
    stamped source, or a weights file that is not {'params': ...}."""
    with open(os.path.join(src, "manifest.json")) as fh:
        m = json.load(fh)
    if m.get("net_zero_mean"):
        raise ValueError("nzm.stamp_dir: %s is already a zero-mean net" % src)
    if os.path.exists(dst):
        raise ValueError("nzm.stamp_dir: %s exists" % dst)
    ws = _sha(os.path.join(src, "weights.pkl"))
    if m.get("weights_sha256") not in (None, ws):
        raise ValueError("nzm.stamp_dir: %s weights sha %s != its manifest" % (src, ws[:16]))
    with open(os.path.join(src, "weights.pkl"), "rb") as fh:
        w = pickle.load(fh)
    if set(w) != {"params"}:
        raise ValueError("nzm.stamp_dir: %s weights.pkl keys %s (want only 'params')" % (src, sorted(w)))
    os.makedirs(dst)
    with open(os.path.join(dst, "weights.pkl"), "wb") as fh:      # the same arrays; two stamp keys -> its own sha
        pickle.dump({"params": w["params"], "net_zero_mean": True, "zero_mean_parent_weights_sha256": ws}, fh,
                    protocol=4)
    m2 = dict(m)
    m2["net_zero_mean"] = True
    m2["zero_mean_parent"] = dict(dir=os.path.abspath(src), manifest_sha256=_sha(os.path.join(src, "manifest.json")),
                                  weights_sha256=ws, framework=m.get("framework"))
    m2["framework"] = str(m.get("framework")) + ZM_FRAMEWORK_SUFFIX
    m2["weights_sha256"] = _sha(os.path.join(dst, "weights.pkl"))
    with open(os.path.join(dst, "manifest.json"), "w") as fh:
        json.dump(m2, fh, indent=1, sort_keys=True)
    return dst


def _load0():
    if _ACT.get("load0") is not None:
        return _ACT["load0"]
    from ml3d.g7 import models as Mo
    return Mo.load_net


def load_net(d, zero_mean=False):
    """the one loader.  zero_mean False: the original ml3d.g7.models.load_net(d) (it refuses a stamped dir by its
    framework).  zero_mean True: <d> must be stamped; the net is rebuilt by the original loader from a private view
    whose manifest has the parent framework back, and returned as a ZeroMeanNet with the stamp."""
    load0 = _load0()
    if not zero_mean:
        return load0(d)
    if not is_stamped(d):
        raise ValueError("nzm.load_net: %s is not a stamped zero-mean net (nzm.stamp_dir)" % d)
    with open(os.path.join(d, "manifest.json")) as fh:
        m = json.load(fh)
    zp = m["zero_mean_parent"]
    if m.get("weights_sha256") != _sha(os.path.join(d, "weights.pkl")):
        raise ValueError("nzm.load_net: %s weights sha != its manifest" % d)
    import tempfile
    tmp = tempfile.mkdtemp(prefix="nzm_view_")
    try:
        m0 = {k: v for k, v in m.items() if k not in ("net_zero_mean", "zero_mean_parent")}
        m0["framework"] = zp["framework"]
        with open(os.path.join(tmp, "manifest.json"), "w") as fh:
            json.dump(m0, fh)
        shutil.copyfile(os.path.join(d, "weights.pkl"), os.path.join(tmp, "weights.pkl"))
        net = load0(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    net.meta = dict(net.meta)
    return ZeroMeanNet(net, stamp=dict(zp, dir=os.path.abspath(d)))


# ------------------------------------------------------------------------------------------------ entry-point hooks
def _patch_scheme():
    """integrators.scheme.rhem3.RHEM3 -> a subclass whose __init__ calls install(self) when self.pass_net is a
    ZeroMeanNet (else nothing).  Done LAZILY, at the first load of a stamped net: rhem3 reads S5_SOLVE_TOL /
    S5_PIECE_FLOOR at import, so it must be imported by the driver's own wiring first (n2d3 / nof load the net after
    their wiring), never earlier by this module."""
    if _ACT.get("base") is not None:
        return
    from integrators.scheme import rhem3 as R3
    base = R3.RHEM3

    class RHEM3(base):
        """rhem3.RHEM3 + lock 2 (nzm): a ZeroMeanNet pass net gets the projection installed at construction"""

        def __init__(self, *a, **k):
            base.__init__(self, *a, **k)
            if isinstance(getattr(self, "pass_net", None), ZeroMeanNet):
                install(self)
    RHEM3.__module__ = base.__module__
    R3.RHEM3 = RHEM3
    _ACT["base"] = base


def activate():
    """ENTRY POINTS ONLY.  In this process: ml3d.g7.models.load_net(d) -> load_net(d, zero_mean=True) for a stamped
    dir (and, at that first stamped load, rhem3.RHEM3 -> the installing subclass: _patch_scheme), else the original
    loader, untouched.  Imports only ml3d.g7.models (numpy; no jax, no rhem3).  Idempotent; returns a record."""
    if _ACT.get("record"):
        return dict(_ACT["record"])
    from ml3d.g7 import models as Mo
    load0 = Mo.load_net
    _ACT["load0"] = load0

    def load_net_hook(d, *a, **k):
        if is_stamped(d):
            _patch_scheme()
            return load_net(d, zero_mean=True)
        return load0(d, *a, **k)
    load_net_hook.nzm_hook = True
    Mo.load_net = load_net_hook
    _ACT["record"] = dict(load_net="ml3d.g7.models.load_net -> nzm for stamped dirs only",
                          scheme="rhem3.RHEM3 -> nzm installing subclass, at the first stamped load only")
    return dict(_ACT["record"])


def patch_predictor(TR):
    """n2v2_train.predictor(net): for a ZeroMeanNet, the inner net's predictor with remove_mean applied to each
    sample's (5, ...) prediction; any other net: the original.  Idempotent."""
    if getattr(TR.predictor, "nzm_patched", False):
        return TR
    p0 = TR.predictor

    def predictor(net):
        if not isinstance(net, ZeroMeanNet):
            return p0(net)
        f = p0(net.inner)
        import numpy as np

        def predict(X):
            y = f(X)
            return np.stack([remove_mean(np, y[i])[0] for i in range(y.shape[0])])
        return predict
    predictor.nzm_patched = True
    TR.predictor = predictor
    return TR


def require_stamped(path, what):
    """entry points: the net input must be a stamped zero-mean dir (else SystemExit 2: use the existing entry point)"""
    if not path or path == "none" or not is_stamped(path):
        print("[nzm] REFUSED: %s=%r is not a stamped zero-mean net (nzm.stamp_dir); for an unprojected net use the "
              "existing entry point" % (what, path), flush=True)
        raise SystemExit(2)
