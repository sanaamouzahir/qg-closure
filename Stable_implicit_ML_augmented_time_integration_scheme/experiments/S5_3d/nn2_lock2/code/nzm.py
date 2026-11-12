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
  stamp_dir(src, dst)         the zero-mean net checkpoint: weights.pkl byte-copied (same sha), manifest = the source's
                              + net_zero_mean True, zero_mean_parent {dir, manifest sha256, framework}, framework
                              'jax-g7port+zero_mean' (so EVERY existing loader -- ml3d.g7.models.load_net -- REFUSES it:
                              no unprojected use of a stamped net through old code)
  load_net(d, zero_mean=False) the one loader: zero_mean False = ml3d.g7.models.load_net(d), unchanged (a stamped dir
                              is refused); zero_mean True = a stamped dir only -> ZeroMeanNet
  build_scheme(factory, *a, pass_net=..., **kw)  factory(*a, pass_net=..., **kw), then install() when pass_net is a
                              ZeroMeanNet (anything else: returned untouched)
  project_np(c)               the same projection in numpy for OFFLINE scorers (c in field units, (5, ...) or 1-D)

Record stamp: the existing record writers capture the net by its checkpoint DIRECTORY and weights sha
(n2d3_core.net_input -> dict(net=<abs dir>, net_weights_sha256, net_preset, net_name); n2v2 combine keys in-loop folders
by (net dir, weights sha, stop reads)).  A stamped net lives in its own directory, so every record made with it names
that directory, and combine never merges it with records of the unprojected net (different key).  The weights sha is
the parent's (byte copy): the DIRECTORY plus the manifest flag net_zero_mean are the stamp."""
import hashlib
import json
import os
import shutil
import threading

ZM_FRAMEWORK_SUFFIX = "+zero_mean"
_ARMED = threading.local()              # depth > 0: inside an installed projection's call of _nn2_corr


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
    if isinstance(kw.get("pass_net"), ZeroMeanNet):
        install(sch)
    return sch


# ------------------------------------------------------------------------------------------------ checkpoints
def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def stamp_dir(src, dst):
    """the zero-mean checkpoint of the net in <src>: <dst>/weights.pkl = a byte copy; <dst>/manifest.json = <src>'s +
    net_zero_mean True, zero_mean_parent, framework + '+zero_mean'.  Refuses an existing <dst> or an already stamped
    source."""
    with open(os.path.join(src, "manifest.json")) as fh:
        m = json.load(fh)
    if m.get("net_zero_mean"):
        raise ValueError("nzm.stamp_dir: %s is already a zero-mean net" % src)
    if os.path.exists(dst):
        raise ValueError("nzm.stamp_dir: %s exists" % dst)
    ws = _sha(os.path.join(src, "weights.pkl"))
    if m.get("weights_sha256") not in (None, ws):
        raise ValueError("nzm.stamp_dir: %s weights sha %s != its manifest" % (src, ws[:16]))
    os.makedirs(dst)
    shutil.copyfile(os.path.join(src, "weights.pkl"), os.path.join(dst, "weights.pkl"))
    if _sha(os.path.join(dst, "weights.pkl")) != ws:
        raise RuntimeError("nzm.stamp_dir: weights copy differs")
    m2 = dict(m)
    m2["net_zero_mean"] = True
    m2["zero_mean_parent"] = dict(dir=os.path.abspath(src), manifest_sha256=_sha(os.path.join(src, "manifest.json")),
                                  framework=m.get("framework"))
    m2["framework"] = str(m.get("framework")) + ZM_FRAMEWORK_SUFFIX
    with open(os.path.join(dst, "manifest.json"), "w") as fh:
        json.dump(m2, fh, indent=1, sort_keys=True)
    return dst


def load_net(d, zero_mean=False):
    """the one loader.  zero_mean False: ml3d.g7.models.load_net(d), unchanged (it refuses a stamped dir by its
    framework).  zero_mean True: <d> must be stamped (stamp_dir); the net is rebuilt by ml3d.g7.models.load_net from a
    private view whose manifest has the parent framework back, and returned as a ZeroMeanNet with the stamp."""
    from ml3d.g7 import models as Mo
    if not zero_mean:
        return Mo.load_net(d)
    with open(os.path.join(d, "manifest.json")) as fh:
        m = json.load(fh)
    zp = m.get("zero_mean_parent") or {}
    if m.get("net_zero_mean") is not True or m.get("framework") != str(zp.get("framework")) + ZM_FRAMEWORK_SUFFIX:
        raise ValueError("nzm.load_net: %s is not a stamped zero-mean net (nzm.stamp_dir)" % d)
    if m.get("weights_sha256") not in (None, _sha(os.path.join(d, "weights.pkl"))):
        raise ValueError("nzm.load_net: %s weights sha != its manifest" % d)
    import tempfile
    tmp = tempfile.mkdtemp(prefix="nzm_view_")
    try:
        m0 = {k: v for k, v in m.items() if k not in ("net_zero_mean", "zero_mean_parent")}
        m0["framework"] = zp["framework"]
        with open(os.path.join(tmp, "manifest.json"), "w") as fh:
            json.dump(m0, fh)
        shutil.copyfile(os.path.join(d, "weights.pkl"), os.path.join(tmp, "weights.pkl"))
        net = Mo.load_net(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    net.meta = dict(net.meta)                 # the manifest as loaded (parent framework); the stamp lives on the wrapper
    return ZeroMeanNet(net, stamp=dict(zp, dir=os.path.abspath(d)))
