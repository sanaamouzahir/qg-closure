"""p2d.variants -- the P2 / P9 variants as configuration over the PRODUCTION scheme classes, and the P9 correction
providers behind the production gate.

A variant (config variants.<name>) is:
    scheme_class     'module:Class' (e.g. integrators.scheme.rhem5:RHEM5)
    arm              optional production arm whose options are taken AS IS (nof_core.diag_arm_opts(arm, preset,
                     stop_reads); substep_net 'on' for a net arm, nof's own rule)
    opts             extra option overrides (config values only)
    net              a name in nets (loaded by the production loaders: nzm.load_net for a stamped zero-mean dir, else
                     ml3d.g7.models.load_net; il_net.activate() for a cin-26 net), or null
    net_activation   'identity' (N2lin: the production forward applied layer by layer = tanh removed, nothing else)
    drop_channels    [channel names of ml3d.g7.features.N2_CHANNELS] zeroed at the input (noDt)
    provider         {kind: net | aitken | anderson | omega_ml | knn | schedule, ...}
    rules            [R-std] or [R-std, R-acc]
    like             another variant to start from (its keys copied, then overridden)

Correction providers act ONLY where the production scheme calls its pass net: inside rhem3/rhem4/rhem5 _v3_net,
after every gate condition held (clean pass, q_gate > pass_gate, the plain-Phi floor and relative pre-tests, the
il upper limit): i.e. the instance's _nn2_corr is replaced (classical providers) or its net is swapped (net-like
providers).  Acceptance, rejection, sub-steps and costs are the scheme's own.  A provider charges its vector work to
the scheme's ledger under the price table's own keys (dot / axpy), and a model call under nn[<price_key>] priced from
the config (measured, LOG.md).

Rules (P3): R-std = the scheme as is.  R-acc = the rate test skipped at the first iteration with c_k != 0: the scheme's
own _v3_decide is called with q replaced by rhem3.G7_QCAP at that one pass (fac_g7 caps q at G7_QCAP, so the floor and
relative tests are unchanged and only the q > 1 rejection is removed).
Floor-only (P5): the scheme's own floor at eps_min (option newton_tol), no relative test (no e_ref transferred: the
relative test and the plain-Phi relative pre-test need e_ref), pass cap = cap (rhem3.PASS_CAP for the attempt only)."""
import copy
import math

import numpy as np

from . import numerics as NU
from .config import Refused

KINDS = ("net", "aitken", "anderson", "omega_ml", "knn", "schedule")
RULES = ("R-std", "R-acc")


def resolve(cfg, name, _seen=()):
    """the variant's definition with `like` chains applied"""
    if name in _seen:
        raise Refused("variant %s: circular 'like'" % name)
    v = copy.deepcopy(cfg.variant(name))
    base = v.pop("like", None)
    if base:
        b = resolve(cfg, base, _seen + (name,))
        for k in ("provider", "net_activation", "drop_channels"):
            if k in b and k not in v:
                v[k] = b[k]
        b.update(v)
        v = b
    v["name"] = name
    if "scheme_class" not in v:
        raise Refused("variant %s: scheme_class missing" % name)
    pk = (v.get("provider") or {}).get("kind", "net")
    if pk not in KINDS:
        raise Refused("variant %s: provider kind %r not in %s" % (name, pk, KINDS))
    for r in v.get("rules", ["R-std"]):
        if r not in RULES:
            raise Refused("variant %s: rule %r not in %s" % (name, r, RULES))
    return v


# ------------------------------------------------------------------------------------------------ context per scheme
class Ctx:
    """per scheme instance: the current pass / member, the solve's history (iterates, plain updates), the provider's
    record (omega, aa columns, cond) of the current pass, and the first pass with c != 0 (R-acc)"""

    def __init__(self):
        self.reset()

    def reset(self, kind=None):
        self.kind = kind
        self.it = None
        self.member = None
        self.X, self.F = [], []
        self.omega_prev = 1.0
        self.n_gated = 0
        self.first_corr_it = None
        self.rec = {}
        self.per_pass = {}

    def on_event(self, ev):
        e = ev.get("ev")
        if e == "begin":
            self.reset(ev.get("kind"))
        elif e == "pass":
            k = int(ev["k"])
            self.X.append(ev.get("u"))
            self.F.append(ev.get("d"))
            if k not in self.per_pass:                   # a pass the provider did not act on: omega 1 (plain)
                self.per_pass[k] = {}
            if not self.per_pass[k].get("acted"):
                self.omega_prev = 1.0


def charge(sch, kind, n, k):
    if k:
        sch._V(kind, int(n), int(k))


# ------------------------------------------------------------------------------------------------ providers
class Provider:
    kind = "net"

    def __init__(self, spec, R3):
        self.spec, self.R3 = spec, R3

    def corr(self, sch, ctx, base_corr, d, d_prev, u, un, h, q_in):
        return base_corr(d, d_prev, u, un, h, q_in)


class Aitken(Provider):
    kind = "aitken"

    def corr(self, sch, ctx, base_corr, d, d_prev, u, un, h, q_in):
        w = sch.prob_raw.w if hasattr(sch.prob_raw, "w") else None
        clip = tuple(float(x) for x in self.spec.get("clip"))
        first = ctx.n_gated == 0
        dprev = ctx.F[-1] if ctx.F else None
        om = NU.aitken_omega(dprev, d, ctx.omega_prev, w, first, clip=clip)
        n = int(getattr(d, "size", 1))
        charge(sch, "axpy", n, 0 if first else 1)       # d_k - d_(k-1)
        charge(sch, "dot", n, 0 if first else 2)        # two inner products
        charge(sch, "scale", n, 1)                      # (omega - 1) d_k
        ctx.omega_prev = om
        ctx.rec = dict(omega=om)
        return (om - 1.0) * d


class Anderson(Provider):
    kind = "anderson"

    def corr(self, sch, ctx, base_corr, d, d_prev, u, un, h, q_in):
        w = sch.prob_raw.w if hasattr(sch.prob_raw, "w") else None
        m = int(self.spec["m"])
        beta = float(self.spec["beta"])
        X = (ctx.X + [u])[-(m + 1):]
        F = (ctx.F + [d])[-(m + 1):]
        D, cols, cond, work = NU.anderson(X, F, beta, w, cond_max=float(self.spec["cond_max"]))
        n = int(getattr(d, "size", 1))
        charge(sch, "dot", n, work["dot"])
        charge(sch, "axpy", n, work["axpy"] + 1)
        ctx.rec = dict(aa_cols=cols, aa_cond=cond)
        return D - d


class OmegaML(Provider):
    """D_k = omega_hat d_k; omega_hat = the fitted model (learners.OmegaModel, CPU-fitted) of the 7 global constants
    the net sees (the 4 standardised constants of ml3d.g7.features.pass_channels + the 3 il_net extras)"""
    kind = "omega_ml"

    def __init__(self, spec, R3, model, feat):
        Provider.__init__(self, spec, R3)
        self.model, self.feat = model, feat

    def corr(self, sch, ctx, base_corr, d, d_prev, u, un, h, q_in):
        g = self.feat(sch, ctx, d, d_prev, u, un, h, q_in)
        om = float(self.model.predict(np.asarray(g, dtype=np.float64)[None, :])[0])
        charge(sch, "scale", int(getattr(d, "size", 1)), 1)
        with sch.led.atomic(self.spec["price_key"]):
            pass                                         # the model call, priced per call (config, measured)
        ctx.rec = dict(omega=om)
        return (om - 1.0) * d


class Schedule(Provider):
    """alt2 / alt3: the deployed net at gated iterations 1, 1 + every, 1 + 2 every, ... (counted from the first gated
    iteration of the solve); plain in between (the gate closed for that pass, see install)"""
    kind = "schedule"

    def take(self, ctx):
        j = ctx.n_gated                                  # 0-based index of this gated iteration
        return j % int(self.spec["every"]) == 0


class _SkipNet(Exception):
    pass


# ------------------------------------------------------------------------------------------------ install
def install(sch, R3, spec, provider, ctx, rule="R-std"):
    """wrap THIS scheme instance (never the class): _v3_net (pass context; the schedule's closed gate), _nn2_corr
    (the provider; outermost, after nzm.install when the net is projected), _v3_decide (R-acc).  Returns sch."""
    base_v3 = sch._v3_net
    base_corr = sch._nn2_corr
    base_decide = sch._v3_decide
    sch.p2_ctx = ctx
    sch.p2_rule = rule

    def _v3_net(it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        ctx.it, ctx.member = int(it), ("piece" if piece else "full")
        led0 = dict(sch.led.counts)
        cnt0 = dict(sch.cnt.d)
        nv0 = dict(nv)
        side = {k: dict(getattr(sch, k)) for k in ("subnet", "d2cnt", "ilcnt", "v3cnt") if isinstance(
            getattr(sch, k, None), dict)}
        try:
            return base_v3(it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr, pre_floor=pre_floor)
        except _SkipNet:                                 # schedule: this gated pass is plain -> the gate closed
            sch.led.counts.clear()
            sch.led.counts.update(led0)
            sch.cnt.d.clear()
            sch.cnt.d.update(cnt0)
            nv.clear()
            nv.update(nv0)
            for k, v in side.items():
                getattr(sch, k).clear()
                getattr(sch, k).update(v)
            keep = sch.o["pass_gate"]
            sch.o["pass_gate"] = 2.0                     # min(1, q) > 2 never holds: the production plain branch
            try:
                return base_v3(it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr, pre_floor=pre_floor)
            finally:
                sch.o["pass_gate"] = keep
    sch._v3_net = _v3_net

    def _nn2_corr(d, d_prev, u, un, h, q_in):
        ctx.rec = {}
        if isinstance(provider, Schedule) and not provider.take(ctx):
            ctx.n_gated += 1
            raise _SkipNet()
        if provider is None or provider.kind in ("net", "knn", "schedule"):
            c = base_corr(d, d_prev, u, un, h, q_in)
        else:
            c = provider.corr(sch, ctx, base_corr, d, d_prev, u, un, h, q_in)
        ctx.n_gated += 1
        pp = ctx.per_pass.setdefault(ctx.it, {})
        pp.update(ctx.rec, acted=True)
        if ctx.first_corr_it is None and c is not None:
            try:
                nz = bool(float(sch.p.xp.max(sch.p.xp.abs(c))) > 0.0)
            except Exception:                            # noqa: BLE001
                nz = True
            if nz:
                ctx.first_corr_it = ctx.it
        return c
    sch._nn2_corr = _nn2_corr

    if rule == "R-acc":
        def _v3_decide(it, nd, nu, q, floor, e_ref=None):
            if (ctx.member == "full" and ctx.first_corr_it is not None and int(it) == int(ctx.first_corr_it)
                    and q is not None and math.isfinite(float(q)) and float(q) > 1.0):
                q = float(R3.G7_QCAP)
            return base_decide(it, nd, nu, q, floor, e_ref)
        sch._v3_decide = _v3_decide
    return sch


# ------------------------------------------------------------------------------------------------ nets
def linear_forward(Mo):
    """N2lin: ml3d.g7.models.forward applied one layer at a time (the production conv / padding / bias; a one-layer
    stack has no activation), i.e. the same net with tanh replaced by the identity"""
    fwd = Mo.forward

    def forward_lin(P, x, spec, d, form="full"):
        h = x
        for i in range(len(spec)):
            h = fwd([P[i]], h, [spec[i]], d, form)
        return h
    return forward_lin


def wrap_net(net, Mo, features, activation=None, drop_channels=()):
    """per-net (instance) changes for N2lin / noDt: the jitted forward rebuilt with the linear stack and / or the
    named input channels zeroed (names resolved in ml3d.g7.features.N2_CHANNELS; extras by il_net's names)"""
    inner = net.__dict__.get("inner", net)               # nzm.ZeroMeanNet keeps the loaded net as .inner
    idx = []
    names = list(features.N2_CHANNELS)
    for nm in drop_channels or ():
        if nm not in names:
            raise Refused("drop_channels: %r is not a channel of ml3d.g7.features.N2_CHANNELS" % nm)
        idx.append(names.index(nm))
    if activation not in (None, "tanh", "identity"):
        raise Refused("net_activation %r" % activation)
    if activation in (None, "tanh") and not idx:
        return net
    fwd = linear_forward(Mo) if activation == "identity" else Mo.forward

    def _fn():
        if getattr(inner, "_p2_jit", None) is None:
            import jax
            import jax.numpy as jnp
            keep = None
            if idx:
                m = np.ones((int(inner.meta["cin"]),), dtype=np.float32)
                m[idx] = 0.0
                keep = jnp.asarray(m).reshape((-1,) + (1,) * int(inner.d))
            spec, d, form = inner.spec, inner.d, inner.form

            def f(p, x):
                if keep is not None:
                    x = x * keep
                return fwd(p, x[None], spec, d, form)[0]
            inner._p2_jit = jax.jit(f)
        return inner._p2_jit
    inner._fn = _fn
    inner.meta = dict(inner.meta, p2_activation=activation or "tanh", p2_drop_channels=list(drop_channels or ()))
    return net
