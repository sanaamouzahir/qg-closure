"""p2d.factory -- scheme instances for the shadow attempts (P2-P5, P8, P12), the Newton solves (P4) and the half
steps, built from the PRODUCTION classes and options:

    options = the live reference scheme's RESOLVED options (sch.o; the precedent: il_gen.make_shadow_of builds its
              net-free shadow as rhem3.RHEM3(sch.prob_raw, fields=sch.fields, **dict(sch.o, ...)))
              + the variant's production arm options (nof_core.diag_arm_opts(arm, preset, stop_reads); substep_net 'on'
              for a net arm = nof's ARMS rule)
              + the variant's config overrides
    class   = variants.<v>.scheme_class
    net     = the production loaders (nzm.load_net for a stamped zero-mean dir -> ZeroMeanNet + nzm.install on the
              scheme; else ml3d.g7.models.load_net; il_net.activate() first for a cin-26 net), weights sha256 checked
              against the config pin
    il_inputs_fn = il_net.extra_fields(il_net.extra_raw(k, member, dt, h), manifest extra_inputs, shape) (the same
              functions il_gen._extra_inputs calls; built per scheme, not through il_gen's process-global state)
Before a variant is used its resolved options are compared with a production run's recorded scheme_options
(variants.<v>.expect_scheme_options_json, e.g. the wp16 HERMES row.json): any difference refuses the variant."""
import hashlib
import json
import os

from . import variants as VA
from .config import Refused


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge_opts(R3, o, overrides):
    """o (resolved options) + overrides, the PRODUCTION precedence respected: under a named preset its switches win
    over plain options (rhem3 OPTIONS['preset']), so an override of a preset switch goes into preset_override (the
    preset's own override channel, keys checked by rhem3.preset_switches); any other key is set directly"""
    o = dict(o)
    sw = R3.PRESETS.get(o.get("preset")) if o.get("preset") else None
    for k, v in (overrides or {}).items():
        if k == "preset_override":
            po = dict(o.get("preset_override") or {})
            po.update(v or {})
            o["preset_override"] = po or None
        elif sw is not None and k in sw:
            po = dict(o.get("preset_override") or {})
            po[k] = v
            o["preset_override"] = po
        else:
            o[k] = v
    return o


class SchemeFactory:
    def __init__(self, cfg, mods, log):
        self.cfg, self.m, self.log = cfg, mods, log
        self.nets = {}
        self.models = {}

    # ---------------------------------------------------------------- nets
    def load_net(self, name):
        if name in self.nets:
            return self.nets[name]
        n = self.cfg.net(name)
        d = n["dir"]
        got = _sha(os.path.join(d, "weights.pkl"))
        if got != str(n["weights_sha256"]).lower():
            raise Refused("net %s: weights sha256 %s != config pin %s" % (name, got, n["weights_sha256"]))
        nzm, il_net, Mo = self.m["nzm"], self.m["il_net"], self.m["models"]
        with open(os.path.join(d, "manifest.json")) as fh:
            man = json.load(fh)
        if int(man.get("cin", 23)) == int(il_net.CIN0) + int(il_net.NEXTRA):
            il_net.activate()
        net = nzm.load_net(d, zero_mean=True) if nzm.is_stamped(d) else Mo.load_net(d)
        self.nets[name] = net
        self.log("net %s loaded from %s (sha %s, zero-mean %s, cin %s)" % (name, d, got[:16], nzm.is_stamped(d),
                                                                            man.get("cin")))
        return net

    def _extra_fn(self, net):
        spec = (getattr(net, "meta", None) or {}).get("extra_inputs")
        if spec is None:
            return None
        il_net = self.m["il_net"]

        def fn(k, member, dt, h, shape, xp, dtype):
            return il_net.extra_fields(il_net.extra_raw(k, member, dt, h), spec, shape, xp=xp, dtype=dtype)
        fn.__name__ = "p2d_extra_inputs(il_net.extra_fields)"
        return fn

    # ---------------------------------------------------------------- options
    def opts_for(self, live, spec, mode="standard"):
        K, R3 = self.m["nof_core"], self.m["rhem3"]
        o = {k: v for k, v in live.o.items()}
        arm = spec.get("arm")
        if arm:
            if arm not in K.DIAG_ARMS and spec.get("arm_module"):
                import importlib                         # the entry that registers the arm (e.g. il_gen_nocap: IL2
                importlib.import_module(spec["arm_module"])   # no-cap); importing it installs no hook
            if arm not in K.DIAG_ARMS:
                raise Refused("variant %s: production arm %s is not registered (import its entry module first)" % (
                    spec["name"], arm))
            o = merge_opts(R3, o, K.diag_arm_opts(arm, self.cfg.get("solver.preset"), self.cfg.get("solver.stop_reads")))
            o["substep_net"] = "on" if K.DIAG_ARMS[arm]["net"] else "off"
        o = merge_opts(R3, o, spec.get("opts") or {})
        o.pop("il_inputs_fn", None)
        if mode == "floor_only":
            o = merge_opts(R3, o, {"newton_tol": float(self.cfg.get_float("protocols.P5.eps_min"))})
        return o

    def _build(self, live, spec, mode="standard"):
        from . import wiring
        cls = wiring.import_obj(spec["scheme_class"])
        o = self.opts_for(live, spec, mode)
        kw = dict(fields=live.fields)
        net = None
        if spec.get("net"):
            net = self.load_net(spec["net"])
            pk = (spec.get("provider") or {}).get("kind", "net")
            if pk == "knn":
                net = self.knn_net(spec, net)
            if spec.get("net_activation") or spec.get("drop_channels"):
                net = VA.wrap_net(net, self.m["models"], self.m["features"], spec.get("net_activation"),
                                  spec.get("drop_channels"))
            kw["pass_net"] = net
            fn = self._extra_fn(net)
            if fn is not None:
                o["il_inputs_fn"] = fn
        if spec.get("pred_net"):                         # P12: the learned initial guess (rhem3 pred 'nn1')
            kw["pred_net"] = self.load_net(spec["pred_net"])
        sch = cls(live.prob_raw, **kw, **o)
        nzm = self.m["nzm"]
        if net is not None and isinstance(net, nzm.ZeroMeanNet) and not getattr(sch, "nzm_installed", False):
            nzm.install(sch)
        if mode == "standard":
            self.check_options(sch, spec)
        return sch

    def check_options(self, sch, spec):
        p = spec.get("expect_scheme_options_json")
        if not p:
            return
        with open(p) as fh:
            row = json.load(fh)
        exp = row.get("scheme_options") or {}
        live = {k: ("callable" if callable(v) else v) for k, v in sch.o.items()}
        diff = {k: (live.get(k), exp.get(k)) for k in sorted(set(exp) | set(live))
                if k not in tuple(spec.get("expect_ignore") or ()) and live.get(k) != exp.get(k)}
        if diff:
            raise Refused("variant %s: resolved scheme options differ from the production run %s: %s" % (
                spec["name"], p, diff))
        self.log("variant %s: scheme options == production %s (%d keys)" % (spec["name"], p, len(exp)))

    # ---------------------------------------------------------------- provider
    def provider(self, spec):
        pv = dict(spec.get("provider") or {"kind": "net"})
        k = pv["kind"]
        R3 = self.m["rhem3"]
        if k == "aitken":
            return VA.Aitken(pv, R3)
        if k == "anderson":
            return VA.Anderson(pv, R3)
        if k == "schedule":
            return VA.Schedule(pv, R3)
        if k == "omega_ml":
            from . import learners
            model = learners.load_model(pv["model_path"], pv["model_sha256"])
            return VA.OmegaML(pv, R3, model, learners.global_constants(self.m))
        return VA.Provider(pv, R3) if k in ("net", "knn") else None

    def knn_net(self, spec, base_net):
        from . import learners
        pv = spec["provider"]
        return learners.KNNNet.load(pv["model_path"], pv["model_sha256"], base_net, pv["price_key"],
                                    projection=bool(pv.get("projection")), nzm=self.m["nzm"])

    # ---------------------------------------------------------------- the three kinds of extra schemes
    def shadow_scheme(self, live, var, rule, mode):
        spec = VA.resolve(self.cfg, var)
        sch = self._build(live, spec, mode)
        return VA.install(sch, self.m["rhem3"], spec, self.provider(spec), VA.Ctx(), rule)

    def install_live(self, sch, var):
        """a P9 variant's FULL trajectory (P10): the provider installed on the live scheme of the production run"""
        spec = VA.resolve(self.cfg, var)
        if spec.get("net_activation") or spec.get("drop_channels"):
            VA.wrap_net(sch.pass_net, self.m["models"], self.m["features"], spec.get("net_activation"),
                        spec.get("drop_channels"))
        pk = (spec.get("provider") or {}).get("kind", "net")
        if pk == "knn":
            sch.pass_net = self.knn_net(spec, sch.pass_net)
        rule = (spec.get("rules") or ["R-std"])[0]
        return VA.install(sch, self.m["rhem3"], spec, self.provider(spec), VA.Ctx(), rule)

    def newton_scheme(self, live):
        if "newton" not in self.models:
            R3 = self.m["rhem3"]
            o = merge_opts(R3, dict(live.o, substep_net="off"), self.cfg.get("protocols.P4.scheme_overrides", {}) or {})
            o.pop("il_inputs_fn", None)
            self.models["newton"] = R3.RHEM3(live.prob_raw, fields=live.fields, **o)
        return self.models["newton"]

    def halves_scheme(self, live):
        if "halves" not in self.models:
            R3 = self.m["rhem3"]
            o = merge_opts(R3, dict(live.o, substep_net="off"), self.cfg.get("protocols.P4.halves_opts"))
            o.pop("il_inputs_fn", None)
            self.models["halves"] = R3.RHEM3(live.prob_raw, fields=live.fields, **o)
        return self.models["halves"]
