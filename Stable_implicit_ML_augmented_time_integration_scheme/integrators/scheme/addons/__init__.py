"""integrators.scheme.addons -- the add-on registry: every add-on is a SWITCH, OFF by default, and the scheme with every
switch off is bit-identical to the merged scheme (tests/test_addons.py).

Two kinds of add-on:
  kwarg   a constructor flag of scheme.rhem2.RHEM2 that already exists in the merged code (the production runner's
          ablations: nohess, nopred, embnd, gstop, newtonk, polewise, tcyc).  Status 'ablation': kept for one-change
          comparisons by E31 ruling 35 ("keep your four ablations") / the X4 build; not merged as default.
  class   a run's own add-on: a function base_class -> subclass that overrides scheme methods.  Registered from the
          run folder (<run>/code/addon_<name>.py calls register(...)) on top of the run's snapshot of this package.
          Status 'candidate' until Sanaa agrees to merge it (tools/promote_addon.md).

Use:
    from integrators.scheme import addons as A
    sch = A.build(prob, {"nohess": True})           # one switch on
    sch = A.build(prob)                              # the merged scheme, every switch off
    A.register("myidea", cls=lambda B: type("RHEM2_myidea", (B,), {...}), doc=..., source=..., status="candidate")
A switch value of False / None / 0 / missing means OFF.  build() refuses unknown names.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from integrators.scheme import rhem2 as R  # noqa: E402

REGISTRY = {}


def register(name, kwarg=None, cls=None, doc="", source="", status="candidate", off=False, default=None):
    """kwarg: the RHEM2 constructor argument the switch sets (value passed through); cls: base -> subclass.
    Exactly one of kwarg / cls.  off: the value that means OFF for a kwarg add-on (False, or None for tcyc).
    status 'merged' (only after Sanaa's agreement, tools/promote_addon.md) needs default = the ON value used when
    the caller does not name the switch; every other status has default None (OFF unless switched on)."""
    assert (kwarg is None) != (cls is None), ("add-on needs exactly one of kwarg / cls", name)
    assert name not in REGISTRY, ("add-on already registered", name)
    assert status in ("ablation", "candidate", "merged"), status
    assert (status == "merged") == (default is not None), ("only a merged add-on has a default", name, status)
    REGISTRY[name] = {"name": name, "kwarg": kwarg, "cls": cls, "doc": doc, "source": source, "status": status,
                      "off": off, "default": default}
    return REGISTRY[name]


def _is_on(v):
    return not (v is None or v is False or v == 0)


def effective(switches=None):
    """The caller's switches over the merged add-ons' defaults (a merged add-on is ON unless switched off)."""
    eff = {k: a["default"] for k, a in REGISTRY.items() if a["default"] is not None}
    eff.update(dict(switches or {}))
    return eff


def scheme_class(switches=None):
    """RHEM2, with every ON class add-on applied in registration order."""
    switches = effective(switches)
    unknown = sorted(k for k in switches if k not in REGISTRY)
    assert not unknown, ("unknown add-on(s)", unknown, sorted(REGISTRY))
    cls = R.RHEM2
    for name, a in REGISTRY.items():
        if a["cls"] is not None and _is_on(switches.get(name)):
            cls = a["cls"](cls)
            assert issubclass(cls, R.RHEM2), name
    return cls


def build(prob, switches=None, **extra):
    """The scheme on `prob` with the given switches; extra = plain RHEM2 keyword arguments (e.g. gmres_max for tests)."""
    switches = effective(switches)
    cls = scheme_class(switches)
    kw = dict(extra)
    for name, a in REGISTRY.items():
        if a["kwarg"] is not None and _is_on(switches.get(name)):
            assert a["kwarg"] not in kw, ("switch and keyword both set", name)
            kw[a["kwarg"]] = switches[name]
    return cls(prob, **kw)


def active(switches=None):
    """The ON switches (name -> value) and their status: the record a run writes next to its results."""
    switches = effective(switches)
    return {k: {"value": v, "status": REGISTRY[k]["status"], "source": REGISTRY[k]["source"]}
            for k, v in switches.items() if k in REGISTRY and _is_on(v)}


_X4 = "X4_hem_novelty/scheme/code/x4_rhem2_v3.py (= x4_rhem2_v2.py) constructor flag; x4_re31_v3.parse_opts option"
register("nohess", kwarg="nohess", status="ablation", source=_X4 + " 'nohess'; RHEM2 spec rev 21:10 section 8",
         doc="tangent without the Hessian term H(u)[v] f(u) (allowed option, not the default)")
register("nopred", kwarg="nopred", status="ablation", source=_X4 + " 'nopred'; ruling 35 ablations",
         doc="u^P = u_n (no Hermite predictor, hence L at u_n)")
register("embnd", kwarg="embnd", status="ablation", source=_X4 + " 'embnd'; spec section 5 'do not' (ablation only)",
         doc="bound-form estimate dt EW_om(0) |alpha| in the stop rule")
register("gstop", kwarg="gstop", status="ablation", source=_X4 + " 'gstop'; ruling 31 (kept as an ablation)",
         doc="stop when |G(u)| <= theta e_prev before a correction")
register("newtonk", kwarg="newtonk", status="ablation", source=_X4 + " 'newtonk'; round-1 verdict section 9 item 3",
         doc="Newton-GMRES at every correction (the round-1 loop)")
register("polewise", kwarg="polewise", status="ablation", source=_X4 + " 'polewise' (declared alternative)",
         doc="per-pole right sides instead of Horner + one action")
register("tcyc", kwarg="tcyc", status="ablation", off=None, source=_X4 + " 'tcyc<m>'; spec 3(1) fallback",
         doc="tangent shifted solves by a fixed number m of stationary multigrid cycles (value = m)")


def load_run_addons(code_dir):
    """Import every <code_dir>/addon_*.py (sorted by name); each file registers its add-on(s) with register(...).
    Returns the names they added.  The run's own add-ons sit on top of the run's snapshot of this package."""
    import glob
    import importlib.util
    before = set(REGISTRY)
    for p in sorted(glob.glob(os.path.join(code_dir, "addon_*.py"))):
        nm = "run_addon_" + os.path.splitext(os.path.basename(p))[0]
        spec = importlib.util.spec_from_file_location(nm, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[nm] = mod
        spec.loader.exec_module(mod)
    return sorted(set(REGISTRY) - before)
