"""g10_refshim.py -- the reference-spec shim of the 30 Oct ruling (Sanaa, option A; ml/nn3_1d_online_vs_plain/online_core.py
RefSpecShim), ported to this job (5 Nov 2026).

Why: job 1906225 stopped in the refs stage. The four bistable r = 5 references (M 256 ... 2048) copied from the bundle cache
(D/data/benchmark/references, built 20-22 Oct) were refused by refcache.install: "does not match the equation in ['spec']".
Same cause as job 1904703 (30 Oct): commit 62fea34c (26 Oct) added the constructor arguments ic / fw to BistableBurgers1D with
defaults that leave u0, f and the label unchanged, but protocols.equation_spec writes every constructor argument, so the
expected spec gained 'ic=perturbation,fw=0.25' while the caches carry the old spec. These are the references the stored
full-T comparator rows (job 1904010 era) were computed against (the rows stage checks their ref_hash), so they are reused,
not rebuilt.

What: THIS JOB ONLY, in-process (parent and pool workers): refcache.install compares the cached meta against an expected meta
whose spec has exactly the two items 'ic=<default>' and 'fw=<default>' removed, ONLY for F4 (BistableBurgers1D) with ic and fw
at their constructor defaults (read from the pinned signature, never hardcoded). A cache with the CURRENT spec goes through the
unchanged production check. Every other compared field (u0 sha256, n, T, rtol, atol, scipy, numpy) is still compared. Every use
is logged (one jsonl per process under <work>/ref_spec_shim/). Shared refcache.py / burgers.py / protocols.py are untouched and
sha-pinned (preflight)."""
import os, json, math, time, hashlib

REF_SHIM_RULE = 'refspec_shim_F4_default_ic_fw_20261030'
PINNED_SHA = {   # the 721cff9d blobs the shim depends on (identical to the nn3 job's pins of 30 Oct); preflight refuses any other bytes
    os.path.join('equations', 'burgers.py'): 'adccd8d5b48d89a6b5714b96455c1a5fa70e497f06aa5a83b13f638c9b056e56',
    os.path.join('benchmark', 'refcache.py'): '70e6fb3ae185b759c0b0d028eb760e723ab43205f308c31e8be551e35c8a7238',
    os.path.join('benchmark', 'protocols.py'): '40d41b27fcaa8e3eee75f42f0682a54df57cd9817c5e87b925c8782c8f5f5541',
}
LOG_ENV = 'G10_REFSHIM_LOG'
SPEC_ERR = "does not match the equation in ['spec']"


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def pinned_problems(pkg_root):
    """[problem] when a file the shim depends on is not the pinned bytes (pkg_root = the HighOrderIntegration package folder)"""
    bad = []
    for rel, want in PINNED_SHA.items():
        p = os.path.join(pkg_root, rel)
        if not os.path.isfile(p): bad.append(f'missing {p}'); continue
        got = _sha(p)
        if got != want: bad.append(f'{p}: sha256 {got} != pinned {want} (the reference-spec shim is validated for the pinned bytes only)')
    return bad


def bistable_defaults():
    """(ic default, fw default) of the pinned BistableBurgers1D constructor (inspect.signature: never hardcoded)"""
    import inspect
    from HighOrderIntegration.equations.burgers import BistableBurgers1D
    p = inspect.signature(BistableBurgers1D.__init__).parameters
    if 'ic' not in p or 'fw' not in p: raise RuntimeError('BistableBurgers1D has no ic / fw arguments: the shim does not apply to this package')
    return p['ic'].default, float(p['fw'].default)


def old_style_spec(eq):
    """the pre-62fea34c spec of eq, or None when the shim does not apply: F4 with ic and fw at their defaults, the current spec
    holding exactly one 'ic=<default>' and one 'fw=<default>' item; returns the current spec with exactly those two items removed"""
    from HighOrderIntegration.equations.burgers import BistableBurgers1D
    from HighOrderIntegration.benchmark.protocols import equation_spec
    if not isinstance(eq, BistableBurgers1D): return None
    ic0, fw0 = bistable_defaults()
    if getattr(eq, 'ic', None) != ic0 or float(getattr(eq, 'fw', math.nan)) != fw0: return None
    spec = equation_spec(eq); head, _, body = spec.partition(':'); items = body.split(',')
    drop = [f'ic={eq.ic}', f'fw={eq.fw}']
    if any(items.count(d) != 1 for d in drop): return None
    return head + ':' + ','.join(x for x in items if x not in drop)


def log_path(base, pid=None):
    """one file per process (no interleaved appends from pool workers on NFS): <base stem>_<pid>.jsonl"""
    stem = base[:-6] if base.endswith('.jsonl') else base
    return f'{stem}_{os.getpid() if pid is None else pid}.jsonl'


def _log(rec):
    p = os.environ.get(LOG_ENV)
    if not p: return
    p = log_path(p); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'a') as fh: fh.write(json.dumps(rec) + '\n')


class RefSpecShim:
    _orig = None
    uses = []        # this process: dict(rule, path, spec_expected, spec_compared, pid, utc)

    @classmethod
    def installed(cls):
        from HighOrderIntegration.benchmark import refcache as RC
        return cls._orig is not None and getattr(RC.install, '__name__', '') == 'install_refspec_shim'

    @classmethod
    def install(cls):
        from HighOrderIntegration.benchmark import refcache as RC
        from HighOrderIntegration.benchmark.protocols import equation_spec
        if cls._orig is not None: return cls
        bistable_defaults()                                            # refuses a package without the ic / fw arguments
        orig = RC.install
        if getattr(orig, '__name__', '') != 'install': raise RuntimeError('refcache.install is not the original (already patched?)')

        def install(eq):
            old = old_style_spec(eq)
            if old is None: return orig(eq)
            try: return orig(eq)                                       # a cache with the CURRENT spec: production's own check
            except RuntimeError as e:
                if SPEC_ERR not in str(e): raise                       # any other refused field: refused as production
            meta0 = RC._meta

            def _meta(e, _m=meta0):
                m = _m(e)
                if e is eq: m = dict(m, spec=old)                      # ONLY the spec; every other field compared as is
                return m
            RC._meta = _meta
            try: r = orig(eq)
            except RuntimeError as e:
                raise RuntimeError(f'{e} [reference-spec shim {REF_SHIM_RULE} active: compared spec {old!r}]') from e
            finally: RC._meta = meta0
            if r is not None:
                rec = dict(rule=REF_SHIM_RULE, path=RC.cache_path(eq), spec_expected=equation_spec(eq), spec_compared=old,
                           pid=os.getpid(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                cls.uses.append(rec); _log(rec)
            return r
        install.__name__ = 'install_refspec_shim'
        cls._orig = orig; RC.install = install
        return cls

    @classmethod
    def uninstall(cls):
        if cls._orig is None: return
        from HighOrderIntegration.benchmark import refcache as RC
        RC.install = cls._orig; cls._orig = None
