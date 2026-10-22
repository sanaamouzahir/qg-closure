"""ml3d/ctxguard.py -- the machine guard against cross-context reuse of the production adapter's compiled solve kernels.

The problem (found 2026-10-22 by the 16^3 consistency check): integrators/rhs/jaxfluids_heat.L3D caches
  _K['x4r_' + mode] = e6_core.Kernels(er)       keyed by MODE only; Kernels captures K = er._K, which for exact_5field
                                                closes over ops.RG.f of the context that built it
and experiments/X3_numerics_lane/.../x3_heatpc.jax_kernels caches the multigrid kernels in _JK keyed by dx only.  A second case
context built in the same process then has its shifted solves (I - g dt L)^-1 computed with the FIRST context's heat
operator while L.apply uses its own: the scheme is inconsistent (TGV16k025 after TGV16: base passes 1 instead of 2, the
predictor arm 3.3e-2 from base instead of 3.6e-8).  The adapter is under an identity contract and is NOT edited; instead:

  fresh_context_caches(ops)    call right after a case context is built: when it is not the context these caches were
                               last filled for, both caches are emptied (a recompile, numerics unchanged)
  assert_caches_current(ops)   call after a run: every Kernels entry of _K was created for THIS context (entries made after a
                               clear are tagged with the owning ops at the first check); raises AssertionError otherwise
env ML3D_CTX_GUARD=off disables the clearing (the test uses it to show the failure without the guard)."""
import os
import sys

_STATE = {'owner': None, 'clears': 0}


def _caches():
    out = []
    jh = sys.modules.get('integrators.rhs.jaxfluids_heat')
    if jh is not None and isinstance(getattr(jh, '_K', None), dict):
        out.append(('jaxfluids_heat._K', jh._K))
    x3 = sys.modules.get('x3_heatpc')
    if x3 is not None and isinstance(getattr(x3, '_JK', None), dict):
        out.append(('x3_heatpc._JK', x3._JK))
    return out


def enabled():
    return os.environ.get('ML3D_CTX_GUARD', 'on').lower() != 'off'


def fresh_context_caches(ops):
    """empty the adapter's kernel caches when `ops` is a different context from the one they were filled for"""
    if _STATE['owner'] is not None and _STATE['owner'] != id(ops) and enabled():
        for _, c in _caches():
            c.clear()
        _STATE['clears'] += 1
    _STATE['owner'] = id(ops)
    return _STATE['clears']


def assert_caches_current(ops):
    """every cached Kernels entry belongs to `ops` (tagged at its first check after the context switch)"""
    if not enabled():
        return
    for name, c in _caches():
        if name != 'jaxfluids_heat._K':
            continue
        for k, v in c.items():
            tag = getattr(v, '_ml3d_owner', None)
            if tag is None:
                try:
                    v._ml3d_owner = _STATE['owner']
                    tag = _STATE['owner']
                except AttributeError:
                    continue
            assert tag == id(ops), ('compiled solve kernels %r belong to another case context (ops id %s, current %s)'
                                    % (k, tag, id(ops)))


def clears():
    return _STATE['clears']
