"""Broadcasting Taylor rules for lax.min_p / lax.max_p (JAX 0.11.2 jet).

FACT, read from the installed jet.py (lines 709-725) and confirmed at runtime by the wrapped-rule
probe find_prim.py (job 23591841):
  * the offending primitive is `min` (params {}), primals [(17,16,16) f64, () f64],
    series [[(17,16,16)], [()]]; the call site is JAX-Fluids
    HLLC.py:70 `wave_speed_K = jnp.minimum(wave_speed_simple_K, 0.0)` (Toro 10.72 wave-speed
    clipping in _compute_flux_star_K_single_phase) -- a face array against a Python scalar.
    lax.min accepts that mix (nary scalar broadcasting); lax.select does not: all cases must have
    identical shapes.  The shapes in JAX's message are printed as a deduplicated set, so
    "[(), (17,16,16)]" does not indicate the operand order.
  * jet's _lax_max_taylor_rule broadcasts BOTH its primals ("x, y = jnp.broadcast_arrays(*primal_in)")
    and its series terms; jet's _lax_min_taylor_rule broadcasts NEITHER.
  * the earlier override in e1_ad.py (_lax_min_taylor_rule_broadcast) broadcasts only the SERIES
    terms; its line `primal_out = lax.select(xgy, x, y)` still mixes a () case with a (17,16,16)
    case, so the identical TypeError persisted -- that patched rule is the one the probe caught.
Term set B (viscous/heat only) and ALDM never reach HLLC, which is why only A and C failed.

VERIFIED, job 23591841 (probe + first pass) and job 23592210 (re-run, identical numbers; the two
runs differ from this file only by this docstring): toy scalar-vs-array
function jet vs nested jvp, orders 1..4, rel 9e-17..1.3e-15; 16^3 weno A and weno C residual jet
orders 1..4 vs nested jvp, rel_l2 8e-15..3.2e-12, all finite (test_fix.py).

The max rule below is mathematically identical to jet's own (which is already correct); it is
registered only so both branches of the same helper are used.
"""
import jax.numpy as jnp
from jax import lax
from jax.experimental import jet as jet_mod


def _minmax_taylor_rule_broadcast(is_max, primal_in, series_in):
    """jet's max/min Taylor rule with full broadcasting of primals AND series terms.

    Semantics are jet's own: the winning branch's series is taken where the comparison is strict,
    and the two branches' series are averaged on ties (the _balanced_eq convention of JAX's jvp
    rule for min/max)."""
    x, y = jnp.broadcast_arrays(*primal_in)
    xgy = x > y if is_max else x < y   # x wins here
    xey = x == y                       # tie -> average the branches
    primal_out = lax.select(xgy, x, y)

    def select_and_avg_eq(x_i, y_i):
        out_i = lax.select(xgy, x_i, y_i)
        return lax.select(xey, (x_i + y_i) / 2, out_i)

    series_out = [select_and_avg_eq(*jnp.broadcast_arrays(*terms_in))
                  for terms_in in zip(*series_in)]
    return primal_out, series_out


def _lax_max_taylor_rule_broadcast(primal_in, series_in):
    return _minmax_taylor_rule_broadcast(True, primal_in, series_in)


def _lax_min_taylor_rule_broadcast2(primal_in, series_in):
    return _minmax_taylor_rule_broadcast(False, primal_in, series_in)


def install():
    """Register the fixed rules (overrides jet's own and e1_ad's partial min override)."""
    jet_mod.jet_rules[lax.min_p] = _lax_min_taylor_rule_broadcast2
    jet_mod.jet_rules[lax.max_p] = _lax_max_taylor_rule_broadcast


install()
