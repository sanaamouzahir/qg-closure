"""E1: nested-jvp Frechet contractions, the N^(m) ladder, and the Taylor-mode (jet) route.

Also registers a Taylor rule for lax.scatter_mul_p, the single primitive of the JAX-Fluids residual
that jet (JAX 0.11.2) lacks (audit job 23588361: missing_jet_rules == ['scatter-mul'] in all six
configurations; it comes from the halo fill's `.at[slices].mul(1 - mask)`).  JAX-Fluids is untouched.
"""
from functools import partial
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import jet as jet_mod


def _scatter_mul_taylor_rule(primals_in, series_in, **params):
    """Taylor coefficients of out(t) = scatter_mul(a(t), idx, w(t)) = a * (1_untouched + scatter(w)).
    jet's internal series are plain Taylor coefficients (no binomials; cf. its _bilinear_taylor_rule
    and _scatter_add_rule).  Not bilinear because untouched cells pass a through, hence
        out_k = scatter_mul(a_k, idx, w_0) + sum_{j<k} a_j * scatter_add(0, idx, w_{k-j}),
    which at k=1 is exactly JAX's own defjvp for scatter_mul_p (slicing.py: lhs bind(g,i,y),
    rhs x * scatter_add(zeros, i, g)).  Self-tested against nested jvp in scatter_mul_rule_selftest()."""
    a0, idx, w0 = primals_in
    a_terms, _, w_terms = series_in
    bind = partial(lax.scatter_mul_p.bind, **params)
    sa = partial(lax.scatter_add, dimension_numbers=params["dimension_numbers"],
                 indices_are_sorted=params["indices_are_sorted"],
                 unique_indices=params["unique_indices"], mode=params["mode"])
    a = [a0] + list(a_terms)
    w = [w0] + list(w_terms)
    primal_out = bind(a0, idx, w0)
    series_out = []
    for k in range(1, len(a)):
        term = bind(a[k], idx, w0)
        for j in range(k):
            term = term + a[j] * sa(jnp.zeros_like(a0), idx, w[k - j])
        series_out.append(term)
    return primal_out, series_out


jet_mod.jet_rules[lax.scatter_mul_p] = _scatter_mul_taylor_rule


def _lax_min_taylor_rule_broadcast(primal_in, series_in):
    """Copy of jet's _lax_min_taylor_rule with BOTH jnp.broadcast_arrays that its
    _lax_max_taylor_rule has and the min rule lacks (JAX 0.11.2 jet.py l.711-725): one on the
    PRIMALS (line 1 of the max rule) and one on each pair of series terms.  lax.min_p accepts a
    rank-0 operand against an array (HLLC Einfeldt signal speeds: jnp.minimum(scalar, array)),
    and every lax.select in the rule then needs both cases at the broadcast shape, else
    'select cases must have the same shapes, got [(), (n+1,n,n)]'.
    Evidence: audit job 23589073 (16^3, both selects unfixed) and rehearsal job 23591305_1
    (32^3, series-only fix -- the traceback still pointed at `primal_out = lax.select(xgy, x, y)`
    in THIS function, which is why the primal broadcast was added)."""
    x, y = jnp.broadcast_arrays(*primal_in)
    xgy = x < y
    xey = x == y
    primal_out = lax.select(xgy, x, y)

    def select_min_and_avg_eq(x_i, y_i):
        min_i = lax.select(xgy, x_i, y_i)
        min_i = lax.select(xey, (x_i + y_i) / 2, min_i)
        return min_i

    series_out = [select_min_and_avg_eq(*jnp.broadcast_arrays(*terms_in)) for terms_in in zip(*series_in)]
    return primal_out, series_out


jet_mod.jet_rules[lax.min_p] = _lax_min_taylor_rule_broadcast


def make_ad(f):
    d1 = lambda u, v: jax.jvp(f, (u,), (v,))[1]
    d2 = lambda u, v, w: jax.jvp(lambda x: d1(x, v), (u,), (w,))[1]
    d3 = lambda u, v, w, x: jax.jvp(lambda y: d2(y, v, w), (u,), (x,))[1]
    d4 = lambda u, v, w, x, y: jax.jvp(lambda z: d3(z, v, w, x), (u,), (y,))[1]

    def N2(u, u1, u2):
        return d1(u, u2) + d2(u, u1, u1)

    def N3(u, u1, u2, u3):
        return d1(u, u3) + 3 * d2(u, u1, u2) + d3(u, u1, u1, u1)

    def N4(u, u1, u2, u3, u4):
        return (d1(u, u4) + 4 * d2(u, u1, u3) + 3 * d2(u, u2, u2)
                + 6 * d3(u, u1, u1, u2) + d4(u, u1, u1, u1, u1))

    def ladder(u):
        u1 = f(u)
        n1 = d1(u, u1); u2 = n1
        n2 = N2(u, u1, u2); u3 = n2
        n3 = N3(u, u1, u2, u3); u4 = n3
        n4 = N4(u, u1, u2, u3, u4)
        return u1, n1, n2, n3, n4

    def jet_k(u, series):
        """One Taylor-mode call of order len(series); series = (u1, ..., uk).
        With jet's default factorial_scaled=True the k-th output term is d^k/dt^k f(u(t))."""
        _, out = jet_mod.jet(f, (u,), (tuple(series),))
        return tuple(out)

    def jet_ladder(u):
        """Recursive jet route: order k needs u^(k) = N^(k-1) from the order-(k-1) call."""
        u1 = f(u)
        (n1,) = jet_k(u, (u1,))
        (_, n2) = jet_k(u, (u1, n1))
        (_, _, n3) = jet_k(u, (u1, n1, n2))
        (_, _, _, n4) = jet_k(u, (u1, n1, n2, n3))
        return u1, n1, n2, n3, n4

    return dict(d1=d1, d2=d2, d3=d3, d4=d4, N2=N2, N3=N3, N4=N4,
                ladder=ladder, jet_k=jet_k, jet_ladder=jet_ladder)


def scatter_mul_rule_selftest():
    """jet along the straight path x0 + t v (only u1 = v) vs nested jvp d^k g[v,..,v], k = 1..4,
    on g(x) = (x**2).at[1:4].mul(jnp.sin(x[0]) * x[1:4]) (operand AND updates depend on x)."""
    def g(x):
        return (x ** 2).at[1:4].mul(jnp.sin(x[0]) * x[1:4])
    x0 = jnp.array([0.3, -1.2, 0.7, 2.0, -0.5, 1.1], dtype=jnp.float64)
    v = jnp.array([1.0, 0.5, -0.3, 0.2, 0.9, -0.7], dtype=jnp.float64)
    ad = make_ad(g)
    nested = [ad["d1"](x0, v), ad["d2"](x0, v, v), ad["d3"](x0, v, v, v), ad["d4"](x0, v, v, v, v)]
    z = jnp.zeros_like(v)
    _, jt = jet_mod.jet(g, (x0,), ((v, z, z, z),))
    return [float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b)) for a, b in zip(jt, nested)]
