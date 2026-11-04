"""integrators.rhs.pair_solve -- the FUSED real + complex shifted solve of one E^-1 action (beat_ark3_night, lever 3,
R2 item "FU", 4 Nov 2026).  OUTSIDE the verbatim classes of rhs/jaxfluids_heat.py (as solve_x0 / solve_tx): it attaches
L3D.solve_pair and is reached only when the rhem3 option einv_pair is 'on'.

One E^-1 action needs (I - g1 dt L) w1 = v (real g1) and (I - g2 dt L) w2 = v (complex g2).  Today they are two
sequential right-preconditioned GMRES solves.  Here both run in LOCKSTEP as one batched system: the two energy-row right
sides are stacked (complex128, the real system's imaginary part is exactly 0), the operator B and the multigrid
preconditioner M are applied to the stack in one call (jax.vmap over the shift coefficients and Jacobi diagonals, the
linearisation parameters passed un-batched; no fallback mode), the inner products of both
Arnoldi processes are fetched in one host transfer, each system keeps its own Hessenberg and least-squares problem, and
a system that has converged is frozen (its columns stop growing; its vectors are still carried in the stack).  Same
operator, preconditioner, stopping test (TRUE relative residual <= tol, Arnoldi estimate <= 0.5 tol) and iteration cap
as _gmres_right_x0; warm guesses x0 per system as solve_x0 (kept only when |r0| < |b|).
Iteration count of the pair = the number of lockstep iterations (the larger of the two systems' counts): priced by the
ledger key gmres_it_pair at the MEASURED pair / complex iteration price ratio of the job's timing probe (bn_probe.py)."""
import time

import numpy as np

_VM = {}


def _batched(self, cs, dt, dSs):
    """(B2, M2, 'vmap'): the operator and the preconditioner on a stack of 2 energy-row vectors, shift coefficients cs
    (2, 2) complex, Jacobi diagonals dSs (2, ...) complex.  The linearisation point's parameters (er.params,
    erp.params: they change with every L3D) are passed as UN-BATCHED ARGUMENTS of the cached jitted vmaps (in_axes None),
    never closed over (review 4 Nov: a closure would bake the first L's parameters into the cached jit).  Only kern /
    x3k (module- / grid-cached, parameter-free) and dt key the cache.  No fallback mode: a failure raises (the probe
    gate requires this path)."""
    jax = self.p.jax
    er, kern, erp, x3k = self.er, self.kern, self.erp, self.x3k
    key = (id(kern), id(x3k), float(dt))
    if key not in _VM:
        dtf = float(dt)
        _VM[key] = (jax.jit(jax.vmap(lambda P, c, w: kern.B(P, c, dtf, w), in_axes=(None, 0, 0))),
                    jax.jit(jax.vmap(lambda P, c, d, r: x3k["mg_apply"](P, c, dtf, d, r), in_axes=(None, 0, 0, 0))))
    vb, vm = _VM[key]
    Pb, Pm = er.params, erp.params
    B2 = lambda W: vb(Pb, cs, W)                                                # noqa: E731
    M2 = lambda R: erp.D * vm(Pm, cs, dSs, R)                                   # noqa: E731
    return B2, M2, "vmap"


def gmres_pair(jnp, A, M, b, tol, maxit, x0=None):
    """lockstep right-preconditioned GMRES for a stack of 2 systems b (2, ...); A, M act on stacks.  Returns
    (x (2, ...), its (lockstep iterations), its_each [2], rel_true [2], nA, info)"""
    ax = tuple(range(1, b.ndim))

    def dots(U, W):                                      # one host transfer for both systems
        return np.asarray(jnp.sum(jnp.conj(U) * W, axis=ax))

    def norms(W):
        return np.sqrt(np.maximum(np.real(dots(W, W)), 0.0))
    bn = norms(b)
    info = {"used": [False, False], "r0_rel": [None, None], "nA_r0": 0}
    live0 = bn > 0.0
    x = jnp.zeros_like(b)
    nA = 0
    r_first = None
    if x0 is not None:
        r0 = b - A(x0)
        nA += 1
        info["nA_r0"] = 1
        r0n = norms(r0)
        keep = [bool(r0n[i] < bn[i]) for i in range(2)]
        info["used"] = keep
        info["r0_rel"] = [float(r0n[i] / bn[i]) if bn[i] > 0 else None for i in range(2)]
        msk = jnp.asarray(np.array(keep, dtype=float).reshape((2,) + (1,) * (b.ndim - 1)))
        x = msk * x0
        r_first = msk * r0 + (1.0 - msk) * b
    its, its_each = 0, [0, 0]
    rel = np.where(bn > 0, 1.0, 0.0)
    while its < maxit:
        if r_first is not None:
            r, r_first = r_first, None
        else:
            r = b - A(x) if its else b
            nA += 1 if its else 0
        rn = norms(r)
        rel = np.where(bn > 0, rn / np.where(bn > 0, bn, 1.0), 0.0)
        act = [bool(live0[i] and rel[i] > tol) for i in range(2)]
        if not any(act):
            break
        scl = jnp.asarray(np.where(rn > 0, 1.0 / np.where(rn > 0, rn, 1.0), 0.0).reshape((2,) + (1,) * (b.ndim - 1)))
        V, Z = [r * scl], []
        m = maxit - its
        H = np.zeros((2, m + 1, m), dtype=complex)
        g = np.zeros((2, m + 1), dtype=complex)
        g[:, 0] = rn
        y = [None, None]
        done = [not a for a in act]
        kk = [0, 0]                                       # columns per system in this cycle
        for k in range(m):
            z = M(V[k])
            Z.append(z)
            wv = A(z)
            nA += 1
            for _ in range(2):
                for i in range(k + 1):
                    hik = dots(V[i], wv)
                    for s in range(2):
                        if not done[s]:
                            H[s, i, k] += hik[s]
                    wv = wv - jnp.asarray(hik.reshape((2,) + (1,) * (b.ndim - 1))) * V[i]
            hn = norms(wv)
            its += 1
            for s in range(2):
                if done[s]:
                    continue
                H[s, k + 1, k] = hn[s]
                kk[s] = k + 1
                its_each[s] += 1
                ys = np.linalg.lstsq(H[s, :k + 2, :k + 1], g[s, :k + 2], rcond=None)[0]
                y[s] = ys
                est = float(np.linalg.norm(g[s, :k + 2] - H[s, :k + 2, :k + 1] @ ys)) / bn[s]
                if est <= 0.5 * tol or hn[s] == 0.0:
                    done[s] = True
            if all(done):
                break
            V.append(wv * jnp.asarray(np.where(hn > 0, 1.0 / np.where(hn > 0, hn, 1.0), 0.0).reshape(
                (2,) + (1,) * (b.ndim - 1))))
        dx = []
        for s in range(2):
            if y[s] is None or kk[s] == 0:
                dx.append(jnp.zeros_like(b[s]))
                continue
            acc = Z[0][s] * complex(y[s][0])
            for j in range(1, kk[s]):
                acc = acc + complex(y[s][j]) * Z[j][s]
            dx.append(acc)
        x = x + jnp.stack(dx)
    r = b - A(x)
    nA += 1
    rn = norms(r)
    rel = [float(rn[i] / bn[i]) if bn[i] > 0 else 0.0 for i in range(2)]
    return x, its, its_each, rel, nA, info


def _l3d_solve_pair(self, g1, g2, v, dt, tol, x0r=None, x0c=None):
    """(w1 real, w2 complex, record): the two shifted solves of one action, fused.  v real (the action's right side);
    g1 real, g2 complex; tol the TRUE relative residual of both; x0r / x0c the warm guesses of the energy-row unknowns
    (or None).  Appends ONE record to prob.solves with g 'pair'."""
    jnp, jax = self.p.jnp, self.p.jax
    t1 = time.perf_counter()
    er, kern = self.er, self.kern
    if jnp.iscomplexobj(v):
        raise TypeError("solve_pair: the action's right side must be real (rhem3 einv)")
    c1, d1 = self._setup(g1, dt)
    c2, d2 = self._setup(g2, dt)
    cs = jnp.stack([c1.astype(jnp.complex128), c2.astype(jnp.complex128)])
    dSs = jnp.stack([jnp.asarray(d1).astype(jnp.complex128), jnp.asarray(d2).astype(jnp.complex128)])
    c0 = er.coupling(v).astype(jnp.complex128)
    v4 = v[4].astype(jnp.complex128)
    rhs = jnp.stack([v4 - kern.q(er.params, cs[0], float(dt), c0), v4 - kern.q(er.params, cs[1], float(dt), c0)])
    from integrators.rhs import jaxfluids_heat as JH
    x0 = None
    if x0r is not None or x0c is not None:
        z = jnp.zeros_like(rhs[0])
        x0 = jnp.stack([z if x0r is None else jnp.asarray(x0r).astype(jnp.complex128),
                        z if x0c is None else jnp.asarray(x0c).astype(jnp.complex128)])
    B2, M2, mode = _batched(self, cs, dt, dSs)
    W, its, its_each, rel, nB, info = gmres_pair(jnp, B2, M2, rhs, float(tol), JH.SOLVE_MAXIT, x0)
    y1 = v.at[4].set(jnp.real(W[0]))                    # the real system: its imaginary part is 0 (real data, real c)
    y2 = v.astype(jnp.complex128).at[4].set(W[1])
    jax.block_until_ready(y2)
    rec = {"g": "pair", "vcycles": int(its), "vcycles_each": [int(x) for x in its_each], "rel_true": max(rel), "rel_true_each": list(rel), "nB": nB,
           "fixed": False, "wall_s": time.perf_counter() - t1, "tol": float(tol), "mode": mode,
           "imag_of_real_system": float(jnp.max(jnp.abs(jnp.imag(W[0])))),
           "warm": x0 is not None, "warm_used": list(info["used"]), "nA_r0": int(info["nA_r0"])}
    self.p.n_heat_jvp_in_solves += nB * 3 + 1
    self.p.solves.append(rec)
    return y1, y2, rec


def install():
    """attach L3D.solve_pair (idempotent); the iteration cap is jaxfluids_heat.SOLVE_MAXIT (the same as every solve)"""
    from integrators.rhs import jaxfluids_heat as JH
    if getattr(JH.L3D, "solve_pair", None) is not _l3d_solve_pair:
        JH.L3D.solve_pair = _l3d_solve_pair
    return JH
