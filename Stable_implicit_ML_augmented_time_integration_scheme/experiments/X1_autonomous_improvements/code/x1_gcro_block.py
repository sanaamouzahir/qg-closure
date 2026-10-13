"""X1 idea 4: block (batched) orthogonalisation in the E10 GCRO (implementation only; same mathematics).

E10 `e10_reuse.GCRO` (imported read-only) orthogonalises each new Krylov vector by modified Gram-Schmidt: for every kept
vector C_i and every Arnoldi vector V_i one jitted dot, one host transfer of that dot (hostv -> float per entry) and one
jitted axpy.  With n_kept up to 200 pairs (64^3) that is ~400 launches and ~200 device->host syncs per inner iteration
(Stage-0: 33-42 % of the step wall at 64^3 large M, 11-14 % at 128^3 80-200x).

BlockGCRO overrides solve() and _append() with classical Gram-Schmidt applied twice (CGS2: h1 = Q^T w, w -= Q h1,
h2 = Q^T w, w -= Q h2, h = h1 + h2), evaluated in ONE jitted call per block that returns the coefficients and |w|, and
ONE host transfer per inner iteration.  CGS2 is as stable as MGS (Giraud, Langou, Rozloznik 2005); the projected
quantities are equal in exact arithmetic, so inner counts and residual histories must agree to round-off (checked by
test_gcro_block() on a dense model problem, and by a laptop step-level A/B when the laptop is free).
To bound retracing, the kept tuple is padded to a multiple of 10 and the Arnoldi tuple to 1, 2, 4, 8 or m+1 entries
with a shared zero vector (zero coefficients, no effect on the result).  Everything else (projection of b on the kept
space, least squares, cycle-end explicit residual, append with QR, cap) follows E10 line by line.
"""
import os
import sys

import numpy as np

if __name__ == "__main__":                       # standalone test: CPU, float64, the E8 / E10 code on the path
    os.environ["JAX_PLATFORMS"] = "cpu"
    _EXP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for _p in ("E10_step_reuse", "E8_implicit_slope_first_march"):
        sys.path.insert(0, os.path.join(_EXP, _p, "code"))
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import e10_reuse as R  # noqa: E402

l2, lincomb, _scl = R.l2, R.lincomb, R._scl


def _cgs2(Q, w):
    if len(Q) == 0:
        return w, jnp.zeros((0,), w.dtype)
    S = Q
    h1 = jnp.stack([jnp.sum(q * w) for q in S])
    w = w - sum(h1[i] * S[i] for i in range(len(S)))
    h2 = jnp.stack([jnp.sum(q * w) for q in S])
    w = w - sum(h2[i] * S[i] for i in range(len(S)))
    return w, h1 + h2


@jax.jit
def _orth(Ct, Vt, w):
    w, b = _cgs2(Ct, w)
    w, h = _cgs2(Vt, w)
    return w, b, h, jnp.sqrt(jnp.sum(w * w))


@jax.jit
def _orth1(Qt, w):
    w, h = _cgs2(Qt, w)
    return w, h, jnp.sqrt(jnp.sum(w * w))


_ZERO = {}


def _zero_like(w):
    k = (w.shape, str(w.dtype))
    if k not in _ZERO:
        _ZERO[k] = jnp.zeros_like(w)
    return _ZERO[k]


def _padC(C, w):
    n = len(C)
    if n == 0:
        return ()
    m = ((n + 9) // 10) * 10
    return tuple(C) + (_zero_like(w),) * (m - n)


def _padV(V, w, mmax):
    n = len(V)
    for b in (1, 2, 4, 8, mmax):
        if n <= b:
            return tuple(V) + (_zero_like(w),) * (b - n)
    return tuple(V)


class BlockGCRO(R.GCRO):
    def solve(self, b, kept):
        m, tol = self.m, self.tol
        tr = kept.track
        bn = l2(b)
        rec = {"bnorm": bn, "new": 0, "cycles": 0, "orth": 0, "kept_at_start": kept.n, "status": None,
               "orth_kind": "CGS2 block"}
        delta = dh1 = dh2 = None
        r = b
        if kept.n:
            cb = np.asarray(jnp.stack([jnp.sum(c * b) for c in kept.C]), dtype=np.float64)
            delta = lincomb(cb, kept.U)
            r = lincomb(-cb, kept.C, acc=b)
            if tr:
                dh1, dh2 = lincomb(cb, kept.H1), lincomb(cb, kept.H2)
            rec["orth"] += kept.n
        rn = l2(r)
        rec["proj_ratio"] = rn / bn if bn > 0 else None
        if not np.isfinite(rn):
            rec["status"] = "nonfinite"
        elif rn <= tol * bn:
            rec["status"] = "ok"
        while rec["status"] is None:
            if rec["new"] >= self.maxnew:
                rec["status"] = "inner_cap"
                break
            rec["cycles"] += 1
            beta = rn
            V = [_scl(1.0 / beta, r)]
            Z, H1, H2 = [], [], []
            nk = kept.n
            Ct = _padC(kept.C, r)
            Hb = np.zeros((m + 1, m))
            Bm = np.zeros((nk, m))
            k = 0
            bad = False
            for j in range(m):
                if rec["new"] >= self.maxnew:
                    break
                z = self.Ms(V[j])
                Z.append(z)
                w, h1, h2 = self.As(z)
                rec["new"] += 1
                if tr:
                    H1.append(h1)
                    H2.append(h2)
                w, bj, hj, hn = _orth(Ct, _padV(V[:j + 1], w, m + 1), w)
                host = np.asarray(jnp.concatenate([bj[:nk], hj[:j + 1], hn[None]]), dtype=np.float64)
                rec["orth"] += nk + j + 1
                Hb[:j + 1, j] = host[nk:nk + j + 1]
                hn = float(host[-1])
                Hb[j + 1, j] = hn
                if nk:
                    Bm[:, j] = host[:nk]
                k = j + 1
                if not (np.isfinite(hn) and np.all(np.isfinite(Hb[:k + 1, :k]))):
                    bad = True
                    break
                V.append(_scl(1.0 / hn, w) if hn > 0 else jnp.zeros_like(w))
                e1 = np.zeros(k + 1)
                e1[0] = beta
                y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
                est = float(np.linalg.norm(e1 - Hb[:k + 1, :k] @ y))
                if hn == 0.0 or est <= tol * bn:
                    break
            if bad or k == 0:
                rec["status"] = "nonfinite" if bad else "inner_cap"
                break
            e1 = np.zeros(k + 1)
            e1[0] = beta
            y, *_ = np.linalg.lstsq(Hb[:k + 1, :k], e1, rcond=None)
            By = Bm[:, :k] @ y if nk else np.zeros(0)
            delta = lincomb(y, Z, acc=delta)
            delta = lincomb(-By, kept.U, acc=delta)
            if tr:
                dh1 = lincomb(-By, kept.H1, acc=lincomb(y, H1, acc=dh1))
                dh2 = lincomb(-By, kept.H2, acc=lincomb(y, H2, acc=dh2))
            Hy = Hb[:k + 1, :k] @ y
            r = lincomb(-Hy, V[:k + 1], acc=r)
            rn = l2(r)
            if self.hook is not None:
                self.hook({"Z": Z, "V": V[:k + 1], "Hb": Hb[:k + 1, :k].copy(), "Bm": Bm[:, :k].copy(),
                           "C": list(kept.C), "y": y, "k": k})
                self.hook = None
            self._append(kept, V[:k + 1], Z, H1, H2, Hb[:k + 1, :k], Bm[:, :k], rec)
            del V, Z, H1, H2
            if not np.isfinite(rn):
                rec["status"] = "nonfinite"
            elif rn <= tol * bn:
                rec["status"] = "ok"
        rec["final_rel"] = rn / bn if bn > 0 else None
        if delta is None:
            delta = jnp.zeros_like(b)
        return delta, r, dh1, dh2, rec

    def _append(self, kept, V, Z, H1, H2, Hb, Bm, rec):
        k = Hb.shape[1]
        if kept.n + k > self.cap_pairs:
            kept.cap_hit = True
            return
        Q, Rm = np.linalg.qr(Hb)
        if not np.all(np.isfinite(Rm)) or np.min(np.abs(np.diag(Rm))) <= 1e-14 * np.max(np.abs(np.diag(Rm))):
            rec["append_skipped_singular"] = True
            return
        Ri = np.linalg.inv(Rm)
        nk = kept.n
        new = {"U": [], "C": [], "H1": [], "H2": []}
        Zt = [lincomb(-Bm[:, j], kept.U, acc=Z[j]) if nk else Z[j] for j in range(k)]
        for l_ in range(k):
            new["C"].append(lincomb(Q[:, l_], V))
            new["U"].append(lincomb(Ri[:, l_], Zt))
        del Zt
        if kept.track:
            H1t = [lincomb(-Bm[:, j], kept.H1, acc=H1[j]) if nk else H1[j] for j in range(k)]
            H2t = [lincomb(-Bm[:, j], kept.H2, acc=H2[j]) if nk else H2[j] for j in range(k)]
            for l_ in range(k):
                new["H1"].append(lincomb(Ri[:, l_], H1t))
                new["H2"].append(lincomb(Ri[:, l_], H2t))
        fl = kept.fields()
        basis = {fn: list(getattr(kept, fn)) for fn in fl}        # kept + accepted new ones, all fields
        for l_ in range(k):
            c = new["C"][l_]
            Qt = _padC(basis["C"], c)
            cw, h, nn = _orth1(Qt, c) if Qt else (c, jnp.zeros((0,)), l2(c))
            hh = np.asarray(h, dtype=np.float64)[:len(basis["C"])]
            nn = float(nn)
            others = [fn for fn in fl if fn != "C"]
            vals = {"C": cw}
            for fn in others:                                     # same transform on U (and H1, H2)
                vals[fn] = lincomb(-hh, basis[fn], acc=new[fn][l_])
            if not (np.isfinite(nn) and nn > 1e-10):
                continue
            for fn in fl:
                v = _scl(1.0 / nn, vals[fn])
                basis[fn].append(v)
                getattr(kept, fn).append(v)
            rec["orth"] += nk + l_


def test_gcro_block(n=6, seed=0):
    """Dense model problem: A = I + 0.6 G/sqrt(N) (nonsymmetric), diagonal preconditioner; five consecutive solves with
    the kept space carried (as passes of one step).  Original E10 GCRO vs BlockGCRO: same new-vector counts, cycles,
    statuses; solutions and final residuals agree to round-off."""
    rng = np.random.default_rng(seed)
    shape = (5, n, n, n)
    N = int(np.prod(shape))
    G = rng.standard_normal((N, N)) / np.sqrt(N)
    A = jnp.asarray(np.eye(N) + 0.9 * G + np.diag(np.linspace(0.5, 4.0, N)))
    d = jnp.asarray(1.0 / np.linspace(1.5, 5.0, N))

    def As(z):
        return (A @ z.reshape(-1)).reshape(shape), None, None

    def Ms(v):
        return (d * v.reshape(-1)).reshape(shape)
    out = []
    for cap in (200, 25):
        ka, kb = R.Kept(), R.Kept()
        ga = R.GCRO(As, Ms, 10, 3e-3, 100, cap)
        gb = BlockGCRO(As, Ms, 10, 3e-3, 100, cap)
        for p in range(5):
            b = jnp.asarray(rng.standard_normal(shape))
            da, ra, _, _, rca = ga.solve(b, ka)
            db, rb, _, _, rcb = gb.solve(b, kb)
            out.append({"cap": cap, "pass": p, "new": (rca["new"], rcb["new"]), "cycles": (rca["cycles"], rcb["cycles"]),
                        "status": (rca["status"], rcb["status"]), "kept": (ka.n, kb.n),
                        "delta_rel_diff": float(l2(da - db) / l2(da)),
                        "final_rel": (rca["final_rel"], rcb["final_rel"]),
                        "true_rel_b": float(l2(b - As(db)[0]) / l2(b))})
    ok = all(o["new"][0] == o["new"][1] and o["cycles"][0] == o["cycles"][1] and o["status"][0] == o["status"][1]
             and o["kept"][0] == o["kept"][1] and o["delta_rel_diff"] < 1e-9 for o in out)
    return ok, out


if __name__ == "__main__":
    import json
    ok, out = test_gcro_block()
    print(json.dumps(out, indent=0, default=str))
    print("PASS" if ok else "FAIL")
