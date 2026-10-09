"""E10 reuse variants of the E8 implicit-slope step (spec/SPEC.md).  Imports jax -> Slurm GPU jobs or the laptop CPU toy
only, NEVER the ORCD login node.  The E8 production code is imported READ-ONLY (sys.path set by the caller).

Diff against production (e8_step.Step8), in words.  StepR subclasses Step8 and REUSES unchanged: __init__ (L = exact heat
JVP at u_n, Norm of u_n, |u_n|), f, Geval (the true residual, 2 f: f(u) and f(u + e f(u))), pred_exactL_pc (predictor),
FM.F8 (right side), FM.Lhs8 / FM.NNd (left side), MHeat (heat-only preconditioner), S0Rule (stop rule), cap_flags.
It REPLACES only Step8.run's outer loop and its Krylov solver (K4.fgmres), with:
  item 1  GCRO(10) with a kept space (U, C), A U = C, C orthonormal in the solve's scaled inner product.  Pass 1 = plain
          FGMRES(10) (kept space empty); every restart cycle's vectors are appended (C_new = V Q, U_new = (Z - U B) R^-1,
          H_bar = Q R), so later cycles and later passes start with the projection delta_proj = U C^T r, r' = r - C C^T r
          (no f) and orthogonalise new vectors against C.  The cycle-end residual is formed EXPLICITLY from stored
          products, r <- r - V_{k+1} H_bar y (E8's FGMRES instead spends one fresh A x per cycle end).
  item 2  after a pass, the next right side is the explicit linear residual G~ = r - A delta (no f); the true G (2 f) is
          evaluated only at pass 0 and when |G~| meets the S0 target; if the true G then misses it, the next pass
          starts from the true G.
  item 3  A1 v = E v - dt EW_{n+1}(J_n v - L v) (one FD product; the dt^2 EW_d (J_n - L) J_n v term lagged).
  item 4a GCRO-DR recycling: k harmonic Ritz vectors of smallest magnitude of A over span(U) (eigenvectors of C^T U with
          the largest |mu| = 1/|theta|), stored in physical units, refreshed at the next step: C = A_{n+1} U~ (k products),
          orthonormalised.
  item 4b predictor shifted by the last step's total correction: u^P <- u^P + (dt_n/dt_{n-1}) (u_n - u^P_{n-1}).
  item 5  pass-0 slope extrapolated: Ndot^0 = (2 q_n - q_{n-1}) - L_new (2 f_n - f_{n-1}), q = the FD quotient
          J f(u_{n+1}) stored at the previous steps' acceptance (coordinator note 5: q, not Ndot, so this step's L is used).
The FD product formula (e = 1e-7 (1 + |u_n|_2)/|v|_2, base f_n reused) and the A8 algebra are copied verbatim from
e8_step.Step8.jfd_n and e8_formulas.A8; the toy check asserts bitwise equality with the production functions.
Diagnostics (true G where item 2 skips it, fresh products for the relation/additivity checks, 4b and item-5 ratios) use
ops._f and a SEPARATE L counter; they are never counted in n_f / n_L and run outside the timers.
"""
import time

import numpy as np

import e8_formulas as FM
import e8_step as S8
import e8_weights as W8
from e8_scheme import EPS, Lop, MHeat, _isfin, _n2, f_, sync
import jax
import jax.numpy as jnp

_dot = jax.jit(lambda a, b: jnp.sum(a * b))
_axpy = jax.jit(lambda a, x, y: y + a * x)
_scl = jax.jit(lambda a, x: a * x)
_stk_dot = jax.jit(lambda S, x: jnp.tensordot(S, x, axes=x.ndim))

CATS = ("res_base", "res_slope", "prod1", "prod2", "refresh")


def l2(x):
    return f_(_n2(x))


def hostv(xs):
    return np.array([f_(x) for x in xs], dtype=np.float64)


def lincomb(cs, vs, acc=None):
    """acc + sum c_i v_i (device vectors, host coefficients); None if nothing was added and acc is None."""
    for c, v in zip(cs, vs):
        c = float(c)
        if c != 0.0:
            acc = _scl(c, v) if acc is None else _axpy(c, v, acc)
    return acc


def _hc(cs, k):
    return cs[k] if k < len(cs) else 0.0


def poly_apply(L, dt, cs, v):
    """sum_k cs_k X^k v, X = dt L (Horner, e8_formulas.horner)."""
    return FM.horner(L, [_hc(cs, k) * v for k in range(len(cs))], dt)


class Kept:
    """Kept space: lists U, C (scaled solve space), A U = C, C^T C = I; H1, H2 = (J - L) U, (J - L) J U in physical
    units (tracked only for the item-2 identity gate)."""

    def __init__(self, track=False):
        self.U, self.C, self.H1, self.H2 = [], [], [], []
        self.track = track
        self.cap_hit = False

    @property
    def n(self):
        return len(self.C)

    def fields(self):
        return ("U", "C", "H1", "H2") if self.track else ("U", "C")


class GCRO:
    """GCRO(m) with kept-space deflation and recycling of every cycle (Parks, de Sturler, Mackey, Johnson, Maiti 2006,
    without the truncation step).  Real data, scaled space.  As(z) -> (A z, h1, h2) (h1, h2 physical or None),
    Ms(v) -> M^-1 v.  tol is relative to |b|; maxnew caps the NEW vectors of one solve (E8 inner cap)."""

    def __init__(self, As, Ms, restart, tol, maxnew, cap_pairs, hook=None):
        self.As, self.Ms = As, Ms
        self.m, self.tol, self.maxnew, self.cap_pairs = int(restart), float(tol), int(maxnew), int(cap_pairs)
        self.hook = hook

    def solve(self, b, kept):
        m, tol = self.m, self.tol
        tr = kept.track
        bn = l2(b)
        rec = {"bnorm": bn, "new": 0, "cycles": 0, "orth": 0, "kept_at_start": kept.n, "status": None}
        delta = dh1 = dh2 = None
        r = b
        if kept.n:
            cb = hostv([_dot(c, b) for c in kept.C])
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
            Z, H1, H2, bs = [], [], [], []
            nk = kept.n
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
                bj = []
                for i in range(nk):
                    s = _dot(kept.C[i], w)
                    w = _axpy(-s, kept.C[i], w)
                    bj.append(s)
                hj = []
                for i in range(j + 1):
                    s = _dot(V[i], w)
                    w = _axpy(-s, V[i], w)
                    hj.append(s)
                hn = l2(w)
                rec["orth"] += nk + j + 1
                Hb[:j + 1, j] = hostv(hj)
                Hb[j + 1, j] = hn
                if nk:
                    Bm[:, j] = hostv(bj)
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
            r = lincomb(-Hy, V[:k + 1], acc=r)                     # explicit: r - V_{k+1} H_bar y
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
        Q, R = np.linalg.qr(Hb)
        if not np.all(np.isfinite(R)) or np.min(np.abs(np.diag(R))) <= 1e-14 * np.max(np.abs(np.diag(R))):
            rec["append_skipped_singular"] = True
            return
        Ri = np.linalg.inv(R)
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
        for l_ in range(k):                                    # re-orthogonalise (same transform on every field)
            for i in range(nk):
                s = -f_(_dot(kept.C[i], new["C"][l_]))
                for fn in fl:
                    new[fn][l_] = _axpy(s, getattr(kept, fn)[i], new[fn][l_])
            for i in range(l_):
                s = -f_(_dot(new["C"][i], new["C"][l_]))
                for fn in fl:
                    new[fn][l_] = _axpy(s, new[fn][i], new[fn][l_])
            nn = l2(new["C"][l_])
            if not (np.isfinite(nn) and nn > 1e-10):
                for fn in fl:
                    new[fn][l_] = None
                continue
            for fn in fl:
                new[fn][l_] = _scl(1.0 / nn, new[fn][l_])
            rec["orth"] += nk + l_
        for l_ in range(k):
            if new["C"][l_] is not None:
                for fn in fl:
                    getattr(kept, fn).append(new[fn][l_])


def harmonic_select(kept, k):
    """k harmonic Ritz vectors of smallest |theta| of A on span(U) (A U = C, C^T C = I): (C^T U) y = (1/theta) y.
    Complex pairs enter as (Re, Im); the coefficient block is orthonormalised.  Returns (list of device vectors in the
    solve's scaled space, info)."""
    n = kept.n
    if n == 0 or k <= 0:
        return [], {"n_space": n, "k": 0}
    G = np.zeros((n, n))
    for i0 in range(0, n, 10):
        S = jnp.stack(kept.C[i0:i0 + 10])
        for j in range(n):
            G[i0:i0 + S.shape[0], j] = np.asarray(_stk_dot(S, kept.U[j]))
        del S
    mu, Y = np.linalg.eig(G)
    order = np.argsort(-np.abs(mu))
    cols, used = [], set()
    for i in order:
        if len(cols) >= k:
            break
        if i in used:
            continue
        used.add(i)
        if abs(mu[i].imag) > 1e-14 * max(abs(mu[i]), 1e-300):
            cols.append(Y[:, i].real)
            cols.append(Y[:, i].imag)
            j = int(np.argmin(np.abs(mu - np.conj(mu[i])) + (np.arange(n) == i) * 1e300))
            used.add(j)
        else:
            cols.append(Y[:, i].real)
    Yr, _ = np.linalg.qr(np.array(cols).T)
    out = [lincomb(Yr[:, l_], kept.U) for l_ in range(Yr.shape[1])]
    th = [1.0 / abs(mu[i]) if mu[i] != 0 else np.inf for i in order[:len(cols)]]
    return out, {"n_space": n, "k": len(out), "theta_abs_selected": th}


class StepR(S8.Step8):
    """Reuse variant.  vcfg: items (subset of {1, 2, 3, 5}; 1 always), rec None | ('4a', k) | ('4b',),
    track (item-2 identity bookkeeping, gate only), cap_bytes (kept-space budget).
    run(mem) -> (u_{n+1}, f(u_{n+1}), q(u_{n+1}) = J f(u_{n+1}) FD quotient, info, mem_out)."""

    def __init__(self, cx, hist, dt, c, vcfg, hook=None):
        super().__init__(cx, hist, dt, c)
        self.items = set(vcfg.get("items", (1,))) | {1}
        self.rec = vcfg.get("rec")
        self.track = bool(vcfg.get("track", False))
        self.diag_true = bool(vcfg.get("diag_true", True))
        self.cap_bytes = float(vcfg.get("cap_bytes", 10e9))
        self.cat = {k: 0 for k in CATS}
        self.nf_diag = 0
        self.Ld = Lop(self.ops, self.un, "exact")              # diagnostic L (separate counter)
        self.hook = hook
        self.tA, self.tM, self.nA, self.nM = 0.0, 0.0, 0, 0

    # ---------------------------------------------------------------- f bookkeeping
    def fcat(self, u, cat):
        self.cat[cat] += 1
        return self.f(u)

    def fdiag(self, u):
        self.nf_diag += 1
        return self.ops._f(u)

    def jfd(self, v, cat, diag=False):
        """Verbatim e8_step.Step8.jfd_n (same e, same reused base f_n); f routed by purpose."""
        nv = f_(_n2(v))
        if nv == 0.0:
            return jnp.zeros_like(v)
        e = S8.EPS_C * (1.0 + self.unl2) / nv
        fp = self.fdiag(self.un + e * v) if diag else self.fcat(self.un + e * v, cat)
        return (fp - self.fn) / e

    def Aparts(self, v, refresh=False, diag=False):
        """A v (item 3 off: verbatim e8_formulas.A8; on: A1) and the pieces h1 = J v - L v, h2 = J J v - L J v."""
        L = self.Ld if diag else self.L
        dt = self.dt
        Jv = self.jfd(v, "refresh" if refresh else "prod1", diag)
        if 3 in self.items:
            h1 = Jv - L(v)
            Av = FM.horner(L, [FM._c(W8.ECO, k) * v - dt * FM._c(W8.WNP1, k) * h1 for k in range(6)], dt)
            return Av, h1, None
        JJv = self.jfd(Jv, "refresh" if refresh else "prod2", diag)
        h1 = Jv - L(v)
        h2 = JJv - L(Jv)
        Av = FM.horner(L, [FM._c(W8.ECO, k) * v - dt * FM._c(W8.WNP1, k) * h1 - dt ** 2 * FM._c(W8.WD, k) * h2
                           for k in range(6)], dt)
        return Av, h1, h2

    def geval_cat(self, u, F):
        n0 = self.nf
        G, Gd = self.Geval(u, F)                             # production residual (2 f)
        self.cat["res_base"] += 1
        self.cat["res_slope"] += self.nf - n0 - 1
        Gd["true"] = True
        return G, Gd

    def geval_diag(self, u, F, fu=None):
        """True residual for diagnostics (bitwise the production formula; f via ops._f, L via Ld)."""
        if fu is None:
            fu = self.fdiag(u)
        nfu = f_(_n2(fu))
        e = S8.EPS_C * (1.0 + f_(_n2(u))) / nfu if nfu > 0 else 0.0
        Jfu = (self.fdiag(u + e * fu) - fu) / e if e > 0 else jnp.zeros_like(fu)
        N, Nd = FM.NNd(self.Ld, u, fu, Jfu)
        lhs = FM.Lhs8(self.Ld, self.dt, u, N, Nd)
        return F - lhs, {"fu": fu, "Jfu": Jfu, "N": N, "Nd": Nd, "lhs": lhs, "e": e, "true": True}

    def geval_extrap(self, u, F, q, f_hist):
        """Item 5: pass-0 residual with Ndot^0 = (2 q_n - q_{n-1}) - L (2 f_n - f_{n-1}) (1 f: f(u))."""
        fu = self.fcat(u, "res_base")
        L = self.L
        N = fu - L(u)
        Nd0 = (2.0 * q[1] - q[0]) - L(2.0 * f_hist[1] - f_hist[0])
        lhs = FM.Lhs8(L, self.dt, u, N, Nd0)
        return F - lhs, {"fu": fu, "Jfu": None, "N": N, "Nd": Nd0, "lhs": lhs, "e": None, "true": False}

    # ---------------------------------------------------------------- the step
    def run(self, mem=None):
        mem = dict(mem or {})
        c, h, dt, ops, L, nrm = self.c, self.h, self.dt, self.ops, self.L, self.norm
        un, un1, fn, fn1 = h["un"], h["un1"], h["fn"], h["fn1"]
        tm, diag = {}, {}
        w = nrm.w

        def T(name, fn_):
            t0 = time.perf_counter()
            out = S8._sync_tree(fn_())
            tm[name] = tm.get(name, 0.0) + time.perf_counter() - t0
            return out

        Nn, Nn1 = T("a_history", lambda: (fn - L(un), fn1 - L(un1)))
        uP0, pinfo, _b = T("b_predictor", lambda: S8.pred_exactL_pc(ops, un, un1, Nn, Nn1, dt,
                                                                     float(c.get("tau_P", 1e-3)),
                                                                     float(c.get("tau_cg_pred", 1e-3))))
        uP = uP0
        shift = None
        if self.rec and self.rec[0] == "4b" and mem.get("dlast") is not None:
            shift = jnp.asarray(mem["dlast"]) * float(mem.get("dt_ratio", 1.0))
            uP = T("b_predictor", lambda: uP0 + shift)
        F = T("c_F", lambda: FM.F8(L, dt, un, Nn, Nn1))
        t0 = time.perf_counter()
        mh = MHeat(ops, un, dt, float(c.get("tau_cg", 1e-3)))
        sync((mh.dS, mh.er.D, mh.er.kf))
        tm["g_build"] = time.perf_counter() - t0

        def As(zs, refresh=False):
            t1 = time.perf_counter()
            Av, h1, h2 = self.Aparts(zs / w, refresh=refresh)
            out = sync(Av * w)
            self.tA += time.perf_counter() - t1
            self.nA += 1
            return out, h1, h2

        def Ms(vs):
            t1 = time.perf_counter()
            z = sync(mh.apply(vs / w) * w)
            self.tM += time.perf_counter() - t1
            self.nM += 1
            return z

        vec_bytes = int(np.prod(un.shape)) * 8
        nvec_per_pair = 4 if self.track else 2
        cap_pairs = max(10, min(200, int(self.cap_bytes // (nvec_per_pair * vec_bytes))))
        kept = Kept(track=self.track)
        refresh_info = None
        if self.rec and self.rec[0] == "4a" and mem.get("Ut"):
            Ut = [jnp.asarray(x) * w for x in mem["Ut"]]          # host -> device outside the timer (lockstep memory)

            def refresh():
                for ut in Ut:
                    cvec, _, _ = As(ut, refresh=True)
                    kept.U.append(ut)
                    kept.C.append(cvec)
                n_in = len(kept.C)
                for l_ in range(n_in):                            # MGS on C, same transform on U
                    for i in range(l_):
                        s = -f_(_dot(kept.C[i], kept.C[l_]))
                        kept.C[l_] = _axpy(s, kept.C[i], kept.C[l_])
                        kept.U[l_] = _axpy(s, kept.U[i], kept.U[l_])
                    nn = l2(kept.C[l_])
                    kept.C[l_] = _scl(1.0 / nn, kept.C[l_])
                    kept.U[l_] = _scl(1.0 / nn, kept.U[l_])
                return n_in
            nin = T("d_refresh", refresh)
            del Ut
            refresh_info = {"k": nin, "f": self.cat["refresh"]}

        # ---------------- pass 0 residual
        extrap = 5 in self.items and mem.get("q") is not None and len(mem["q"]) == 2
        if extrap:
            q = [jnp.asarray(x) for x in mem["q"]]
            G0, Gd = T("h_G0", lambda: self.geval_extrap(uP, F, q, (fn1, fn)))
            Gt0, Gdt0 = self.geval_diag(uP, F, fu=Gd["fu"])
            diag["item5_G0_extrap_rel_err"] = nrm(G0 - Gt0) / nrm(Gt0)
            diag["item5_G0_true_norm"] = nrm(Gt0)
            del q
        else:
            G0, Gd = T("h_G0", lambda: self.geval_cat(uP, F))
            Gt0, Gdt0 = G0, Gd
        g0 = nrm(G0)
        if shift is not None:
            Gu, _ = self.geval_diag(uP0, F)
            Ad, _, _ = self.Aparts(shift, diag=True)
            gu = nrm(Gu)
            diag["item4b_G0_shifted_over_unshifted"] = nrm(Gt0) / gu
            diag["item4b_lin_reduction"] = nrm(Gu - Ad) / gu
            del Gu, Ad
        s0 = S8.S0Rule(g0)
        cap, icap = int(c.get("outer_cap", 10)), int(c.get("inner_cap", 100))
        solver = GCRO(As, Ms, int(c.get("restart", 10)), float(c.get("tau_in", 1e-3)), icap, cap_pairs, hook=self.hook)
        outer, Gn_true, checks = [], [g0], []
        status, fired = "not_converged", "cap_hit"
        u, r = uP, G0
        Gtrue_u, Gd_u = Gt0, Gdt0                                 # true residual at u (diag or counted)
        last_true_counted = (uP, Gd) if Gd.get("true") else None
        rem_prev = None
        rhs_kind = "extrap" if extrap else "true"
        if not (np.isfinite(g0) and bool(_isfin(G0))):
            cap, status, fired = 0, "nonfinite", "nonfinite_before_solve"
        for k in range(cap):
            t1 = time.perf_counter()
            dS, rS, dh1, dh2, srec = solver.solve(r * w, kept)
            d = sync(dS / w)
            tm["i_solve"] = tm.get("i_solve", 0.0) + time.perf_counter() - t1
            rlin = rS / w
            u1 = u + d
            glin = nrm(rlin)
            thr = max(s0.rel * s0.g0, s0.fac * s0.floor if s0.floor is not None else 0.0)
            o = {"k": k + 1, "rhs": rhs_kind, "rhs_norm": nrm(r),
                 "fgmres_its": srec["new"], "fgmres_status": "ok" if srec["status"] == "ok" else srec["status"],
                 "new_vectors": srec["new"], "cycles": srec["cycles"], "orth": srec["orth"],
                 "kept_at_start": srec["kept_at_start"], "proj_ratio": srec["proj_ratio"],
                 "inner_final_rel": srec["final_rel"], "G_lin": glin, "thr": thr, "delta_norm": nrm(d)}
            true_counted = (2 not in self.items) or (glin <= thr)
            if true_counted:
                G1, Gd1 = T("k_G", lambda: self.geval_cat(u1, F))
                last_true_counted = (u1, Gd1)
            elif self.diag_true or self.track:
                G1, Gd1 = self.geval_diag(u1, F)
            else:
                G1, Gd1 = None, None
            if G1 is not None:
                g1 = nrm(G1)
                Ad = r - rlin                                       # A delta from stored products
                rem = G1 - (Gtrue_u - Ad)
                gtu = nrm(Gtrue_u)
                o["G_true"] = g1
                o["G_true_counted"] = bool(true_counted)
                o["chord_defect"] = nrm(rem) / gtu if gtu > 0 else None
                o["rem_abs"] = nrm(rem)
                o["contraction_true"] = g1 / gtu if gtu > 0 else None
                if self.track:
                    o.update(self._identity(F, Gtrue_u, Gd_u, G1, Gd1, Ad, dh1, dh2))
                rem_now = nrm(rem)
            else:
                g1, rem_now = None, None
            if 2 in self.items and true_counted:
                st0, kind0, thr0 = s0.update(g1)
                Gn_true.append(g1)
                cheap = glin + (rem_prev if rem_prev is not None else 0.0)
                checks.append({"pass": k + 1, "G_lin": glin, "rem_prev": rem_prev, "cheap": cheap, "G_true": g1,
                               "thr": thr0, "accept_true": bool(st0), "accept_cheap": bool(cheap <= thr0),
                               "ratio_true_over_cheap": g1 / cheap if cheap > 0 else None})
                o["acceptance_check"] = True
            elif 2 not in self.items:
                st0, kind0, thr0 = s0.update(g1)
                Gn_true.append(g1)
            else:
                st0, kind0, thr0 = False, None, thr
            o["thr_after"] = thr0
            outer.append(o)
            rem_prev = rem_now
            u = u1
            if G1 is not None:
                Gtrue_u, Gd_u = G1, Gd1
            if not bool(_isfin(u1)) or (g1 is not None and not np.isfinite(g1)) or srec["status"] == "nonfinite":
                status, fired = "nonfinite", "nonfinite"
                break
            if st0:
                status, fired = "ok", kind0
                break
            if true_counted and G1 is not None:
                r, rhs_kind = G1, "true"
            else:
                r, rhs_kind = rlin, "linear"
        # the returned f(u_{n+1}), q(u_{n+1}) must be at the returned u: evaluate (counted) if the last true G is not
        if last_true_counted is None or last_true_counted[0] is not u:
            if status != "nonfinite":
                Gf, Gdf = T("k_G", lambda: self.geval_cat(u, F))
                last_true_counted = (u, Gdf)
                diag["final_true_G_extra"] = nrm(Gf)
        Gd_last = last_true_counted[1] if last_true_counted is not None else Gdt0
        t_step = sum(tm.values())
        info = {"status": status, "stop_fired": fired, "m_outer": len(outer), "G0": g0, "G_norms_true": Gn_true,
                "G_final_over_G0": (Gn_true[-1] / g0) if (g0 > 0 and np.isfinite(g0) and Gn_true[-1] is not None)
                else None, "outer": outer, "acceptance_checks": checks,
                "n_true_G": 1 + sum(1 for o in outer if o.get("G_true_counted")) + (1 if "final_true_G_extra" in diag
                                                                                    else 0),
                "accept_fail_after_linear_stop": sum(1 for x in checks if not x["accept_true"]),
                "dist_uP": nrm(u - uP0) if bool(_isfin(u)) else None, "phases_s": tm, "t_step_s": t_step,
                "n_f": self.nf, "f_by_purpose": dict(self.cat), "n_f_diag": self.nf_diag, "n_L": L.n,
                "n_L_diag": self.Ld.n, "n_A": self.nA, "n_Minv": self.nM, "A_s": self.tA, "Minv_s": self.tM,
                "new_vectors_per_pass": [o["new_vectors"] for o in outer],
                "new_vectors_total": sum(o["new_vectors"] for o in outer),
                "orth_total": sum(o["orth"] for o in outer),
                "cg_solves": 5 * len(mh.log) + int(pinfo.get("pc_cg_solves", 0)),
                "cg_its_total": sum(int(x[0]) for app in mh.log for x in app) + int(pinfo.get("pc_cg_its_total", 0)),
                "cg_its_heat": sum(int(x[0]) for app in mh.log for x in app),
                "kept_final": kept.n, "kept_cap_pairs": cap_pairs, "kept_cap_hit": kept.cap_hit,
                "item5_applied": bool(extrap), "item4b_applied": shift is not None, "refresh": refresh_info,
                "diag": diag, "pred": pinfo, "variant_items": sorted(self.items), "variant_rec": self.rec}
        info.update(S8.cap_flags(info, c, s0))
        info["n_Lk"] = S8.lk_count(mh, pinfo)
        # ---------------- memory for the next step (host copies, outside the timers)
        out = {}
        if 5 in self.items and Gd_last.get("Jfu") is not None:
            qprev = mem.get("q")
            qn = np.asarray(Gd_last["Jfu"])
            out["q"] = [qprev[-1], qn] if qprev else [qn]
        if self.rec and self.rec[0] == "4b":
            out["dlast"] = np.asarray(u - uP0)
            out["dt_ratio"] = 1.0
        if self.rec and self.rec[0] == "4a":
            t1 = time.perf_counter()
            sel, hinfo = harmonic_select(kept, int(self.rec[1]))
            out["Ut"] = [np.asarray(x / w) for x in sel]
            info["harmonic"] = dict(hinfo, select_s=time.perf_counter() - t1)
        del kept
        return u, Gd_last["fu"], Gd_last["Jfu"], info, out

    def _identity(self, F, Gk, Gdk, G1, Gd1, Ad, dh1, dh2):
        """Item-2 identity: G(u^{k+1}) = [G(u^k) - A d] + dt EW_{n+1}(x)[dN - (J-L) d] + dt^2 EW_d(x)[dNdot - (J-L) J d],
        every bracket from stored per-vector products (dh1 = sum y_j (J z_j - L z_j), dh2 = sum y_j (J J z_j - L J z_j))."""
        nrm, dt, Ld = self.norm, self.dt, self.Ld
        if dh1 is None:
            return {"identity": "no stored products (delta from projection only?)"}
        R1 = (Gd1["N"] - Gdk["N"]) - dh1
        if 3 in self.items or dh2 is None:
            return {"identity": "item 3 on: second bracket not stored"}
        R2 = (Gd1["Nd"] - Gdk["Nd"]) - dh2
        t1 = dt * poly_apply(Ld, dt, W8.WNP1, R1)
        t2 = dt ** 2 * poly_apply(Ld, dt, W8.WD, R2)
        rhs = (Gk - Ad) + t1 + t2
        gk = nrm(Gk)
        floor = 10.0 * EPS * (nrm(F) + nrm(Gd1["lhs"]) + nrm(Gdk["lhs"])) / gk
        return {"identity_mismatch_rel": nrm(G1 - rhs) / gk, "identity_roundoff_floor_rel": floor,
                "remainder_N_rel": nrm(t1) / gk, "remainder_Ndot_rel": nrm(t2) / gk,
                "lin_residual_rel": nrm(Gk - Ad) / gk}
