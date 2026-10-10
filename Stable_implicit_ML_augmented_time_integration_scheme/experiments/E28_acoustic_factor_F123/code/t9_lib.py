"""E28 T9 library: the P+TH arm (T8) plus T9's one-change options, all applied IN-PROCESS on top of the read-only
modules e28_precond / t8_arms / t8_ops / t7_ops / t6_f2_elim (no other module is edited).

Arm syntax  <T8 arm>[+mod]...   e.g.  TH, TH+1s, TH+1s+tc, TH+fft3+1s, TH-k1, TH+reset
  T8 arms (t8_arms.ARMS): TH = P+TH = F3adA-k2-F2(a), temperature-form heat block, heat CG 1e-3.
  T9 extra base arms (registered here, one change each from TH):
    TH-k1 / TH-k3      k = 1 / 3 inner GMRES iterations on A_lin (k / tau trade-off)
    TH-F2a             the F2(a) product alone (k = 0: no A_lin iterations), temperature-form heat block
  modifiers (each one named change):
    1s        mu^-1 by the ONE-SOLVE form (Sanaa's ruling): mu(B)^-1 q = Im[(B - r1)^-1 q] / (a2 Im r1), q real
              (r2 = conj r1, so (B - r2)^-1 q = conj((B - r1)^-1 q)); default = the two-solve partial fractions.
    fftN      F2(a)'s shifted solve (B_a - r I)^-1 by the PORTABLE route: right-preconditioned GMRES(30) on the 3N
              system, conditioner = the exact block-circulant inverse at the MEAN state (3x3 per Fourier mode; in 3D
              5x5 per mode, FFT-diagonal), tolerance 10^-N (fft3 = 1e-3, fft6 = 1e-6, fft12 = 1e-12) instead of the
              1D sparse LU.
    fft0      the mean-state block-FFT inverse ALONE as (B_a - r I)^-1 (no Krylov; 1 conditioner application).
    tc        GCRO true-residual check on at every convergence claim (main thread's standing rule).
    reset     GCRO kept space emptied at the start of every pass (T3/T8 change).
    band      E25 floor band (rescue pass at tau_in / 10).
    tauX      inner GCRO tolerance tau_in = X (e.g. tau1e-2) instead of the production value of the state.
    cgX       heat CG tolerance X inside the preconditioner (e.g. cg1e-5).
    chpred    chord linearisation point moved from u_n to the predictor uP (J products at uP; f(uP) is already
              evaluated for G0, so no extra f).  Task 4 candidate.
    ch1       chord refreshed ONCE, at the pass-1 iterate (Newton-chord hybrid); the GCRO kept space is emptied at
              that pass (recycled vectors belong to the old operator: part of the same change).  No extra f.
    chk       chord refreshed at EVERY residual evaluation, starting at the predictor (pass 1 uses J at uP, pass k
              J at u_{k-1}; f reused from G); kept space emptied whenever the chord changed.  = JFNK without the f'' f
              term; matches t9_chord_dense 'chord_k'.  (v1 of this option refreshed only from pass 2; its runs are in
              results/T9/quarantine/, labelled chk_v1.)
    ubar      the BASE F2(a) built with the boost velocity replaced by its spatial MEAN (rho, p, w still local); A_lin
              unchanged.  (At rest with a velocity ripple: the base becomes F1(a)-like; uniform flow: unchanged.)
    wbar      the BASE F2(a) built with the heat blend weight w replaced by its spatial MEAN; A_lin unchanged.
    s2g       stop rule stall2g (mirror of E27 o2_cg.make_stall2(guard=True), adopted into the provisional base
              2026-10-10 13:43): the floor is registered only after TWO consecutive passes without a 10 % decrease of
              |G|; fail at once if |G_k| > 10 |G0| or non-finite ('FAIL_divergence_guard').  Guard E1 <= 1e-3 |G0|
              unchanged.
    exch      DIAGNOSTIC: every pass solved EXACTLY (dense LU of the current chord in the solve's scaled variables)
              instead of GCRO; its f counts include the dense build and are not a cost.
float64 / complex128; no clipping."""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e28_precond as P  # noqa: E402
import t8_arms as A8  # noqa: E402
import t8_ops as O8  # noqa: E402
import t6_f2_elim as T6  # noqa: E402

EH = P.EH
if "Bmv_shift" not in P.CNT_KEYS:                       # T9 counters (portable shifted solve), in-process only
    P.CNT_KEYS = tuple(P.CNT_KEYS) + ("Bmv_shift", "fftc")
E28 = os.path.dirname(HERE)
PE_PFLOOR = os.path.join(os.path.dirname(E28), "E27_order4_recovery", "results", "O1", "sets", "pe_pfloor.json")

A8.ARMS.setdefault("TH-k1", ("T9: k = 1 (from TH)", {"heat": "T", "k": 1}))
A8.ARMS.setdefault("TH-k3", ("T9: k = 3 (from TH)", {"heat": "T", "k": 3}))
A8.ARMS.setdefault("TH-F2a", ("T9: F2(a) product alone with the temperature-form heat block (k = 0)", {"heat": "T", "form": "F2"}))


def parse(arm):
    parts = arm.split("+")
    base, mods = parts[0], parts[1:]
    o = {"base": base, "onesolve": False, "fft": None, "tc": False, "reset": False, "band": False, "tau_in": None,
         "tau_cg": None, "chord": None, "exch": False, "ubar": False, "wbar": False, "s2g": False}
    for m in mods:
        if m == "1s":
            o["onesolve"] = True
        elif m.startswith("fft"):
            o["fft"] = int(m[3:])
        elif m == "tc":
            o["tc"] = True
        elif m == "reset":
            o["reset"] = True
        elif m == "band":
            o["band"] = True
        elif m.startswith("tau"):
            o["tau_in"] = float(m[3:])
        elif m.startswith("cg"):
            o["tau_cg"] = float(m[2:])
        elif m in ("chpred", "ch1", "chk"):
            o["chord"] = m[2:]
        elif m == "exch":
            o["exch"] = True
        elif m in ("ubar", "wbar", "s2g"):
            o[m] = True
        else:
            raise ValueError("unknown modifier " + m)
    return o


# ---------------------------------------------------------------------------------------------- portable F2(a) solve
class BlockFFT:
    """Exact inverse of (B_bar - r I) where B_bar = the candidate-(a) operator at the MEAN state (constant
    coefficients -> block circulant); per Fourier mode a 3x3 complex solve (precomputed inverses)."""

    def __init__(self, step, r, kind="F2", w0=False):
        un, N = step.un, step.un.shape[1]
        rho, u, p = EH.prim(un)
        w = np.zeros(N) if w0 else T6.w_heat(un, step.dx, step.dt, step.kap0)
        Ub = EH.cons(np.full(N, rho.mean()), np.full(N, u.mean()), np.full(N, p.mean()))
        co = O8.LacA8(Ub, step.dt, step.dx, kind, step.ws, kap0=step.kap0, w=np.full(N, w.mean()))
        Bb = co.sparse().tocsc()
        self.N, self.r = N, complex(r)
        Bh = np.zeros((N, 3, 3), complex)
        for b in range(3):
            col = Bb[:, b * N].toarray().ravel()
            for a in range(3):
                Bh[:, a, b] = np.fft.fft(col[a * N:(a + 1) * N])
        self.Minv = np.linalg.inv(Bh - self.r * np.eye(3)[None])
        self.n = 0

    def apply(self, v):
        self.n += 1
        V = v.reshape(3, self.N)
        Vh = np.fft.fft(V, axis=1)
        Zh = np.einsum("kab,bk->ak", self.Minv, Vh)
        return np.fft.ifft(Zh, axis=1).ravel()


class ShiftedPortable:
    """(B_a - r I) x = q by right-preconditioned GMRES(30) with the BlockFFT conditioner (tol) or by the conditioner
    alone (tol None).  Counters: shift, Bmv_shift (B_a matvecs), fftc (conditioner applications)."""

    def __init__(self, step, Bm, r, tol, cnt):
        self.Bm = sp.csr_matrix(Bm).astype(complex)
        self.r, self.tol, self.cnt = complex(r), tol, cnt
        self.C = BlockFFT(step, r)
        self.its = []

    def op(self, x):
        self.cnt["Bmv_shift"] = self.cnt.get("Bmv_shift", 0) + 1
        return self.Bm @ x - self.r * x

    def solve(self, p, scalar=None, tol=None):
        self.cnt["shift"] += 1
        b = np.asarray(p, complex).ravel()
        n0 = self.C.n
        if self.tol is None:
            x, its = self.C.apply(b), 0
        else:
            x, its, rel = T6._gmres(self.op, b, self.tol, self.C.apply, 30, 3000)
        self.cnt["fftc"] = self.cnt.get("fftc", 0) + self.C.n - n0
        self.its.append(its)
        return x.reshape(p.shape), its


class LacBar(O8.LacA8):
    """t8_ops.LacA8 (T8 defaults: heat-consistent w, boost u, Roe |Ahat| with c_e) with the boost velocity and/or the
    blend weight replaced by their spatial means (one named change each)."""

    def __init__(self, step, ubar=False, wbar=False):
        U = step.un
        rho, u, p = EH.prim(U)
        w = T6.w_heat(U, step.dx, step.dt, step.kap0)
        if wbar:
            w = np.full_like(w, w.mean())
        if ubar:
            U = EH.cons(rho, np.full_like(u, u.mean()), p)
        super().__init__(U, step.dt, step.dx, "F2", step.ws, kap0=step.kap0, w=w)


def onesolve_mu_inv(prec):
    """mu(B)^-1 q = Im[(B - r1)^-1 q] / (a2 Im r1), q real; ONE complex shifted solve."""
    s, ws = prec.s, prec.ws
    r1 = prec.r1
    assert abs(prec.r2 - np.conj(r1)) < 1e-14 * abs(r1), "one-solve form needs r2 = conj r1"

    def mu_inv(q):
        t0 = time.perf_counter()
        assert np.isrealobj(q)
        y1, i1 = prec.sh[0].solve(q.astype(complex), prec.scalar, prec.tau_S)
        prec.S_its.append((i1,))
        out = np.imag(y1) / (ws.a2 * np.imag(r1))
        s.tim["shift"] += time.perf_counter() - t0
        return out
    return mu_inv


def make(s, arm):
    o = parse(arm)
    if o["tau_cg"] is not None:
        nm = o["base"] + "@cg%g" % o["tau_cg"]
        if nm not in A8.ARMS:
            d, kw = A8.ARMS[o["base"]]
            A8.ARMS[nm] = (d + "; heat CG %g" % o["tau_cg"], dict(kw, tau_cg=o["tau_cg"]))
        p = A8.make(s, nm)
    else:
        p = A8.make(s, o["base"])
    base = p.inner if p.form == "F3" else p
    if o["ubar"] or o["wbar"]:
        base.Bm = sp.csr_matrix(LacBar(s, ubar=o["ubar"], wbar=o["wbar"]).sparse())
        base.sh = [P.ShiftedDirect(base.Bm, r, s.cnt) for r in (base.r1, base.r2)]
    if o["fft"] is not None:
        tol = None if o["fft"] == 0 else 10.0 ** (-o["fft"])
        base.sh = [ShiftedPortable(s, base.Bm, r, tol, s.cnt) for r in (base.r1, base.r2)]
        if o["onesolve"]:
            base.sh[1] = None
        base.label = base.label.replace("[LU]", "") + "[GMRES+blockFFT %s]" % ("alone" if tol is None else "%g" % tol)
    if o["onesolve"]:
        base.mu_inv = onesolve_mu_inv(base)
    p.label = p.label + "".join("+" + m for m in arm.split("+")[1:])
    return p


class DenseGCRO:
    """exch diagnostic: drop-in for e28_precond.GCRO; solves A x = b exactly by a dense LU of As (per solver instance;
    rebuilt when the step refreshes its chord)."""

    def __init__(self, As, Ms, restart=10, tol=1e-3, maxnew=100, cap_pairs=200, true_check=False):
        self.As, self.tol = As, tol
        self._lu, self._ver = None, None
        self.step = None

    def solve(self, b, kept):
        import scipy.linalg as sla
        ver = getattr(self.step, "_chord_ver", 0) if self.step is not None else 0
        if self._lu is None or ver != self._ver:
            n = b.size
            M = np.zeros((n, n))
            for j in range(n):
                e = np.zeros(n); e[j] = 1.0
                M[:, j] = self.As(e.reshape(b.shape)).ravel()
            self._lu, self._ver = sla.lu_factor(M), ver
        x = sla.lu_solve(self._lu, b.ravel()).reshape(b.shape)
        return x, b - self.As(x), {"its": 0, "status": "ok", "exact": True}


class E1GuardS2G(P.E1Guard):
    """stall2g on top of the E28 1D guarded E1 rule (E18 E1Rule1D + E25 guard)."""

    def __init__(self, g0, e0):
        super().__init__(g0, e0)
        self._run, self.deferred = 0, 0

    def update(self, g, d, e):
        import math
        if not math.isfinite(g) or g > 10.0 * self.g0:
            super().update(g, d, e)
            self.failed = True
            return True, "FAIL_divergence_guard"
        prev = self.hist[-1]
        defer = False
        if self.floor is None and math.isfinite(prev) and g >= 0.9 * prev:
            self._run += 1
            defer = self._run < 2
        else:
            self._run = 0
        if not defer:
            return super().update(g, d, e)
        self.hist.append(float("inf"))
        try:
            out = super().update(g, d, e)
        finally:
            del self.hist[-2]
        self.deferred += 1
        return out


class Step28T9(A8.Step28T8):
    t9_arm = None
    s2g = False

    def run(self, *a, **k):
        if not self.s2g:
            return super().run(*a, **k)
        G = P.E1Guard
        P.E1Guard = E1GuardS2G
        try:
            return super().run(*a, **k)
        finally:
            P.E1Guard = G
    chord_mode = None
    _cur = None

    def jfd_n(self, v):
        if self._cur is None:
            return super().jfd_n(v)
        ub, fb = self._cur
        nv = np.linalg.norm(v)
        if nv == 0.0:
            return np.zeros_like(v)
        e = P.EPS_C * (1.0 + self.unl2) / nv
        return (self.f(ub + e * v) - fb) / e

    def Geval(self, u, F):
        out = super().Geval(u, F)
        m = self.chord_mode
        if m is not None:
            self._ng = getattr(self, "_ng", 0) + 1
            refresh = (m == "pred" and self._ng == 1) or (m == "1" and self._ng == 2) or (m == "k" and self._ng >= 1)
            if refresh:
                self._cur = (u.copy(), out[1].copy())
                self._chord_ver = getattr(self, "_chord_ver", 0) + 1
            if m in ("1", "k"):
                self.kept_reset = bool(refresh) and self._ng >= 2
        return out

    def make_prec(self, form, **opts):
        if self.t9_arm is not None and form == self.t9_arm:
            return make(self, form)
        return super().make_prec(form, **opts)


def step_class(arm):
    o = parse(arm)
    return type("Step28T9_" + arm.replace("+", "_").replace("-", "_").replace(".", "p"), (Step28T9,),
                {"t9_arm": arm, "band_on": o["band"], "kept_reset": o["reset"], "chord_mode": o["chord"], "s2g": o["s2g"]})
