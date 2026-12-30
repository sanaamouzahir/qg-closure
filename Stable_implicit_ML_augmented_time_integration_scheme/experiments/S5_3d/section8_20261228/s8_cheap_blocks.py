"""s8_cheap_blocks.py -- SPEC_2 Part A (HERM_partI_cheaper_20261229/SPEC_2.md, section 1): cheaper block algebra, same numbers.
ADDITIVE: used by s8_cheap.py only when the switch S8_BLOCKS is 'pre' or 'eig' (default 'off' = s8_cheap.py's own code,
A-T1).

pre (1.1)  the solved blocks R = E^-1 P, W_j = dt E^-1 EW_j, W_dj = dt E^-1 EW_dj are formed once per step size (HermRP.setup:
           set-up, outside the ledger).  History in Fourier space (U^, N^, (dtN')^ per level).  New here:
           r^_n = ALL history block products in ONE fused kernel ('bsum[m]');
           the iterate is carried in Fourier space, so a pass = f, J f (FD), FFT(f), FFT(J f), ONE fused kernel
           'bsum+[3]' (pass maps on F^, J^, U^, plus r^_n), ONE inverse FFT: two forward transforms, no solve;
           predictor 2.3 = two fused combinations 'csum[6]' + one 'bsum+[2]'; an accepted level reuses the iterate's U^
           (no transform of u) and forms N^, (dtN')^ in one fused kernel 'lev_blk'; indicator = 'csum[m]' + one block
           product.  The symbol S is the FFT of a real operator's impulse response, so S(-k) = conj S(k) (Nyquist real):
           real data have Hermitian transforms, but a carried U^ is NOT re-projected by a transform pair, and its
           anti-Hermitian round-off part is amplified by the pass map's U^ block (-A1 S: stiff, no f to cancel it;
           observed: H1 K2 0.64 stalled at q 0.97 after 18 steps).  So the carried U^ is projected on its Hermitian part
           U^(k) <- (U^(k) + conj U^(-k)) / 2 inside the same fused kernel ('bsum+h[m]'), which equals
           FFT(Re(IFFT(U^))) exactly.
eig (1.2)  once per run S(k) = V diag(lam) V^-1 per wavenumber.  The history weights are then diagonal: r~_n = sum_j
           w_j(dt lam) . (V^-1 history_j) in ONE fused diagonal kernel 'dsum[m]', r^_n = V r~_n (one block product);
           each new level is mapped once to eigen-coordinates (3 block products).  Per pass: the 'pre' blocks (one fused
           3-block kernel, against V^-1 . diag . V = 4 block products + a diagonal kernel; the price table decides,
           REPORT).  GUARD: wavenumbers with cond(V) > 1e8 or reconstruction defect |V lam V^-1 - S|/|S| > 1e-10
           (defective) keep the 'pre' blocks (gathered subset); their count is recorded.
fused (1.3) the fused kernels re-associate sums: NOT bit-identical, hence under S8_BLOCKS.
comparators (1.4) under S8_BLOCKS on: history in Fourier space, solved blocks once per step size (outside the ledger):
           SBDF-k, Adams-Pade: U^+ = sum_j A_j U^_j + sum_j B_j F^_j in ONE fused kernel 'bsum[2k]' (Adams-Pade's
             conjugate pole pairs folded exactly: 2 Re(w) has Fourier block R(g, S) + R(conj g, S) with conjugated
             coefficients, since S(-k) = conj S(k)); per step 1 f, 1 FFT, 1 inverse FFT, 1 fused kernel.
           ARK4 / ARK5: stage U^_i = B (U^_n + h sum AE_ij F^_j) + B S (h sum (AI_ij - AE_ij) U^_j) ('csum' x2 + 'bsum[2]');
             u_(n+1) = U^_n + h sum b_i F^_i (since N_i + L U_i = f_i); per stage 1 f, 1 FFT, 1 inverse FFT.
           ETDRK4: stage values formed in Fourier space, U^_(n+1) carried: per step 4 f, 4 FFT, 4 inverse FFT.
Prices: every new key is timed alone by s8_cheap.cmd_price (block_price_keys)."""
import math
import os
import time

def _resolve():
    """S8_BLOCKS (off | pre | eig) wins; else the combo driver's S8_BLOCK_ALG (off | pre | eig | auto: 'pre' iff
    $S8_COMBO_GATES/partA/test.json exists with ok true, else 'off')"""
    v = (os.environ.get("S8_BLOCKS") or "").strip().lower()
    if v:
        return v, "S8_BLOCKS"
    v = (os.environ.get("S8_BLOCK_ALG") or "off").strip().lower()
    if v == "auto_min":                          # per scheme, chosen by grid-ladder from block_choice.json (choose())
        return "off", "S8_BLOCK_ALG=auto_min (scheme not chosen yet)"
    if v != "auto":
        return v, "S8_BLOCK_ALG"
    import json
    g = os.path.join(os.environ.get("S8_COMBO_GATES", ""), "partA", "test.json")
    try:
        ok = bool(json.load(open(g)).get("ok"))
    except (OSError, ValueError):
        ok = False
    return ("pre" if ok else "off"), "S8_BLOCK_ALG=auto (%s: %s)" % (g, "ok" if ok else "missing or not ok")


BLOCKS, BLOCKS_SRC = _resolve()
AUTO_MIN = (not (os.environ.get("S8_BLOCKS") or "").strip()) and \
    (os.environ.get("S8_BLOCK_ALG") or "").strip().lower() == "auto_min"
CHOICE_REC = None                                # set by choose(); copied into every end.json of the process


def choose(scheme):
    """S8_BLOCK_ALG=auto_min: the path of `scheme` for the whole grid, read from $S8_BLOCK_CHOICE (written by grid-test
    block_choice: pre is eligible only if the card's partA test is ok; then per scheme min(off, pre) of the counted work per
    step of a short K2 calibration run priced with the card's own prices).  File missing / not ok / scheme absent -> off.
    Returns (mode, record)."""
    import json
    global BLOCKS, BLOCKS_SRC, CHOICE_REC
    fp = os.environ.get("S8_BLOCK_CHOICE", "")
    try:
        bc = json.load(open(fp))
    except (OSError, ValueError):
        bc = None
    rec = dict(file=fp, scheme=scheme, rule="min(off, pre) per scheme, fixed for the whole grid; pre only if partA ok")
    h31 = scheme == "HERM31_RL"                  # SPEC_9 1: the locked HERM(3,1) has its own partA verdict
    if not bc:
        mode, rec["why"] = "off", "block_choice.json missing or unreadable"
        rec["reason"] = "pre_not_gated"
    elif h31 and "partA_h31_rl_ok" not in bc:
        mode, rec["why"], rec["reason"] = "off", "this block_choice.json predates the locked pre form", "pre_not_built"
    elif h31 and not bc.get("partA_h31_rl_ok"):
        mode, rec["why"], rec["reason"] = "off", "the locked pre form's partA rows did not pass", "pre_not_gated"
    elif not h31 and not bc.get("partA_ok"):
        mode, rec["why"] = "off", "partA not ok on this card: every scheme off"
    elif scheme not in (bc.get("schemes") or {}):
        mode, rec["why"] = "off", "scheme not calibrated"
    else:
        sc = bc["schemes"][scheme]
        mode = sc.get("choice") or "off"
        rec.update(C_off=sc.get("C_off"), C_pre=sc.get("C_pre"), why=sc.get("why"), reason=sc.get("reason"))
    rec["choice"] = mode
    BLOCKS, BLOCKS_SRC, CHOICE_REC = mode, "S8_BLOCK_ALG=auto_min (%s: %s)" % (fp, rec["why"]), rec
    return mode, rec
if BLOCKS not in ("off", "pre", "eig"):
    raise SystemExit("s8_cheap_blocks: S8_BLOCKS must be off | pre | eig (got %r)" % BLOCKS)
EIG_COND_MAX = 1.0e8
EIG_DEFECT_TOL = 1.0e-10
BSUM_MAX = 16


class _NoLed:
    def charge(self, key, k=1):
        pass


# ================================================================================================ fused kernels
class KB:
    """jitted fused kernels; each call charges ONE ledger key (priced alone by cmd_price)"""

    def __init__(self, jax, jnp, led):
        self.jax, self.jnp, self.led = jax, jnp, led
        self._c = {}

    def _get(self, kind, m):
        key = (kind, m)
        if key not in self._c:
            if kind == "bsum":
                def fn(Ms, Vs):
                    return sum((Ms[i] @ Vs[i][..., None])[..., 0] for i in range(m))
            elif kind == "bsum+":
                def fn(Ms, Vs, X):
                    return X + sum((Ms[i] @ Vs[i][..., None])[..., 0] for i in range(m))
            elif kind == "bsum+h":
                jnp = self.jnp

                def fn(Ms, Vs, X):
                    Y = X + sum((Ms[i] @ Vs[i][..., None])[..., 0] for i in range(m))
                    ax = tuple(range(Y.ndim - 1))
                    Ym = jnp.roll(jnp.flip(Y, axis=ax), 1, axis=ax)           # Y(-k)
                    return 0.5 * (Y + jnp.conj(Ym))                          # Hermitian part = FFT(Re(IFFT(Y)))
            elif kind == "csum":
                def fn(c, Vs):
                    return sum(c[i] * Vs[i] for i in range(m))
            elif kind == "dsum":
                def fn(Ds, Vs):
                    return sum(Ds[i] * Vs[i] for i in range(m))
            elif kind == "lev":
                def fn(S, U, F, J, dt):
                    return F - (S @ U[..., None])[..., 0], dt * (J - (S @ F[..., None])[..., 0])
            else:
                raise KeyError(kind)
            self._c[key] = self.jax.jit(fn)
        return self._c[key]

    def bsum(self, Ms, Vs, extra=None, herm=False):
        m = len(Ms)
        if herm:
            self.led.charge("bsum+h[%d]" % m)
            return self._get("bsum+h", m)(tuple(Ms), tuple(Vs), extra)
        if extra is None:
            self.led.charge("bsum[%d]" % m)
            return self._get("bsum", m)(tuple(Ms), tuple(Vs))
        self.led.charge("bsum+[%d]" % m)
        return self._get("bsum+", m)(tuple(Ms), tuple(Vs), extra)

    def csum(self, cs, Vs):
        m = len(Vs)
        self.led.charge("csum[%d]" % m)
        return self._get("csum", m)(self.jnp.asarray(cs, dtype=self.jnp.complex128), tuple(Vs))

    def dsum(self, Ds, Vs):
        m = len(Vs)
        self.led.charge("dsum[%d]" % m)
        return self._get("dsum", m)(tuple(Ds), tuple(Vs))

    def lev(self, S, U, F, J, dt):
        self.led.charge("lev_blk")
        return self._get("lev", 0)(S, U, F, J, float(dt))


def block_price_keys(jax, jnp, S, U, F):
    """name -> callable for cmd_price (every fused kernel shape the runs can charge)"""
    kb = KB(jax, jnp, _NoLed())
    nf = S.shape[-1]
    M = jnp.linalg.inv(jnp.eye(nf, dtype=S.dtype) - 0.01 * S)
    D = jnp.ones(U.shape, dtype=U.dtype) * 0.5
    keys = {}
    for m in range(1, BSUM_MAX + 1):
        keys["bsum[%d]" % m] = (lambda m=m: kb.bsum((M,) * m, (U,) * m))
        keys["csum[%d]" % m] = (lambda m=m: kb.csum([0.5] * m, (U,) * m))
        keys["dsum[%d]" % m] = (lambda m=m: kb.dsum((D,) * m, (U,) * m))
    for m in range(1, 5):
        keys["bsum+[%d]" % m] = (lambda m=m: kb.bsum((M,) * m, (U,) * m, extra=F))
        keys["bsum+h[%d]" % m] = (lambda m=m: kb.bsum((M,) * m, (U,) * m, extra=F, herm=True))
    keys["lev_blk"] = lambda: kb.lev(S, U, F, U, 0.01)
    keys["gather_bad"] = lambda: U.at[0].set(F[0])
    return keys


def _polyval(cs, X):
    out = 0.0 * X + float(cs[-1])
    for c in reversed(cs[:-1]):
        out = out * X + float(c)
    return out


# ================================================================================================ the member (pre / eig)
def hermfast_class():
    import s8_cheap as SC

    class HermFast(SC.HermRP):
        """S8_BLOCKS 'pre' / 'eig' of SC.HermRP: same rules, same iteration; the block algebra of SPEC_2 1.1 - 1.3"""

        def __init__(self, *args, mode="pre", **kw):
            super().__init__(*args, **kw)
            assert mode in ("pre", "eig"), mode
            self.mode = mode
            self.kb = KB(self.jax, self.jnp, self.led)
            self.eig = None

        def setup(self, dt):
            fresh = dt not in self.mats
            M = super().setup(dt)
            if fresh:
                t1 = time.perf_counter()
                jW = sorted(j for j in M["W"] if j <= 0)
                jD = sorted(j for j in M["Wd"] if j <= 0)
                M["hist_M"] = [M["P"]] + [M["W"][j] for j in jW] + [M["Wd"][j] for j in jD]
                M["hist_K"] = [("U", 0)] + [("N", j) for j in jW] + [("D", j) for j in jD]
                M["pred_M"] = [M["W"][1], M["Wd"][1]]
                M["pass_M"] = [M["pf"], M["pj"], M["pu"]]
                if self.mode == "eig":
                    self._eig_setup(dt, M)
                self.jax.block_until_ready(M["hist_M"][0])
                self.setup_log[-1]["blocks_%s_wall_s" % self.mode] = time.perf_counter() - t1
            return M

        def _eig_setup(self, dt, M):
            import numpy as np
            jnp = self.jnp
            if self.eig is None:
                t1 = time.perf_counter()
                S = np.asarray(self.L.S)
                sh = S.shape
                A = S.reshape(-1, sh[-1], sh[-1])
                lam, V = np.linalg.eig(A)
                cond = np.linalg.cond(V)
                ok = np.isfinite(cond) & (cond <= EIG_COND_MAX)
                Vi = np.where(ok[:, None, None], np.linalg.inv(np.where(ok[:, None, None], V, np.eye(sh[-1]))), 0.0)
                rec = np.einsum("bij,bj,bjk->bik", V, lam, Vi)
                nA = np.maximum(np.linalg.norm(A, axis=(1, 2)), 1e-300)
                defect = np.where(ok, np.linalg.norm(rec - A, axis=(1, 2)) / nA, np.inf)
                bad = (~ok) | (defect > EIG_DEFECT_TOL)
                bad_idx = np.nonzero(bad)[0]
                V, Vi = V.copy(), Vi.copy()
                V[bad_idx] = 0.0                       # the eig path contributes 0 there; the 'pre' subset is written in
                Vi[bad_idx] = 0.0
                lam = np.where(bad[:, None], 0.0, lam)
                self.eig = dict(lam=lam.reshape(sh[:-1]), V=jnp.asarray(V.reshape(sh)), Vi=jnp.asarray(Vi.reshape(sh)),
                                n_bad=int(bad.sum()), n_k=int(A.shape[0]),
                                max_cond_good=float(np.max(cond[~bad])) if (~bad).any() else None,
                                max_defect_good=float(np.max(defect[~bad])) if (~bad).any() else None,
                                wall_s=time.perf_counter() - t1)
                if len(bad_idx):
                    self.eig["bad_nd"] = tuple(jnp.asarray(ix) for ix in np.unravel_index(bad_idx, sh[:-2]))
            m = self.m
            X = dt * self.eig["lam"]
            Ex = _polyval(m["E"], X)

            def w(cs, scale):
                return jnp.asarray(scale * _polyval(cs, X) / Ex)
            jW = sorted(j for j in M["W"] if j <= 0)
            jD = sorted(j for j in M["Wd"] if j <= 0)
            M["eig_D"] = [w(m["P"], 1.0)] + [w(m["EW"][j], dt) for j in jW] + [w(m["EWd"][j], dt) for j in jD]
            if self.eig["n_bad"]:
                ix = self.eig["bad_nd"]
                M["hist_M_bad"] = [A[ix] for A in M["hist_M"]]

        def _ecoords(self, lv):
            if "eU" not in lv:
                Vi, ft = self.eig["Vi"], self.ft
                lv["eU"], lv["eN"], lv["eD"] = ft.bm(Vi, lv["U"]), ft.bm(Vi, lv["N"]), ft.bm(Vi, lv["D"])
            return lv

        # ---- hooks (see HermRP)
        def level(self, u, dt, fu=None, U=None):
            ft = self.ft
            if fu is None:
                fu = self.f(u)
            jf = self.jf_fd(u, fu)
            if U is None:
                U = ft.fwd(u)
            N, D = self.kb.lev(ft.S, U, ft.fwd(fu), ft.fwd(jf), dt)
            return dict(u=u, N=N, D=D, U=U)

        def _rhist(self, M, lev):
            vecs = [lev(j)[k] for k, j in M["hist_K"]]
            if self.mode == "pre":
                return dict(rhat=self.kb.bsum(M["hist_M"], vecs))
            evs = [self._ecoords(lev(j))["e" + k] for k, j in M["hist_K"]]
            rhat = self.ft.bm(self.eig["V"], self.kb.dsum(M["eig_D"], evs))
            if self.eig["n_bad"]:
                ix = self.eig["bad_nd"]
                sub = self.kb.bsum(M["hist_M_bad"], [v[ix] for v in vecs])
                self.led.charge("gather_bad")
                rhat = rhat.at[ix].set(sub)
            return dict(rhat=rhat)

        def _predict(self, M, lev, ctx):
            if self.pred == "part1":
                NP, DP = (self.kb.csum([c for c, k, j in cs], [lev(j)[k] for c, k, j in cs]) for cs in self.pred_c)
            else:
                vs = [lev(0)["N"], lev(-1)["N"], lev(-2)["N"], lev(0)["D"], lev(-1)["D"], lev(-2)["D"]]
                NP = self.kb.csum((-18.0, 9.0, 10.0, 9.0, 18.0, 3.0), vs)
                DP = self.kb.csum((-57.0, 24.0, 33.0, 24.0, 57.0, 10.0), vs)
            ctx["U"] = self.kb.bsum(M["pred_M"], [NP, DP], extra=ctx["rhat"], herm=True)
            return self.ft.inv(ctx["U"])

        def _pass(self, M, u, fu, jf, ctx):
            ft = self.ft
            ctx["U"] = self.kb.bsum(M["pass_M"], [ft.fwd(fu), ft.fwd(jf), ctx["U"]], extra=ctx["rhat"], herm=True)
            return ft.inv(ctx["U"])

        def _accept(self, u, dt, ctx):
            return self.level(u, dt, U=ctx["U"])

        def _indicator(self, M, new, lev):
            m = self.m
            cs = list(m["eta_N"].values()) + list(m["eta_D"].values())
            vs = ([(new if j == 1 else lev(j))["N"] for j in m["eta_N"]] +
                  [(new if j == 1 else lev(j))["D"] for j in m["eta_D"]])
            return self.norm(self.ft.inv(self.ft.bm(M["chi"], self.kb.csum(cs, vs))))

        def eig_record(self):
            if not self.eig:
                return None
            return {k: v for k, v in self.eig.items() if k in ("n_bad", "n_k", "max_cond_good", "max_defect_good", "wall_s")}
    return HermFast


# ================================================================================================ comparators (1.4)
class _FBase:
    def __init__(self, prob, L):
        import s8_cheap as SC
        self.p, self.L, self.jnp, self.jax = prob, L, L.jnp, L.jax
        self.led = SC.Led()
        self.ft = SC.FT(L, self.led, int(L.uP.size))
        self.kb = KB(self.jax, self.jnp, self.led)
        self.mats, self.setup_log = {}, []
        self.c = {"n_f": 0, "n_steps": 0}
        self.I = self.jnp.eye(L.S.shape[-1], dtype=L.S.dtype)

    def f(self, u):
        self.led.charge("f")
        self.c["n_f"] += 1
        return self.p.f(u, 0.0)

    def B(self, g, h):
        return self.jnp.linalg.inv(self.I - complex(g) * float(h) * self.L.S)


class FLMS(_FBase):
    """SBDF-k and Adams-Pade in Fourier space: U^+ = sum_j A_j U^_j + sum_j B_j F^_j (one fused kernel)"""

    def __init__(self, prob, L, method):
        super().__init__(prob, L)
        import s8_methods as SM
        self.ref = SM.make(method, prob)                # coefficients only; never stepped
        self.name = self.ref.name + "_F"
        self.steps_needed, self.order = self.ref.steps_needed, self.ref.order

    def setup(self, h):
        if h in self.mats:
            return self.mats[h]
        t1 = time.perf_counter()
        S, I, r, k = self.L.S, self.I, self.ref, self.steps_needed
        if hasattr(r, "alpha"):
            Bm = self.B(r.g, h)
            A = [r.g * (Bm @ (-r.alpha[j] * I - h * r.beta[j] * S)) for j in range(1, k + 1)]
            Bf = [r.g * h * r.beta[j] * Bm for j in range(1, k + 1)]
        else:
            A = [0.0 * S for _ in range(k)]
            Bf = [0.0 * S for _ in range(k)]
            p = r.p_steps
            for pl in r.poles:
                gs = [(pl["g"], pl["a"], pl["b"])]
                if pl["pair"]:
                    gs.append((complex(pl["g"]).conjugate(), complex(pl["a"]).conjugate(),
                               [complex(x).conjugate() for x in pl["b"]]))
                for g, a, b in gs:
                    Bm = self.B(g, h)
                    for j in range(k):
                        c = sum(b[kk] * ((-1) ** j) * math.comb(kk, j) for kk in range(j, p))
                        A[j] = A[j] + Bm @ ((a if j == 0 else 0.0) * I - h * c * S)
                        Bf[j] = Bf[j] + h * c * Bm
        M = dict(Ms=A + Bf)
        self.jax.block_until_ready(M["Ms"][0])
        self.setup_log.append(dict(h=float(h), wall_s=time.perf_counter() - t1, n_blocks=len(M["Ms"])))
        self.mats[h] = M
        return M

    def init_history(self, levels):
        lv = levels[-self.steps_needed:]
        keep = self.led.comp
        self.led.comp = "start"
        try:
            self.H = [(t, u, self.ft.fwd(u), self.ft.fwd(self.f(u))) for (t, u) in reversed(lv)]
        finally:
            self.led.comp = keep
        self.c_start = dict(self.c)
        self.c = {"n_f": 0, "n_steps": 0}
        return self.H[0][0], self.H[0][1]

    def step(self, h):
        M = self.setup(h)
        U1 = self.kb.bsum(M["Ms"], [x[2] for x in self.H] + [x[3] for x in self.H])
        u1 = self.ft.inv(U1)
        self.H = [(self.H[0][0] + h, u1, U1, self.ft.fwd(self.f(u1)))] + self.H[:self.steps_needed - 1]
        self.c["n_steps"] += 1
        return u1


class FARK(_FBase):
    """ARK4 / ARK5 in Fourier space"""

    def __init__(self, prob, L, method):
        super().__init__(prob, L)
        if method == "ARK4":
            from integrators.baseline import ark4 as A4
            self.G, self.AE, self.AI, self.BW, self.S = A4.G, A4.AE, A4.AI, A4.BW, A4.S
        else:
            import s8_methods as SM
            R = SM.ARK5
            self.G, self.AE, self.AI, self.BW, self.S = R.G, R.AE, R.AI, R.BW, R.S
        self.name = method + "_F"
        self.Uh = None

    def setup(self, h):
        if h in self.mats:
            return self.mats[h]
        t1 = time.perf_counter()
        Bm = self.B(self.G, h)
        M = dict(B=Bm, BS=Bm @ self.L.S)
        self.jax.block_until_ready(M["BS"])
        self.setup_log.append(dict(h=float(h), wall_s=time.perf_counter() - t1))
        self.mats[h] = M
        return M

    def step(self, un, t, h):
        M = self.setup(h)
        ft, kb = self.ft, self.kb
        Un = self.Uh if self.Uh is not None else ft.fwd(un)
        Us, Fs = [Un], [ft.fwd(self.f(un))]
        for i in range(1, self.S):
            a = kb.csum([1.0] + [h * self.AE[i][j] for j in range(i)], [Un] + Fs[:i])
            b = kb.csum([h * (self.AI[i][j] - self.AE[i][j]) for j in range(i)], Us[:i])
            Ui = kb.bsum([M["B"], M["BS"]], [a, b])
            Us.append(Ui)
            Fs.append(ft.fwd(self.f(ft.inv(Ui))))
        self.Uh = kb.csum([1.0] + [h * self.BW[i] for i in range(self.S)], [Un] + Fs)
        self.c["n_steps"] += 1
        return ft.inv(self.Uh)


def etd_fast_class():
    import s8_cheap as SC

    class ETDRK4F(SC.ETDRK4):
        """ETDRK4, stage values in Fourier space, U^_(n+1) carried"""

        def __init__(self, prob, L):
            super().__init__(prob, L)
            self.kb = KB(self.jax, self.jnp, self.led)
            self.Uh = None
            self.negS = -L.S

        def NU(self, U, u=None):
            ft = self.ft
            self.led.charge("f")
            self.c["n_f"] += 1
            fu = self.p.f(ft.inv(U) if u is None else u, 0.0)
            return self.kb.bsum([self.negS], [U], extra=ft.fwd(fu))

        def step(self, u, t, h):
            M = self.setup(h)
            ft, kb = self.ft, self.kb
            V = self.Uh if self.Uh is not None else ft.fwd(u)
            Nv = self.NU(V, u)
            E2V = ft.bm(M["E2"], V)
            Ah = kb.bsum([M["Q"]], [Nv], extra=E2V)
            Na = self.NU(Ah)
            Bh = kb.bsum([M["Q"]], [Na], extra=E2V)
            Nb = self.NU(Bh)
            Ch = kb.bsum([M["E2"], M["Q"]], [Ah, kb.csum([2.0, -1.0], [Nb, Nv])])
            Nc = self.NU(Ch)
            self.Uh = kb.bsum([M["E"], M["f1"], M["f2"], M["f3"]], [V, Nv, kb.csum([2.0, 2.0], [Na, Nb]), Nc])
            self.c["n_steps"] += 1
            return ft.inv(self.Uh)
    return ETDRK4F
