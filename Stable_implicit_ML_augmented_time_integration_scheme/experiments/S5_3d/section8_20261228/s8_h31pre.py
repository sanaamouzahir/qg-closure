"""s8_h31pre.py -- SPEC_9 1: the pre-solved weight-block form ('pre') of LOCKED HERM(3,1) (rule set RL: rhem3 g10p,
quintic predictor with the rational fallback, stop rule v3, exit rule, halving fallback) on a CONSTANT linear part
(L_ref, L_D).  ADDITIVE: rhem3 / hermlocked are not edited; install(sch) patches three methods of ONE scheme instance.

What changes (and only this): every evaluation of the scheme's form
        einv( sum_parts  hornerX(h, comb(terms)) )          terms = [(coeffs p, vector v, scalar s)]
i.e.  E(X)^-1 sum_terms s p(X) v,  X = h L,  is computed in Fourier space with blocks solved once per (L, h, p):
        B_p(k) = Einv(k) p(h S(k)),   Einv(k) = C1 (I - G1 h S)^-1 + C2 (I - G2 h S)^-1 + conj(C2) (I - conj(G2) h S)^-1
(the last two = the Fourier form of rhem3's 2 Re[C2 (I - G2 h L)^-1 v] for real v, since S(-k) = conj S(k)), so
        einv(...) = IFFT( sum_v M_v FFT(v) ),  M_v = sum over the terms of v of s B_p.
Each distinct vector is transformed once (cached by identity while referenced); a part that recurs with the same vectors
and coefficients (the history part r, re-formed by setup() at every pass) is summed once and reused.  Mathematically
identical to the locked operations; round-off differs (re-association), hence the gate (same passes at every step, final
state within max(1e-11, 2 x the locked path's own round-off floor)).

Every other use is unchanged: comb() is lazy and materialises with the ORIGINAL code (and charges) the moment anything
other than hornerX reads it; hornerX() of a non-lazy list and einv() of an array run the original code; a lazy polynomial
used anywhere else raises (fail loud).  Charges in pre: 'fft' per new transform, 'bsum[m]' / 'bsum+[m]' per fused
kernel, 'ifft' per result, 'caxpy' when cached parts are added; block set-up is outside the ledger (wall recorded).
"""
import time


class LazyComb:
    """the result of scheme._comb(terms), not yet computed; reading it (index / len / iter) computes the original list"""

    def __init__(self, sch, terms):
        self.sch, self.terms, self._v = sch, [(tuple(float(c) for c in p), v, s) for p, v, s in terms], None

    def _real(self):
        if self._v is None:
            self._v = self.sch._h31pre_orig_comb(self.terms_orig())
        return self._v

    def terms_orig(self):
        return [(list(p), v, s) for p, v, s in self.terms]

    def __getitem__(self, i):
        return self._real()[i]

    def __len__(self):
        return len(self._real())

    def __iter__(self):
        return iter(self._real())


class LazyPoly:
    """sum over parts of hornerX(h, comb(terms)): parts = [terms], each term (p, v, s)"""

    def __init__(self, h, parts):
        self.h, self.parts = float(h), parts

    def __add__(self, other):
        if not isinstance(other, LazyPoly) or other.h != self.h:
            raise TypeError("s8_h31pre: a lazy E^-1 argument is combined with a non-lazy value (%s)" % type(other).__name__)
        return LazyPoly(self.h, self.parts + other.parts)

    def __radd__(self, other):
        raise TypeError("s8_h31pre: a lazy E^-1 argument is combined with a non-lazy value (%s)" % type(other).__name__)

    def __mul__(self, other):
        raise TypeError("s8_h31pre: a lazy E^-1 argument is used outside einv")
    __rmul__ = __sub__ = __rsub__ = __neg__ = __mul__


class Pre:
    def __init__(self, sch):
        import s8_cheap as SC
        import s8_cheap_blocks as BK
        from integrators.scheme import rhem3 as R3
        self.sch, self.R3 = sch, R3
        self.SC, self.BK = SC, BK
        self.ft = {}                         # id(L) -> FT
        self.kb = None
        self.einv_blk = {}                   # (id L, h) -> Einv(k)
        self.pblk = {}                       # (id L, h, p) -> B_p
        self.mblk = {}                       # (id L, h, ((p, s), ...)) -> M_v
        self.vhat = {}                       # id(v) -> (v, V^)
        self.part = {}                       # part key -> (vectors kept alive, R^)
        self.setup_log = []
        self.n = dict(einv_lazy=0, einv_array=0, comb_materialised=0, fft=0, part_reuse=0)

    # ------------------------------------------------------------------------------------------- blocks (set-up)
    def _L(self):
        L = self.sch.L
        if not hasattr(L, "S"):
            raise RuntimeError("s8_h31pre: the scheme's L has no symbol S (not a constant L_ref / L_D): pre refused")
        return L

    def _ftk(self, L):
        f = self.ft.get(id(L))
        if f is None or f[0] is not L:
            f = (L, self.SC.FT(L, self.sch.led, int(L.uP.size)))
            self.ft[id(L)] = f
            if self.kb is None:
                self.kb = self.BK.KB(L.jax, L.jnp, self.sch.led)
        return f[1]

    def _einv(self, L, h):
        k = (id(L), h)
        if k not in self.einv_blk:
            jnp, R3 = L.jnp, self.R3
            t1 = time.perf_counter()
            I = jnp.eye(L.nf, dtype=L.S.dtype)
            X = h * L.S
            g2c = complex(R3.G2).conjugate()
            c2 = complex(R3.C2)
            E = (float(R3.C1) * jnp.linalg.inv(I - float(R3.G1) * X) + c2 * jnp.linalg.inv(I - complex(R3.G2) * X)
                 + c2.conjugate() * jnp.linalg.inv(I - g2c * X))
            L.jax.block_until_ready(E)
            self.einv_blk[k] = E
            self.setup_log.append(dict(what="Einv", h=h, wall_s=time.perf_counter() - t1))
        return self.einv_blk[k]

    def _pb(self, L, h, p):
        k = (id(L), h, p)
        if k not in self.pblk:
            jnp = L.jnp
            t1 = time.perf_counter()
            X = h * L.S
            I = jnp.eye(L.nf, dtype=L.S.dtype)
            P = float(p[-1]) * I
            for c in reversed(p[:-1]):
                P = X @ P + float(c) * I
            B = self._einv(L, h) @ P
            L.jax.block_until_ready(B)
            self.pblk[k] = B
            self.setup_log.append(dict(what="B_p", h=h, deg=len(p) - 1, wall_s=time.perf_counter() - t1))
        return self.pblk[k]

    def _mb(self, L, h, ps):
        k = (id(L), h, ps)
        if k not in self.mblk:
            M = None
            for p, s in ps:
                B = complex(s) * self._pb(L, h, p) if s != 1.0 else self._pb(L, h, p)
                M = B if M is None else M + B
            self.mblk[k] = M
        return self.mblk[k]

    # ------------------------------------------------------------------------------------------- transforms
    def _fwd(self, ft, v):
        e = self.vhat.get(id(v))
        if e is not None and e[0] is v:
            return e[1]
        V = ft.fwd(v)                                    # charges 'fft'
        self.n["fft"] += 1
        if len(self.vhat) > 48:
            self.vhat.clear()
        self.vhat[id(v)] = (v, V)
        return V

    @staticmethod
    def _group(terms):
        """terms -> [(v, ((p, s), ...))] grouped by vector identity, first-seen order"""
        out, idx = [], {}
        for p, v, s in terms:
            i = idx.get(id(v))
            if i is None:
                idx[id(v)] = len(out)
                out.append((v, [(p, float(s))]))
            else:
                out[i][1].append((p, float(s)))
        return [(v, tuple(ps)) for v, ps in out]

    def _pkey(self, L, h, g):
        return (id(L), h, tuple((id(v), ps) for v, ps in g))

    def einv_lazy(self, lp):
        L = self._L()
        ft = self._ftk(L)
        h = lp.h
        groups = [self._group(t) for t in lp.parts]
        extra, todo = [], []
        for g in groups:
            k = self._pkey(L, h, g)
            hit = self.part.get(k)
            if hit is not None and all(a is b for a, (b, _) in zip(hit[0], g)):
                extra.append(hit[1])
                self.n["part_reuse"] += 1
            else:
                todo.append((k, g))
        # every part but the last new one is summed alone and kept (it recurs: the history part r of setup())
        for k, g in todo[:-1]:
            R = self.kb.bsum([self._mb(L, h, ps) for _, ps in g], [self._fwd(ft, v) for v, _ in g])
            self.part[k] = ([v for v, _ in g], R)
            extra.append(R)
        X = None
        if len(extra) > 1:
            X = ft.comb([(1.0, R) for R in extra])        # charges caxpy
        elif extra:
            X = extra[0]
        if todo:
            k, g = todo[-1]
            Ms, Vs = [self._mb(L, h, ps) for _, ps in g], [self._fwd(ft, v) for v, _ in g]
            Y = self.kb.bsum(Ms, Vs) if X is None else self.kb.bsum(Ms, Vs, extra=X)
            if len(lp.parts) == 1:
                self.part[k] = ([v for v, _ in g], Y)
        else:
            Y = X
        if len(self.part) > 16:
            self.part.clear()
        self.n["einv_lazy"] += 1
        return ft.inv(Y)                                 # charges 'ifft' (real part: the exact result is real)


def install(sch):
    """patch ONE locked scheme instance (rhem3.RHEM3) to the pre form; returns the Pre object (counts, set-up log)"""
    if getattr(sch, "_h31pre", None) is not None:
        return sch._h31pre
    pre = Pre(sch)
    orig_comb, orig_horner, orig_einv = sch._comb, sch._hornerX, sch.einv
    sch._h31pre_orig_comb = orig_comb

    def _comb(terms):
        return LazyComb(sch, terms)

    def _hornerX(h, cs):
        if isinstance(cs, LazyComb) and cs._v is None:
            return LazyPoly(h, [cs.terms])
        if isinstance(cs, LazyComb):
            pre.n["comb_materialised"] += 1
        return orig_horner(h, list(cs))

    def materialise(lp):
        """the ORIGINAL operations of a lazy argument (another denominator than Q23: the start members' E3)"""
        pre.n["lazy_materialised"] = pre.n.get("lazy_materialised", 0) + 1
        out = None
        for t in lp.parts:
            y = orig_horner(lp.h, orig_comb([(list(p_), v_, s_) for p_, v_, s_ in t]))
            out = y if out is None else out + y
        return out

    def einv(v, dt, tan=False):
        if isinstance(v, LazyPoly) and (getattr(sch, "_den", None) != "Q23" or tan):
            return orig_einv(materialise(v), dt, tan)
        if isinstance(v, LazyPoly):
            if float(dt) != v.h:
                raise ValueError("s8_h31pre: einv step %r != the lazy argument's h %r" % (dt, v.h))
            sch._audit_row(sch._role())["actions"] += 1      # the locked bookkeeping of one E^-1 action
            sch.cnt.d["n_actions"] += 1
            return pre.einv_lazy(v)
        pre.n["einv_array"] += 1
        return orig_einv(v, dt, tan)

    sch._comb, sch._hornerX, sch.einv = _comb, _hornerX, einv
    sch._h31pre = pre
    return pre


def record(sch):
    pre = getattr(sch, "_h31pre", None)
    if pre is None:
        return None
    return dict(mode="pre", counts=dict(pre.n), n_blocks=len(pre.pblk), n_einv_blocks=len(pre.einv_blk),
                setup_wall_s=sum(x["wall_s"] for x in pre.setup_log), n_setup=len(pre.setup_log))
