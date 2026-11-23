"""alt_passes.py -- the 23 Nov alternatives on ONE locked 3-D scheme instance (HERM lock6), installed BESIDE the production
code and BESIDE eq_passes (nothing edited): every variant is a WRAPPER of a full-step pass loop that changes only the
starting iterate u0 of the attempt, then hands over to the loop underneath -- rhem3's own loop (HERM) or eq_passes'
Anderson loop (imported: one source).  Installed before hermlocked.install, so the lock's exit rule B 19 wraps every
variant exactly as it wraps HERM.

Variants ('kind:args'; anything else goes to eq_passes.install unchanged, e.g. 'aa:3', 'herm'):
  u0mem:a        NET-FREE starting-guess memory: u0 = u_Q + a * (u_acc - u_Q)(previous full step, same dt, accepted from
                 a quintic start).  The predictor error the scheme measured one step ago is reused; charged 4 axpy
                 (the memory, u0, the guard's two differences).
  aa_u0mem:m     the same (a = 1) on top of Anderson depth m (eq_passes 'aa')
  aa_u0:m:f      CEILING: Anderson depth m + the oracle starting guess u0 = u_Q + (1 - 1/f)(u* - u_Q) (eq_passes' oracle_u0
                 conventions: uncharged shadow u*, L re-formed at u0 uncharged, one net call + 2 axpy charged)
  rec:s:c        arm F data: HERM unchanged (bit for bit); on every s-th quintic-start attempt (at most c per run) the
                 uncharged shadow u* is solved and one training record is written (alt_rec)
  nn1:K          arm F at run time: u0 = u_Q + sQ sigma_t net(X) (alt_rec.start), net K in {F, Fm} from the environment
                 (ALT_NN1_<K> = its checkpoint folder); charged: one net call (ledger nn[<name>], priced at the case's
                 measured net price), the feature build as the key feat[pred_channels3] (excluded from the cost by the
                 standing rule), 3 axpy (u0 + the guard) (+ 1 axpy for the memory of 'Fm')
  aa_nn1:m:K     the same on top of Anderson depth m: the net + Anderson hybrid
What every wrapper does NOT do: it never re-forms L for a real (non-oracle) variant.  Pass 0 runs under the caller's L at
u_Q, already charged, exactly as HERM's pass 0; from pass 1 on L is at the iterate as in HERM.  No uncharged work.
A changed start is used only when the attempt's u0 IS the quintic predictor (first step after the start, guard
replacements and retries from other starts run as HERM) and it passes the guard: finite, admissible, |u0 - u_Q| <=
|u_Q - u_n| (the correction never exceeds the step's own increment); else u_Q (counted).
Record only (uncharged norms): per attempt e_plain = |u_acc - u_Q|, e_used = |u_acc - u0|, f = e_plain / e_used
(sch.alt_log; the realised factor of spec T1c with the accepted state in place of u*).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (os.path.join(os.path.dirname(HERE), "v2_trainer_20261122"), os.path.join(os.path.dirname(HERE), "eqerr_20261122"),
           HERE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import eq_passes as EP  # noqa: E402
import alt_rec as AR  # noqa: E402

KINDS = ("u0mem", "aa_u0mem", "aa_u0", "rec", "nn1", "aa_nn1")


def parse(variant):
    """-> (kind, dict) for this module's kinds; (None, None) for everything eq_passes owns"""
    k, _, v = str(variant or "").partition(":")
    if k not in KINDS:
        return None, None
    a = v.split(":") if v else []
    try:
        if k == "u0mem":
            return k, dict(alpha=float(a[0]), aa=0)
        if k == "aa_u0mem":
            return k, dict(alpha=1.0, aa=int(a[0]))
        if k == "aa_u0":
            f = float(a[1])
            if f < 1.0:
                raise ValueError("f >= 1")
            return k, dict(aa=int(a[0]), f=f)
        if k == "rec":
            return k, dict(stride=max(1, int(a[0])), cap=int(a[1]), aa=0)
        if k == "nn1":
            return k, dict(net=_kind(a[0]), aa=0)
        return k, dict(aa=int(a[0]), net=_kind(a[1]))
    except (IndexError, ValueError) as ex:
        raise ValueError("bad variant %r (%s)" % (variant, ex))


def _kind(s):
    if s not in AR.KINDS:
        raise ValueError("net kind %r not in %s" % (s, sorted(AR.KINDS)))
    return s


def tag(variant):
    k, _ = parse(variant)
    if k is None:
        return EP.tag(variant)
    return str(variant).replace(":", "_").replace(".", "p").replace("-", "m")


# ---------------------------------------------------------------------------------------------- the net's guess
class NN1Guess(object):
    """the trained starting-guess net at run time (jax): features by the Step-1 builder, input by alt_rec.assemble"""

    def __init__(self, sch, net):
        self.net, self.meta = net, net.meta["alt_norm"]
        self.mem = AR.KINDS[self.meta["kind"]]["mem"]
        self.fl = sch.fields
        self.name = "nn1_" + self.meta["kind"]

    def guess(self, sch, s, mem_e):
        from ml3d import features3d as F3
        xp, fl = sch.p.xp, self.fl

        def build():
            x, c, sQ = F3.pred_channels3(s["uq"], s["um"], s["un"], s["fq"], s["fm"], s["fn"], s["h"], fl.kappa(s["un"]),
                                         fl.speed(s["un"]), fl.dx, consts=None, xp=xp)
            m = None if (mem_e is None or not self.mem) else mem_e / AR._bx(xp, sQ, mem_e)
            return AR.assemble(x, c, m, m is not None, self.meta, xp), sQ
        # charged as eq_passes charges its oracle (the proven path on the HERM arm): one feature-build key (excluded from
        # the cost by the standing rule, hl_v2price.excluded_key) and one net call (priced at the case's measured price)
        sch.led.charge("feat[pred_channels3]", 1)
        sch.led.charge("nn[%s]" % self.name, 1)
        with sch.led.suppress():
            X, sQ = build()
            y = self.net.infer(X)
        return AR.start(s["uQ"], sQ, y, self.meta, xp)


def load_guess(sch, kind):
    from ml3d.g7 import models as Mo
    d = os.environ.get("ALT_NN1_" + kind)
    if not d:
        raise ValueError("ALT_NN1_%s (the %s checkpoint folder) is not set" % (kind, kind))
    net = Mo.load_net(d)
    if (net.meta.get("alt_norm") or {}).get("kind") != kind:
        raise ValueError("%s is not a %s starting-guess net" % (d, kind))
    return NN1Guess(sch, net)


# ---------------------------------------------------------------------------------------------- the recorder
class Recorder(object):
    """arm F data: writes alt_rec records under ALT_REC_DIR (one run = one folder); budget by v2_budget on ALT_REC_RUN"""

    def __init__(self, sch, stride, cap, out=None, featfn=None, budget_run=None):
        self.stride, self.cap, self.out = int(stride), int(cap), out or os.environ.get("ALT_REC_DIR")
        if not self.out:
            raise ValueError("ALT_REC_DIR is not set")
        self.featfn = featfn or self._feat
        self.budget_run = budget_run or os.environ.get("ALT_REC_RUN")
        self.fl = sch.fields
        self.seen, self.n, self.stopped, self.rows = 0, 0, None, []

    def _feat(self, sch, s):
        from ml3d import features3d as F3
        return F3.pred_channels3(s["uq"], s["um"], s["un"], s["fq"], s["fm"], s["fn"], s["h"], self.fl.kappa(s["un"]),
                                 self.fl.speed(s["un"]), self.fl.dx, consts=None, xp=sch.p.xp)

    def want(self):
        self.seen += 1
        return self.stopped is None and self.n < self.cap and (self.seen - 1) % self.stride == 0

    def write(self, sch, s, ustar, sinfo, mem_e, tn1):
        import numpy as np
        with sch.led.suppress():                         # record only: nothing here is charged (HERM bit for bit)
            return self._write(np, sch, s, ustar, sinfo, mem_e, tn1)

    def _write(self, np, sch, s, ustar, sinfo, mem_e, tn1):
        p = sch.p
        x, c, sQ = self.featfn(sch, s)
        sQn = np.asarray(sQ, np.float64)
        e = ustar - s["uQ"]
        b = sQn.reshape((sQn.size,) + (1,) * (np.ndim(e) - 1)) if np.ndim(e) > 1 else sQn
        t = np.asarray(e, np.float64) / b
        m = np.zeros_like(t) if mem_e is None else np.asarray(mem_e, np.float64) / b
        e0 = float(p.norm(e))
        need = AR.need_bytes(t.shape[1:] if t.ndim > 1 else t.shape)
        if self.budget_run:
            import v2_budget as VB
            ok, info = VB.check(self.budget_run, need)
            if not ok:
                self.stopped = info
                return None
        path = os.path.join(self.out, "rec_%04d.npz" % self.n)
        try:
            AR.write(path, x, m, t, AR.ws_of(getattr(p, "w", None), sQn, t.shape), c, sQn,
                     has_mem=int(mem_e is not None), h=float(s["h"]), t1=float(tn1), e0=e0,
                     e_mem=(float(p.norm(e - mem_e)) if mem_e is not None else float("nan")),
                     nu=1.0 + float(p.norm(s["uQ"])), shadow_passes=int(sinfo["passes"]),
                     shadow_nd=float(sinfo["nd_last"]))
        except OSError as ex:
            import v2_budget as VB
            if not VB.is_quota_error(ex):
                raise
            self.stopped = dict(why="quota error %s" % ex)
            return None
        self.n += 1
        self.rows.append(dict(i=self.n - 1, t1=float(tn1), h=float(s["h"]), e0=e0, has_mem=int(mem_e is not None)))
        return path


# ---------------------------------------------------------------------------------------------- the wrapper
def _same(xp, a, b):
    return a is b or (getattr(a, "shape", None) == getattr(b, "shape", None) and bool(xp.all(a == b)))


def make(sch, kind, a, guess=None, recorder=None):
    """the replacement of sch._passes_v3 (bound closure) + the quintic kernel tap; returns the wrapper"""
    p, xp = sch.p, sch.p.xp
    base = EP.make_passes(sch, "aa", a["aa"]) if a.get("aa") else sch._passes_v3
    S = dict(stash=None, mem=None)
    sch.alt_log = []
    cnt = sch.alt_cnt = dict(attempts=0, quintic=0, used=0, guard_fb=0, no_mem=0, nn_calls=0, u0_calls=0, shadow_ok=0,
                             shadow_fail=0, records=0, rec_shadow_fail=0)
    k0 = sch._kern["quintic"]

    def quintic(uq, fq, um, fm, un, fn, h, w):
        out = k0(uq, fq, um, fm, un, fn, h, w)
        S["stash"] = dict(uq=uq, fq=fq, um=um, fm=fm, un=un, fn=fn, h=h, uQ=out)
        return out
    sch._kern = dict(sch._kern, quintic=quintic)         # this instance's kernel table only

    def mem_of(h, tn1):
        m = S["mem"]
        if m is None or abs(m["h"] - float(h)) > 1e-12 * abs(float(h)) or \
                abs(float(tn1) - (m["t1"] + m["h"])) > 1e-9 * abs(float(h)):
            return None
        return m["e"]

    def guard(u, uQ, un):
        if not bool(xp.all(xp.isfinite(u))) or not p.admissible(u):
            return False
        return float(p.norm(u - uQ)) <= float(p.norm(uQ - un))

    def _passes_v3(u0, st, Sd, setup, G, un, h, tn1, theta, attempt):
        n = EP.R3._size(u0)
        cnt["attempts"] += 1
        s = S["stash"]
        isq = s is not None and _same(xp, u0, s["uQ"])
        u, used, ent = u0, False, dict(t1=float(tn1), h=float(h), attempt=attempt, quintic=bool(isq))
        if isq:
            cnt["quintic"] += 1
            me = mem_of(h, tn1)
            cand = None
            if kind in ("u0mem", "aa_u0mem"):
                if me is None:
                    cnt["no_mem"] += 1
                else:
                    cand = u0 + float(a["alpha"]) * me
                    sch._V("axpy", n, 2)                 # the memory e = u_acc - u_Q of the last step + this u0
            elif kind in ("nn1", "aa_nn1"):
                cand = guess.guess(sch, s, me)
                cnt["nn_calls"] += 1
                sch._V("axpy", n, 2 if (me is not None and getattr(guess, "mem", False)) else 1)
            elif kind == "aa_u0":
                ustar, sinfo = EP.shadow_solve(sch, u0, Sd, setup, G)
                cnt["shadow_ok" if ustar is not None else "shadow_fail"] += 1
                if ustar is not None:
                    u = u0 + (1.0 - 1.0 / float(a["f"])) * (ustar - u0)
                    snap = EP._snapshot(sch)             # eq_passes' oracle_u0 convention: L at the new start, uncharged
                    try:
                        with sch.led.suppress():
                            Sd[0] = setup(u)
                    finally:
                        Lnew = (sch.L, getattr(sch, "Lpoint", None))
                        EP._restore(sch, snap)
                        sch.L, sch.Lpoint = Lnew
                        EP._bind(sch.L)
                    sch.led.charge("nn[oracle_u0]", 1)
                    sch._V("axpy", n, 2)
                    cnt["u0_calls"] += 1
                    used = True
            elif kind == "rec" and recorder.want():
                ustar, sinfo = EP.shadow_solve(sch, u0, Sd, setup, G)
                if ustar is None:
                    cnt["rec_shadow_fail"] += 1
                elif recorder.write(sch, s, ustar, sinfo, me, tn1):
                    cnt["records"] += 1
            if cand is not None:
                sch._V("axpy", n, 2)                     # the guard's two differences
                if guard(cand, u0, un):
                    u, used = cand, True
                else:
                    cnt["guard_fb"] += 1
            cnt["used"] += int(used)
        try:
            out = base(u, st, Sd, setup, G, un, h, tn1, theta, attempt)
        except BaseException:
            S["mem"] = None
            raise
        if isq:
            e = out - s["uQ"]
            S["mem"] = dict(e=e, t1=float(tn1), h=float(h))
            with sch.led.suppress():                     # record only
                ep = float(p.norm(e))
                eu = float(p.norm(out - u)) if used else ep
            ent.update(used=used, e_plain=ep, e_used=eu, f=(ep / eu if eu > 0 else None))
        else:
            S["mem"] = None
        sch.alt_log.append(ent)
        return out
    return _passes_v3


def summary(sch):
    """the run's counters + the realised-f statistics of the attempts where the changed start was used"""
    log = getattr(sch, "alt_log", None) or []
    fs = [e.get("f") for e in log if e.get("used")]
    out = dict(cnt=dict(getattr(sch, "alt_cnt", {}) or {}), f_used=AR.f_stats(fs))
    rec = getattr(sch, "alt_recorder", None)
    if rec is not None:
        out["recorder"] = dict(n=rec.n, seen=rec.seen, stopped=rec.stopped, rows=rec.rows)
    return out


def install(sch, variant, guess=None, recorder=None):
    """install the variant on ONE scheme instance (before hermlocked.install).  Returns sch; records sch.alt_variant"""
    kind, a = parse(variant)
    if kind is None:
        return EP.install(sch, variant)
    if getattr(sch, "pass_net", None) is not None:
        raise TypeError("alt variant %s runs on HERM (no pass net)" % variant)
    if not sch._v3:
        raise ValueError("alt variants need stop_v3 (preset g10p)")
    if kind in ("nn1", "aa_nn1") and guess is None:
        guess = load_guess(sch, a["net"])
    if kind == "rec" and recorder is None:
        recorder = Recorder(sch, a["stride"], a["cap"])
    sch.alt_recorder = recorder
    sch.alt_variant = dict(variant=variant, kind=kind, args=a)
    sch.eq_variant = dict(variant=variant, kind=kind, value=None)        # eq_job's record / smoke gate read this
    sch._passes_v3 = make(sch, kind, a, guess=guess, recorder=recorder)
    return sch


def patch_nof_core(K, variant):
    """wrap nof_core.build_scheme_class BEFORE hermlocked.patch_nof_core (eq_passes.patch_nof_core's pattern)"""
    if parse(variant)[0] is None:
        return EP.patch_nof_core(K, variant)
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3m, *aa, **kw):
        return install(b0(orig, cls, R3m, *aa, **kw), variant)
    K.build_scheme_class = build_scheme_class
    if parse(variant)[1].get("aa"):                      # job 30222448 smoke: the Anderson-based kinds set aa_depth /
        EP.declare_aa(K)                                 # aa_mix, which nof's options_equal_plain_path check must be
    return K                                             # told (eq_passes.declare_aa, the equal-error lane's fix I5)


__all__ = ["parse", "tag", "install", "patch_nof_core", "make", "summary", "Recorder", "NN1Guess", "KINDS", "math"]
