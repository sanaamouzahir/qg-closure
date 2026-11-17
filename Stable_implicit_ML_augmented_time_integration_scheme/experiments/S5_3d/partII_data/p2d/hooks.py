"""p2d.hooks -- the in-process extension of ONE production run (record only for the reference trajectory).

Installed on the live scheme around nof_core.install (solver_entry wraps nof_core.install): an INNER step wrapper
(installed before nof_core.install wraps sch.step, so the production wrapper's smoke / step-limit stop and finite guard
act after this hook's work for the step) and a pass hook CHAINED after the production PassRecorder (attach, after).  Per macro step:
  1. before the reference step: a snapshot of the carried solver state (S = u_n + history + t, dt, and the scheme
     attributes listed in solver.carried_state, shallow-copied: arrays are never written in place by the scheme);
  2. the reference step runs UNCHANGED (production step, fallback and all);
  3. after it, if the step is in S_diag (the reference full attempt was rejected, or it was accepted with
     step mod sdiag.every == 0):
       P4  u* = rhem3.fixed_point_full_nk on a SEPARATE net-free scheme (JVP + GMRES, the solver's own operators),
           from the reference's accepted state when it exists, else from u^P;
       P2  every configured (variant, rule, stop mode): ONE full attempt from the snapshot on a SEPARATE scheme
           instance of the variant (state transferred from the snapshot), production step() with the fallback
           replaced by a raiser (no retry, no fallback), its own PassRecorder (the production recorder), then the
           copy is discarded; prob.solves is swapped for the attempt so the reference's per-solve record is untouched;
       P5  floor-only attempts (stop_mode floor_only) on accepted S_diag steps: newton_tol = eps_min, no e_ref, pass
           cap from the config, only after the one-step pre-check passed (task flag);
       P6  Fourier shells of e, d, c at every iteration of the selected steps (reference + configured variants);
       P7  singular values of the update history at every reference rejection;
       halves: two HERM half steps from the same state (member_only 'on', fallback 'halves': the production one-step
           member with its standard rules) for du_halves_S;
  4. record-only extras of every reference pass (cos(d_k, d_(k-1)), h_k, e_k on S_diag steps), the accepted state's
     sha256 per step (P2 bit-identity check) and saved states every save_every steps (P16).
Nothing here charges the reference scheme's ledger or changes its state; every failure inside the hook is recorded
as a problem and never changes the run (the 20-step bit-identity check verifies it)."""
import copy
import csv
import hashlib
import json
import math
import os
import time

import numpy as np

from . import numerics as NU


class NoFallback(BaseException):
    """raised by the replaced fallback of a shadow scheme: the attempt was rejected, no fallback (P2 rule 3)"""


def _host(x):
    return np.asarray(x, dtype=np.float64)


def _copy_attr(v):
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, list):
        return list(v)
    if isinstance(v, np.ndarray):
        return v.copy()
    return copy.copy(v) if isinstance(v, set) else v


def _fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class Collector:
    """the pass-hook view of ONE scheme: per solve the begin / pass / end events with device references, and the
    per-pass record-only measures (S-norms, cos, h_gain, e vs u*, shells)"""

    def __init__(self, w, keep_arrays=True):
        self.w = w
        self.keep = keep_arrays
        self.solves = []
        self.ustar = None
        self.shell_fn = None
        self.shell_rows = None

    def reset(self):
        self.solves = []

    def __call__(self, ev):
        e = ev.get("ev")
        if e == "begin":
            self.solves.append(dict(kind=ev.get("kind"), attempt=ev.get("attempt"), depth=ev.get("depth"),
                                    h=_fl(ev.get("h")), nu=_fl(ev.get("nu")), u0=ev.get("u0"), passes=[], ok=None,
                                    reason=None, u_end=None))
            return
        if not self.solves:
            return
        s = self.solves[-1]
        if e == "pass":
            d = ev.get("d")
            D = ev.get("D", d)
            c = ev.get("c")
            row = dict(k=int(ev["k"]), nd=_fl(ev.get("nd")), q=_fl(ev.get("q")), act=ev.get("act"),
                       test=ev.get("test"), net_on=bool(ev.get("net_on")))
            prev = s["passes"][-1] if s["passes"] else None
            row["d_S"] = NU.norm_S(d, self.w)
            row["D_S"] = NU.norm_S(D, self.w) if D is not None else row["d_S"]
            row["c_S"] = NU.norm_S(c, self.w) if c is not None else 0.0
            row["h_gain"] = NU.h_gain(c, d, self.w) if c is not None else 0.0
            row["cos_d_dprev"] = NU.cos_S(d, prev["_d"], self.w) if (prev is not None and prev.get("_d") is not None) \
                else None
            if self.ustar is not None and s["kind"] == "full":
                e_ = ev["u"] - self.ustar
                row["e_2"], row["e_S"] = NU.norm_2(e_), NU.norm_S(e_, self.w)
                if self.shell_fn is not None:
                    self.shell_fn(s, row["k"], e_, d, c)
            if prev is not None and s["kind"] != "full":
                prev.pop("_d", None)                      # pieces: only the previous d is needed (the cos)
            row["_d"] = d                                 # full attempts: every d kept (the P7 history)
            if self.keep and s["kind"] == "full":
                row["_u"], row["_D"], row["_c"] = ev.get("u"), D, c
            s["passes"].append(row)
            return
        if e == "end":
            s.update(ok=bool(ev.get("ok")), reason=str(ev.get("reason")), u_end=ev.get("u"))

    def full(self):
        f = [s for s in self.solves if s["kind"] == "full"]
        return f[-1] if f else None

    def drop_arrays(self):
        for s in self.solves:
            s["u0"] = s["u_end"] = None if not self.keep else s["u_end"]
            for p in s["passes"]:
                for k in ("_u", "_D", "_c", "_d"):
                    p.pop(k, None)


def chain(*fns):
    fs = [f for f in fns if f is not None]

    def hook(ev):
        for f in fs:
            f(ev)
    return hook


class P2Hook:
    def __init__(self, task, live, rec, mods, out_dir, log):
        self.t = task
        self.live, self.rec = live, rec
        self.K, self.R3, self.Mo = mods["nof_core"], mods["rhem3"], mods.get("models")
        self.mods = mods
        self.out = out_dir
        self.log = log
        os.makedirs(out_dir, exist_ok=True)
        self.xp = live.p.xp
        self.w = getattr(live.prob_raw, "w", None)
        self.problems = []
        self.ref = Collector(self.w, keep_arrays=True)
        self.prev_hook = None
        self.n = 0
        self.n_rej_seen = 0
        self.shadow_cache = {}
        self.factory = task.get("_factory")             # solver_entry's SchemeFactory (variants, nets)
        self.attempts, self.ref_extras, self.shell_rows, self.svd_rows, self.hashes = [], [], [], [], []
        self.shadow_pass_rows, self.shadow_solve_rows = [], []
        self.norm_checked = False
        sh = task.get("shells") or {}
        self.shell_acc_steps = set(sh.get("accepted_steps") or [])
        self.shell_rej_every = int(sh.get("rejected_every") or 0)
        self.shell_variants = set(sh.get("variants") or [])
        self.sidx = None
        self.step0 = live.step                          # INNER wrapper: installed BEFORE nof_core.install, so the
        live.step = self._step                          # production step wrapper (smoke / limit stops, finite guard)
        if rec is not None:                             # calls it and every step's S_diag work is done before a stop
            self.attach(rec)

    def attach(self, rec):
        """chain the record-only collector AFTER the production PassRecorder (call after nof_core.install, which sets
        sch.pass_hook = rec)"""
        self.rec = rec
        self.prev_hook = self.live.pass_hook
        self.live.pass_hook = chain(self.prev_hook, self.ref)


    # ------------------------------------------------------------------------------------------------ step
    def _snapshot(self, S, dt):
        names = self.t.get("carried_state") or []
        car = {a: _copy_attr(getattr(self.live, a)) for a in names if hasattr(self.live, a)}
        return dict(S=dict(S), dt=float(dt), carried=car,
                    e_ref=(getattr(self.live, "_v3_eref", None) or {}).get(float(dt)),
                    theta=float(getattr(self.live, "theta", float("nan"))))

    def _step(self, S, dt, tight=False):
        i = self.n
        snap = None
        if self.t.get("shadows") or self.t.get("newton") or self.t.get("svd"):
            snap = self._snapshot(S, dt)
        self.ref.reset()
        out = self.step0(S, dt, tight=tight)            # the production step (K.install's wrapper inside)
        self.n += 1
        try:
            self._after(i, snap, out)
        except Exception as ex:                          # noqa: BLE001  record only: never changes the run
            self.problems.append("step %d: %s: %s" % (i, type(ex).__name__, str(ex)[:300]))
        finally:
            self.ref.ustar = None
            self.ref.solves = []
        return out

    def _in_sdiag(self, i, full):
        sd = self.t.get("sdiag") or {}
        if full is None:
            return False, None
        if sd.get("steps") is not None:                  # pre-checks: an explicit step list only
            return (i in set(int(x) for x in sd["steps"])), "listed"
        if full["ok"] is False and sd.get("include_rejected", True):
            return True, "rejected"
        if full["ok"] and int(sd.get("every", 0)) > 0 and i % int(sd["every"]) == 0:
            return True, "accepted"
        if sd.get("force_all"):
            return True, "forced"
        return False, None

    def _after(self, i, snap, out):
        S2 = out[0]
        if self.t.get("hash_states"):
            u = np.ascontiguousarray(_host(S2["u"]))
            self.hashes.append(dict(step=i, sha256=hashlib.sha256(u.tobytes()).hexdigest(), t=float(S2["t"])))
        se = int(self.t.get("save_every") or 0)
        if se > 0 and i % se == 0:
            d = os.path.join(self.out, "states")
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "step_%06d.npy" % i), _host(S2["u"]))
            if self.w is not None and not os.path.exists(os.path.join(d, "w.npy")):
                np.save(os.path.join(d, "w.npy"), _host(self.w))
            with open(os.path.join(d, "index.csv"), "a") as fh:
                fh.write("%d,%.17g,%.17g\n" % (i, float(S2["t"]), float(snap["dt"] if snap else float("nan"))))
        full = self.ref.full()
        if full is not None and not self.norm_checked and full["passes"] and full["passes"][0].get("_d") is not None:
            ok, a, b = NU.check_norm_identity(self.live.p._p.norm if hasattr(self.live.p, "_p") else self.live.p.norm,
                                              full["passes"][0]["_d"], self.w, float(self.t.get("norm_identity_tol")))
            self.norm_checked = True
            self.log("norm identity |d|_S (p2d.numerics, w = prob.w) %.17g vs p.norm %.17g: %s" % (a, b, ok))
            if not ok:
                self.problems.append("norm identity failed: %r vs %r" % (a, b))
        # every reference pass: record-only extras (cos, h_gain; e_k added below on S_diag steps)
        insd, why = self._in_sdiag(i, full)
        ustar = None
        nwt = None
        if insd and snap is not None and self.t.get("newton"):
            ustar, nwt = self._newton(snap, full)
        if ustar is not None:
            self.ref.ustar = ustar
        for si, s in enumerate(self.ref.solves):
            for p in s["passes"]:
                r = dict(step=i, solve_in_step=si, kind=s["kind"], k=p["k"], cos_d_dprev=p.get("cos_d_dprev"),
                         h_gain=p.get("h_gain"), d_S=p["d_S"], D_S=p["D_S"], c_S=p["c_S"])
                if ustar is not None and s["kind"] == "full" and p.get("_u") is not None:
                    e_ = p["_u"] - ustar
                    r["e_2"], r["e_S"] = NU.norm_2(e_), NU.norm_S(e_, self.w)
                    p["e_2"], p["e_S"] = r["e_2"], r["e_S"]
                self.ref_extras.append(r)
        if not insd:
            return
        ref_rej = full is not None and full["ok"] is False
        if ref_rej:
            self.n_rej_seen += 1
        last = full["passes"][-1] if (full and full["passes"]) else None
        q_rej = last["q"] if (ref_rej and last) else None
        cos_rej = last.get("cos_d_dprev") if (ref_rej and last) else None
        shells_here = (ref_rej and self.shell_rej_every > 0 and (self.n_rej_seen - 1) % self.shell_rej_every == 0) or \
                      ((not ref_rej) and i in self.shell_acc_steps)
        # the reference attempt's row
        ref_acc = full["u_end"] if (full and full["ok"]) else None
        arow = self._attempt_row(i, snap, full, variant=self.t["variant"], rule="R-std", stop_mode="standard",
                                 shadow=False, q_rej=q_rej, cos_rej=cos_rej, ustar=ustar, nwt=nwt, ref_acc=ref_acc,
                                 why=why)
        self.attempts.append(arow)
        if shells_here and ustar is not None and full is not None:
            for p in full["passes"]:
                if p.get("_u") is not None:
                    self._shells(i, arow["attempt_id"], p["k"], p["_u"] - ustar, p["_d"], p.get("_c"))
        if ref_rej and self.t.get("svd") and full is not None:
            ds = [p["_d"] for p in full["passes"] if p.get("_d") is not None]
            m, sv = NU.history_svd(ds, self.w, m_max=int(self.t["svd"]["m_max"]))
            for j, x in enumerate(sv):
                self.svd_rows.append(dict(step=i, attempt_id=arow["attempt_id"], k_reject=int(last["k"]), m=m,
                                          index=j, sigma=float(x)))
        # halves
        u_halves = self._halves(snap) if (self.t.get("halves") and snap is not None) else None
        if u_halves is not None and ref_acc is not None:
            arow["du_halves_S"] = NU.norm_S(ref_acc - u_halves, self.w)
        # shadows
        for sh in self.t.get("shadows") or []:
            if sh.get("only") == "accepted" and full is not None and not full["ok"]:
                continue
            self._shadow(i, snap, sh, full, ustar, nwt, q_rej, cos_rej, ref_acc, u_halves, shells_here)

    # ------------------------------------------------------------------------------------------------ pieces
    def _attempt_row(self, i, snap, s, variant, rule, stop_mode, shadow, q_rej, cos_rej, ustar, nwt, ref_acc, why,
                     eps_min=None, ledger=None, ctx=None):
        nu = s["nu"] if s else None
        floor = float(self.live.o.get("newton_tol"))
        ps = s["passes"] if s else []
        row = dict(variant=variant, rule=rule, stop_mode=stop_mode, eps_min=eps_min, shadow=shadow, step=i,
                   attempt_id="s%06d_%s_%s_%s%s" % (i, variant, rule, stop_mode, "_shadow" if shadow else ""),
                   t_from=float(snap["S"]["t"]) if snap else None, dt=snap["dt"] if snap else None, nu_n=nu,
                   eps_n=(floor * nu if nu is not None else None), accepted=bool(s and s["ok"]),
                   reason=(s["reason"] if s else "no full attempt"), npass=len(ps),
                   n_corr=sum(1 for p in ps if p.get("net_on")), q_ref_reject=q_rej, cos_ref_reject=cos_rej,
                   theta_e_n=(snap["theta"] * snap["e_ref"]) if (snap and snap.get("e_ref") is not None) else None,
                   sdiag_reason=why, ledger=ledger)
        if s and s["ok"] and ps:
            row["d_over_D_acc"] = (ps[-1]["d_S"] / ps[-1]["D_S"]) if ps[-1]["D_S"] > 0 else None
        if nwt is not None:
            row.update(ustar_newton_it=nwt.get("its"), ustar_res_S=nwt.get("res_over_nu_n"))
        if ustar is not None and ps:
            row["eps0_2"], row["eps0_S"] = ps[0].get("e_2"), ps[0].get("e_S")
            if s["ok"] and s["u_end"] is not None:
                row["efinal_2"] = NU.norm_2(s["u_end"] - ustar)
        if shadow and s and s["ok"] and ref_acc is not None and s["u_end"] is not None:
            row["du_herm_S"] = NU.norm_S(s["u_end"] - ref_acc, self.w)
        if ctx is not None:
            row["n_gated"] = ctx.n_gated
        return row

    def _shells(self, i, aid, k, e, d, c):
        if self.sidx is None:
            self.sidx = NU.shell_index(int(d.shape[-1]), self.xp)
        Ee = NU.shell_spectrum(e, self.w, self.sidx, self.xp) if e is not None else None
        Ed = NU.shell_spectrum(d, self.w, self.sidx, self.xp)
        Ec = NU.shell_spectrum(c, self.w, self.sidx, self.xp) if c is not None else np.zeros_like(Ed)
        for s_ in range(len(Ed)):
            self.shell_rows.append(dict(step=i, attempt_id=aid, k=int(k), s=s_,
                                        E_e=(float(Ee[s_]) if Ee is not None else None), E_d=float(Ed[s_]),
                                        E_c=float(Ec[s_])))

    def _acfl(self, snap):
        """acoustic CFL of the step, max speed x dt / min dx (nnj.acfl's rule), from the fields object (record only:
        no ledger)"""
        try:
            f = self.live.fields
            sp = float(self.xp.max(f.speed(snap["S"]["u"])))
            return sp * snap["dt"] / float(min(f.dx))
        except Exception as ex:                          # noqa: BLE001
            self.problems.append("acoustic cfl: %s: %s" % (type(ex).__name__, str(ex)[:120]))
            return None

    def _swap_solves(self):
        p = self.live.prob_raw
        if hasattr(p, "solves") and isinstance(p.solves, list):
            keep = p.solves
            p.solves = []
            return p, keep
        return None, None

    def _newton(self, snap, full):
        nt = self.t["newton"]
        sch = self.factory.newton_scheme(self.live)
        self._transfer(snap, sch, with_eref=False)
        u0 = full["u_end"] if (full is not None and full["ok"] and full["u_end"] is not None) else \
            (full["u0"] if full is not None else None)
        if u0 is None:
            return None, None
        p, keep = self._swap_solves()
        try:
            us, info = sch.fixed_point_full_nk(dict(snap["S"]), snap["dt"], u0, tol=float(nt["tol"]),
                                               maxit=int(nt["maxit"]), rtol=float(nt["gmres_rtol"]))
        finally:
            if p is not None:
                p.solves = keep
        nu_n = full["nu"] if full is not None else None
        nuu = 1.0 + float(sch.p.norm(us))
        info = dict(info, res_over_nu_n=(info.get("res") * nuu / nu_n if (nu_n and info.get("res") is not None)
                                         else None), start=("accepted" if full["ok"] else "u_P"))
        if info["res_over_nu_n"] is not None and info["res_over_nu_n"] > float(nt["flag_above"]):
            self.log("P4 step: Newton residual %.3e > %.1e (flagged)" % (info["res_over_nu_n"], float(nt["flag_above"])))
        return us, info

    def _halves(self, snap):
        sch = self.factory.halves_scheme(self.live)
        self._transfer(snap, sch, with_eref=True)
        p, keep = self._swap_solves()
        try:
            S2, _r = sch.step(dict(snap["S"]), snap["dt"])
            return S2["u"]
        except Exception as ex:                          # noqa: BLE001
            self.problems.append("halves: %s: %s" % (type(ex).__name__, str(ex)[:200]))
            return None
        finally:
            if p is not None:
                p.solves = keep

    def _transfer(self, snap, sch, with_eref=True):
        for a, v in snap["carried"].items():
            if a == "_v3_eref" and not with_eref:
                setattr(sch, a, {})
                continue
            setattr(sch, a, _copy_attr(v))

    def _shadow(self, i, snap, sh, full, ustar, nwt, q_rej, cos_rej, ref_acc, u_halves, shells_here):
        var, rule, mode = sh["variant"], sh.get("rule", "R-std"), sh.get("stop_mode", "standard")
        cfl = None
        if sh.get("cfl_max") is not None:                # P12: full steps with CFL_a <= cfl_max only
            cfl = self._acfl(snap)
            if cfl is None or cfl > float(sh["cfl_max"]):
                return
        key = (var, rule, mode)
        sch = self.shadow_cache.get(key)
        if sch is None:
            sch = self.shadow_cache[key] = self.factory.shadow_scheme(self.live, var, rule, mode)
        self._transfer(snap, sch, with_eref=(mode != "floor_only"))
        ctx = sch.p2_ctx
        col = Collector(self.w, keep_arrays=False)
        col.ustar = ustar
        tag = "%s%s" % (var, "@floor" if mode == "floor_only" else "")
        aid = "s%06d_%s_%s_%s_shadow" % (i, var, rule, mode)
        if shells_here and ustar is not None and var in self.shell_variants:
            col.shell_fn = lambda s, k, e, d, c: self._shells(i, aid, k, e, d, c)
        rec = self.K.PassRecorder(sch, self.R3.g7_q_in, meta=dict(variant=tag, rule=rule, step=i),
                                  fac_fn=self.R3.fac_g7)
        rec.step_i = i
        sch.pass_hook = chain(rec, ctx.on_event, col)

        def _raise(*a, **k):
            raise NoFallback()
        sch._onestep_1d = _raise
        led0 = dict(sch.led.counts)
        p, keep = self._swap_solves()
        cap0 = self.R3.PASS_CAP
        if mode == "floor_only":
            self.R3.PASS_CAP = int(sh["cap"])
        err = None
        try:
            sch.step(dict(snap["S"]), snap["dt"])
        except NoFallback:
            pass
        except Exception as ex:                          # noqa: BLE001  recorded, the reference is untouched
            err = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        finally:
            self.R3.PASS_CAP = cap0
            if p is not None:
                p.solves = keep
            del sch._onestep_1d
            try:
                rec.finish()
            except Exception:                            # noqa: BLE001
                pass
        from .pricing import diff_counts
        led = diff_counts(dict(sch.led.counts), led0)
        s = col.full()
        row = self._attempt_row(i, snap, s, variant=var, rule=rule, stop_mode=mode, shadow=True, q_rej=q_rej,
                                cos_rej=cos_rej, ustar=ustar, nwt=nwt, ref_acc=ref_acc, why=None,
                                eps_min=(float(sh["eps_min"]) if mode == "floor_only" else None),
                                ledger={"%s|%s" % k if isinstance(k, tuple) else str(k): v for k, v in led.items()},
                                ctx=ctx)
        if err:
            row["reason"] = "error: " + err
        if cfl is not None:
            row["acoustic_cfl"] = cfl
        if u_halves is not None and s is not None and s["ok"] and s["u_end"] is not None:
            row["du_halves_S"] = NU.norm_S(s["u_end"] - u_halves, self.w)
        if var == self.t.get("replay_variant") and rule == "R-std" and mode == "standard" and full is not None:
            a = [(p_["k"], p_["d_S"], p_["D_S"], p_["act"], p_["test"]) for p_ in full["passes"]]
            b = [(p_["k"], p_["d_S"], p_["D_S"], p_["act"], p_["test"]) for p_ in (s["passes"] if s else [])]
            row["replay_identical"] = bool(a == b and (s is not None and s["ok"] == full["ok"]))
        self.attempts.append(row)
        for r in rec.passes:
            pp = ctx.per_pass.get(int(r["k"]), {}) if r.get("kind") == "full" else {}
            extra = next((x for x in (s["passes"] if s else []) if x["k"] == int(r["k"])), {}) if r.get(
                "kind") == "full" else {}
            self.shadow_pass_rows.append(dict(r, p2_variant=tag, p2_rule=rule, p2_stop_mode=mode, p2_attempt_id=aid,
                                              p2_step=i, omega=pp.get("omega"), aa_cols=pp.get("aa_cols"),
                                              aa_cond=pp.get("aa_cond"), e_2=extra.get("e_2"), e_S=extra.get("e_S"),
                                              h_gain=extra.get("h_gain"), cos_d_dprev=extra.get("cos_d_dprev")))
        for r in rec.solves:
            self.shadow_solve_rows.append(dict(r, p2_variant=tag, p2_rule=rule, p2_stop_mode=mode, p2_attempt_id=aid,
                                               p2_step=i))

    # ------------------------------------------------------------------------------------------------ output
    def finish(self):
        def wcsv(name, rows):
            if not rows:
                return
            cols = []
            for r in rows:
                for k in r:
                    if k not in cols and not k.startswith("_"):
                        cols.append(k)
            with open(os.path.join(self.out, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
                w.writeheader()
                for r in rows:
                    w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()
                                if not k.startswith("_")})
        with open(os.path.join(self.out, "attempts.jsonl"), "w") as fh:
            for r in self.attempts:
                fh.write(json.dumps(r, default=str) + "\n")
        wcsv("ref_pass_extras.csv", self.ref_extras)
        wcsv("shadow_passes.csv", self.shadow_pass_rows)
        wcsv("shadow_solves.csv", self.shadow_solve_rows)
        wcsv("shells_raw.csv", self.shell_rows)
        wcsv("svd_raw.csv", self.svd_rows)
        wcsv("step_hash.csv", self.hashes)
        with open(os.path.join(self.out, "HOOK_DONE.json"), "w") as fh:
            json.dump(dict(steps=self.n, attempts=len(self.attempts), problems=self.problems[:100],
                           n_problems=len(self.problems), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                      fh, indent=1)
        return len(self.problems)
