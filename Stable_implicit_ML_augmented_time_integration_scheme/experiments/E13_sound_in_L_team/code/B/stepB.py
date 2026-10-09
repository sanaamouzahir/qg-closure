"""E13 PART_B: stop rules for the 1D sound-in-L step, evaluated side by side on shared histories.

Base (read-only, imported): code/base/c4_step.py (Step1D, fgmres, Norm), stepF.py (residual forms), gcommon.py
(installs the RELAXED weights in memory, TIGHT config).  Nothing in code/base is edited.

What changes here: Step1D.run is replaced by solve_rules(), the same chord loop (predictor, F, G0, FGMRES(10) passes
with tau_in 1e-3, caps 10 passes / 100 inner) that evaluates SEVERAL stop rules on the SAME iterate sequence.  The
iterate sequence of a step does not depend on the stop rule (the loop is deterministic), so every rule's accepted
iterate is the one it would have accepted alone; the loop runs until every rule has decided (or the pass cap).
Each rule: update(g, info) -> (stop: bool, kind: str); kind starting with 'FAIL' = the step fails.  info carries
delta (scheme norm of the pass's correction), eest (scheme norm of the S2 error-estimate vector at the iterate),
floorS2 (E8's round-off floor for S2), g0, k.  (S0 uses only g: the production interface.)

Rules (cap behaviour stated: 'accept' = production, the capped step is accepted and the march goes on):
  S0       production: |G| <= max(1e-6 |G0|, 10 floor); floor registered at the first stall (|G_k| >= 0.9 |G_{k-1}|)
           as min |G| so far INCLUDING |G0| (verbatim c4_step.S0Rule).  Cap: accept.
  S0fix    proposed fix: floor = min |G| over PASSES only (G0 excluded), registered at the first stall; accept on
           |G| <= 10 floor only if floor <= 1e-3 |G0|; a stall with floor > 1e-3 |G0| FAILS the step at once.
           Cap: accept (unchanged from production, so the floor clause is the only change).
  S0fixc   S0fix, and the pass cap also FAILS (no silent capped acceptance).
  Stight   |G| <= 1e-6 |G0| only, no floor.  Cap: FAIL.
  Sest     production arm S2 verbatim (e8_step): |G| <= max(0.1 |e_est2|, floorS2), e_est2 = (7/1440) dt^5 N^(4)
           (e8_formulas.eest2_vec; step 1 uses the step-1 formula with Ndot_n from the start history),
           floorS2 = 10 eps (|F| + |Lhs(u)|) + (dt^2/8) 2 eps |f(u)| / e.  kappa = 0.1 (the production value).  Cap: FAIL.
  SHW      Hairer & Wanner, Solving ODEs II, sec. IV.8 (simplified Newton for implicit RK; prior art):
           theta_k = |d_k|/|d_{k-1}|, eta_k = theta_k/(1 - theta_k); pass 1 uses eta = max(eta_old, uround)^0.8 from
           the previous step (eta_old = 1 at the first step of a march).  Stop when eta_k |d_k| <= kappa tol,
           tol = |e_est2| (the scheme's own estimate, scheme norm, u units), kappa = 0.1.
           FAIL when theta_k >= 1, or when theta_k^(cap-k)/(1-theta_k) |d_k| > kappa tol (cannot finish by the cap).
           Cap: FAIL.
  Scomb    (new combination, this part): SHW's contraction estimate and tolerance, plus an error-scaled stall test:
           stop when eta_k |d_k| <= kappa |e| (k >= 2, theta < 1), or |G| <= 1e-6 |G0|;
           at a stall (theta_k >= 0.9): accept iff |d_k| <= kappa |e| (the stall noise is below kappa x the scheme's own
           truncation error), else FAIL.  Pass 1 as SHW.  Cap: FAIL.
All norms are the step's norm (production per-field max norm, or the floored-momentum norm), as the solver uses."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "base")
sys.path.insert(0, BASE)
import gcommon as G  # noqa: E402  (installs the relaxed weights)

SF, CS, EU, B = G.SF, G.CS, G.EU, G.B
FM = CS.FM
EPS = float(np.finfo(np.float64).eps)
URND = EPS
KAPPA = 0.1

# ---- capture N, Ndot from the residual evaluation (FM.NNd is called inside every Geval); single-threaded
_LAST = {}
_NNd0 = FM.NNd


def _NNd_capture(L, u, fu, Jfu):
    N, Nd = _NNd0(L, u, fu, Jfu)
    _LAST["N"], _LAST["Nd"] = N, Nd
    return N, Nd


FM.NNd = _NNd_capture
assert CS.FM is FM


# ------------------------------------------------------------------------------------------------ rules
class S0:
    name, cap_fail = "S0", False

    def __init__(self, g0, state=None):
        self.r = CS.S0Rule(g0)
        assert CS.S0Rule.__module__ == "c4_step"

    def update(self, g, info=None):
        st, kind = self.r.update(g)
        return st, kind


class S0fix:
    name, cap_fail = "S0fix", False

    def __init__(self, g0, state=None):
        self.g0, self.hist, self.floor = float(g0), [float(g0)], None

    def update(self, g, info=None):
        prev = self.hist[-1]
        self.hist.append(float(g))
        if not np.isfinite(g):
            return False, None
        if g <= 1e-6 * self.g0:
            return True, "rel1e-6"
        if self.floor is None and np.isfinite(prev) and g >= CS.STALL_RATIO * prev:
            self.floor = float(min(x for x in self.hist[1:] if np.isfinite(x)))
            if self.floor > 1e-3 * self.g0:
                return True, "FAIL_floor>1e-3"
        if self.floor is not None and g <= 10.0 * self.floor:
            return True, "10x_floor"
        return False, None


class S0fixc(S0fix):
    name, cap_fail = "S0fixc", True


class Stight:
    name, cap_fail = "Stight", True

    def __init__(self, g0, state=None):
        self.g0 = float(g0)

    def update(self, g, info=None):
        if np.isfinite(g) and g <= 1e-6 * self.g0:
            return True, "rel1e-6"
        return False, None


class Sest:
    name, cap_fail = "Sest", True

    def __init__(self, g0, state=None):
        self.g0 = float(g0)

    def update(self, g, info):
        if not np.isfinite(g) or info["eest"] is None:
            return False, None
        thr = max(KAPPA * info["eest"], info["floorS2"])
        if g <= thr:
            return True, "est" if KAPPA * info["eest"] >= info["floorS2"] else "est_floorS2"
        return False, None


class SHW:
    name, cap_fail = "SHW", True

    def __init__(self, g0, state):
        self.state = state                      # per-march dict: eta_old
        self.dprev = None
        self.cap = None

    def _eta(self, d):
        if self.dprev is None:
            return max(self.state.get("eta_old", 1.0), URND) ** 0.8, None
        th = d / self.dprev if self.dprev > 0 else 0.0
        return (th / (1.0 - th) if th < 1.0 else np.inf), th

    def update(self, g, info):
        d, tol, k, cap = info["delta"], info["eest"], info["k"], info["cap"]
        if not np.isfinite(g) or not np.isfinite(d) or tol is None:
            return False, None
        eta, th = self._eta(d)
        self.dprev = d
        if th is not None:
            if th >= 1.0:
                return True, "FAIL_theta>=1"
            if th > 0 and th ** (cap - k) / (1.0 - th) * d > KAPPA * tol:
                return True, "FAIL_predicted"
        if eta * d <= KAPPA * tol:
            if th is not None:
                self.state["eta_old"] = eta
            return True, "hw" if th is not None else "hw_pass1"
        return False, None


class Scomb(SHW):
    name, cap_fail = "Scomb", True

    def update(self, g, info):
        d, tol, k, g0 = info["delta"], info["eest"], info["k"], info["g0"]
        if not np.isfinite(g) or not np.isfinite(d) or tol is None:
            return False, None
        eta, th = self._eta(d)
        self.dprev = d
        if g <= 1e-6 * g0:
            if th is not None and th < 1:
                self.state["eta_old"] = eta
            return True, "rel1e-6"
        if th is not None and th >= CS.STALL_RATIO:
            return (True, "stall_ok") if d <= KAPPA * tol else (True, "FAIL_stall")
        if eta * d <= KAPPA * tol:
            if th is not None:
                self.state["eta_old"] = eta
            return True, "hw" if th is not None else "hw_pass1"
        return False, None


class Tight:
    """gcommon.TightRule logic: |G| <= 1e-8 |G0|; used with the TIGHT cfg for u_tight."""
    name, cap_fail = "tight", True

    def __init__(self, g0, state=None):
        self.g0 = float(g0)

    def update(self, g, info=None):
        return (True, "tight1e-8") if (np.isfinite(g) and g <= G.TIGHT_REL * self.g0) else (False, None)


RULES = {r.name: r for r in (S0, S0fix, S0fixc, Stight, Sest, SHW, Scomb)}
ALL = ["S0", "S0fix", "S0fixc", "Stight", "Sest", "SHW", "Scomb"]


# ------------------------------------------------------------------------------------------------ the multi-rule solve
def f_count(step):
    """f-equivalent evaluations: full WENO f + frozen-weight flux evaluations (same cost class).  StepF 'fd' counts its
    chord FD products in nf already (nAf duplicates them)."""
    extra = getattr(step, "nAf", 0) if getattr(step, "jmode", "fd") != "fd" else 0
    return step.nf + extra


def solve_rules(step, rules, states, hist_e):
    """Run the chord loop of Step1D.run on `step` until every rule in `rules` (names) has decided.
    hist_e: dict(Nn2=..., Ndn=...) for the S2 estimate (with this step's L).  Returns (per-rule decision dict,
    list of pass records, iterates list).  iterates[k] = u^k (k = 0 is u^P)."""
    c, dt, L, nrm, w = step.c, step.dt, step.L, step.norm, step.norm.w
    Nn, Nn1 = step.fn - L(step.un), step.fn1 - L(step.un1)
    uP, pinfo = step.predictor(Nn, Nn1)
    F = FM.F8(L, dt, step.un, Nn, Nn1)
    nF = nrm(F)
    Nn2 = hist_e["fn2"] - L(hist_e["un2"]) if hist_e.get("un2") is not None else None
    Ndn = hist_e["Jfn"] - L(step.fn) if Nn2 is None else None

    def est(u, fu):
        vec, _ = FM.eest2_vec(dt, _LAST["N"], _LAST["Nd"], Nn, Nn1, Nn2=Nn2, Ndn=Ndn)
        lhs = FM.Lhs8(L, dt, u, _LAST["N"], _LAST["Nd"])
        nfu = np.linalg.norm(fu)
        e = CS.EPS_C * (1.0 + np.linalg.norm(u)) / nfu if nfu > 0 else 0.0
        fl = 10.0 * EPS * (nF + nrm(lhs))
        if e > 0:
            fl += (dt ** 2 / 8.0) * 2.0 * EPS * nrm(fu) / e
        return nrm(vec), fl

    u = uP
    Gk, fu = step.Geval(u, F)
    g0 = nrm(Gk)
    e0, fl0 = est(u, fu) if np.isfinite(g0) else (None, None)
    objs = {r: RULES[r](g0, states[r]) if r in RULES else Tight(g0) for r in rules}
    dec = {}
    its = [u.copy()]
    fus = [fu]
    passes = [{"k": 0, "g": g0, "G_over_G0": 1.0, "eest": e0, "floorS2": fl0, "nf": f_count(step), "inner": 0}]
    cap = c["outer_cap"]
    inner_tot = 0
    for k in range(1, cap + 1):
        xs, rec = CS.fgmres(lambda x: step.A(x / w) * w, lambda y: step.Minv(y / w) * w, Gk * w, c["restart"],
                            c["tau_in"], c["inner_cap"])
        d = xs / w
        u = u + d
        Gk, fu = step.Geval(u, F)
        g1 = nrm(Gk)
        fin = bool(np.all(np.isfinite(u)) and np.isfinite(g1))
        e1, fl1 = est(u, fu) if fin else (None, None)
        inner_tot += rec["its"]
        pr = {"k": k, "g": g1, "G_over_G0": g1 / g0, "delta": nrm(d), "eest": e1, "floorS2": fl1,
              "fgmres_its": rec["its"], "fgmres_status": rec["status"], "nf": f_count(step), "inner": inner_tot,
              "inner_hit": bool(rec["its"] >= c["inner_cap"] and rec["status"] != "ok")}
        passes.append(pr)
        its.append(u.copy())
        fus.append(fu)
        if not fin:
            for r in rules:
                if r not in dec:
                    dec[r] = {"k": k, "kind": "nonfinite", "fail": True}
            break
        info = {"delta": pr["delta"], "eest": e1, "floorS2": fl1, "g0": g0, "k": k, "cap": cap}
        for r in rules:
            if r in dec:
                continue
            st, kind = objs[r].update(g1, info)
            if st:
                dec[r] = {"k": k, "kind": kind, "fail": kind.startswith("FAIL")}
        if len(dec) == len(rules):
            break
    for r in rules:
        if r not in dec:
            capf = objs[r].cap_fail
            dec[r] = {"k": len(passes) - 1, "kind": "FAIL_cap" if capf else "cap_accept", "fail": capf}
    for r, dd in dec.items():
        kk = dd["k"]
        dd["G_over_G0"] = passes[kk]["G_over_G0"]
        dd["nf"] = passes[kk]["nf"]
        dd["inner"] = passes[kk]["inner"]
        dd["passes"] = kk
        dd["capped"] = bool(dd["kind"] in ("cap_accept", "FAIL_cap") or any(p.get("inner_hit") for p in passes[1:kk + 1]))
    return dec, passes, its, fus, {"pred": pinfo, "g0": g0, "nF": nF}


def full_f(step, u, fu_G):
    """History f for the next step: frozen / linearised forms return the full WENO5-Z f(u_{n+1}) (one extra f, as the
    base classes' run() does); the full form already has it."""
    if isinstance(step, (SF.StepFG, SF.StepFGlin)):
        return EU.f_euler(u, step.dx), 1
    return fu_G, 0


# ------------------------------------------------------------------------------------------------ USER RULING 2026-10-07
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import stop_rule as SR  # noqa: E402  shared implementation (code/tools/stop_rule.py, self-tested at import)


class R:
    """The ruled rule (stop_rule.RulingRule), wrapped: kind 'S0fix_FAIL_floor' -> step FAILS, march ends.
    Cap behaviour unchanged from production (cap_hit accepted, counted as capped)."""
    name, cap_fail = "R", False

    def __init__(self, g0, state=None):
        self.r = SR.RulingRule(g0)

    def update(self, g, info=None):
        st, kind = self.r.update(g)
        if st and kind == "S0fix_FAIL_floor":
            assert self.r.failed
            return True, "FAIL_floor>1e-3"
        return st, kind


RULES["R"] = R
