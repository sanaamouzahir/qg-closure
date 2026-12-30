"""s8_locked.py -- SPEC_3_rev2 (HERM_partI_cheaper_20261229) section 2.5 and blocks G4, G5, G6, + SPEC_4 (HERM(6,2)): the
HERM(r,p) members on the LOCKED linear part L_lock = L_lambda0 + L_mu (GMRES + multigrid shifted solves, the arms job's
set-up reuse ON) and on L_frozen; the comparators on L_lock for case K4.  ADDITIVE: a new module; no existing file is
edited, nothing is patched at import.  Every new behaviour is behind the switch S8_LOCKED (default OFF: every command
except 'st3-child' refuses, and 'st3-child' is s8_stage3.child unchanged -- the identity check).

LINEAR PARTS (--lin)
  Llock    L_lambda0 + L_mu formed at the iterate, re-formed before every pass (the lock), set-up reuse ON (s8_arms switch
           (a): the momentum symbol S and its shifted inverses cached per full step).
  Lfrozen  the same L, formed ONCE per step at u_n and kept for the predictor and every pass of the step; re-formed at the
           next step (one set-up per step).  HERM(3,1) RL: install_frozen (one wrapper on rhem3._solve_g7: the attempt's
           setup(.) returns the step's L(u_n) -- reused from the rational predictor when it formed it -- instead of
           re-forming).  Fallback pieces stay as locked (they re-form L as the lock does) -- declared.
  Llock_l0 (SPEC_8 1, block G7) L_lambda0 ALONE (conduction; Stage 3's first linear part, the locked JH.L3D) formed at the
           iterate and re-formed before every pass; viscosity stays in the remainder N.  The scheme = s8_stage3.herm_build
           (part 'lambda0', the Stage 3 scheme: no set-up cache -- s8_arms defines it for L_lambda0 + L_mu only), B 19.
           Members HERM33 / 44 / 62 / 71 only, cases K1 - K3, rules RL / R1 / R2; start levels by the same Stage 3
           HERM(3,1) on L_lambda0.  Each rung also records rho(L_mu) at u(0) and u(t_f) (power_ritz2, outside the wall);
           each ladder the largest Courant with no fallback (halved) step, dt rho(L_mu) there, and the scalar-model limit.
SCHEMES (--scheme)
  HERM31 + RL           the locked rhem3 scheme of the arms job's set-up reuse arm (s8_arms.herm_build_arm('a_cache'):
                        lock 6, g10p, Section 7.4 pieces, tol_p 1e-7, B 19), marched by march3 as Stage 3.  Its predictor is
                        the lock's (quintic, guarded, rational fallback) -- DECLARED: identical to the arms job's runs on
                        K1 - K3, which SPEC_3_rev2 3 says are this cell; the Part I predictor of 2.2 equals the lock's
                        rational predictor (checked exactly, s8_locked_pf.check_predictor).
  HERM31 + R1 | R2, HERM33, HERM44, HERM71, HERM62 (any rule set)
                        class LockMember (below): the member's step equation in the vector form of s8_locked_pf (E^-1 and
                        every E^-1 weight by partial fractions over the zeros of E, one shifted solve per real zero and
                        per conjugate pair, shared by all data: Pade (2,3) 1 r + 1 c, (3,4) 2 c, (4,5) 1 r + 2 c), the
                        solves through the locked scheme's own counted solve (warm start, inexact tolerance on passes
                        k >= 1 as g10p, ledger keys of Stage 3), f and J f by the scheme's counted primitives (J f by the
                        locked finite difference).
  SBDF4 SBDF5 AdamsPade5_i ARK4 (G6, --rules none)   s8_stage3._run_comparator unchanged (Stage 3's methods, solves,
                        HERM(1,2) ramp start, records) on the K4 context; ARK5: not run (Stage 3 dropped it: failed the
                        Stage 0 verification; s8_methods.ARK5 exists but has no Stage 3 run) unless S8_G6_ARK5=on.
RULE SETS (2.2): RL = Part I predictor of the member (s8_locked_pf.partI_predictor, exact), theta 0.1, no pass-0 rate test
  (rate 1 = the lock); R1 / R2 = the three-level predictor of SPEC.md 2.3, theta 1 / 2, pass-0 relative stop with the last
  measured rate of the previous step clipped to [0.001, 0.98] (the cheaper branch's reading, s8_cheap.HermRP.step).
  Everything else locked: floor 3e-10 (1 + |u^(0)|), reject q > 1 from pass 2, relative stop F(q) |d| <= theta e_ref
  (e_ref = the indicator of the last accepted full step at this dt), the exit rule (hermlocked.exit_target /
  passes_needed, B = 19), 60-pass cap, fallback = the locked halves pieces (rhem3._onestep_1d, HERM(1,2), dt/32 limit).
INDICATOR: e = h |E^-1 chi(X) eta| (SPEC.md 2.2; chi as typed), by partial fractions, L = the L of the stopping pass.
PREDICTOR L: L formed at u_n (both linear parts).  START (members): the levels t_1 .. t_(m-1) by the locked HERM(3,1) on
  L_lock at dt/8 (march3, ramp start), every 8th kept (SPEC.md 2.1 on the locked L), f and J f at each kept level; all of
  it start cost (its own ledger, and component 'start' of the run's ledger), outside C.
RUNGS: the Stage 3 rungs (Courant 0.6 .. 0.028, N >= 20) of the case (K4: K2's), ascending; the ladder stops at its first
  failed rung (SPEC.md 4: not finished, eps_T > 1e-1, HERM fall-back share > 5 %); a rung whose run would pass 20 min
  (estimate, or the run's own wall cap S8_CHEAP_MAX_RUN_S) is skipped and recorded.
Commands (python -B s8_locked.py <cmd>):
  grid-ladder --name N --case K --scheme S --lin Llock|Lfrozen|Llock_l0 --rules RL|R1|R2|none --tol 3e-10 --budget 19 --rungs S3
              --out ROOT                         (the combo GRID_CONTRACT; ROOT/runs/N_C<c>/end.json, ROOT/ladders/N.json)
  rung   (one rung; called by grid-ladder in a child process)
  grid-test --test pf|frozen|frozen_member|a4|g7_pf|g7_a4 --out DIR [--members ...] [--case K2] [--courant C]
  st3-child --out OUT --task T                    (switches off: s8_stage3.child, nothing else)
  lists  --groot GROOT --out DIR                  (the task-list files of G4, G5, G6; G7 = group 65, its gates 66)"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import s8_stage3 as S3  # noqa: E402  (sets the Stage 3 sys.path; pure python at import)
import s8_locked_pf as PF  # noqa: E402

PY = sys.executable
ENABLE = os.environ.get("S8_LOCKED", "").strip().lower() in ("1", "on", "yes")
G6_ARK5 = os.environ.get("S8_G6_ARK5", "").strip().lower() in ("1", "on", "yes")
PART = "lambda0+mu"
LINS = ("Llock", "Lfrozen", "Llock_l0")
LIN_PART = {"Llock": "lambda0+mu", "Lfrozen": "lambda0+mu", "Llock_l0": "lambda0"}
G7_CASES = ("K1", "K2", "K3")
# SPEC_8 1: the scalar-model limit of dt rho(L_mu) of each member on L_lambda0 (HERM(3,1): 1.40; its Stage 3 run: no
# fallback up to dt rho(L_mu) 0.69 (D 2) / 0.88 (D 10), first halved rung at 1.00 / 1.26)
G7_LIMIT = {"HERM33": 2.02, "HERM44": 2.21, "HERM62": 2.04, "HERM71": 1.62, "HERM31": 1.40}
RULES = ("RL", "R1", "R2")
THETA = {"RL": 0.1, "R1": 1.0, "R2": 2.0}
QCLIP = (0.001, 0.98)
TOL = 3.0e-10
B_LOCK = 19
PASS_CAP = 60
MEMBERS = ("HERM31", "HERM33", "HERM44", "HERM71", "HERM62")
NEW = ("HERM33", "HERM44", "HERM71", "HERM62")
COMPS = ("SBDF4", "SBDF5", "AdamsPade5_i", "ARK4", "ARK5")
CASES = ("K1", "K2", "K3", "K4")
CASE_D = {"K1": 2.0, "K2": 10.0, "K3": 50.0, "K4": 10.0}
ERR_FAIL, FB_FAIL = 1e-1, 0.05
MAX_RUN_S = float(os.environ.get("S8_CHEAP_MAX_RUN_S", "1200"))
REL = "experiments/S5_3d/section8_20261228/"
# wall per run (s) = a + b N on the L40S, the combo size model (s8_combo_grid.COST, LOCK rows: the arms job a_cache fit for
# HERM(3,1); members x 2.5 on the per-step part, comparators x 1.5 -- ASSUMED there, kept here); members also pay the start
COST = {"HERM31": (89.0, 0.64), "member": (89.0, 1.6), "comp": (89.0, 0.96)}
START_PER_LEVEL_S = 8 * 0.64                       # the dt/8 march: 8 HERM(3,1) sub-steps per kept level (estimate)
# G7 (L_lambda0): Stage 3 HERM(3,1) on L_lambda0 measured <= 1.0 s per step at its no-fallback rungs (shared pool card,
# run_2_L0 report: 0.43 - 1.0); members x 2.5 as above (ASSUMED); no set-up cache on this part
COST_L0 = {"member": (89.0, 2.5)}
START_PER_LEVEL_S_L0 = 8 * 1.0


def say(m):
    print("[s8_locked %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, d=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return d


def need_on():
    if not ENABLE:
        raise SystemExit("s8_locked: this command needs S8_LOCKED=on (default OFF)")


class WallLimit(Exception):
    pass


class Deadline(Exception):
    pass


def _deadline():
    dl = float(os.environ.get("S8_DEADLINE", "0") or 0)
    if dl and time.time() > dl:
        raise Deadline("job deadline (S8_DEADLINE)")


# ================================================================================================ cases and rungs
def stage3_rungs(case):
    """the Stage 3 rungs of the case (K4: K2's): s8_stage3.build_plan on the staged Stage 2 coefficients (S8_COEF)"""
    import s8_stage2 as S2
    co = json.load(open(os.environ["S8_COEF"]))
    cal = (co.get("calib") or {})["2:R"]
    plan = S3.build_plan(co["coefficients"], cal, PART, n_scale=S2.N_SCALE)
    return [dict(r) for r in plan["cases"]["%g" % CASE_D[case]]["rungs"]]


def make_case(case, root):
    import s8_cheap as SC
    return SC.make_case(case, root)


def stage_inputs(d):
    """the production options record the locked scheme checks against (pa_run.scheme_checked): S8_HERM_OPTS_JSON"""
    src = os.environ.get("S8_HERM_OPTS_JSON")
    dst = os.path.join(d, "inputs", "herm_scheme_options.json")
    if src and not os.path.isfile(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ================================================================================================ schemes
def arm_name(budget):
    """the s8_arms arm with set-up reuse ON at budget B (19 = 'a_cache'; 40 / 80 registered here, SPEC_3_rev2 2.4 reruns)"""
    import s8_arms as AR
    if int(budget) == B_LOCK:
        return "a_cache"
    nm = "a_cache_B%d" % int(budget)
    if nm not in AR.ARMS:
        AR.ARMS[nm] = dict(cache=True, tol=None, budget=int(budget), parts=(PART,), rows="all", bundle=True,
                           production=False)
    return nm


def build_scheme(a, cx, budget=B_LOCK, frozen=False, part=PART):
    if part == "lambda0":                              # G7: the Stage 3 scheme on L_lambda0 (no set-up cache), B 19 only
        from integrators.scheme import hermlocked as HL
        if frozen or int(budget) != B_LOCK:
            raise ValueError("s8_locked: L_lambda0 (G7) is the lock at B 19 only")
        sch, prob, chk = S3.herm_build(a, cx, "lambda0")
        if int(getattr(sch, "r4_exit_budget", -1)) != B_LOCK or int(HL.BUDGET) != B_LOCK:
            chk["ok"] = False
            chk["why"] = list(chk.get("why") or []) + ["exit budget %r (want 19)" % getattr(sch, "r4_exit_budget", None)]
        chk["part"] = part
        return sch, prob, chk
    import s8_arms as AR
    sch, prob, chk = AR.herm_build_arm(arm_name(budget))(a, cx, PART)
    if frozen:
        install_frozen(sch)
    return sch, prob, chk


def install_frozen(sch):
    """L_frozen on the locked rhem3 scheme: every full-step attempt uses L (and r) formed at u_n for every pass.  The
    rational predictor (if it ran) already formed L(u_n): that one is reused; else L(u_n) is formed once."""
    if getattr(sch, "s8_frozen", None) is not None:
        return sch
    orig = sch._solve_g7
    rec = sch.s8_frozen = dict(attempts=0, formed=0, reused_pred=0, setup_calls=0)

    def _solve_g7(uP, uR, uQ, st, Sd, setup, use, G, un, *rest, **kw):
        rec["attempts"] += 1
        box = {}
        if isinstance(Sd[0], dict) and Sd[0].get("Lpt") is un:
            box["d"] = Sd[0]
            rec["reused_pred"] += 1

        def fsetup(Lu):
            rec["setup_calls"] += 1
            if "d" not in box:
                box["d"] = setup(un)
                rec["formed"] += 1
            return box["d"]
        return orig(uP, uR, uQ, st, Sd, fsetup, use, G, un, *rest, **kw)
    sch._solve_g7 = _solve_g7
    return sch


def install_pred_probe(sch):
    """record only: the predictor u^P of every full-step attempt (the argument of _solve_g7), as host bytes"""
    import numpy as np
    orig = sch._solve_g7
    sch.s8_pred_probe = []

    def _solve_g7(uP, *rest, **kw):
        sch.s8_pred_probe.append(np.asarray(uP).copy())
        return orig(uP, *rest, **kw)
    sch._solve_g7 = _solve_g7
    return sch


# ================================================================================================ the member on the locked L
# the member coefficients (r, p, Pade, P, E, EW, EWd, chi, eta) as produced by s8_cheap_coef at section8-g7-20261229:
# sha256 of the canonical json (coef_sha), PINNED here.  s8_locked_pf.member(name) IS s8_cheap_coef.MEMBERS[name]() (it
# falls back to its own SPEC_4 typed HERM62 only when s8_cheap_coef lacks HERM62), so the recomputed-sha comparison is the
# same producer (recorded, a tautology); the independent checks (L008) are the pinned sha and, for HERM62, SPEC_4's typed
# copy s8_locked_pf.herm62_spec4().  Every LockMember asserts both
COEF_KEYS = ("r", "p", "pade", "P", "E", "EW", "EWd", "chi", "eta_N", "eta_D")
COEF_SHA = {"HERM33": "57f64dffd28e7dfb33afb516daf38ed28118a51e5d220c512f24b06e9704b2d9",
            "HERM44": "c8498c0bf180ca7ba6057d1e7deeb2c42b3e201b8e24ca002f9071598d42a579",
            "HERM62": "3d727471efc1703a7c5deb6a3c99a6b7a672eaac6bda18a0e43e83bd111339e6",
            "HERM71": "68726cb744953d85ec788acf985575a4be04212df2468d7b14600bfccef8e0ab"}


def _canon(x):
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return str(x)


def coef_sha(m, keys=COEF_KEYS):
    import hashlib
    return hashlib.sha256(json.dumps({k: _canon(m[k]) for k in keys}, sort_keys=True).encode()).hexdigest()


def member_record(name, rules):
    """the member this run integrates: its coefficient sha (asserted against the pinned value and against
    s8_cheap_coef.MEMBERS, the independent producer) and the sha of the predictor coefficients of the rule set"""
    m = PF.member(name)
    sh = coef_sha(m)
    sh_cf = coef_sha(PF.CF.MEMBERS[name]()) if name in PF.CF.MEMBERS else None
    sh_typed = coef_sha(PF.herm62_spec4()) if name == "HERM62" else None
    if name in COEF_SHA:
        assert sh == COEF_SHA[name], "s8_locked: %s coefficients sha %s != pinned %s" % (name, sh, COEF_SHA[name])
        assert sh_cf == sh, "s8_locked: %s coefficients differ from s8_cheap_coef (%s vs %s)" % (name, sh, sh_cf)
    if sh_typed is not None:
        assert sh_typed == sh, "s8_locked: HERM62 differs from SPEC_4's typed copy (%s vs %s)" % (sh_typed, sh)
    pc = PF.partI_predictor(m["r"]) if rules == "RL" else PF.three_level_predictor()
    import hashlib
    return dict(name=name, r=m["r"], p=m["p"], pade=list(m["pade"]), coef_sha=sh, coef_sha_s8_cheap_coef=sh_cf,
                coef_sha_pinned=COEF_SHA.get(name), coef_sha_spec4_typed=sh_typed,
                independence="s8_locked_pf.member = s8_cheap_coef.MEMBERS (same producer: coef_sha_s8_cheap_coef is a "
                             "tautology); independent: coef_sha_pinned (fixed in s8_locked.py at section8-g7-20261229) and, "
                             "for HERM62, coef_sha_spec4_typed (SPEC_4 typed copy)",
                predictor=("partI_predictor(r=%d)" % m["r"] if rules == "RL" else
                                                               "three_level_predictor"),
                predictor_sha=hashlib.sha256(json.dumps(_canon(pc), sort_keys=True).encode()).hexdigest(),
                tables="s8_locked_pf.table(%s, pass | est | %s): weights, Pade E zeros and predictor of THIS member; "
                       "the HERM(3,1) scheme object supplies only f, J f, the shifted solve of the linear part, the "
                       "ledger and the locked fallback pieces" % (name, "pred_RL" if rules == "RL" else "pred_3L"))


def levels_needed(name, rules):
    m = PF.member(name)
    js = list(m["EW"]) + list(m["EWd"]) + list(m["eta_N"]) + list(m["eta_D"])
    pc = PF.partI_predictor(m["r"]) if rules == "RL" else PF.three_level_predictor()
    js += [j for c in pc for (_k, j) in c]
    return 1 - min(j for j in js if j <= 0)


class LockMember:
    """HERM(r,p) on L_lock / L_frozen by partial fractions (module docstring).  sch: the locked HERM(3,1) scheme of this run
    (primitives, ledger, pieces); every count goes to sch.led"""

    def __init__(self, sch, name, rules, frozen, budget=B_LOCK):
        assert rules in RULES, rules
        self.sch, self.p, self.name, self.rules, self.frozen = sch, sch.p, name, rules, bool(frozen)
        self.jnp = sch.p.xp
        self.B = int(budget)
        self.theta = THETA[rules]
        self.relaxed = rules != "RL"
        self.member = member_record(name, rules)           # asserts the coefficient sha (pinned + s8_cheap_coef)
        self.T = {"pass": PF.table(name, "pass"), "est": PF.table(name, "est"),
                  "pred": PF.table(name, "pred_RL" if rules == "RL" else "pred_3L")}
        self.nlev = levels_needed(name, rules)
        self.cache = getattr(sch, "s8_setup_cache", None)
        self.e_ref = {}
        self.q_carry = 1.0
        self.qs, self.steps = [], []
        self.cnt = dict(steps=0, passes=0, rejected=0, fell_back=0, stop_floor=0, stop_theta=0, stop_theta_pass0=0,
                        reject_rate=0, reject_exit=0, reject_cap=0, reject_nonfinite=0, reject_inadmissible=0, L_form=0)
        self.last_pred = None
        self.pass_probe = None                              # test only: [dict(k, u, L, un)] per pass (record only)

    # -- counted helpers
    def _V(self, kind, n, k=1):
        self.sch._V(kind, n, k)

    def norm(self, v):
        return float(self.p.norm(v))

    def setL(self, u):
        self.cnt["L_form"] += 1
        self.sch.setL(u)

    def level(self, u, t, fu=None):
        sch = self.sch
        if fu is None:
            fu = sch.f(u, t)
        J = sch.jvp(u, fu, t) + sch.ft(u, t)
        self._V("axpy", int(u.size))
        return dict(u=u, f=fu, J=J)

    def vecs(self, lev):
        out = {}
        for j, L_ in lev.items():
            out[("u", j)], out[("f", j)], out[("J", j)] = L_["u"], L_["f"], L_["J"]
        return out

    def combine(self, tab, vecs, h, keep=None):
        """(c0 part, [b_k per pole]) of the atoms of tab (filter keep(key)); real for c0 and real poles, complex else"""
        c0, bs = None, [None] * len(tab.poles)
        n = None
        for key, (hp, a0, cks) in tab.atoms.items():
            if keep is not None and not keep(key):
                continue
            v = vecs[key]
            n = int(v.size)
            s = float(h) ** hp
            if a0 != 0.0:
                self._V("scale" if c0 is None else "axpy", n)
                c0 = (s * a0) * v if c0 is None else c0 + (s * a0) * v
            for i, (kind, _g) in enumerate(tab.poles):
                c = s * cks[i]
                if kind == "r":
                    t = c.real * v
                    self._V("axpy", n)
                else:
                    t = c * v
                    self._V("caxpy", n)
                bs[i] = t if bs[i] is None else bs[i] + t
        return c0, bs

    def apply(self, tab, c0, bs, h, n):
        """c0 + sum_real y_k + sum_pairs 2 Re y_k, y_k = (I - g_k h L)^-1 b_k with the scheme's current L"""
        out = c0
        for (kind, g), b in zip(tab.poles, bs):
            if b is None:
                continue
            y = self.sch.solve(float(g.real) if kind == "r" else complex(g), b, h)
            t = y if kind == "r" else 2.0 * self.jnp.real(y)
            if kind == "c":
                self._V("vop", n)
            out = t if out is None else out + t
            self._V("axpy", n)
        return out

    @staticmethod
    def _add(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return a + b

    # -- one step
    def predict(self, hist, h, t):
        """u^(0): the rule set's predictor with L formed at u_n (component 'pred')"""
        sch = self.sch
        lev = {j: hist[-1 + j] for j in range(0, -self.nlev, -1)}
        n = int(lev[0]["u"].size)
        with sch.led.component("pred"):
            self.setL(lev[0]["u"])
            Ln = sch.L
            c0, bs = self.combine(self.T["pred"], self.vecs(lev), h)
            u = self.apply(self.T["pred"], c0, bs, h, n)
        self.last_pred = u
        return u, Ln, lev

    def step(self, hist, h, t):
        from integrators.scheme import rhem3 as R3
        from integrators.scheme import hermlocked as HL
        sch, p, jnp = self.sch, self.p, self.jnp
        if self.cache is not None:
            self.cache.reset()                              # the arms' set-up cache: per full step (rhem3._step_body rule)
        tn1 = t + h
        u, Ln, lev = self.predict(hist, h, t)
        n = int(u.size)
        tab = self.T["pass"]
        V = self.vecs(lev)
        with sch.led.component("pass"):
            c0h, bh = self.combine(tab, V, h, keep=lambda key: key[1] <= 0)
        nu = 1.0 + self.norm(u)
        e_ref = self.e_ref.get(float(h))
        q0 = min(QCLIP[1], max(QCLIP[0], self.q_carry)) if self.relaxed else 1.0
        theta = self.theta
        rec = dict(t=tn1, dt=h, passes=[], e_ref=e_ref, q0=q0)
        nd_prev, reason, ok, kind = None, None, False, None
        inexact = sch.o.get("inexact") == "on"
        fk = sch.floor_knobs
        for k in range(PASS_CAP):
            self.cnt["passes"] += 1
            with sch.led.component("pass"):
                if self.frozen:
                    sch.L, sch.Lpoint = Ln, lev[0]["u"]
                else:
                    self.setL(u)                            # the lock: L re-formed at the iterate before every pass
                if self.pass_probe is not None:
                    self.pass_probe.append(dict(t=float(tn1), k=k, u=u, L=sch.L, un=lev[0]["u"]))
                if inexact and k >= 1:                      # rhem3._G_at (g10 switch 4)
                    tt = fk["inexact_eta"] * float(nd_prev) / float(nu)
                    sch._itol = max(fk["inexact_floor"], min(fk["inexact_cap"], tt)) if math.isfinite(tt) else \
                        fk["inexact_floor"]
                try:
                    fu = sch.f(u, tn1)
                    Ju = sch.jvp(u, fu, tn1) + sch.ft(u, tn1)
                    c0n, bn = self.combine(tab, {("u", 1): u, ("f", 1): fu, ("J", 1): Ju}, h, keep=lambda key: key[1] == 1)
                    phi = self.apply(tab, self._add(c0h, c0n), [self._add(x, y) for x, y in zip(bh, bn)], h, n)
                finally:
                    sch._itol = None
                d = phi - u
                self._V("axpy", n)
                nd = self.norm(d)
            q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
            rec["passes"].append(dict(k=k, d=nd, q=q))
            if q is not None:
                self.qs.append(q)
            if not math.isfinite(nd) or not bool(jnp.all(jnp.isfinite(phi))):
                reason = "nonfinite"
                self.cnt["reject_nonfinite"] += 1
                break
            u = phi
            if nd <= TOL * nu:
                ok, kind = True, "floor"
                break
            if k == 0 and self.relaxed and e_ref is not None and R3.fac_g7(q0) * nd <= theta * e_ref:
                ok, kind = True, "theta_pass0"
                break
            if k >= 2 and q is not None:
                if q > 1.0:
                    reason = "rate_gt1"
                    self.cnt["reject_rate"] += 1
                    break
                if e_ref is not None and R3.fac_g7(q) * nd <= theta * e_ref:
                    ok, kind = True, "theta"
                    break
                tg = HL.exit_target(TOL * nu, e_ref, q, theta)
                pn = HL.passes_needed(nd, q, tg)
                if k + pn > self.B:
                    reason = "pass_budget"
                    self.cnt["reject_exit"] += 1
                    break
            nd_prev = nd
        else:
            reason = "pass_cap"
            self.cnt["reject_cap"] += 1
        if ok and not p.admissible(u):
            ok, reason = False, "inadmissible"
            self.cnt["reject_inadmissible"] += 1
        lastq = [x["q"] for x in rec["passes"] if x["q"] is not None]
        if lastq and math.isfinite(lastq[-1]):
            self.q_carry = lastq[-1]
        rec.update(npass=len(rec["passes"]), stop=(kind if ok else None), reject=reason)
        if not ok:
            self.cnt["rejected"] += 1
            return None, rec
        self.cnt["stop_" + kind] += 1
        with sch.led.component("est"):
            new = self.level(u, tn1)
            V2 = dict(V)
            V2.update({("u", 1): new["u"], ("f", 1): new["f"], ("J", 1): new["J"]})
            c0e, be = self.combine(self.T["est"], V2, h)
            ev = self.apply(self.T["est"], c0e, be, h, n)
            e = self.norm(ev)
        if math.isfinite(e) and e > 0:
            self.e_ref[float(h)] = e
        rec["e"] = e
        self.cnt["steps"] += 1
        return new, rec

    def fallback(self, hist, h, t):
        """the locked fallback of rhem3._step_1d (halves: two HERM(1,2) pieces by sch._onestep_1d, Section 7.4 rule,
        halving to dt/32) -- s8_cheap.HermRP.fallback's body on this run's scheme; then f, J f at the level"""
        from integrators.scheme import rhem3 as R3
        sch = self.sch
        un, um, uq = hist[-1]["u"], hist[-2]["u"], hist[-3]["u"]
        sch._den = "Q23"
        sch._sub_kind = "fallback"
        sch._subnet_live = True
        sch._last_st = {}
        sch._fb = {"t_n": float(t), "dt": float(h), "un": un, "um": um, "uq": uq, "fn": None, "fm": None, "fq": None,
                   "uP": None}
        if sch.o["piece_stop"] == "relative":
            sch._fb.update(sch._piece_eref({}, {"e_prev": None}, h))
        u, tt = un, t
        try:
            with sch._tag("substep"):
                for frac in R3.FALLBACK_SCHEDULES[sch.o["fallback_schedule"]]:
                    u = sch._onestep_1d(u, tt, frac * h)
                    tt += frac * h
        finally:
            sch._subnet_live = False
            sch._fb = None
        self.cnt["fell_back"] += 1
        p = self.p
        if not bool(self.jnp.all(self.jnp.isfinite(u))) or float(p.norm(u)) > 1e6 * (1.0 + float(p.norm(un))):
            raise R3.StepFail("run failed: the fallback result is non-finite or blown up")
        return self.level(u, t + h)


# ================================================================================================ A4 (outside the loop)
class A4Check:
    """the member's step equation of an accepted full step recomputed OUTSIDE the solver loop on a fresh, uncounted
    problem: L_lock formed at the accepted state u_(n+1) (and, second number, at the stopping pass's point), polynomials
    of X by Horner with L.apply, N = f - L u, h N' = h (J f - L f) with J f by the locked finite difference (and by the
    exact jvp); R = E(X) u - [P u_n + h sum EW N + h sum EWd h N']; reported |E^-1 R| / (1 + |u|) (E^-1 by the partial
    fractions with the fresh L's solves) against 3e-10, and |R| / |E(X) u|"""

    def __init__(self, cx, name, part=PART):
        import s8_linear as SL
        self.prob = SL.make_prob(cx, part)
        self.m = PF.member(name)
        self.Einv = PF.table(name, "einv")
        self.rows = []

    def _poly(self, L, cs, v, h):
        out = float(cs[-1]) * v
        for c in reversed(cs[:-1]):
            out = h * L.apply(out) + float(c) * v
        return out

    def check(self, hist, u, h, t, Lpt=None):
        from integrators.scheme import rhem3 as R3
        import jax.numpy as jnp
        p, m = self.prob, self.m
        f = lambda x: p.f(x, 0.0)                                           # noqa: E731

        def jfd(x, fx):
            eps = R3.FD_EPS * (1.0 + float(p.norm(x))) / float(p.norm(fx))
            return (p.f(x + eps * fx, 0.0) - fx) * (1.0 / eps)
        lev = {1: u}
        for j in list(m["EW"]) + list(m["EWd"]):
            if j <= 0:
                lev[j] = hist[-1 + j]["u"]
        out = {}
        for lab, pt in (("Lnew", u), ("Lstop", Lpt)):
            if pt is None:
                continue
            L = p.Lmake(pt)
            for tag, jf in (("fd", jfd), ("exact", lambda x, fx: p.jvp(x, fx, 0.0))):
                N, D = {}, {}
                for j, x in lev.items():
                    fx = f(x)
                    N[j] = fx - L.apply(x)
                    D[j] = h * (jf(x, fx) - L.apply(fx))
                rhs = self._poly(L, m["P"], lev[0], h)
                for j, c in m["EW"].items():
                    rhs = rhs + h * self._poly(L, c, N[j], h)
                for j, c in m["EWd"].items():
                    rhs = rhs + h * self._poly(L, c, D[j], h)
                Eu = self._poly(L, m["E"], u, h)
                R = Eu - rhs
                hp, a0, cks = self.Einv.atoms[("v", 0)]
                G = a0 * R
                for i, (kind, g) in enumerate(self.Einv.poles):
                    if kind == "r":
                        y, _ = L.solve(float(g.real), cks[i].real * R, h)
                    else:
                        y, _ = L.solve(complex(g), cks[i] * R.astype(jnp.complex128), h)
                        y = 2.0 * jnp.real(y)
                    G = G + y
                out["%s_%s" % (lab, tag)] = dict(rel_R=float(p.norm(R)) / float(p.norm(Eu)),
                                                 G_over_1pu=float(p.norm(G)) / (1.0 + float(p.norm(u))))
        self.rows.append(dict(t=float(t + h), **{k + "_" + kk: v for k, d in out.items() for kk, v in d.items()}))


# ================================================================================================ start (members)
def start_levels(a, cx, h, nlev, budget=B_LOCK, part=PART):
    """states at t_0 .. t_(nlev-1) by the locked HERM(3,1) on L_lock (set-up reuse on) at h/8, march3 ramp start, every
    8th level kept.  -> (states, record with the start scheme's own ledger)"""
    from integrators.scheme import march3
    sch, prob, chk = build_scheme(a, cx, budget, part=part)
    if not chk["ok"]:
        raise RuntimeError("start scheme refused: %s" % chk["why"])
    w0 = time.time()
    states = {0: cx.S.u}
    h8 = h / 8.0
    if nlev > 1:
        def keep(S, *_):
            j = S["t"] / h
            if abs(j - round(j)) <= 1e-9 * max(1.0, j) and round(j) >= 1:
                states[int(round(j))] = S["u"]
        res = march3.march(sch, cx.S.u, 0.0, h8, (nlev - 1) * h, start="ramp1d", on_start=keep, on_step=keep)
        if res["status"] not in ("ok", "ok_halved") or any(j not in states for j in range(nlev)):
            raise RuntimeError("start march %s (levels %s)" % (res["status"], sorted(states)))
        st = res["status"]
    else:
        st = "ok"
    return [states[j] for j in range(nlev)], dict(nlev=nlev, dt8=h8, status=st, wall_s=time.time() - w0,
                                                  ledger=S3.led_counts(sch.led), scheme=(
                                                      "locked HERM(3,1), L_lock, set-up reuse, march3 ramp1d at dt/8, "
                                                      "every 8th level kept" if part != "lambda0" else
                                                      "Stage 3 HERM(3,1) on L_lambda0, march3 ramp1d at dt/8, every 8th "
                                                      "level kept"))


# ================================================================================================ one rung
def eps_T(U, case, root):
    import numpy as np
    import s8_cheap as SC
    return SC.eps_T(np, U, case, root)


def run_member(a, cx, info, r, root):
    import numpy as np
    import jax.numpy as jnp
    from integrators.scheme import rhem3 as R3
    w0 = time.time()
    h, N = float(r["dt"]), int(r["N"])
    part = LIN_PART[a.lin]
    sch, prob, chk = build_scheme(a, cx, a.budget, frozen=False, part=part)
    if not chk["ok"]:
        return dict(status="refused", reason=chk["why"])
    mem = LockMember(sch, a.scheme, a.rules, a.lin == "Lfrozen", a.budget)
    nlev = mem.nlev
    try:
        states, srec = start_levels(a, cx, h, nlev, a.budget, part=part)
    except RuntimeError as ex:
        return dict(status="failed", reason="start: %s" % ex, wall_s=time.time() - w0)
    with sch.led.component("start"):
        hist = [mem.level(u, j * h) for j, u in enumerate(states)]
    k0 = nlev - 1
    t = k0 * h
    nsteps = N if not a.maxsteps else min(N, k0 + a.maxsteps)
    a4 = A4Check(cx, a.scheme, part) if a.a4 else None
    status, reason = "ok", None
    stf = open(os.path.join(a.out, "steps.jsonl"), "w", buffering=1)
    try:
        for k in range(k0 + 1, nsteps + 1):
            if time.time() - w0 > MAX_RUN_S:
                raise WallLimit("run wall above %g s at step %d" % (MAX_RUN_S, k))
            _deadline()
            new, rec = mem.step(hist, h, t)
            if new is None:
                new = mem.fallback(hist, h, t)
                rec["kind"] = "fallback"
            else:
                rec["kind"] = "full"
                if a4 is not None and len(a4.rows) < 10:
                    a4.check(hist, new["u"], h, t, Lpt=sch.Lpoint)
                    a4.rows[-1]["npass"] = rec.get("npass")
            stf.write(json.dumps({kk: rec.get(kk) for kk in ("t", "kind", "npass", "stop", "reject", "e", "e_ref", "q0")},
                                 default=str) + "\n")
            hist.append(new)
            del hist[:-(nlev + 1)]
            t = k * h
            if a4 is not None and a.a4_only and len(a4.rows) >= 10:
                break
            if not bool(jnp.all(jnp.isfinite(new["u"]))):
                raise R3.StepFail("non-finite level")
    except R3.StepFail as ex:
        status, reason = "failed", "fallback failed: %s" % ex
    except WallLimit as ex:
        status, reason = "skipped_wall", str(ex)
    stf.close()
    counted = max(1, mem.cnt["steps"] + mem.cnt["fell_back"])         # the full steps actually taken
    U = hist[-1]["u"]
    end = dict(status=status, reason=reason, t_reached=t, ledger=S3.led_counts(sch.led), counters=dict(mem.cnt),
               counted_steps=counted, start=srec, start_levels=nlev, v3cnt=dict(sch.v3cnt),
               setup_cache=(mem.cache.record() if mem.cache is not None else None),
               q_median=(sorted(mem.qs)[len(mem.qs) // 2] if mem.qs else None), q_max=(max(mem.qs) if mem.qs else None),
               passes_per_step=mem.cnt["passes"] / counted, fallback_share=mem.cnt["fell_back"] / counted,
               budget_rejections=mem.cnt["reject_exit"], a4=(a4.rows if a4 else None),
               a4_steps=([dict(t=x["t"], npass=x.get("npass")) for x in a4.rows] if a4 else None),
               pf=dict(poles=[(k_, str(g)) for k_, g in mem.T["pass"].poles], solves_per_action=mem.T["pass"].n_solves()),
               member=mem.member,
               wall_s=time.time() - w0)
    if part == "lambda0":                               # G7 record (after the wall): rho(L_mu) at u(0) and at the end
        end.update(part=part, scalar_limit_dt_rho_Lmu=G7_LIMIT.get(a.scheme),
                   rho_Lmu=dict(t0=rho_Lmu(cx, states[0]), tend=rho_Lmu(cx, U)))
        for k_ in ("t0", "tend"):
            rr = end["rho_Lmu"][k_].get("rho")
            end["dt_rho_Lmu_" + k_] = (h * rr) if rr is not None else None
    if status == "ok" and end["fallback_share"] > FB_FAIL:
        end.update(status="failed", reason="fallback share %.3f > 5 %%" % end["fallback_share"])
    return end, U


def rho_Lmu(cx, U, maxit=None, seed=8103):
    """rho(L_mu) at U: s8_stage3.spectra's rule for its 'Lmu' operator (power_ritz2, z-uniform start, tol 1e-6, Stage 3's
    t_f iteration cap 300), record only"""
    import jax.numpy as jnp
    import numpy as np
    import s8_linear as SL
    import s8_stage2 as S2
    import ts_spec as TS
    t1 = time.time()
    try:
        prob = SL.make_prob(cx, "lambda0+mu")
        lin = SL.LinOps(prob)
        Ac = TS.Counted(lambda v: lin.V(U, v), "Lmu")
        p = TS.power_ritz2(Ac, S3._rvec_zu(np, jnp, U.shape, seed), S2._dot(jnp), int(maxit or S3.RHO_MAXIT_TF),
                           S3.RHO_TOL)
        return dict(rho=float(p["rho"]), converged=bool(p["converged"]), relres=float(p["relres"]), iters=int(p["iters"]),
                    matvecs=Ac.n, wall_s=time.time() - t1)
    except Exception as ex:                                  # noqa: BLE001  (a diagnostic; recorded, never fatal)
        return dict(rho=None, error="%s: %s" % (type(ex).__name__, ex))


def run_h31(a, cx, info, r, root):
    """HERM(3,1) RL: the arms job's set-up reuse scheme (Llock) or the same + install_frozen (Lfrozen), march3 as Stage 3"""
    import numpy as np
    from integrators.scheme import march3
    w0 = time.time()
    h, N = float(r["dt"]), int(r["N"])
    sch, prob, chk = build_scheme(a, cx, a.budget, frozen=(a.lin == "Lfrozen"))
    if not chk["ok"]:
        return dict(status="refused", reason=chk["why"]), None
    tf = float(r["t_f"])
    if a.maxsteps:
        tf = min(tf, (3 + a.maxsteps) * h)
    box = dict(n=0)

    def on_step(S, rec, u_prev):
        box["n"] += 1
        _deadline()
        if time.time() - w0 > MAX_RUN_S:
            raise WallLimit("run wall above %g s" % MAX_RUN_S)
    status, res, reason = "running", None, None
    try:
        res = march3.march(sch, cx.S.u, 0.0, h, tf, start="ramp1d", on_step=on_step)
        status = res["status"]
        reason = res.get("fail_reason")
    except WallLimit as ex:
        status, reason = "skipped_wall", str(ex)
    ok = res is not None and status in ("ok", "ok_halved")
    hd = os.path.join(a.out, "hl")
    rok, rerr = S3._hl_records(sch, hd, status, cx, a.name, PART, counted=(N - 3 if ok and not a.maxsteps else None))
    hs = S3.herm_summary(os.path.join(hd, "hl_records")) if rok else dict(error=rerr)
    counted = max(1, N - 3)
    try:
        fb = float(hs.get("steps_fell_back") or 0) / counted
    except (TypeError, ValueError):
        fb = None
    end = dict(status=("ok" if ok else status), march_status=status, reason=reason, t_reached=(res or {}).get("t"),
               ledger=S3.led_counts(sch.led), v3cnt=dict(sch.v3cnt), herm=hs, counted_steps=N - 3,
               frozen=getattr(sch, "s8_frozen", None),
               setup_cache=(sch.s8_setup_cache.record() if getattr(sch, "s8_setup_cache", None) else None),
               budget_rejections=int(sch.v3cnt.get("r4_pass_budget", 0)), fallback_share=fb,
               passes_per_step=hs.get("Nbar_k"), q_median=hs.get("q_full_median"), q_max=hs.get("q_full_max"),
               predictor="lock 6 (quintic, guarded; rational on the first step)", wall_s=time.time() - w0)
    if end["status"] == "ok" and fb is not None and fb > FB_FAIL:
        end.update(status="failed", reason="fallback share %.3f > 5 %%" % fb)
    return end, (res["u"] if ok else None)


def run_comparator(a, cx, info, r, root):
    """G6: s8_stage3._run_comparator on the K4 context (Stage 3's methods, solves, ramp start, records), its rows under
    OUT/s3 (row ids carry D10 = K2's rungs; the case is the folder's)"""
    import numpy as np
    import s8_methods as SM
    from integrators.baseline import ark4 as A4
    w0 = time.time()
    s3 = os.path.join(a.out, "s3")
    stage_inputs(s3)
    an = NS(out=s3, task="g6:%s:%s" % (a.case, a.scheme))
    c = dict(D=CASE_D[a.case], case=a.case, mu=info["mu"], lambda0=info["lambda0"])
    r = dict(r)
    if a.maxsteps:
        S3.MAXSTEPS = int(a.maxsteps)
    if a.scheme == "ARK4":
        rc = S3._run_comparator(an, None, cx, c, r, "ARK4", PART, lambda p: A4.ARK4(p))
    elif a.scheme == "ARK5":
        rc = S3._run_comparator(an, None, cx, c, r, "ARK5", PART, lambda p: SM.make("ARK5", p))
    else:
        levels, rrec = S3.ramp(an, None, cx, c, r, PART)
        rr = dict(t_levels=rrec.get("t_levels"), sha256=rrec.get("sha256"), ledger_start=rrec.get("ledger_start"),
                  wall_s=rrec.get("wall_s"), loaded=rrec.get("loaded"))
        rc = S3._run_comparator(an, None, cx, c, r, a.scheme, PART, lambda p: SM.make(a.scheme, p), start_levels=levels,
                                ramp_rec=rr)
    rid = S3.row_id(c["D"], PART, a.scheme, r["i"])
    e = rjson(os.path.join(s3, "runs", rid, "end.json"))
    if e is None:
        return dict(status="crash_or_wall", reason="no terminal end.json (rc %s)" % rc, wall_s=time.time() - w0), None
    U = None
    if e.get("status") == "ok":
        U = np.load(os.path.join(s3, "runs", rid, e["attempt_dir"], "state_tf.npy"))
    end = dict(status=("ok" if e["status"] == "ok" else "failed"), reason=e.get("end_cause"), s3_row=rid,
               s3_end=os.path.relpath(os.path.join(s3, "runs", rid, "end.json"), a.out), ledger=e.get("ledger"),
               gmres=e.get("gmres"), steps_done=e.get("steps_done"), budget_rejections=0, fallback_share=None,
               wall_s=time.time() - w0)
    return end, U


def cmd_rung(a):
    """one rung -> OUT/end.json (terminal; never overwritten).  Exit 0 = terminal, 4 = deadline"""
    need_on()
    import numpy as np
    import lk_ctx as LC
    LC.enable_x64()
    if os.path.isfile(os.path.join(a.out, "end.json")):
        return 0
    os.makedirs(a.out, exist_ok=True)
    stage_inputs(a.out)
    cx, info = make_case(a.case, a.root)
    rg = [x for x in stage3_rungs(a.case) if abs(x["courant"] - a.courant) < 1e-12]
    if not rg:
        raise SystemExit("s8_locked: no Stage 3 rung at Courant %g" % a.courant)
    r = rg[0]
    meta = dict(name=a.name, case=a.case, scheme=a.scheme, lin=a.lin, part=LIN_PART.get(a.lin), rules=a.rules,
                budget=a.budget, tol=TOL, rung=r,
                info={k: v for k, v in info.items() if k != "ic_check"}, argv=sys.argv,
                switches=dict(S8_LOCKED=ENABLE, S8_G6_ARK5=G6_ARK5), utc=time.strftime("%FT%TZ", time.gmtime()))
    wjson(os.path.join(a.out, "meta.json"), meta)
    U = None
    try:
        if a.scheme in COMPS:
            end, U = run_comparator(a, cx, info, r, a.root)
        elif a.scheme == "HERM31" and a.rules == "RL":
            end, U = run_h31(a, cx, info, r, a.root)
        else:
            res = run_member(a, cx, info, r, a.root)
            end, U = res if isinstance(res, tuple) else (res, None)
    except Deadline as ex:
        say("deadline: %s" % ex)
        return 4
    if U is not None and end.get("status") == "ok" and not (a.maxsteps or a.a4_only):
        np.save(os.path.join(a.out, "state_tf.npy"), np.asarray(U))
        end.update(eps_T(U, a.case, a.root))
        if end.get("eps_T") is not None and end["eps_T"] > ERR_FAIL:
            end.update(status="failed", reason="eps_T %.3g > 1e-1" % end["eps_T"])
    end.update(name=a.name, courant=r["courant"], courant_actual=r["courant_actual"], N=r["N"], dt=r["dt"], t_f=r["t_f"],
               case=a.case, scheme=a.scheme, lin=a.lin, rules=a.rules, budget=a.budget, tol=TOL,
               block_alg="off (shifted solves; no FFT blocks on the locked L)", maxsteps=a.maxsteps or None,
               utc=time.strftime("%FT%TZ", time.gmtime()))
    if a.maxsteps or a.a4_only:
        wjson(os.path.join(a.out, "end_smoke.json"), end)       # a smoke / A4-only run never writes the done marker
    else:
        wjson(os.path.join(a.out, "end.json"), end)
    say("rung %s C %g: %s %s eps_T %s wall %.0f s" % (a.name, r["courant"], end["status"], end.get("reason") or "",
                                                       end.get("eps_T"), end.get("wall_s", 0)))
    return 0


# ================================================================================================ ladder
def est_run_s(scheme, rules, N, nlev=1, part=PART):
    if part == "lambda0":
        a_, b_ = COST_L0["member"]
        return a_ + START_PER_LEVEL_S_L0 * nlev + b_ * N
    if scheme in COMPS:
        a_, b_ = COST["comp"]
    elif scheme == "HERM31" and rules == "RL":
        a_, b_ = COST["HERM31"]
    else:
        a_, b_ = COST["member"]
        a_ += START_PER_LEVEL_S * nlev
    return a_ + b_ * N


def rung_failed(e):
    return e.get("status") not in ("ok", "skipped_wall", "skipped_est")


def cmd_ladder(a):
    need_on()
    if a.lin not in LINS:
        raise SystemExit("s8_locked: --lin must be Llock, Lfrozen or Llock_l0 (got %s)" % a.lin)
    if a.lin == "Llock_l0" and (a.scheme not in NEW or a.case not in G7_CASES or a.rules not in RULES):
        raise SystemExit("s8_locked: L_lambda0 (G7) runs the members %s on %s with RL|R1|R2 only" % (NEW, G7_CASES))
    if a.rungs != "S3":
        raise SystemExit("s8_locked: the locked linear parts use the Stage 3 rungs (--rungs S3)")
    if abs(float(a.tol) - TOL) > 1e-20 and a.scheme not in COMPS:
        raise SystemExit("s8_locked: G4 / G5 / G6 run at tol 3e-10 only")
    if a.scheme in COMPS and (a.case != "K4" or a.lin != "Llock" or a.rules != "none"):
        raise SystemExit("s8_locked: comparators run here only on K4 / Llock (G6)")
    if a.scheme == "ARK5" and not G6_ARK5:
        lad = os.path.join(a.out, "ladders", "%s.json" % a.name)
        if not os.path.isfile(lad):
            wjson(lad, dict(name=a.name, stopped="not_run_failed_verification", rungs=[],
                            why="ARK5 was dropped in Stage 3 (failed the Stage 0 1-D heat slope verification); no Stage "
                                "3 run exists; S8_G6_ARK5=on runs s8_methods.ARK5"))
        return 0
    if a.scheme not in COMPS and a.rules not in RULES:
        raise SystemExit("s8_locked: --rules RL|R1|R2 for HERM members")
    lad = os.path.join(a.out, "ladders", "%s.json" % a.name)
    if os.path.isfile(lad):
        return 0
    rungs = sorted([r for r in stage3_rungs(a.case) if r["status"] == "run"], key=lambda r: r["courant"])
    nlev = levels_needed(a.scheme, a.rules) if (a.scheme in MEMBERS and not (a.scheme == "HERM31" and a.rules == "RL")) else 1
    rows, stopped, rate = [], None, None
    for r in rungs:
        rd = os.path.join(a.out, "runs", "%s_C%g" % (a.name, r["courant"]))
        ep = os.path.join(rd, "end.json")
        e = rjson(ep)
        if e is None:
            est = est_run_s(a.scheme, a.rules, r["N"], nlev, LIN_PART[a.lin]) if rate is None else \
                rate[0] + rate[1] * r["N"]
            if est > MAX_RUN_S:
                e = dict(status="skipped_est", reason="estimated %.0f s > %.0f s (20-min rule)" % (est, MAX_RUN_S),
                         courant=r["courant"], N=r["N"], est_s=est)
                wjson(ep, e)
            else:
                dl = float(os.environ.get("S8_DEADLINE", "0") or 0)
                if dl and time.time() + 1.5 * est > dl:
                    say("deadline: rung %g not started" % r["courant"])
                    return 4
                cmd = [PY, "-B", os.path.abspath(__file__), "rung", "--name", a.name, "--case", a.case, "--scheme",
                       a.scheme, "--lin", a.lin, "--rules", a.rules, "--budget", str(a.budget), "--courant",
                       repr(r["courant"]), "--root", a.out, "--out", rd]
                try:
                    rc = subprocess.run(cmd, timeout=MAX_RUN_S + 900).returncode
                except subprocess.TimeoutExpired:
                    rc = None
                    e = dict(status="skipped_wall", reason="killed at %.0f s (20-min rule + set-up margin)"
                             % (MAX_RUN_S + 900), courant=r["courant"], N=r["N"])
                    wjson(ep, e)
                if rc == 4:
                    return 4
                e = rjson(ep)
                if e is None:
                    say("rung %g: no end.json (rc %s): ladder stops for a retry" % (r["courant"], rc))
                    return 3
                if e.get("status") == "ok" and e.get("wall_s"):
                    b_ = float(e["wall_s"]) / max(1, int(r["N"]))
                    rate = (0.0, b_)
        rows.append(dict(courant=r["courant"], N=r["N"], status=e.get("status"), reason=e.get("reason"),
                         eps_T=e.get("eps_T"), budget_rejections=e.get("budget_rejections"),
                         fallback_share=e.get("fallback_share"), passes_per_step=e.get("passes_per_step")))
        if a.lin == "Llock_l0":
            rows[-1].update(fell_back=(e.get("counters") or {}).get("fell_back"), dt=r["dt"],
                            dt_rho_Lmu_t0=e.get("dt_rho_Lmu_t0"), dt_rho_Lmu_tend=e.get("dt_rho_Lmu_tend"))
        if rung_failed(e):
            stopped = "failed at Courant %g: %s" % (r["courant"], e.get("reason") or e.get("status"))
            break
    rec = dict(name=a.name, case=a.case, scheme=a.scheme, lin=a.lin, rules=a.rules, budget=a.budget, rungs=rows,
               stopped=stopped or "all rungs done", utc=time.strftime("%FT%TZ", time.gmtime()))
    if a.lin == "Llock_l0":
        rec.update(g7_limits(a.scheme, rows))
    wjson(lad, rec)
    return 0


def g7_limits(scheme, rows):
    """SPEC_8 1 per ladder: the largest Courant that ran ok with no fallback (halved) step, dt rho(L_mu) there (at u(0) and
    at the end), the smallest Courant with a fallback step, and the member's scalar-model limit beside them"""
    ok0 = [x for x in rows if x.get("status") == "ok" and x.get("fell_back") == 0]
    fb = [x for x in rows if (x.get("fell_back") or 0) > 0]
    b = max(ok0, key=lambda x: x["courant"]) if ok0 else None
    f = min(fb, key=lambda x: x["courant"]) if fb else None
    return dict(courant_max_no_fallback=(b["courant"] if b else None),
                dt_rho_Lmu_t0_at_max_no_fallback=(b.get("dt_rho_Lmu_t0") if b else None),
                dt_rho_Lmu_tend_at_max_no_fallback=(b.get("dt_rho_Lmu_tend") if b else None),
                courant_min_with_fallback=(f["courant"] if f else None),
                dt_rho_Lmu_t0_at_min_with_fallback=(f.get("dt_rho_Lmu_t0") if f else None),
                scalar_limit_dt_rho_Lmu=G7_LIMIT.get(scheme),
                note="no-fallback = status ok and 0 fallback steps; rungs not run (skipped_est / skipped_wall / after "
                     "the ladder stop) are not evidence either way")


# ================================================================================================ tests
def test_pf(a):
    res = PF.check_all()
    wjson(os.path.join(a.out, "pf.json"), res)
    return res["ok"], dict(pf_ok=res["ok"], pf_worst_rel_term_scale=res["worst_rel"], pf_literal_ok=res["literal_ok"],
                           predictor_ok=res["predictor"]["ok"], herm31_pred_equals_locked=res["predictor"][
                               "herm31_equals_locked"], herm62_exact=res["predictor"]["herm62_exact"]["ok"])


def test_a4(a, members, lin="Llock", case=None, courant=None, tag="", maxsteps=0, min_rows=10, optional=False):
    """A4 for each member on L_lock (RL; G7: on L_lambda0, lin Llock_l0): 10 accepted steps (min_rows within maxsteps
    steps when given), recomputed outside the loop on the run's own linear part; bar 3e-10"""
    out, ok = {}, True
    case = case or a.case
    courant = a.courant if courant is None else courant
    for m in members:
        d = os.path.join(a.out, "a4_%s%s" % (m, tag))
        cmd = [PY, "-B", os.path.abspath(__file__), "rung", "--name", "A4_%s" % m, "--case", case, "--scheme", m,
               "--lin", lin, "--rules", a.rules, "--budget", "19", "--courant", repr(courant), "--root", a.root,
               "--out", d, "--a4", "--a4-only"] + (["--maxsteps", str(int(maxsteps))] if maxsteps else [])
        rc = subprocess.run(cmd).returncode
        e = rjson(os.path.join(d, "end_smoke.json")) or {}
        rows = e.get("a4") or []
        mx = max((x.get("Lnew_fd_G_over_1pu", float("inf")) for x in rows), default=None)
        mxs = max((x.get("Lstop_fd_G_over_1pu", float("nan")) for x in rows), default=None)
        mxe = max((x.get("Lnew_exact_G_over_1pu", float("nan")) for x in rows), default=None)
        good = rc == 0 and len(rows) >= min_rows and mx is not None and mx <= 3e-10
        note = None
        if optional and rc == 0 and not rows:             # an optional (stiff) point with no accepted full step: recorded
            good, note = True, "no full step accepted (expected: past the scalar limit)"
        ok = ok and good
        out[m] = dict(ok=good, rc=rc, n=len(rows), max_G_over_1pu_Lnew_fd=mx, max_Lstop_fd=mxs, max_Lnew_exact=mxe,
                      status=e.get("status"), reason=e.get("reason"), fell_back=(e.get("counters") or {}).get("fell_back"),
                      case=case, courant=courant, min_rows=min_rows, maxsteps=maxsteps or None,
                      passes=[x.get("npass") for x in (e.get("a4_steps") or [])], member=e.get("member"),
                      dt_rho_Lmu_t0=e.get("dt_rho_Lmu_t0"), optional=optional, note=note)
    return ok, out


G7_SOLVE_BAR = 1e-8          # shifted-solve true residual and E^-1 (partial fractions vs product of factors), relative


def apply_split(apply, y, jnp):
    """L y for complex y by a REAL linear operator L: L Re y + i L Im y (exact).  The locked JH.L3D.apply is a jax.jvp
    with a real primal and refuses a complex tangent (TypeError; the G7 pf gate crashed on it, laptop 30 Dec 17:05 UTC)"""
    if not jnp.iscomplexobj(y):
        return apply(y)
    return apply(jnp.real(y)) + 1j * apply(jnp.imag(y))


def test_l0_solves(a, members, case=None, courant=None):
    """G7 gate, shifted solves on L_lambda0 (the locked JH.L3D at u(0) of the case, the rung's dt): for every member,
    (1) each pole's solve (I - g dt L) y = b (real g; complex g with complex data): true residual / |b|; (2) E(dt L)^-1 v by
    the partial fractions of s8_locked_pf (c0 v + real terms + 2 Re of the pair terms) against the product of the
    factors E(X) = E_0 prod (1 - X / rho_k) (every zero, conjugates included, solved one after the other), and the
    imaginary part the product leaves; (3) the same for the predictor / pass weight tables' atom with the largest
    numerator degree applied as num(dt L) v then the product -- recorded, not gated (num(dt L) amplifies the solve
    tolerance by |num|).  v = f(u(0)).  Bars: (1), (2) <= 1e-8 (the GMRES true-residual tolerance S5_SOLVE_TOL is 1e-12 in the job)"""
    import jax.numpy as jnp
    import s8_linear as SL
    case = case or a.case
    courant = a.courant if courant is None else courant
    cx, info = make_case(case, a.root)
    r = [x for x in stage3_rungs(case) if abs(x["courant"] - courant) < 1e-12][0]
    h = float(r["dt"])
    prob = SL.make_prob(cx, "lambda0")
    u0 = cx.S.u
    L = prob.Lmake(u0)
    v = prob.f(u0, 0.0)
    nrm = lambda x: float(prob.norm(jnp.real(x))) + float(prob.norm(jnp.imag(x)))      # noqa: E731

    def solve(g, b):
        y, _ = L.solve(g, b, h)
        res = (y - complex(g) * h * apply_split(L.apply, y, jnp) if isinstance(g, complex) else y - g * h * L.apply(y)) - b
        return y, nrm(res) / max(nrm(b), 1e-300)

    def product(Ecoef, pl, b):
        w = b * (1.0 / float(Ecoef[0]))
        for kind, g in pl:
            if kind == "r":
                w, _ = solve(float(g.real), w)
            else:
                w, _ = solve(complex(g), w.astype(jnp.complex128))
                w, _ = solve(complex(g).conjugate(), w)
        return jnp.real(w), nrm(jnp.imag(w)) / max(nrm(w), 1e-300)

    def pfapply(tab, key, b):
        hp, a0, cks = tab.atoms[key]
        G = (a0 * (h ** hp)) * b
        for i, (kind, g) in enumerate(tab.poles):
            c = cks[i] * (h ** hp)
            if kind == "r":
                y, _ = solve(float(g.real), c.real * b)
            else:
                y, _ = solve(complex(g), c * b.astype(jnp.complex128))
                y = 2.0 * jnp.real(y)
            G = G + y
        return G

    def poly(cs, b):
        out = float(cs[-1]) * b
        for c in reversed(cs[:-1]):
            out = h * L.apply(out) + float(c) * b
        return out
    out, ok = dict(case=case, courant=r["courant"], dt=h, bar=G7_SOLVE_BAR, members={}), True
    for m in members:
        mm = PF.member(m)
        E = mm["E"]
        T = PF.table(m, "einv")
        rec = dict(poles=[(k_, str(g)) for k_, g in T.poles], solve_res={})
        for kind, g in T.poles:
            _, rr = solve(float(g.real) if kind == "r" else complex(g),
                          v if kind == "r" else v.astype(jnp.complex128))
            rec["solve_res"][str(g)] = rr
        G = pfapply(T, ("v", 0), v)
        P, im = product(E, T.poles, v)
        rec["einv_pf_vs_product"] = nrm(G - P) / max(nrm(P), 1e-300)
        rec["product_imag_rel"] = im
        good = max(rec["solve_res"].values()) <= G7_SOLVE_BAR and rec["einv_pf_vs_product"] <= G7_SOLVE_BAR
        info_rows = {}
        for ctx in ("pass", "pred_RL"):
            atoms = PF.context_atoms(m, ctx)
            key = max(atoms, key=lambda k_: (len(atoms[k_]), str(k_)))
            Tc = PF.table(m, ctx)
            hp = Tc.atoms[key][0]
            Gc = pfapply(Tc, key, v)
            Pc, _ = product(E, Tc.poles, poly([float(c) for c in atoms[key]], v) * (h ** hp))
            info_rows[ctx] = dict(atom=str(key), deg_num=len(atoms[key]) - 1, rel=nrm(Gc - Pc) / max(nrm(Pc), 1e-300))
        rec["weights_recorded_not_gated"] = info_rows
        rec["ok"] = bool(good)
        ok = ok and good
        out["members"][m] = rec
    return ok, out


def install_pass_probe(sch, rec):
    """record only (outermost wrapper): per full step the L formations (rhem3 n_Lform over _step_body: predictor + attempt),
    per attempt the iterate u^(k) entering each pass and the operator object G applied at that pass (sch.L after G)"""
    o_sb, o_sg = sch._step_body, sch._solve_g7

    def _step_body(S, h, tight):
        n0 = sch.cnt.d["n_Lform"]
        rec.append(dict(nL=None, att=[], ok=False))
        try:
            out = o_sb(S, h, tight)
            rec[-1]["ok"] = True
            return out
        finally:
            rec[-1]["nL"] = sch.cnt.d["n_Lform"] - n0

    def _solve_g7(uP, uR, uQ, st, Sd, setup, use, G, un, *rest, **kw):
        att = dict(un=un, uP=uP, passes=[])
        if rec:
            rec[-1]["att"].append(att)

        def G2(u):
            att["passes"].append(dict(u=u))
            out = G(u)
            att["passes"][-1]["L"] = sch.L
            return out
        G2.Fbox = G.Fbox
        return o_sg(uP, uR, uQ, st, Sd, setup, use, G2, un, *rest, **kw)
    sch._step_body, sch._solve_g7 = _step_body, _solve_g7
    return sch


def hand_noreform_funcs():
    """TEST ONLY, the independent side of the SPEC_5 4 bit check (L008): the locked code itself with re-forming switched
    off by hand, at the L-forming sites: rhem3's own _passes_v3 and _solve_g7 source, recompiled with exactly two line
    edits -- (1) _solve_g7 (v3 branch): pass 0's L at u_n instead of u^P; (2) _passes_v3: the re-forming line
    'Sd[0] = setup(u)' skipped.  Nothing of install_frozen is used; rhem3.py is not edited (the copies live on this
    scheme built with them only: build_hand_scheme puts them on the class for the build -- so hermlocked's exit-rule
    wrapper and the other lock wrappers wrap THEM -- and restores the class at once)."""
    import inspect
    import textwrap
    from integrators.scheme import rhem3 as R3
    edits = {"_passes_v3": ("                Sd[0] = setup(u)                         # L (and r) re-formed ONCE, at the new iterate",
                            "                pass                                     # S8 TEST: re-forming switched off by hand"),
             "_solve_g7": ("                Sd[0] = setup(uP)\n                return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, \"main\", False)",
                           "                Sd[0] = setup(un)                        # S8 TEST: pass 0 at u_n\n                return self._passes_g7(uP, st, Sd, setup, G, un, h, tn1, theta, \"main\", False)")}
    out = {}
    for name, (old, new) in edits.items():
        src = textwrap.dedent(inspect.getsource(getattr(R3.RHEM3, name)))
        old_d, new_d = textwrap.dedent(old) if False else old[4:], new[4:]
        old_d = old_d.replace("\n    ", "\n")
        new_d = new_d.replace("\n    ", "\n")
        if src.count(old_d) != 1:
            raise RuntimeError("hand switch: the edit site of %s is not unique / not found" % name)
        ns = {}
        exec(compile(src.replace(old_d, new_d), "<s8 hand %s>" % name, "exec"), vars(R3), ns)
        out[name] = ns[name]
    return out


def build_hand_scheme(a, cx, budget=B_LOCK):
    from integrators.scheme import rhem3 as R3
    fn = hand_noreform_funcs()
    keep = {k: R3.RHEM3.__dict__[k] for k in fn}
    try:
        for k, f in fn.items():
            setattr(R3.RHEM3, k, f)
        sch, prob, chk = build_scheme(a, cx, budget)
    finally:
        for k, f in keep.items():
            setattr(R3.RHEM3, k, f)
    import types
    how = {}
    for k, f in fn.items():                    # a site no wrapper captured during the build: bound on the object
        if k not in sch.__dict__:
            setattr(sch, k, types.MethodType(f, sch))
            how[k] = "bound on the scheme object"
        else:
            how[k] = "wrapped by the lock's own wrappers (built while the class held the hand copy)"
    sch.s8_hand = how
    return sch, prob, chk


def test_frozen(a):
    """L_frozen checks (G4).  At a rung with multi-pass steps (default K2, Courant 0.6):
    (1) bit check: the predictor u^P of the first full step is the same bytes on L_frozen and L_lock;
    (2) counts: on L_frozen every full step forms L exactly once (rhem3 n_Lform over the step = 1) whatever its passes;
        on L_lock it forms 1 (predictor, first step only) + passes;
    (3) independent operator check: at a pass k >= 2 the operator the solver applied, times a random v, equals a FRESH
        L(u_n) v (fresh problem, outside the wrapper) to <= 1e-14 and differs from a fresh L(u^(k)) v (the test can fail);
        on L_lock the same check gives the opposite (applied = L(u^(k)));
    (4) the states after the same full steps differ between L_frozen and L_lock beyond round-off;
    (5) the member path (HERM(4,4) RL): predictor bytes equal; L formed once per step on L_frozen, 1 + passes on L_lock;
        states differ."""
    import numpy as np
    import lk_ctx as LC
    import s8_linear as SLn
    from integrators.scheme import march3
    LC.enable_x64()
    os.makedirs(a.out, exist_ok=True)
    stage_inputs(a.out)
    cx, info = make_case(a.case, a.root)
    r = [x for x in stage3_rungs(a.case) if abs(x["courant"] - a.courant) < 1e-12][0]
    h = float(r["dt"])
    NST = int(os.environ.get("S8_LOCKED_FROZEN_STEPS", "4"))
    res, why = {}, []

    class Stop(Exception):
        pass
    runs = {}
    for lin in LINS + ("Lhand",):
        if lin == "Lhand":
            sch, prob, chk = build_hand_scheme(NS(out=a.out), cx, B_LOCK)
        else:
            sch, prob, chk = build_scheme(NS(out=a.out), cx, B_LOCK, frozen=(lin == "Lfrozen"))
        install_pred_probe(sch)
        rec = []
        install_pass_probe(sch, rec)
        box = dict(n=0, u=None, us=[])

        def on_step(S, rr, u_prev, box=box):
            box["n"] += 1
            box["us"].append(np.asarray(S["u"]).copy())
            if box["n"] >= NST:
                box["u"] = S["u"]
                raise Stop()
        try:
            march3.march(sch, cx.S.u, 0.0, h, r["t_f"], start="ramp1d", on_step=on_step)
        except Stop:
            pass
        runs[lin] = dict(sch=sch, rec=rec, u=box["u"], pred=sch.s8_pred_probe, us=box["us"])
    fz, lk, hd = runs["Lfrozen"], runs["Llock"], runs["Lhand"]
    # SPEC_5 4: wrapper (install_frozen) == hand switch in the locked code, bit for bit, at every full step; lock differs
    ex = []
    passes_fz = [sum(len(x["passes"]) for x in st["att"]) for st in fz["rec"] if st["ok"]]
    for k_ in range(min(len(fz["us"]), len(hd["us"]), len(lk["us"]))):
        A, Bh, C = fz["us"][k_], hd["us"][k_], lk["us"][k_]
        ex.append(dict(step=k_ + 1, passes=(passes_fz[k_] if k_ < len(passes_fz) else None),
                       bitwise_frozen_eq_hand=A.tobytes() == Bh.tobytes(), max_abs_frozen_minus_hand=float(np.max(np.abs(A - Bh))),
                       max_abs_frozen_minus_lock=float(np.max(np.abs(A - C))), max_abs_hand_minus_lock=float(np.max(np.abs(Bh - C))),
                       rel_frozen_vs_lock=float(np.linalg.norm(A - C) / np.linalg.norm(C))))
    res["exact_vs_hand"] = ex
    res["hand_sites"] = hd["sch"].s8_hand
    if not ex or not all(x["bitwise_frozen_eq_hand"] for x in ex):
        why.append("L_frozen (wrapper) != hand switch bit for bit: %s" % [x["max_abs_frozen_minus_hand"] for x in ex])
    if not any((x["passes"] or 0) >= 3 and x["max_abs_frozen_minus_lock"] > 0.0 and x["max_abs_hand_minus_lock"] > 0.0
               for x in ex):
        why.append("no step with >= 3 passes where the lock differs from the frozen runs (the bit check could not fail)")
    p0, p1 = lk["pred"][0], fz["pred"][0]
    res["pred_bitwise_equal_first_step"] = p0.tobytes() == p1.tobytes()
    if not res["pred_bitwise_equal_first_step"]:
        why.append("first-step predictor bytes differ")
    steps = {}
    for lin, R in runs.items():
        rows = []
        for st in R["rec"]:
            np_ = sum(len(x["passes"]) for x in st["att"])
            rows.append(dict(ok=st["ok"], attempts=len(st["att"]), passes=np_, L_formed=st["nL"],
                             distinct_L=len(set(id(p["L"]) for x in st["att"] for p in x["passes"]))))
        steps[lin] = rows
    res["steps"] = steps
    res["frozen_wrapper"] = fz["sch"].s8_frozen
    full = [x for x in steps["Lfrozen"] if x["ok"]]
    if not any(x["passes"] >= 3 for x in full):
        why.append("no frozen step with >= 3 passes at this rung: the check would be vacuous")
    for x in full:
        if x["L_formed"] != 1 or x["distinct_L"] != 1:
            why.append("L_frozen step formed L %s times (%s distinct operators) over %d passes" % (
                x["L_formed"], x["distinct_L"], x["passes"]))
    for k_, x in enumerate(steps["Llock"]):
        if x["ok"] and x["L_formed"] - x["passes"] not in (0, 1):
            why.append("L_lock step %d formed L %s times over %d passes (want passes, +1 if the predictor formed one)" % (
                k_, x["L_formed"], x["passes"]))
    # (3) independent operator check, at the first pass k >= 2 of each run
    fresh = SLn.make_prob(cx, PART)
    v = np.random.default_rng(4242).standard_normal(np.asarray(cx.S.u).shape)
    import jax.numpy as jnp
    v = jnp.asarray(v)

    def rel(x, y):
        return float(np.linalg.norm(np.asarray(x) - np.asarray(y)) / np.linalg.norm(np.asarray(y)))
    opc = {}
    for lin, R in runs.items():
        hit = None
        for st in R["rec"]:
            for at in st["att"]:
                if len(at["passes"]) >= 3:
                    hit = (at, 2)
                    break
            if hit:
                break
        if hit is None:
            opc[lin] = None
            why.append("%s: no attempt with a pass k >= 2" % lin)
            continue
        at, k = hit
        Av = at["passes"][k]["L"].apply(v)
        Bn = fresh.Lmake(at["un"]).apply(v)
        Ck = fresh.Lmake(at["passes"][k]["u"]).apply(v)
        opc[lin] = dict(k=k, rel_applied_vs_L_un=rel(Av, Bn), rel_applied_vs_L_uk=rel(Av, Ck), rel_L_un_vs_L_uk=rel(Bn, Ck))
    res["operator_check"] = opc
    if opc.get("Lfrozen"):
        o = opc["Lfrozen"]
        if not (o["rel_applied_vs_L_un"] <= 1e-14 and o["rel_applied_vs_L_uk"] > 1e-10):
            why.append("L_frozen operator check failed: %s" % o)
    if opc.get("Llock"):
        o = opc["Llock"]
        if not (o["rel_applied_vs_L_uk"] <= 1e-14 and o["rel_applied_vs_L_un"] > 1e-10):
            why.append("L_lock operator check (falsifier) failed: %s" % o)
    du = rel(fz["u"], lk["u"]) if fz["u"] is not None and lk["u"] is not None else None
    res["state_rel_diff_after_%d_steps" % NST] = du
    if du is None or not du > 1e-13:
        why.append("states of L_frozen and L_lock do not differ beyond round-off: %s" % du)
    # (5) member path
    nm = a.members[0] if a.members else "HERM44"
    mres = {}
    sch, prob, chk = build_scheme(NS(out=a.out), cx, B_LOCK)
    m0 = LockMember(sch, nm, "RL", False)
    states, srec = start_levels(NS(out=a.out), cx, h, m0.nlev)
    out_u = {}
    for lin in LINS:
        s_, _p, _c = build_scheme(NS(out=a.out), cx, B_LOCK)
        mm = LockMember(s_, nm, "RL", lin == "Lfrozen")
        hist = [mm.level(u, j * h) for j, u in enumerate(states)]
        t = (mm.nlev - 1) * h
        u0, _, _ = mm.predict(hist, h, t)
        mres.setdefault("pred_bytes", []).append(np.asarray(u0).tobytes())
        mm.cnt["L_form"] = 0
        rows = []
        for k_ in range(NST):
            l0, p0_ = mm.cnt["L_form"], mm.cnt["passes"]
            new, rr = mm.step(hist, h, t)
            if new is None:
                new = mm.fallback(hist, h, t)
            rows.append(dict(passes=mm.cnt["passes"] - p0_, L_formed=mm.cnt["L_form"] - l0, stop=rr.get("stop"),
                             reject=rr.get("reject")))
            hist.append(new)
            del hist[:-(mm.nlev + 1)]
            t += h
        mres[lin] = rows
        out_u[lin] = hist[-1]["u"]
        for x in rows:
            want = 1 if lin == "Lfrozen" else 1 + x["passes"]
            if x["reject"] is None and x["L_formed"] != want:
                why.append("member %s %s: L formed %d over %d passes (want %d)" % (nm, lin, x["L_formed"], x["passes"], want))
    mres["pred_bitwise_equal"] = mres["pred_bytes"][0] == mres["pred_bytes"][1]
    del mres["pred_bytes"]
    mres["state_rel_diff"] = rel(out_u["Lfrozen"], out_u["Llock"])
    if not mres["pred_bitwise_equal"]:
        why.append("member predictor bytes differ")
    if not any(x["passes"] >= 2 for x in mres["Lfrozen"]):
        why.append("member: no step with >= 2 passes")
    if not mres["state_rel_diff"] > 1e-13:
        why.append("member states do not differ beyond round-off")
    res["member_%s" % nm] = mres
    res["rung"] = dict(case=a.case, courant=r["courant"], N=r["N"], dt=h)
    res["why"] = why
    return not why, res


def test_frozen_member(a):
    """G4, members on L_frozen (no hand-switch twin): the independent operator check.  K2 (default), dt = the Courant-0.6
    Stage 3 rung's dt x (a.courant / 0.6) so that member steps take >= 3 passes; for each member: start, then up to
    S8_LOCKED_FROZEN_STEPS full steps on L_frozen and on L_lock with the pass probe; at the first pass k >= 2 of each:
    applied operator x v (random v) vs a FRESH L(u_n) v and a FRESH L(u^(k)) v (fresh problem, outside the driver).
    Pass: L_frozen applied == L(u_n) (rel <= 1e-14) and != L(u^(k)) (rel > 1e-10); L_lock the opposite (falsifier)."""
    import numpy as np
    import jax.numpy as jnp
    import lk_ctx as LC
    import s8_linear as SLn
    LC.enable_x64()
    os.makedirs(a.out, exist_ok=True)
    stage_inputs(a.out)
    cx, info = make_case(a.case, a.root)
    r0 = [x for x in stage3_rungs(a.case) if abs(x["courant"] - 0.6) < 1e-12][0]
    h = float(r0["dt"]) * float(a.courant) / 0.6
    NST = int(os.environ.get("S8_LOCKED_FROZEN_STEPS", "4"))
    fresh = SLn.make_prob(cx, PART)
    v = jnp.asarray(np.random.default_rng(4243).standard_normal(np.asarray(cx.S.u).shape))

    def rel(x, y):
        return float(np.linalg.norm(np.asarray(x) - np.asarray(y)) / np.linalg.norm(np.asarray(y)))
    res, why = dict(case=a.case, courant=float(a.courant), dt=h, dt_rung06=float(r0["dt"])), []
    for nm in (a.members or ["HERM44"]):
        s0, _p, _c = build_scheme(NS(out=a.out), cx, B_LOCK)
        nlev = LockMember(s0, nm, "RL", False).nlev
        states, srec = start_levels(NS(out=a.out), cx, h, nlev)
        mrec = dict(start_status=srec["status"])
        for lin in LINS:
            sch, _p, _c = build_scheme(NS(out=a.out), cx, B_LOCK)
            mm = LockMember(sch, nm, "RL", lin == "Lfrozen")
            mm.pass_probe = []
            hist = [mm.level(u, j * h) for j, u in enumerate(states)]
            t = (nlev - 1) * h
            rows = []
            for _ in range(NST):
                n0 = len(mm.pass_probe)
                new, rr = mm.step(hist, h, t)
                rows.append(dict(passes=len(mm.pass_probe) - n0, stop=rr.get("stop"), reject=rr.get("reject")))
                if new is None:
                    new = mm.fallback(hist, h, t)
                hist.append(new)
                del hist[:-(nlev + 1)]
                t += h
                if any(x["k"] >= 2 for x in mm.pass_probe):
                    break
            hit = next((x for x in mm.pass_probe if x["k"] >= 2), None)
            o = dict(steps=rows)
            if hit is None:
                why.append("%s %s: no pass k >= 2 in %d steps at Courant %g" % (nm, lin, len(rows), a.courant))
            else:
                Av = hit["L"].apply(v)
                Bn = fresh.Lmake(hit["un"]).apply(v)
                Ck = fresh.Lmake(hit["u"]).apply(v)
                o.update(k=hit["k"], t=hit["t"], rel_applied_vs_L_un=rel(Av, Bn), rel_applied_vs_L_uk=rel(Av, Ck),
                         rel_L_un_vs_L_uk=rel(Bn, Ck),
                         distinct_L_in_step=len(set(id(x["L"]) for x in mm.pass_probe if x["t"] == hit["t"])))
                if lin == "Lfrozen" and not (o["rel_applied_vs_L_un"] <= 1e-14 and o["rel_applied_vs_L_uk"] > 1e-10):
                    why.append("%s L_frozen operator check failed: %s" % (nm, o))
                if lin == "Llock" and not (o["rel_applied_vs_L_uk"] <= 1e-14 and o["rel_applied_vs_L_un"] > 1e-10):
                    why.append("%s L_lock falsifier failed: %s" % (nm, o))
            mrec[lin] = o
        res[nm] = mrec
    res["why"] = why
    return not why, res


def cmd_test(a):
    need_on()
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(os.path.join(a.out, "test.json")):
        return 0
    w0 = time.time()
    if a.test == "pf":
        ok, rec = test_pf(a)
        ok4, rec4 = test_a4(a, a.members or list(NEW))
        rec["a4"] = rec4
        ok = ok and ok4
    elif a.test == "a4":
        ok, rec = test_a4(a, a.members or list(NEW))
    elif a.test == "g7_pf":                                       # G7 gate 1: the pf tables + shifted solves on L_lambda0
        ok, rec = test_pf(a)
        rec["l0_solves"] = {}
        for c_, C_, _ms, _mr, _op in g7_points(a):
            ok2, rec2 = test_l0_solves(a, a.members or list(NEW), c_, C_)
            rec["l0_solves"]["%s_C%g" % (c_, C_)] = rec2
            ok = ok and ok2
    elif a.test == "g7_a4":                                       # G7 gate 2: A4 of every member on L_lambda0
        ok, rec = True, {}
        for c_, C_, ms, mr, op in g7_points(a):
            ok2, rec2 = test_a4(a, a.members or list(NEW), lin="Llock_l0", case=c_, courant=C_,
                                tag="_%s_C%g" % (c_, C_), maxsteps=ms, min_rows=mr, optional=op)
            rec["%s_C%g" % (c_, C_)] = rec2
            ok = ok and ok2
    elif a.test == "frozen":
        ok, rec = test_frozen(a)
    elif a.test == "frozen_member":
        ok, rec = test_frozen_member(a)
    else:
        raise SystemExit("s8_locked: unknown test %s" % a.test)
    wjson(os.path.join(a.out, "test.json"), dict(test=a.test, ok=ok, rec=rec, wall_s=time.time() - w0,
                                                 utc=time.strftime("%FT%TZ", time.gmtime())))
    say("test %s: %s" % (a.test, "OK" if ok else "FAILED"))
    return 0


def g7_points(a):
    """the G7 gate points: --points 'K2:0.028,K2:0.6:3:1:opt' = case:courant[:maxsteps:min_rows[:opt]] (default:
    --case/--courant, 10 accepted steps).  opt (A4 only): a member with no accepted full step there is recorded as
    'no full step accepted (expected: past the scalar limit)', not a failure; the residual bar holds for every row"""
    if not a.points:
        return [(a.case, a.courant, 0, 10, False)]
    out = []
    for x in a.points.split(","):
        f = x.split(":")
        out.append((f[0], float(f[1]), int(f[2]) if len(f) > 2 else 0, int(f[3]) if len(f) > 3 else 10,
                    len(f) > 4 and f[4] == "opt"))
    return out


def cmd_st3_child(a):
    """identity path: s8_stage3.child with nothing of this module installed (refused while S8_LOCKED is on)"""
    if ENABLE:
        raise SystemExit("s8_locked st3-child is the switches-off identity path (unset S8_LOCKED)")
    return S3.main(["child", "--out", a.out, "--task", a.task])


# ================================================================================================ task lists
def ladder_name(block, case, scheme, lin, rules, tol):
    return "%s_%s_%s_%s_%s_t%s" % (block, case, scheme, lin, rules, ("%g" % tol).replace("-", "m"))


K_D = {"K1": 89.39, "K2": 17.88, "K3": 3.576, "K4": 17.88}      # t_f s0 / dx (s8_combo_grid.K_D; K4 on K2's rungs)
S3R = (0.6, 0.45, 0.3165, 0.22, 0.158, 0.11, 0.079, 0.056, 0.04, 0.028)


def ladder_est(case, scheme, rules, part=PART):
    nlev = levels_needed(scheme, rules) if scheme in MEMBERS else 1
    tot = 0.0
    for C in S3R:
        N = int(math.ceil(K_D[case] / C - 1e-9))
        if N < 20:
            continue
        e = est_run_s(scheme, rules, N, nlev, part)
        if e <= MAX_RUN_S:
            tot += e
    return tot


def grid(members=MEMBERS):
    L = []
    for case in ("K2", "K1", "K4", "K3"):
        for s in members:
            nn = 50 if s == "HERM31" else 60
            for lin, blk in (("Lfrozen", "G4"), ("Llock", "G5")):
                for r in RULES:
                    if blk == "G5" and s == "HERM31" and r == "RL" and case != "K4":
                        continue                    # = the arms job's set-up reuse arm (SPEC_3_rev2 3): not rerun
                    L.append(dict(block=blk, case=case, scheme=s, lin=lin, rules=r, tol=TOL, nn=nn,
                                  name=ladder_name(blk, case, s, lin, r, TOL), est=ladder_est(case, s, r)))
    for s in ("SBDF4", "SBDF5", "AdamsPade5_i", "ARK4", "ARK5"):
        L.append(dict(block="G6", case="K4", scheme=s, lin="Llock", rules="none", tol=0.0, nn=50,
                      name=ladder_name("G6", "K4", s, "Llock", "none", 0.0),
                      est=(0.0 if (s == "ARK5" and not G6_ARK5) else ladder_est("K4", s, "none"))))
    return L


def grid_g7():
    """SPEC_8 1 block G7: HERM33 / 44 / 62 / 71 on L_lambda0 (Llock_l0) x RL / R1 / R2 x K1 - K3 = 36 ladders (group 65)"""
    L = []
    for case in ("K2", "K1", "K3"):
        for s in NEW:
            for r in RULES:
                L.append(dict(block="G7", case=case, scheme=s, lin="Llock_l0", rules=r, tol=TOL, nn=65,
                              name=ladder_name("G7", case, s, "Llock_l0", r, TOL),
                              est=ladder_est(case, s, r, "lambda0")))
    return L


G7_GATES = ("test_g7_pf", "test_g7_a4")
# gate points: K2 at Courant 0.028 (10 accepted steps) and the stiffest G7 rung, K2 at 0.6 (dt rho(L_lambda0) 19.4,
# dt rho(L_mu) 18.8; A4: the accepted full steps of the first 3); A4 also at K1 0.3165 (dt rho(L_lambda0) 10.3,
# dt rho(L_mu) 2.0: the stiff A4 point when K2 0.6 accepts no full step -- main's ruling 29 Dec).  Both stiff points
# 'opt': a member with no accepted full step there is recorded, it does not block the ladders
G7_POINTS_PF = "K2:0.028,K2:0.6"
G7_POINTS_A4 = "K2:0.028,K2:0.6:3:1:opt,K1:0.3165:6:1:opt"


# 30 Dec (Sanaa: the laptop tests move to the cluster): the G7 gates are group 66 (campaign g7gates, tasks_66_g7gates.txt),
# loaded whenever 65 is on (s8_combo.list_files); every group-65 ladder comes AFTER all of them (a failed / given-up gate
# skips the ladders, listed in done/pool_*.json).  pf + a4 = the laptop q3.sh gates (were the two in-list gates of 65);
# the three pairs = the laptop iv_run.sh / ident.sh / h31id.sh, run by s8_g7gates.py on the deployed tree
G7_CAMP = "g7gates"
G7_GATE_LINES = (   # name, OUT, PHASE, EST (s), entry, args
    ("test_g7_pf", "tests/g7_pf", "alone", 1200, "s8_locked.py",
     "grid-test --test g7_pf --points %s --root {ROOT} --out {OUT}" % G7_POINTS_PF),
    ("test_g7_a4", "tests/g7_a4", "alone", 2400, "s8_locked.py",
     "grid-test --test g7_a4 --points %s --root {ROOT} --out {OUT}" % G7_POINTS_A4),
    ("test_g7_lref_a3", "tests/g7_lref_a3", "pool", 1800, "s8_g7gates.py", "pair --kind lref_a3 --out {OUT}"),
    ("test_g7_locked_pair", "tests/g7_locked_pair", "pool", 900, "s8_g7gates.py", "pair --kind locked_pair --out {OUT}"),
    ("test_g7_h31_preoff", "tests/g7_h31_preoff", "pool", 900, "s8_g7gates.py",
     "pair --kind h31_preoff --out {OUT} --before-tree {BEFORE} --before-sha {BEFORE_SHA}"),
)
G7_GATES = tuple("%s:%s" % (G7_CAMP, x[0]) for x in G7_GATE_LINES)
# the 'before' operand of the pre-OFF check: the deployed tree of 9d3b20cd (the preflight fix; job 35296809's tree, no
# pre branch).  Path on ORCD: $HOME/s5_trees/<sha8> (the deploy convention of submit_s8_combo.sh); s8_g7gates checks
# its COMMIT.txt and refuses (gate FAILED, recorded) when it is not that commit
H31_BEFORE_SHA = "9d3b20cddc0ba6a44133919ab834aa457c3e0b33"
H31_BEFORE_TREE = "/home/sanaamz/s5_trees/9d3b20cd/Stable_implicit_ML_augmented_time_integration_scheme"


def g7_gate_list(groot):
    """group 66 (tasks_66_g7gates.txt): the five G7 gates, GATE=1, results in {ROOT}/tests/<gate>/test.json"""
    lines = ["# G7 gates (group 66; 30 Dec: the laptop gate queue g7c/q3.sh moved into the combined job): partial fractions + "
             "L_lambda0 shifted solves, A4, the L_ref A3 identity pair, the locked identity pair, HERM(3,1)/RL pre OFF "
             "bit-identical to %s; every G7 ladder (group 65) comes AFTER all of them" % H31_BEFORE_SHA[:8],
             "# 5 gates, sum of EST %.2f h (alone-equivalent upper bound; pf / a4 as in the G7 list; pairs: production-size "
             "Stage 3 / s8_cheap runs of 14 - 90 steps x 2 - 4 operands at <= 1 s / step + stage + compile)"
             % (sum(x[3] for x in G7_GATE_LINES) / 3600.0),
             "#@ ROOT %s" % groot,
             "#@ ENV S8_LOCKED=on S8_CHEAP=on S8_CHEAP_MAX_RUN_S=1200 S8_COMBO_GATES={ROOT}/tests"]
    for name, out, phase, est, ent, args in G7_GATE_LINES:
        lines.append("%s OUT=%s DONE=test.json%s GATE=1 EST=%d %s%s %s"
                     % (name, out, " PHASE=alone" if phase == "alone" else "", est, REL, ent,
                        args.replace("{BEFORE_SHA}", H31_BEFORE_SHA).replace("{BEFORE}", H31_BEFORE_TREE)))
    return lines


def g7_list(groot):
    entry = REL + "s8_locked.py"
    lines = ["# SPEC_8 1 block G7: HERM(3,3) (4,4) (6,2) (7,1) on L_lambda0 (conduction only, formed at the iterate, re-formed "
             "every pass; viscosity in the remainder), RL / R1 / R2, K1 - K3; entry s8_locked.py (branch "
             "section8-g7-20261229); its gates are group 66 (tasks_66_g7gates.txt, loaded with this list)",
             "#@ ROOT %s" % groot,
             "#@ ENV S8_LOCKED=on S8_CHEAP=on S8_CHEAP_MAX_RUN_S=1200 S8_COMBO_GATES={ROOT}/tests"]
    n, est = 0, 0.0
    for x in grid_g7():
        aft = list(G7_GATES)
        lines.append("%s OUT=ladders DONE=%s.json AFTER=%s EST=%.0f %s grid-ladder --name %s --case %s --scheme %s --lin %s "
                     "--rules %s --tol %s --budget 19 --rungs S3 --out {ROOT}"
                     % (x["name"], x["name"], ";".join(aft), max(60.0, x["est"]), entry, x["name"], x["case"], x["scheme"],
                        x["lin"], x["rules"], "%g" % x["tol"]))
        n += 1
        est += x["est"]
    lines.insert(1, "# %d ladders, sum of EST %.1f h (alone-equivalent upper bound, combo cost model; L_lambda0 member rate "
                    "ASSUMED 2.5 s / step); gates: group 66" % (n, est / 3600))
    return lines


def cmd_lists(a):
    """tasks_50_gridH31G6.txt (G4 + G5 HERM(3,1), G6) and tasks_60_gridnew.txt (G4 + G5 new members incl. HERM(6,2)),
    TASKLIST_FORMAT (combo 56cd04d0), code-provided lists of groups 50 / 60 (s8_combo_grid then does not generate them;
    combo 700ffb90).  ROOT = the combo grid root 'grid' (cases/K4.json and ref/K4_h, ref/K4_h2 of gridprep live there)"""
    G = grid()
    hdr = ["#@ ROOT %s" % a.groot,
           "#@ ENV S8_LOCKED=on S8_CHEAP=on S8_CHEAP_MAX_RUN_S=1200 S8_COMBO_GATES={ROOT}/tests"]
    entry = REL + "s8_locked.py"
    gates = ["test_lock_pf OUT=tests/lock_pf DONE=test.json PHASE=alone GATE=1 EST=2400 %s grid-test --test pf --case K2 "
             "--courant 0.3165 --root {ROOT} --out {OUT}" % entry,
             "test_lock_frozen OUT=tests/lock_frozen DONE=test.json PHASE=alone GATE=1 EST=600 %s grid-test --test frozen "
             "--case K2 --courant 0.6 --root {ROOT} --out {OUT}" % entry,
             "test_lock_frozen_member OUT=tests/lock_frozen_member DONE=test.json PHASE=alone GATE=1 EST=1800 %s grid-test "
             "--test frozen_member --case K2 --courant 1.2 --members HERM33;HERM44;HERM71;HERM62 --root {ROOT} --out {OUT}"
             % entry]
    k4 = ["gridprep:case_K4", "gridprep:ref_K4_h", "gridprep:ref_K4_h2"]
    files = {}
    for nn, nm, title in ((50, "gridH31G6", "G4 + G5 HERM(3,1) and G6 (SPEC_3_rev2 4 item 6)"),
                          (60, "gridnew", "G4 + G5 new members incl. HERM(6,2) (SPEC_3_rev2 4 item 7, SPEC_4)")):
        lines = ["# SPEC_3_rev2 %s; entry s8_locked.py (branch section8-locked-members-20261229)" % title] + hdr
        if nn == 50:
            lines += gates
        n, est = 0, 0.0
        for x in G:
            if x["nn"] != nn:
                continue
            aft = []
            if x["lin"] == "Lfrozen":
                aft.append("gridH31G6:test_lock_frozen")
                if x["scheme"] in NEW:
                    aft.append("gridH31G6:test_lock_frozen_member")
            if x["scheme"] in NEW:
                aft.append("gridH31G6:test_lock_pf")
            if x["case"] == "K4":
                aft += k4
            lines.append("%s OUT=ladders DONE=%s.json%s EST=%.0f %s grid-ladder --name %s --case %s --scheme %s --lin %s "
                         "--rules %s --tol %s --budget 19 --rungs S3 --out {ROOT}"
                         % (x["name"], x["name"], (" AFTER=" + ";".join(aft)) if aft else "", max(60.0, x["est"]), entry,
                            x["name"], x["case"], x["scheme"], x["lin"], x["rules"], "%g" % x["tol"]))
            n += 1
            est += x["est"]
        lines.insert(1, "# %d ladders, sum of EST %.1f h (alone-equivalent upper bound, combo cost model)" % (n, est / 3600))
        files["tasks_%d_%s.txt" % (nn, nm)] = lines
    files["tasks_65_gridG7.txt"] = g7_list(a.groot)
    files["tasks_66_g7gates.txt"] = g7_gate_list(a.groot)
    os.makedirs(a.out, exist_ok=True)
    for k, v in files.items():
        with open(os.path.join(a.out, k), "w", newline="\n") as fh:
            fh.write("\n".join(v) + "\n")
    summ = {}
    for x in G + grid_g7():
        s = summ.setdefault(x["block"], dict(n=0, est_h=0.0))
        s["n"] += 1
        s["est_h"] += x["est"] / 3600.0
    print(json.dumps(dict(files=sorted(files), blocks=summ), indent=1))
    return 0


# ================================================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("grid-ladder", "rung", "grid-test", "st3-child", "lists"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--case", default="K2", choices=CASES)
    ap.add_argument("--scheme", default="HERM44")
    ap.add_argument("--lin", default="Llock")
    ap.add_argument("--rules", default="RL")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--budget", type=int, default=B_LOCK)
    ap.add_argument("--rungs", default="S3")
    ap.add_argument("--courant", type=float, default=0.3165)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--task", default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--members", default=None)
    ap.add_argument("--points", default=None)               # G7 gates: case:courant[:maxsteps:min_rows],...
    ap.add_argument("--groot", default="grid")             # the combo grid root (relative to the combo ROOT)
    ap.add_argument("--maxsteps", type=int, default=0)
    ap.add_argument("--a4", action="store_true")
    ap.add_argument("--a4-only", dest="a4_only", action="store_true")
    a = ap.parse_args(argv)
    if a.members:
        a.members = [x for x in a.members.replace(";", ",").split(",") if x]
    if a.cmd == "grid-ladder":
        return cmd_ladder(a)
    if a.cmd == "rung":
        a.root = a.root or os.path.dirname(os.path.dirname(os.path.abspath(a.out)))
        return cmd_rung(a)
    if a.cmd == "grid-test":
        a.root = a.root or os.path.dirname(os.path.dirname(os.path.abspath(a.out)))
        return cmd_test(a)
    if a.cmd == "st3-child":
        return cmd_st3_child(a)
    return cmd_lists(a)


if __name__ == "__main__":
    sys.exit(main())
