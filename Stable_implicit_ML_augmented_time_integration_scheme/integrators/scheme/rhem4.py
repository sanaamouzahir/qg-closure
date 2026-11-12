"""integrators.scheme.rhem4 -- rhem3.RHEM3 + ONE acting option for the piece/floor/net diagnostic job (arm P, Sanaa
11 Nov): a relative stop in stop_v3 fallback PIECES with a piece estimate e_piece supplied from outside.
rhem3.py is NOT touched (its sha256 929b91d5... stays the gate of every other arm); this module subclasses RHEM3 and
overrides ONLY _piece_v3.

Options (popped here, never seen by RHEM3's option check):
    v3_piece_eref   None (DEFAULT) | callable(piece_info) -> float e_piece | None.
                    None: the class IS rhem3.RHEM3 (_piece_v3 delegates to RHEM3._piece_v3; bit-identical, tested).
                    A callable is asked once per stop_v3 fallback piece, BEFORE its passes, with piece_info =
                    dict(t0, h, depth, nu, kind, prev_h, prev_e_piece, prev_npass, prev_stop_kind, prev_stop_value)
                    (prev_* = the previous ACCEPTED piece of this scheme, None before any; prev_e_piece None when that
                    piece ran without an estimate).  It returns None -> that piece is plain rhem3 (delegated).
    v3_piece_F      '1' (DEFAULT) | 'q1mq' (F = q/(1-q), q = min(0.98, q): rhem3.fac_g7)
    v3_piece_theta  1.0 (DEFAULT)
The piece pass decision with an e_piece (rhem3._v3_decide with the piece's own F and theta, NOT the full-step theta):
    floor |D_k| <= piece_floor nu at any pass  -> stop 'floor'
    from pass k >= 2 (as _v3_decide): q > 1 -> reject 'rate_gt1';  F(q) |D_k| <= theta_piece e_piece -> stop 'theta'
Stops are booked under their own kind (piece_stop_cnt n_theta / n_floor / n_<kind>; v3cnt n_stop_<kind>).
Logged per pass (v3_passes entry and the pass_hook 'pass' event): e_piece, test_value = F |D_k| (None when F needs a q
and none exists yet), thr = theta_piece e_piece.  Per piece (slog / piece_log): e_piece, e_ref_src 'v3_piece_eref',
piece_F, piece_theta, stop_value [F |D|, thr, |D|, floor nu].  Counters: self.p4cnt.

Diagnostic job 2 (Sanaa 11 Nov evening, SPEC diagjob2): three more switches, each DEFAULT OFF (off = rhem3 bit for bit:
the overrides below delegate to rhem3.RHEM3 unchanged).  They act only in the stop_v3 loops (g10p: _passes_v3 full
steps, _piece_v3 fallback pieces).
    s1_tight        'off' (DEFAULT) | 'on'  (arm S1): tight inner solves + exact J.f ONLY near the floor.  rhem3 decides
                    the solve tolerance of pass k+1 in _G_at(G, u_(k+1), |D_k|, nu), i.e. from the update D_k just
                    applied (D_k = d_k with the net off).  S1 uses the SAME update: when |D_k| <= s1_factor floor nu
                    (floor = newton_tol on full steps, piece_floor in pieces; nu = 1 + |u^P| of the loop) the G call of
                    pass k+1 (its shifted solves and its J.f) runs with
                        solve tolerance s1_solve_tol (default 1e-12 = arm B3's solve_tol), through the same tolerance
                        path rhem3 uses for inexact / solve_tol (self._itol -> RHEM3._solve_tol / _solve_pair), and
                        J.f exact (rhem3's own jf 'exact' branch of jvp: RHEM2.jvp under the 'jv' charge) when
                        s1_jf = 'exact' (default; 'same' keeps the run's jf rule);
                    otherwise rhem3._G_at unchanged (the inexact rule).  Pass 0 (G at the predictor / piece start) has
                    no preceding update: unchanged.  s1_factor default 10.0.
    g1_gate_max     None (DEFAULT) | float  (arm G1: 1.0): with a pass net, no net call on a pass whose gate secant
                    q_gate > g1_gate_max (D_k = d_k; tested after rhem3's lower gate and plain-Phi pre-tests, just
                    before the net would be called).  rhem3 has no upper gate (its test is min(1, q_gate) > pass_gate).
    g3_cap          'off' (DEFAULT) | 'on'  (arm G3): c_k = the net's correction as _nn2_corr returns it (AFTER the
                    per-field zero-mean projection when the driver wraps _nn2_corr, arm C2's install_zero_mean);
                    if |c_k| > |d_k| (scheme norm, d_k the plain update the net corrects): c_k <- c_k |d_k| / |c_k|.
                    Charged on every net call as one norm (|c_k|, through the counted problem) + one axpy (the scale;
                    branch-free c min(1, |d|/|c|) on a device), exactly like C2's projection charge.  The factor s =
                    min(1, |d_k|/|c_k|) (1.0 when not scaled or |c_k| non-finite) is in the pass record (g3_scale,
                    g3_c_raw, g3_d) and in the pass_hook 'pass' event (g3_scale, g3_c_raw; None when the net did not act).
    G2 (gate lower limit 0.4) is the existing rhem3 option pass_gate (not a preset switch, so a plain option is live
    under g10p): pass_gate=0.4.  Nothing added.
Counters: self.d2cnt; S1 decisions: self.s1_log; option record: self.d2_knobs.

Diagnostic job 3 (Sanaa 12 Nov, step 2): ONE more switch, DEFAULT "D" (= rhem3 bit for bit: pieces delegate to
rhem3.RHEM3._piece_v3 unchanged).
    piece_floor_reads  "D" (DEFAULT) | "d" (arm FA) | "d_within:<w>" (arm FB, w = 1.5): the floor test of a stop_v3
                    fallback PIECE on a NET pass (the net was called and acted).  rhem3: |D_k| <= piece_floor nu
                    (rhem3.py:3005 in _v3_decide, called from _piece_v3 at rhem3.py:3193).  "d": |d_k| <= floor nu.
                    "d_within:w": |D_k| <= floor nu AND |d_k| <= w floor nu.  Plain passes, the rejection rule, the
                    plain-Phi pre-test and every full-step test are unchanged.  Needs v3_net_stop_reads "D".
                    Counters self.f3cnt; per pass (switch on) f3_reads / f3_D_floor / f3_d_floor / f3_d_within.

Factory: build(prob, **kw) -> RHEM4; scheme_class(arm) -> RHEM4 for arms P, P2, S1, G1, G3, rhem3.RHEM3 otherwise.
"""
import math

from integrators.scheme import rhem3 as R3

P4_OPTIONS = {"v3_piece_eref": None, "v3_piece_F": "1", "v3_piece_theta": 1.0}
P4_F = ("1", "q1mq")
D2_OPTIONS = {"s1_tight": "off", "s1_factor": 10.0, "s1_solve_tol": 1.0e-12, "s1_jf": "exact", "g1_gate_max": None,
              "g3_cap": "off"}
F3_OPTIONS = {"piece_floor_reads": "D"}                # diag job 3 (Sanaa 12 Nov): "D" | "d" | "d_within:<w>"
F3_REC = ("f3_reads", "f3_D_floor", "f3_d_floor", "f3_d_within")   # record-only pass fields (switch on only)
RHEM4_ARMS = ("P", "P2", "S1", "G1", "G3", "F0", "FA", "FB")


def parse_floor_reads(v):
    """piece_floor_reads -> (mode, w): "D" -> ("D", None); "d" -> ("d", None); "d_within:<w>" -> ("d_within", w > 0)"""
    v = str(v)
    if v in ("D", "d"):
        return v, None
    if v.startswith("d_within:"):
        w = float(v.split(":", 1)[1])
        assert math.isfinite(w) and w > 0.0, v
        return "d_within", w
    raise AssertionError("piece_floor_reads: 'D' | 'd' | 'd_within:<w>', got %r" % (v,))


def piece_F(mode, q):
    """F of the piece relative test: '1' -> 1; 'q1mq' -> fac_g7(q) (None without a q)"""
    if mode == "1":
        return 1.0
    return None if q is None else R3.fac_g7(q)


class RHEM4(R3.RHEM3):
    """rhem3.RHEM3 + the piece estimate option v3_piece_eref (arm P).  See the module docstring."""

    def __init__(self, prob, **opts):
        p4 = {k: opts.pop(k) for k in list(opts) if k in P4_OPTIONS}
        d2 = {k: opts.pop(k) for k in list(opts) if k in D2_OPTIONS}
        f3 = {k: opts.pop(k) for k in list(opts) if k in F3_OPTIONS}
        self.f3 = dict(F3_OPTIONS, **f3)
        self.f3_mode, self.f3_w = parse_floor_reads(self.f3["piece_floor_reads"])
        self.f3cnt = {"n_net_floor_tests": 0, "n_D_floor": 0, "n_d_floor": 0, "n_stop": 0, "n_D_floor_not_stopped": 0,
                      "n_stop_D_not_floor": 0}
        self.d2 = dict(D2_OPTIONS, **d2)
        assert self.d2["s1_tight"] in ("off", "on"), self.d2["s1_tight"]
        assert self.d2["s1_jf"] in ("exact", "same"), self.d2["s1_jf"]
        assert self.d2["g3_cap"] in ("off", "on"), self.d2["g3_cap"]
        self.d2["s1_factor"] = float(self.d2["s1_factor"])
        self.d2["s1_solve_tol"] = float(self.d2["s1_solve_tol"])
        if self.d2["g1_gate_max"] is not None:
            self.d2["g1_gate_max"] = float(self.d2["g1_gate_max"])
        self._d2_loop = None                             # 'full' | 'piece' inside the stop_v3 loops (S1's floor)
        self._d2_exact_jf = False
        self.d2cnt = {"n_s1_G": 0, "n_s1_tight": 0, "n_s1_jv_exact": 0, "n_g1_skip": 0, "n_g3_net": 0,
                      "n_g3_scaled": 0}
        self.s1_log = []                                 # S1 only: one row per G call it decided (record only)
        self.d2_knobs = dict(self.d2)
        self.p4 = dict(P4_OPTIONS, **p4)
        assert self.p4["v3_piece_eref"] is None or callable(self.p4["v3_piece_eref"]), self.p4["v3_piece_eref"]
        assert self.p4["v3_piece_F"] in P4_F, self.p4["v3_piece_F"]
        self.p4["v3_piece_theta"] = float(self.p4["v3_piece_theta"])
        R3.RHEM3.__init__(self, prob, **opts)
        if self.f3_mode != "D":                          # [F3] the switch is defined on the D-reading stop only
            assert self.o["v3_net_stop_reads"] == "D", ("piece_floor_reads needs v3_net_stop_reads 'D'",
                                                        self.o["v3_net_stop_reads"])
            assert self.p4["v3_piece_eref"] is None, "piece_floor_reads is not combined with v3_piece_eref"
        self.p4cnt = {"n_asked": 0, "n_eref_none": 0, "n_eref": 0, "n_stop_theta": 0, "n_stop_floor": 0,
                      "n_stop_other": 0}
        self._p4_prev = None                             # the previous ACCEPTED piece: dict(h, e_piece, npass, ...)
        self.p4_knobs = dict(v3_piece_eref=(None if self.p4["v3_piece_eref"] is None else
                                            getattr(self.p4["v3_piece_eref"], "__name__", repr(self.p4["v3_piece_eref"]))),
                             v3_piece_F=self.p4["v3_piece_F"], v3_piece_theta=self.p4["v3_piece_theta"])

    def _p4_info(self, t0, h, nu):
        pv = self._p4_prev or {}
        return dict(t0=float(t0), h=float(h), depth=int(getattr(self, "_pdepth", 0) or 0), nu=float(nu),
                    kind=getattr(self, "_sub_kind", "ramp"), prev_h=pv.get("h"), prev_e_piece=pv.get("e_piece"),
                    prev_npass=pv.get("npass"), prev_stop_kind=pv.get("stop_kind"), prev_stop_value=pv.get("stop_value"))

    def _p4_decide(self, it, nd, nu, q, floor, e_piece):
        """rhem3._v3_decide with e_piece and the PIECE F / theta; returns (action, kind, test_value, thr)"""
        F = piece_F(self.p4["v3_piece_F"], q)
        tv = (F * nd) if F is not None else None
        thr = self.p4["v3_piece_theta"] * float(e_piece)
        if nd <= float(floor) * nu:
            return "stop", "floor", tv, thr
        if q is not None and it >= 2:
            if q > 1.0:
                return "reject", "rate_gt1", tv, thr
            if tv is not None and tv <= thr:
                return "stop", "theta", tv, thr
        return None, None, tv, thr

    def _piece_v3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        e_piece = None
        if self.p4["v3_piece_eref"] is not None:
            self.p4cnt["n_asked"] += 1
            e_piece = self.p4["v3_piece_eref"](self._p4_info(t0, h, nu))
            if e_piece is not None:
                e_piece = float(e_piece)
                assert math.isfinite(e_piece) and e_piece >= 0.0, e_piece
                self.p4cnt["n_eref"] += 1
            else:
                self.p4cnt["n_eref_none"] += 1
        if e_piece is None:                              # option None (or no estimate for this piece): rhem3 unchanged
            fn = R3.RHEM3._piece_v3 if self.f3_mode == "D" else RHEM4._piece_v3_f3   # [F3] "D": rhem3's own
            out = self._d2_piece_wrap(fn, self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0)
            if self.p4["v3_piece_eref"] is not None:     # record only: the lag for the callable
                lp = self._last_piece_stop or {}
                self._p4_prev = dict(h=float(h), e_piece=None, npass=lp.get("npass"), stop_kind=lp.get("stop_kind"),
                                     stop_value=None)
            return out
        return self._d2_piece_wrap(self._piece_v3_eref, u0, t0, h, u, nu, G, setup, plog, pl0, pt0, e_piece)

    # ------------------------------------------------------------------ diagnostic job 2: S1, G1, G3 (default off)
    def _passes_v3(self, *a, **k):
        if self.d2["s1_tight"] != "on":
            return R3.RHEM3._passes_v3(self, *a, **k)
        keep, self._d2_loop = self._d2_loop, "full"
        try:
            return R3.RHEM3._passes_v3(self, *a, **k)
        finally:
            self._d2_loop = keep

    def _d2_piece_wrap(self, fn, *a):
        if self.d2["s1_tight"] != "on":
            return fn(*a)
        keep, self._d2_loop = self._d2_loop, "piece"
        try:
            return fn(*a)
        finally:
            self._d2_loop = keep

    def _G_at(self, G, u, nD, nu):
        """S1: G of pass k+1 with tight solves + exact J.f when the update just applied |D_k| <= s1_factor floor nu"""
        if self.d2["s1_tight"] != "on" or self._d2_loop is None:
            return R3.RHEM3._G_at(self, G, u, nD, nu)
        piece = self._d2_loop == "piece"
        floor = float(self.floor_knobs["piece_floor"] if piece else self.o["newton_tol"])
        thr = self.d2["s1_factor"] * floor * float(nu)
        tight = math.isfinite(float(nD)) and float(nD) <= thr
        self.d2cnt["n_s1_G"] += 1
        self.s1_log.append(dict(loop=self._d2_loop, nD=float(nD), nu=float(nu), floor=floor, thr=thr, tight=bool(tight)))
        if not tight:
            return R3.RHEM3._G_at(self, G, u, nD, nu)
        self.d2cnt["n_s1_tight"] += 1
        keep = self._itol
        self._itol = self.d2["s1_solve_tol"]             # rhem3's tolerance path (solve -> _solve_tol; _solve_pair)
        self._d2_exact_jf = self.d2["s1_jf"] == "exact"
        try:
            return G(u)
        finally:
            self._itol = keep
            self._d2_exact_jf = False

    def jvp(self, u, v, t):
        if self._d2_exact_jf and self._fcache is not None:   # S1 tight G: rhem3's jf 'exact' branch, verbatim
            self.d2cnt["n_s1_jv_exact"] += 1
            with self.led.atomic("jv"):
                return self.timer.time("jv", R3.R2.RHEM2.jvp, self, u, v, t)
        return R3.RHEM3.jvp(self, u, v, t)

    def _v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
        """G1 / G3 on: a COPY of rhem3.RHEM3._v3_net (cd431be4, rhem3.py:3266-3323); changed lines marked  # [G1] / [G3].
        Both off: rhem3's own method."""
        if self.d2["g1_gate_max"] is None and self.d2["g3_cap"] != "on":
            return R3.RHEM3._v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=slog, pre_thr=pre_thr,
                                    pre_floor=pre_floor)
        p = self.p
        n = R3._size(d)
        cross = R3.v21_cross_l(it, fresh, nv["fresh_prev"])
        nv["fresh_prev"] = bool(fresh)
        qg = None
        if it > 0 and nv["nD_prev"] is not None:
            if nv["prev_net"]:
                qg = float(p.norm(d - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                self._V("axpy", n, 2)
            else:
                qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
        info = dict(net_on=False, cross_l=bool(cross), q_gate=qg, c=0.0)
        D, nD, c = d, nd, None
        if cross:
            if it > 0:
                self._v21_off = getattr(self, "_v21_off", 0) + 1
        elif not (math.isfinite(float(nd)) and qg is not None and math.isfinite(qg) and
                  min(1.0, qg) > float(self.o["pass_gate"])):
            if piece:
                self.subnet["n_gate_off"] += 1
            else:
                self.cnt.d["n_gate_off"] += 1
        elif pre_floor is not None and float(nd) <= float(pre_floor):
            info.update(phi_pre="phi_pre_floor")         # plain Phi on the floor: no net call, no charge
        elif pre_thr is not None and R3.fac_g7(qg) * float(nd) <= float(pre_thr):
            info.update(phi_pre="phi_pre_theta")         # plain Phi passes the relative stop: no net call, no charge
        elif self.d2["g1_gate_max"] is not None and qg > self.d2["g1_gate_max"]:                           # [G1]
            info.update(g1_gate_hi=True)                 # gate secant above the upper limit: no net call     # [G1]
            self.d2cnt["n_g1_skip"] += 1                                                                       # [G1]
        else:
            q_in = R3.g7_q_in(it, 1.0, qg, nv["prev_net"])
            c = self._nn2_corr(d, nv["d_prev"], u, un, h, q_in)
            if self.d2["g3_cap"] == "on":                                                                      # [G3]
                nc = float(p.norm(c))                    # one norm (charged by the counted problem)          # [G3]
                self._V("axpy", n)                       # one axpy: the scale, charged on every net call    # [G3]
                s = (float(nd) / nc) if (math.isfinite(nc) and math.isfinite(float(nd)) and nc > float(nd)) else 1.0
                if s != 1.0:                                                                                   # [G3]
                    c = c * s                                                                                  # [G3]
                    self.d2cnt["n_g3_scaled"] += 1                                                             # [G3]
                self.d2cnt["n_g3_net"] += 1                                                                    # [G3]
                info.update(g3_scale=float(s), g3_c_raw=nc, g3_d=float(nd))                                    # [G3]
            D = d + c
            self._V("axpy", n)
            nD = float(p.norm(D))
            info.update(net_on=True, q_in=float(q_in), c=float(p.norm(c)))
            if piece and not math.isfinite(nD):          # as _subnet_pass: plain pass, never a piece failure
                self.subnet["n_nonfinite"] += 1
                slog["n_nonfinite"] += 1
                D, nD, c = d, nd, None
                info.update(net_on=False, c=0.0, nonfinite_net=True)
            elif piece:
                self.subnet["n_pass"] += 1
                slog["n_net"] += 1
            else:
                self.cnt.d["n_net_pass"] += 1
        nv.update(d_prev=d, D_prev=D, nD_prev=nD, prev_net=c is not None, c_last=c)   # c_last: record only (pass_hook)
        return D, nD, info

    def _v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD):
        ev = R3.RHEM3._v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD)
        if ninfo is not None:                            # record only: G1 / G3 fields (only when the switch is on)
            if self.d2["g1_gate_max"] is not None:
                ev["g1_gate_hi"] = bool(ninfo.get("g1_gate_hi", False))
            if self.d2["g3_cap"] == "on":
                ev["g3_scale"] = ninfo.get("g3_scale") if ninfo.get("net_on") else None
                ev["g3_c_raw"] = ninfo.get("g3_c_raw") if ninfo.get("net_on") else None
        return ev

    def _piece_v3_eref(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0, e_piece):
        """a COPY of rhem3.RHEM3._piece_v3 (6ee867e7, rhem3.py:3129-3255); the changed lines are marked  # [P4]"""
        p = self.p
        assert self.data_recorder is None, "stop_v3 pieces keep no data-recorder rows"
        floor = float(self.floor_knobs["piece_floor"])
        slog = {"kind": getattr(self, "_sub_kind", "ramp"), "h": float(h), "npass": 0, "n_net": 0, "n_nonfinite": 0,
                "rates": [], "stop_rule": "v3+piece_eref", "e_piece": e_piece, "e_ref": None, "dt_ref": None,   # [P4]
                "e_ref_src": "v3_piece_eref", "piece_F": self.p4["v3_piece_F"],                                # [P4]
                "piece_theta": self.p4["v3_piece_theta"]}                                                      # [P4]
        passes = slog["v3_passes"] = []
        nd_prev, nform = None, 0
        net = self.pass_net if (self.o["substep_net"] == "on" and self._subnet_live) else None
        nv = self._v3_net_state(net)
        rd = net is not None and self.o["v3_net_stop_reads"] == "d"
        ndd_prev = None
        if self.pass_hook is not None:                   # record only
            self.pass_hook(dict(ev="begin", kind="piece", u0=u0, uP=u, t0=float(t0), h=float(h), nu=float(nu),
                                depth=int(getattr(self, "_pdepth", 0) or 0), e_piece=e_piece))                 # [P4]
        try:
            setup(u)                                     # pass 0: L at the piece's initial iterate
            Lpt = u
            g = G(u)
            for it in range(R3.PASS_CAP):
                du = -1.0 * g
                nd = float(p.norm(du))
                nd_d, ninfo = nd, None
                d_plain = du                             # record only (pass_hook): the plain d_k of this pass
                pre = False
                if net is not None:
                    pfl = (floor * nu) if self._v3_pre_piece else None
                    du, nd, ninfo = self._v3_net(it, du, nd, u, u0, h, nv, Lpt is u, piece=True, slog=slog, pre_floor=pfl)
                    pre = ninfo.get("phi_pre")
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = dict(k=it, D=nd, D_over_nu=nd / nu, raw_rate=q, clean_rate=q, refreshed_before=it >= 1,
                           L_at="iterate" if it >= 1 else "initial iterate", test=None)
                nds, qs = nd, q
                if ninfo is not None:
                    ent.update(ninfo, d=nd_d)
                    q_d = ninfo["q_d"] = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                    if rd:
                        nds, qs = nd_d, q_d
                    ent.update(stop_reads=self.o["v3_net_stop_reads"], q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds)
                passes.append(ent)
                slog["npass"] = it + 1
                if it > 0:
                    slog["rates"].append(float(q) if q is not None else float("nan"))
                if plog:
                    slog.setdefault("d", []).append(nd_d)
                    slog.setdefault("D", []).append(nd)
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_corr_func"] += 1
                if not math.isfinite(nd):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise R3._OneStepFail("start corrections diverged (v3: non-finite |D|)")
                uk = u
                u = u + du
                if not bool(p.xp.all(p.xp.isfinite(u))):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise R3._OneStepFail("start corrections diverged")
                if pre:                                                                                        # [P4]
                    act, kind = "stop", pre                                                                    # [P4]
                    tv_, thr_ = None, self.p4["v3_piece_theta"] * e_piece                                      # [P4]
                else:                                                                                          # [P4]
                    act, kind, tv_, thr_ = self._p4_decide(it, nds, nu, qs, floor, e_piece)                    # [P4]
                ent.update(e_piece=e_piece, test_value=tv_, thr=thr_)                                          # [P4]
                if self.pass_hook is not None:           # record only
                    ev_ = self._v3_hook_pass("piece", it, uk, d_plain, du, nds, nu, qs, act, kind, ninfo, nv, nd_d, nd, q)
                    ev_.update(e_piece=e_piece, test_value=tv_, thr=thr_)                                      # [P4]
                    self.pass_hook(ev_)
                if act == "stop":
                    ent["test"] = kind
                    slog["stop_kind"] = kind
                    self.v3cnt["n_stop_" + kind] = self.v3cnt.get("n_stop_" + kind, 0) + 1                     # [P4]
                    ck_ = {"theta": "n_theta", "floor": "n_floor"}.get(kind, "n_" + kind)                      # [P4]
                    self.piece_stop_cnt[ck_] = self.piece_stop_cnt.get(ck_, 0) + 1                             # [P4]
                    self.p4cnt["n_stop_" + kind if kind in ("theta", "floor") else "n_stop_other"] += 1        # [P4]
                    self.stop_sum["pieces"] += float(R3.fac_g7(qs) * nds) if qs is not None else float(nds)
                    self.stop_sum["n_pieces"] += 1
                    self._last_piece_stop = dict(u0=u0, t0=float(t0), h=float(h), Lpt=Lpt, nu=float(nu), npass=it + 1,
                                                 stop_kind=kind)
                    self._p4_prev = dict(h=float(h), e_piece=e_piece, npass=it + 1, stop_kind=kind,           # [P4]
                                         stop_value=tv_)                                                       # [P4]
                    if self.sub_log is not None:
                        self.sub_log.append(dict({k: v for k, v in slog.items() if k not in R3.PLOG_ONLY}, ok=True,
                                                 n_refresh=int(nform)))
                    if plog:
                        slog["stop_value"] = [tv_, thr_, nds, floor * nu]                                      # [P4]
                        self._piece_rec(slog, True, nform, None, t0, h, u, pl0, pt0)
                        self.piece_log[-1]["v3_passes"] = list(passes)
                    if self.pass_hook is not None:       # record only
                        self.pass_hook(dict(ev="end", kind="piece", ok=True, reason=kind, u=u))
                    return u
                if act == "reject":
                    ent["test"] = "reject_" + kind
                    self.v3cnt["n_reject_gt1"] += 1
                    raise R3._OneStepFail("piece: pass rate %.4g > 1 (rate_gt1 rule, v3)" % float(qs))
                setup(u)                                 # L (and r) re-formed ONCE, at the new iterate
                Lpt = u
                nform += 1
                self.v3cnt["n_refresh"] += 1
                self.cnt.d["n_Lrefresh"] += 1
                self.cnt.d["n_Lrefresh_sub"] += 1
                nd_prev = nd
                ndd_prev = nd_d
                g = self._G_at(G, u, nd, nu)
            self.v3cnt["n_reject_cap"] += 1
            passes[-1]["test"] = "reject_cap"
            raise R3._OneStepFail("start corrections did not converge in %d iterations" % R3.PASS_CAP)
        except Exception as ex:
            if self.sub_log is not None:
                self.sub_log.append(dict({k: v for k, v in slog.items() if k not in R3.PLOG_ONLY}, ok=False,
                                         n_refresh=int(nform), reason=str(ex)[:80]))
            if plog:
                self._piece_rec(slog, False, nform, str(ex)[:120], t0, h, None, pl0, pt0)
                self.piece_log[-1]["v3_passes"] = list(passes)
            if self.pass_hook is not None:               # record only
                self.pass_hook(dict(ev="end", kind="piece", ok=False, reason=str(ex)[:120], u=None))
            raise


    # ------------------------------------------------------------------ diagnostic job 3: piece_floor_reads (default "D")
    def _f3_decide(self, it, nds, nu, qs, floor, nd_d, ninfo, ent):
        """the piece pass decision with piece_floor_reads "d" / "d_within:w".  Plain passes (no net call: ninfo None or
        net_on False) -> rhem3._v3_decide unchanged.  NET passes: rhem3's floor test |D_k| <= floor nu
        (rhem3.py:3005, called from rhem3.py:3193) is replaced by
            "d"            |d_k| <= floor nu                               (arm FA: reads the plain update only)
            "d_within:w"   |D_k| <= floor nu  AND  |d_k| <= w floor nu     (arm FB: D read only when d is within w floors)
        then rhem3's own order: from pass 2, q > 1 -> reject 'rate_gt1' (q = the rate the stop reads, unchanged).
        Records (pass entry, record only): f3_reads, f3_D_floor (today's test), f3_d_floor, f3_d_within."""
        if ninfo is None or not ninfo.get("net_on"):
            return self._v3_decide(it, nds, nu, qs, floor, None)
        fl = float(floor) * nu
        D_hit = nds <= fl                                # today's test (stop reads D: nds = |D_k|)
        d_hit = nd_d <= fl
        if self.f3_mode == "d":
            hit, dw = d_hit, None
        else:
            dw = nd_d <= self.f3_w * fl
            hit = D_hit and dw
        c = self.f3cnt
        c["n_net_floor_tests"] += 1
        c["n_D_floor"] += int(D_hit)
        c["n_d_floor"] += int(d_hit)
        c["n_stop"] += int(hit)
        c["n_D_floor_not_stopped"] += int(D_hit and not hit)
        c["n_stop_D_not_floor"] += int(hit and not D_hit)
        ent.update(f3_reads=self.f3["piece_floor_reads"], f3_D_floor=bool(D_hit), f3_d_floor=bool(d_hit),
                   f3_d_within=(None if dw is None else bool(dw)))
        if hit:
            return "stop", "floor"
        if qs is not None and it >= 2 and qs > 1.0:
            return "reject", "rate_gt1"
        return None, None

    def _piece_v3_f3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        """a COPY of rhem3.RHEM3._piece_v3 (929b91d5, rhem3.py:3129-3241); the changed lines are marked  # [F3].
        Only the floor test on a NET pass changes (piece_floor_reads); see _f3_decide"""
        p = self.p
        assert self.data_recorder is None, "stop_v3 pieces keep no data-recorder rows"
        floor = float(self.floor_knobs["piece_floor"])
        slog = {"kind": getattr(self, "_sub_kind", "ramp"), "h": float(h), "npass": 0, "n_net": 0, "n_nonfinite": 0,
                "rates": [], "stop_rule": "v3", "e_piece": None, "e_ref": None, "dt_ref": None,
                "e_ref_src": "none (v3: no piece relative stop)"}
        passes = slog["v3_passes"] = []
        nd_prev, nform = None, 0
        # merge 10 Nov: the net acts in fallback pieces only with substep_net 'on' (as the old piece loop); else plain
        net = self.pass_net if (self.o["substep_net"] == "on" and self._subnet_live) else None
        nv = self._v3_net_state(net)
        rd = net is not None and self.o["v3_net_stop_reads"] == "d"   # open question (Sanaa): the stop reads d_k
        ndd_prev = None
        if self.pass_hook is not None:                   # record only
            self.pass_hook(dict(ev="begin", kind="piece", u0=u0, uP=u, t0=float(t0), h=float(h), nu=float(nu),
                                depth=int(getattr(self, "_pdepth", 0) or 0)))
        try:
            setup(u)                                     # pass 0: L at the piece's initial iterate
            Lpt = u
            g = G(u)
            for it in range(R3.PASS_CAP):
                du = -1.0 * g
                nd = float(p.norm(du))
                nd_d, ninfo = nd, None
                d_plain = du                             # record only (pass_hook): the plain d_k of this pass
                pre = False
                if net is not None:                      # NN2 v2.1: D_k = d_k + c_k on clean passes; nd = |D_k| below
                    # v3_phi_pretest_piece 'floor': the plain floor tested on |d_k| before the net (gate-open passes)
                    pfl = (floor * nu) if self._v3_pre_piece else None
                    du, nd, ninfo = self._v3_net(it, du, nd, u, u0, h, nv, Lpt is u, piece=True, slog=slog, pre_floor=pfl)
                    pre = ninfo.get("phi_pre")           # None | 'phi_pre_floor'
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = dict(k=it, D=nd, D_over_nu=nd / nu, raw_rate=q, clean_rate=q, refreshed_before=it >= 1,
                           L_at="iterate" if it >= 1 else "initial iterate", test=None)
                nds, qs = nd, q                          # what the floor / stop / reject read (default: |D_k|, its rate)
                if ninfo is not None:
                    ent.update(ninfo, d=nd_d)
                    q_d = ninfo["q_d"] = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                    if rd:
                        nds, qs = nd_d, q_d
                    ent.update(stop_reads=self.o["v3_net_stop_reads"], q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds)
                passes.append(ent)
                slog["npass"] = it + 1
                if it > 0:
                    slog["rates"].append(float(q) if q is not None else float("nan"))
                if plog:
                    slog.setdefault("d", []).append(nd_d)
                    slog.setdefault("D", []).append(nd)
                self.cnt.d["n_corr"] += 1
                self.cnt.d["n_corr_func"] += 1
                if not math.isfinite(nd):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise R3._OneStepFail("start corrections diverged (v3: non-finite |D|)")
                uk = u                                   # record only: the iterate of pass k (pass_hook)
                u = u + du
                if not bool(p.xp.all(p.xp.isfinite(u))):
                    self.v3cnt["n_reject_nonfinite"] += 1
                    ent["test"] = "reject_nonfinite"
                    raise R3._OneStepFail("start corrections diverged")
                act, kind = ("stop", pre) if pre else self._f3_decide(it, nds, nu, qs, floor, nd_d, ninfo,  # [F3]
                                                                      ent)                                  # [F3]
                if self.pass_hook is not None:           # record only
                    ev_ = self._v3_hook_pass("piece", it, uk, d_plain, du, nds, nu, qs, act, kind, ninfo, nv, nd_d,
                                             nd, q)
                    ev_.update({k_: ent[k_] for k_ in F3_REC if k_ in ent})                         # [F3] record only
                    self.pass_hook(ev_)                                                                # [F3]
                if act == "stop":
                    ent["test"] = kind
                    slog["stop_kind"] = kind
                    self.v3cnt["n_stop_" + kind] += 1
                    self.piece_stop_cnt["n_floor"] += 1
                    self.stop_sum["pieces"] += float(R3.fac_g7(qs) * nds) if qs is not None else float(nds)
                    self.stop_sum["n_pieces"] += 1
                    self._last_piece_stop = dict(u0=u0, t0=float(t0), h=float(h), Lpt=Lpt, nu=float(nu), npass=it + 1,
                                                 stop_kind=kind)
                    if self.sub_log is not None:
                        self.sub_log.append(dict({k: v for k, v in slog.items() if k not in R3.PLOG_ONLY}, ok=True,
                                                 n_refresh=int(nform)))
                    if plog:
                        slog["stop_value"] = [nds, None, nds, floor * nu]
                        self._piece_rec(slog, True, nform, None, t0, h, u, pl0, pt0)
                        self.piece_log[-1]["v3_passes"] = list(passes)
                    if self.pass_hook is not None:       # record only
                        self.pass_hook(dict(ev="end", kind="piece", ok=True, reason=kind, u=u))
                    return u
                if act == "reject":
                    ent["test"] = "reject_" + kind
                    self.v3cnt["n_reject_gt1"] += 1
                    raise R3._OneStepFail("piece: pass rate %.4g > 1 (rate_gt1 rule, v3)" % float(qs))
                setup(u)                                 # L (and r) re-formed ONCE, at the new iterate
                Lpt = u
                nform += 1
                self.v3cnt["n_refresh"] += 1
                self.cnt.d["n_Lrefresh"] += 1
                self.cnt.d["n_Lrefresh_sub"] += 1
                nd_prev = nd
                ndd_prev = nd_d
                g = self._G_at(G, u, nd, nu)
            self.v3cnt["n_reject_cap"] += 1
            passes[-1]["test"] = "reject_cap"
            raise R3._OneStepFail("start corrections did not converge in %d iterations" % R3.PASS_CAP)
        except Exception as ex:
            if self.sub_log is not None:
                self.sub_log.append(dict({k: v for k, v in slog.items() if k not in R3.PLOG_ONLY}, ok=False,
                                         n_refresh=int(nform), reason=str(ex)[:80]))
            if plog:
                self._piece_rec(slog, False, nform, str(ex)[:120], t0, h, None, pl0, pt0)
                self.piece_log[-1]["v3_passes"] = list(passes)
            if self.pass_hook is not None:               # record only
                self.pass_hook(dict(ev="end", kind="piece", ok=False, reason=str(ex)[:120], u=None))
            raise


def scheme_class(arm):
    """the scheme class of a diagnostic-job arm: RHEM4 for arms P, P2, S1, G1, G3, F0, FA, FB (RHEM4_ARMS), rhem3.RHEM3 (unchanged)
    for every other arm (G2 = rhem3 option pass_gate 0.4; S2 = B3's settings)"""
    return RHEM4 if str(arm).upper() in RHEM4_ARMS else R3.RHEM3


def build(prob, **kw):
    return RHEM4(prob, **kw)
