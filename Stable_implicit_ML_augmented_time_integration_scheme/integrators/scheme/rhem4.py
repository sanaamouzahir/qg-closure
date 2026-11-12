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

Factory: build(prob, **kw) -> RHEM4; scheme_class(arm) -> RHEM4 for arm 'P', rhem3.RHEM3 for every other arm.
"""
import math

from integrators.scheme import rhem3 as R3

P4_OPTIONS = {"v3_piece_eref": None, "v3_piece_F": "1", "v3_piece_theta": 1.0}
P4_F = ("1", "q1mq")


def piece_F(mode, q):
    """F of the piece relative test: '1' -> 1; 'q1mq' -> fac_g7(q) (None without a q)"""
    if mode == "1":
        return 1.0
    return None if q is None else R3.fac_g7(q)


class RHEM4(R3.RHEM3):
    """rhem3.RHEM3 + the piece estimate option v3_piece_eref (arm P).  See the module docstring."""

    def __init__(self, prob, **opts):
        p4 = {k: opts.pop(k) for k in list(opts) if k in P4_OPTIONS}
        self.p4 = dict(P4_OPTIONS, **p4)
        assert self.p4["v3_piece_eref"] is None or callable(self.p4["v3_piece_eref"]), self.p4["v3_piece_eref"]
        assert self.p4["v3_piece_F"] in P4_F, self.p4["v3_piece_F"]
        self.p4["v3_piece_theta"] = float(self.p4["v3_piece_theta"])
        R3.RHEM3.__init__(self, prob, **opts)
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
            out = R3.RHEM3._piece_v3(self, u0, t0, h, u, nu, G, setup, plog, pl0, pt0)
            if self.p4["v3_piece_eref"] is not None:     # record only: the lag for the callable
                lp = self._last_piece_stop or {}
                self._p4_prev = dict(h=float(h), e_piece=None, npass=lp.get("npass"), stop_kind=lp.get("stop_kind"),
                                     stop_value=None)
            return out
        return self._piece_v3_eref(u0, t0, h, u, nu, G, setup, plog, pl0, pt0, e_piece)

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


def scheme_class(arm):
    """the scheme class of a diagnostic-job arm: RHEM4 for arm 'P' only, rhem3.RHEM3 (unchanged) for every other arm"""
    return RHEM4 if str(arm).upper() == "P" else R3.RHEM3


def build(prob, **kw):
    return RHEM4(prob, **kw)
