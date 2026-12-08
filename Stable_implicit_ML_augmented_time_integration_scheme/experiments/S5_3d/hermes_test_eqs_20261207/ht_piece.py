"""ht_piece.py -- HERMES fires in fallback PIECES too (Sanaa 7 Dec): the same correction object as the full steps
(eq_passes 'corr' + hn_inloop.LazyLinCorr's gate: k >= 2, 0.4 < min(1, q_gate), q_gate <= 2.5, ALT), on every fallback
piece solve (half steps and every piece level), with the piece's OWN pass index and rates.  ADDITIVE: an instance
attribute replacing sch._piece_v3 (rhem3.RHEM3._piece_v3 is never edited), installed before hermlocked.install, exactly
as eq_passes.install_corr replaces sch._passes_v3 for full steps.

The replacement = rhem3._piece_v3's net-None path LINE FOR LINE (the plain Picard piece loop under stop rule v3) with
the 'corr' update inserted where rhem3's own net branch sits, using eq_passes' corr rules verbatim:
  gate secant q_gate = |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)| after a fire, else |d_k| / |D_(k-1)|  (k >= 1)
  gate open (corr.gate_open(k, q_gate)) -> pre-test: |d_k| <= floor nu -> no fire (the plain floor stop then reads the
    same |d_k|: HERM's own test and label 'floor'; pieces carry no e_ref under v3, so no theta pre-test) -> else
    c = corr.correct(...), D_k = d_k + c, charge (nn[n2] + 1 axpy)
  the stop / reject read |D_k| and, after a fired pass, the rate q_d = |d_k| / |d_(k-1)| (else q = |D_k| / |D_(k-1)|)
  the iterate moves by D_k
corr.ctx is set to {'kind': 'piece', 'depth': level, 't0', 'h'} for the call, so every fire records full / piece and
the piece level.  The pass_hook events carry kind 'piece' and the HERMES fields (D, c, q_gate, net_on, ...).
A corrector that never fires (c = None everywhere: LinCorr mode 'zero', hn_inloop's I1) leaves every operation of the
plain loop in place: HERM bit for bit (test_ht_fam's zero-corrector identity on a run with fallbacks)."""
import math


def install_piece_corr(sch, corr):
    """replace sch._piece_v3 on this instance (before hermlocked.install, after eq_passes.install_corr)"""
    from integrators.scheme import rhem3 as R3
    if not getattr(sch, "_v3", False):
        raise ValueError("ht_piece: pieces under stop rule v3 only (preset g10p)")
    if getattr(sch, "pass_net", None) is not None:
        raise TypeError("ht_piece: HERM only (no pass net)")
    sch.ht_piece_cnt = dict(pieces=0, gate_open=0, fires=0, phi_pre=0)

    def _piece_v3(u0, t0, h, u, nu, G, setup, plog, pl0, pt0):
        self = sch
        p = self.p
        assert self.data_recorder is None, "stop_v3 pieces keep no data-recorder rows"
        floor = float(self.floor_knobs["piece_floor"])
        slog = {"kind": getattr(self, "_sub_kind", "ramp"), "h": float(h), "npass": 0, "n_net": 0, "n_nonfinite": 0,
                "rates": [], "stop_rule": "v3", "e_piece": None, "e_ref": None, "dt_ref": None,
                "e_ref_src": "none (v3: no piece relative stop)"}
        passes = slog["v3_passes"] = []
        nd_prev, nform = None, 0
        ndd_prev = None
        nv = dict(d_prev=None, D_prev=None, nD_prev=None, prev_net=False)
        prev_net = False
        depth = int(getattr(self, "_pdepth", 0) or 0)
        n = R3._size(u0)
        sch.ht_piece_cnt["pieces"] += 1
        if self.pass_hook is not None:                   # record only
            self.pass_hook(dict(ev="begin", kind="piece", u0=u0, uP=u, t0=float(t0), h=float(h), nu=float(nu),
                                depth=depth))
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
                c = None
                # ---- ht: the corr update (eq_passes 'corr' rules, the piece's own pass index / rates)
                q_d = (nd_d / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
                qg = None
                if it > 0 and nv["nD_prev"] is not None:
                    if nv["prev_net"]:
                        qg = float(p.norm(du - nv["d_prev"] + nv["D_prev"])) / max(float(nv["nD_prev"]), 1e-300)
                        self._V("axpy", n, 2)
                    else:
                        qg = float(nd) / nv["nD_prev"] if nv["nD_prev"] > 0 else 1.0
                ninfo = dict(net_on=False, q_gate=qg, c=0.0, q_d=q_d)
                open_ = (qg is not None and math.isfinite(qg) and math.isfinite(nd) and bool(corr.gate_open(it, qg)))
                if open_:
                    sch.ht_piece_cnt["gate_open"] += 1
                    if nd <= floor * nu:                 # the plain floor holds: no fire; the floor stop below reads
                        ninfo["phi_pre"] = "phi_pre_floor"  # |D_k| = |d_k| (same test, HERM's label 'floor')
                        sch.ht_piece_cnt["phi_pre"] += 1
                    else:
                        corr.ctx = dict(kind="piece", depth=depth, t0=float(t0), h=float(h))
                        try:
                            c, cinfo = corr.correct(self, it, u, du, nd, nv, qg, None, h, floor * nu)
                        finally:
                            corr.ctx = None
                        ninfo.update(cinfo or {})
                        if c is not None:
                            du = du + c
                            corr.charge(self, n)
                            nd = float(p.norm(du))
                            sch.ht_piece_cnt["fires"] += 1
                            ninfo.update(net_on=True, c=float(p.norm(c)))
                nv.update(d_prev=d_plain, D_prev=du, nD_prev=nd, prev_net=c is not None, c_last=c)
                # ---- end of the corr update
                q = (nd / nd_prev) if (nd_prev is not None and nd_prev > 0) else None
                ent = dict(k=it, D=nd, D_over_nu=nd / nu, raw_rate=q, clean_rate=q, refreshed_before=it >= 1,
                           L_at="iterate" if it >= 1 else "initial iterate", test=None)
                nds = nd_d if pre else nd
                qs = (qg if pre else (q_d if prev_net else q))
                ent.update(ninfo, d=nd_d, q_D=q, q_d=q_d, q_stop=qs, nd_stop=nds, stop_reads="D (ht corr), rate q_d")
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
                act, kind = ("stop", pre) if pre else self._v3_decide(it, nds, nu, qs, floor, None)
                if self.pass_hook is not None:           # record only
                    ev = dict(ev="pass", kind="piece", k=it, u=uk, d=d_plain, nd=nds, nu=float(nu), q=qs, act=act,
                              test=kind, depth=depth, D=du, c=c, nd_d=float(nd_d), nD=float(nd), q_D=q, q_d=q_d,
                              net_on=bool(ninfo.get("net_on")), q_gate=qg, q_in=None, cross_l=False, stop_reads="D")
                    if pre:
                        ev["phi_pre"] = pre
                    self.pass_hook(ev)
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
                prev_net = c is not None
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

    sch._piece_v3 = _piece_v3
    sch.ht_piece_installed = True
    return sch
