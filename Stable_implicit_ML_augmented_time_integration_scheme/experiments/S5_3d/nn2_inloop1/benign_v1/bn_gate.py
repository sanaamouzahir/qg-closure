"""bn_gate.py -- the ONE gate of spec v1 §3 (HERMES benign training set), as a subclass of rhem5.RHEM5.
rhem3.py / rhem4.py / rhem5.py are NOT touched.  make_class(R5) -> RHEM6(R5.RHEM5); a driver rebinds rhem4.RHEM4 to it.

Where the gate values come from (spec §3, C12): the NET MANIFEST, block `bn_gate` (written by bn_manifest.write_gate when
the set is assembled).  The arm may NOT set them: any arm option pass_gate / il_gate_full_max that disagrees with the
manifest aborts the construction (C1).  Without a net (plain HERM) the class is never used.
    G1  pass k >= G1_k_min (2)                      rhem3's own clean-q rule (v21_cross_l: no net before pass 2)
    G2  plain pre-test (floor; theta on full steps) rhem3's own (v3_phi_pretest under g10p), BEFORE the net
    G3  q_Phi > G3_q_lower                          rhem3's pass_gate = G3 (min(1, q_Phi) > pass_gate; G3 < 1)
    G4  q_Phi <= G4_q_upper                         rhem5's il_gate_full_max = G4
    G5  level: 'full' -> no net in pieces           substep_net must be 'off' (C1); a piece call is refused here too
    G6  scalar inputs 19..25 inside [lo - m w, hi + m w], w = hi - lo, m = G6_margin, on the values AS FED TO THE NET
        (standardised with the same manifest); out of range -> the pass is PLAIN (D = d, no net call, no charge) and
        counted (bncnt n_g6_closed, per run; the pass event carries g6_closed True and the 7 values)
Settings that are part of the gate record (spec §3):
    rate test after a net pass ('q_d'): on a PLAIN pass that follows a net pass the REJECT test reads
        q_d = |d_k| / |d_(k-1)| (the plain rate) instead of q_D = |d_k| / |D_(k-1)|.  The floor and the theta stop are
        unchanged (deployed: |D_k|, q_D).  'q_D' = deployed behaviour (rhem3 unchanged).
    stop on full steps reads D (v3_net_stop_reads 'D', as deployed) -- checked, not set here.
    exit rule: none acts in rhem3/4/5 (il_rec's exit rule is record only) -- recorded as 'off'.
Extra switches (evaluation / checks only):
    bn_force_closed  True: the gate never opens (C3: must reproduce HERM bit for bit).  No manifest gate needed.
    bn_fixed_factor  None | f (spec §15 control arm): on a gate-open pass the applied update is f d_k (c = (f-1) d_k),
                     the net is NOT evaluated, and the zero-mean projection is bypassed (D = f d exactly).
Counters: self.bncnt.  Record: self.bn_record() (the C1 settings record)."""
import math

BN_OPTIONS = {"bn_gate": None, "bn_force_closed": False, "bn_fixed_factor": None, "bn_rate_after_net": "q_d",
              "bn_arm_words": ""}
G6_CH = tuple(range(19, 26))
INF_CAP = 1.0e299


class G6Closed(Exception):
    def __init__(self, vals):
        Exception.__init__(self, "G6 closed")
        self.vals = vals


class C1Abort(RuntimeError):
    pass


def g6_bounds(g6):
    """[(lo', hi')] per channel: the manifest range widened by margin x width"""
    m = float(g6["margin"])
    out = []
    for lo, hi in zip(g6["lo"], g6["hi"]):
        lo, hi = float(lo), float(hi)
        w = hi - lo
        out.append((lo - m * w, hi + m * w))
    return out


def g6_inside(vals, g6):
    """(ok, [indices of channels outside])"""
    bad = [i for i, (v, (lo, hi)) in enumerate(zip(vals, g6_bounds(g6))) if not (lo <= float(v) <= hi)]
    return not bad, bad


def check_gate_block(g):
    need = ("G1_k_min", "G3_q_lower", "G4_q_upper", "G5_level", "G6", "rate_test_after_net_reads", "stop_full_reads")
    miss = [k for k in need if k not in g]
    if miss:
        raise C1Abort("manifest bn_gate lacks %s" % miss)
    g6 = g["G6"]
    for k in ("channels", "lo", "hi", "margin"):
        if k not in g6:
            raise C1Abort("manifest bn_gate.G6 lacks %r" % k)
    if list(g6["channels"]) != list(G6_CH) or len(g6["lo"]) != 7 or len(g6["hi"]) != 7:
        raise C1Abort("manifest G6 must cover channels 19..25 (7 lo / hi)")
    if not (0.0 < float(g["G3_q_lower"]) < 1.0):
        raise C1Abort("G3 %r: must lie in (0, 1) (rhem3's test is min(1, q_Phi) > pass_gate)" % g["G3_q_lower"])
    if str(g["G5_level"]) not in ("full", "full+pieces"):
        raise C1Abort("G5 %r" % g["G5_level"])
    if int(g["G1_k_min"]) != 2:
        raise C1Abort("G1 %r: rhem3's clean-q rule fixes k >= 2; another value needs a solver change" % g["G1_k_min"])


def c1_audit(words, gate, live):
    """C1 (spec §14): pure.  live = dict(pass_gate, full_max, substep_net, stop_reads).  Returns the record; raises C1Abort
    when an arm label mentions caps while a cap is infinite, when the piece setting differs from G5, or when a live value
    differs from the manifest."""
    rec = dict(G1=int(gate["G1_k_min"]), G2="plain pre-test (floor; theta on full steps), before the net",
               G3=float(gate["G3_q_lower"]), G4=float(gate["G4_q_upper"]), G5=str(gate["G5_level"]),
               G6=dict(channels=list(gate["G6"]["channels"]), lo=list(gate["G6"]["lo"]), hi=list(gate["G6"]["hi"]),
                       margin=float(gate["G6"]["margin"])),
               rate_test_after_net=gate["rate_test_after_net_reads"], stop_full_reads=gate["stop_full_reads"],
               exit_rule="off (no acting exit rule in rhem3/4/5)", live=dict(live), arm_words=words)
    err = []
    w = (words or "").lower()
    caps_inf = (not math.isfinite(float(gate["G4_q_upper"]))) or float(gate["G4_q_upper"]) >= INF_CAP or \
        float(live["full_max"]) >= INF_CAP
    if "cap" in w and caps_inf:
        err.append("arm label mentions caps but a cap is infinite (G4 %r, live %r)" % (gate["G4_q_upper"],
                                                                                       live["full_max"]))
    want_sub = "off" if gate["G5_level"] == "full" else "on"
    if live["substep_net"] != want_sub:
        err.append("piece setting substep_net %r != G5 %r (want %r)" % (live["substep_net"], gate["G5_level"], want_sub))
    if float(live["pass_gate"]) != float(gate["G3_q_lower"]):
        err.append("live pass_gate %r != manifest G3 %r" % (live["pass_gate"], gate["G3_q_lower"]))
    if float(live["full_max"]) != float(gate["G4_q_upper"]):
        err.append("live il_gate_full_max %r != manifest G4 %r" % (live["full_max"], gate["G4_q_upper"]))
    if live.get("stop_reads") != gate["stop_full_reads"]:
        err.append("live v3_net_stop_reads %r != %r" % (live.get("stop_reads"), gate["stop_full_reads"]))
    rec["ok"] = not err
    rec["errors"] = err
    if err:
        raise C1Abort("C1: " + "; ".join(err))
    return rec


def decide_after_net(it, nd, nu, q, q_d, floor, e_ref, theta, fac):
    """rhem3._v3_decide with the reject test reading q_d (spec §3 rate test after a net pass); pure.
    floor first on |D_k| (= |d_k| on a plain pass); from k >= 2: q_d > 1 -> reject; else theta on the deployed q."""
    if nd <= float(floor) * nu:
        return "stop", "floor"
    if it >= 2:
        if q_d is not None and q_d > 1.0:
            return "reject", "rate_gt1"
        if q is not None and e_ref is not None and fac(q) * nd <= theta * float(e_ref):
            return "stop", "theta"
    return None, None


def make_class(R5):
    """RHEM6(R5.RHEM5): see the module docstring"""
    R3 = __import__("integrators.scheme.rhem3", fromlist=["rhem3"])

    class RHEM6(R5.RHEM5):
        def __init__(self, prob, **opts):
            bn = {k: opts.pop(k) for k in list(opts) if k in BN_OPTIONS}
            self.bn = dict(BN_OPTIONS, **bn)
            assert self.bn["bn_rate_after_net"] in ("q_d", "q_D"), self.bn["bn_rate_after_net"]
            self.bncnt = dict(n_g6_closed=0, n_g6_checked=0, n_force_closed=0, n_q_d_reject=0, n_q_d_saved=0,
                              n_fixed=0, n_piece_refused=0)
            self.bn_g6_log = []
            self._bn_ctx = None
            self._bn_ndd = None
            R5.RHEM5.__init__(self, prob, **opts)
            g = self.bn["bn_gate"]
            if g is None and not self.bn["bn_force_closed"]:
                g = (getattr(self, "pass_net", None) and dict(self.pass_net.meta).get("bn_gate"))
            if g is None and not self.bn["bn_force_closed"]:
                raise C1Abort("RHEM6: no bn_gate in the net manifest (spec §3: the gate lives in the manifest)")
            self.bn_gate = g
            if g is not None:
                check_gate_block(g)
                self.o["pass_gate"] = float(g["G3_q_lower"])          # G3 (rhem3 reads o['pass_gate'] per pass)
                self.il["il_gate_full_max"] = float(g["G4_q_upper"])  # G4 (rhem5's per-member limit, full steps)
            if self.bn["bn_fixed_factor"] is not None:
                f = float(self.bn["bn_fixed_factor"])
                assert 0.0 < f <= 1.0, f
                self.__dict__.pop("_nn2_corr", None)                  # no zero-mean projection: D = f d exactly
                self.bn["bn_fixed_factor"] = f

        # ------------------------------------------------------------------ record
        def bn_record(self, substep_net):
            live = dict(pass_gate=float(self.o["pass_gate"]), full_max=float(self.il["il_gate_full_max"]),
                        substep_net=substep_net, stop_reads=self.o.get("v3_net_stop_reads"))
            if self.bn_gate is None:
                return dict(force_closed=True, live=live, counters=dict(self.bncnt))
            rec = c1_audit(self.bn["bn_arm_words"], self.bn_gate, live)
            rec.update(force_closed=bool(self.bn["bn_force_closed"]), fixed_factor=self.bn["bn_fixed_factor"],
                       rate_after_net=self.bn["bn_rate_after_net"])
            return rec

        # ------------------------------------------------------------------ G6 + the net
        def _bn_inputs(self, d, d_prev, u, un, h, q_in):
            """the 26 net inputs as rhem5._nn2_corr builds them (its il_inputs_fn branch, copied) -> (x, sc)"""
            net, xp = self.pass_net, self.p.xp
            k, member = self._il_ctx
            kap = self.kappa(u)
            g7f = R3._g7features()
            x, sc = self._feat(lambda: g7f.pass_channels(d, d_prev, u, un, kap, self.fields.g, h, self.fields.dx,
                                                         consts=net.meta.get("consts"), rate=q_in, xp=xp,
                                                         target_norm=net.meta["target_norm"]),
                               key="feat[pass_channels_g7]")
            e = self.il["il_inputs_fn"](int(k), member, float(self._il_dt), float(h), tuple(x.shape[1:]), xp, x.dtype)
            return xp.concatenate([x, e], axis=0), sc

        def _bn_scalars(self, x):
            import numpy as np
            return [float(v) for v in np.asarray(x[19:26].reshape(7, -1)[:, 0], dtype=np.float64)]

        def _bn_apply(self, x, sc, d):
            net, xp = self.pass_net, self.p.xp
            y = self._nn(net, x)
            self.cnt.d["n_MAC"] += int(net.meta["macs_per_point"]) * R3._cells(x)
            self._V("scale", R3._size(d))
            self.ilcnt["n_inputs_calls"] += 1
            return R3._bcast(xp, sc, y) * y

        def _nn2_corr(self, d, d_prev, u, un, h, q_in):
            if self._il_ctx is not None and self._il_ctx[1] == "piece" and self.bn_gate is not None \
                    and self.bn_gate["G5_level"] == "full":
                self.bncnt["n_piece_refused"] += 1
                raise RuntimeError("bn_gate: a net call in a piece under G5 'full' (substep_net must be off)")
            x, sc = self._bn_inputs(d, d_prev, u, un, h, q_in)
            vals = self._bn_scalars(x)
            self.bncnt["n_g6_checked"] += 1
            ok, bad = g6_inside(vals, self.bn_gate["G6"])
            if not ok:
                raise G6Closed(dict(vals=vals, bad=[G6_CH[i] for i in bad]))
            self._bn_last_vals = vals
            if self.bn["bn_fixed_factor"] is not None:
                self.bncnt["n_fixed"] += 1
                self._V("scale", R3._size(d))
                return (self.bn["bn_fixed_factor"] - 1.0) * d
            return self._bn_apply(x, sc, d)

        # ------------------------------------------------------------------ the pass
        def _v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=None, pre_thr=None, pre_floor=None):
            if int(it) == 0:
                self._bn_ndd = None
            prev_net = bool(nv.get("prev_net"))
            ndd_prev = self._bn_ndd
            self._bn_last_vals = None
            if self.bn["bn_force_closed"]:
                self.bncnt["n_force_closed"] += 1
                # record only: the gate secant of a plain pass, |d_k| / |D_(k-1)| (no norm computed; nof's smoke check
                # needs a finite rate on k >= 1, fix 18 Nov after job 29556590)
                qg = (float(nd) / float(nv["nD_prev"])) if (int(it) > 0 and nv.get("nD_prev")) else None
                D, nD, info = d, nd, dict(net_on=False, cross_l=None, q_gate=qg, c=0.0, bn_force_closed=True)
                nv.update(d_prev=d, D_prev=d, nD_prev=nd, prev_net=False, c_last=None)
            else:
                st0 = dict(d_prev=nv.get("d_prev"), D_prev=nv.get("D_prev"), nD_prev=nv.get("nD_prev"))
                try:
                    D, nD, info = R5.RHEM5._v3_net(self, it, d, nd, u, un, h, nv, fresh, piece, slog=slog,
                                                   pre_thr=pre_thr, pre_floor=pre_floor)
                except G6Closed as ex:
                    self.bncnt["n_g6_closed"] += 1
                    qg = None
                    if it > 0 and st0["nD_prev"] is not None:
                        if prev_net:
                            qg = float(self.p.norm(d - st0["d_prev"] + st0["D_prev"])) / max(float(st0["nD_prev"]),
                                                                                              1e-300)
                        else:
                            qg = float(nd) / st0["nD_prev"] if st0["nD_prev"] > 0 else 1.0
                    D, nD = d, nd
                    info = dict(net_on=False, cross_l=False, q_gate=qg, c=0.0, g6_closed=True, g6_vals=ex.vals["vals"],
                                g6_bad=ex.vals["bad"], il_member="piece" if piece else "full",
                                il_gate_max=self.il["il_gate_full_max"])
                    nv.update(d_prev=d, D_prev=d, nD_prev=nd, prev_net=False, c_last=None)
                    self.bn_g6_log.append(dict(k=int(it), vals=ex.vals["vals"], bad=ex.vals["bad"]))
                if self._bn_last_vals is not None and info.get("net_on"):
                    info["g6_vals"] = list(self._bn_last_vals)
            q_d = (float(nd) / ndd_prev) if (ndd_prev is not None and ndd_prev > 0) else None
            self._bn_ctx = dict(it=int(it), piece=bool(piece), plain=not bool(info.get("net_on")),
                                pre=info.get("phi_pre"), prev_net=prev_net, q_d=q_d)
            self._bn_ndd = float(nd)
            return D, nD, info

        def _v3_decide(self, it, nd, nu, q, floor, e_ref=None):
            ctx, self._bn_ctx = self._bn_ctx, None
            if (self.bn["bn_rate_after_net"] == "q_d" and ctx is not None and ctx["it"] == int(it) and
                    not ctx["piece"] and ctx["plain"] and ctx["prev_net"] and not ctx["pre"]):
                a0 = R3.RHEM3._v3_decide(self, it, nd, nu, q, floor, e_ref)
                a1 = decide_after_net(it, nd, nu, q, ctx["q_d"], floor, e_ref, self.theta, R3.fac_g7)
                if a1 != a0:
                    if a1[0] == "reject":
                        self.bncnt["n_q_d_reject"] += 1
                    elif a0[0] == "reject":
                        self.bncnt["n_q_d_saved"] += 1
                return a1
            return R3.RHEM3._v3_decide(self, it, nd, nu, q, floor, e_ref)

        def _v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD):
            ev = R5.RHEM5._v3_hook_pass(self, kind, it, uk, d, D, nds, nu, qs, act, test, ninfo, nv, nd_d, nD, qD)
            if ninfo is not None:                         # record only
                ev["g6_closed"] = bool(ninfo.get("g6_closed", False))
                ev["g6_vals"] = ninfo.get("g6_vals")
                ev["bn_force_closed"] = bool(ninfo.get("bn_force_closed", False))
            return ev

    RHEM6.__name__ = RHEM6.__qualname__ = "RHEM6"
    return RHEM6
