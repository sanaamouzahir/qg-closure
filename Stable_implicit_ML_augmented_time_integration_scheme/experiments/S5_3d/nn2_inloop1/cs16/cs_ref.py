"""cs_ref.py -- the conduction sweep's reference legs (Sanaa 16 Nov, cost cut (c); a DEVIATION from sfc's reference):
  ref      RK3 at h_RK3/4 over the FULL window, saved at every grid point (every 100 h_RK3 + T) -- unchanged;
  fine     RK3 at h_RK3/8 over the SUB-WINDOW c = 0 .. C_SUB only (was: the full window);
  coarse   RK3 at h_RK3/2 over the same sub-window.
C_SUB = min(SUB_WINDOW, W) h_RK3, SUB_WINDOW = 2000 (the parents' whole window in their own h_RK3; a grid point).
The self-convergence verdict (observed order p = log2(|h2 - h4| / |h4 - h8|) in [2.5, 3.5], or the round-off floor),
the Richardson error estimate of the h/4 reference (8/7)|h4 - h8| and the order job's |h4 - h8| / 7 are taken at C_SUB
(order_at_T / h4_vs_h8_at_T keep sfc's key names, the record says 'at the sub-window end').  Grid points after C_SUB
carry None (not measured; never filled).  Record-only extrapolation to T beside it: e(T) ~ e(C_SUB) x W / C_SUB
(linear growth of the reference error in time: an ESTIMATE, labelled).
Same loops, steps and checkpoints as ltj.build_reference_ckpt (resumable per leg), installed by cs_ltj.py as
ltj.build_reference_ckpt in the reference process only."""
import math
import time

SUB_WINDOW = 2000
SUB_RULE = ("Sanaa 16 Nov, cost cut (c): reference = RK3 h_RK3/4 over the full window; its self-convergence legs (RK3 "
            "h_RK3/8 and h_RK3/2) over the sub-window c 0 .. C_SUB = min(%d, W) h_RK3 only; order / error estimate at "
            "C_SUB; grid points after C_SUB: not measured (None)" % SUB_WINDOW)


def install(L):
    """L = the ltj module: its build_reference_ckpt replaced in this process by build() below"""
    S = L.S

    def build(step, u0, h, window, grid, save, load, norms, finite, wave=None, sub_ref=None, sub_fine=None,
              sub_coarse=None, block=None, ckpt=None):
        import numpy as np
        sub_ref = S.SUB_REF if sub_ref is None else sub_ref
        sub_fine = S.SUB_FINE if sub_fine is None else sub_fine
        sub_coarse = S.SUB_COARSE if sub_coarse is None else sub_coarse
        G_ = set(int(c) for c in grid)
        csub = min(SUB_WINDOW, int(window))
        if csub not in G_:
            raise S.Refused("cs_ref: the sub-window end %d is not a grid point" % csub)
        out = dict(sub_ref=sub_ref, sub_fine=sub_fine, sub_coarse=sub_coarse, live_wave_over_alpha0={},
                   cs_sub_window=dict(c_sub=csub, window=int(window), rule=SUB_RULE))
        u_ck = None
        if ckpt is not None:
            key = dict(h_repr=repr(float(h)), window=int(window), grid=sorted(G_), subs=[sub_ref, sub_fine, sub_coarse],
                       u0_sha=L.arr_sha(np, u0), c_sub=csub, rule="cs_ref v1")
            u_ck = ckpt.resume(key)
            done, cur = ckpt.meta["done"], ckpt.meta.get("cur")
            if ckpt.meta.get("resumes"):
                ckpt.write_meta()
        else:
            done, cur = {}, None
        for leg, sub in zip(L.REF_LEGS, (sub_ref, sub_fine, sub_coarse)):
            wl = int(window) if leg == "ref" else csub
            if leg in done:
                data, wall = done[leg]["data"], done[leg]["wall"]
            else:
                if cur and cur.get("leg") == leg and u_ck is not None:
                    c0, wall0, data = int(cur["c"]), float(cur["wall"]), dict(cur["data"])
                    u = L._like(u0, u_ck)
                    L.say("ref checkpoint: leg %s resumed at c %d of %d (resume %d)" % (leg, c0, wl,
                                                                                       ckpt.meta["resumes"]))
                else:
                    c0, wall0, data, u = 0, 0.0, {}, u0
                t1 = time.perf_counter()
                for c in range(c0 + 1, wl + 1):
                    for _ in range(sub):
                        u = step(u, h / sub)
                    if c in G_:
                        if leg == "ref":
                            if not finite(u):
                                raise S.Refused("the h/%d reference is non-finite at c %d" % (sub_ref, c))
                            save(c, u)
                            if wave is not None:
                                data[str(c)] = wave(u)
                        else:
                            data[str(c)] = norms(load(c), u)
                    if ckpt is not None and c < wl and ckpt.due(sub):
                        ckpt.save(dict(leg=leg, c=c, wall=wall0 + time.perf_counter() - t1, data=data), u)
                if block:
                    block(u)
                wall = wall0 + time.perf_counter() - t1
                if ckpt is not None:
                    done[leg] = dict(data=data, wall=wall)
                    ckpt.save()
            if leg == "ref":
                out["live_wave_over_alpha0"] = dict(data)
                out["wall_ref_s"] = wall
            else:
                out["diff_%s" % leg] = dict(data)
                out["wall_%s_s" % leg] = wall
        post(S, out, G_, int(window), csub, sub_ref, sub_fine, sub_coarse)
        if ckpt is not None:
            out["ltj_ckpt"] = dict(dir=ckpt.d, resumes=int(ckpt.meta.get("resumes", 0)),
                                   segments=ckpt.meta.get("segments"), writes_this_process=ckpt.writes)
        return out
    L.build_reference_ckpt = build
    return build


def post(S, out, G_, window, csub, sub_ref, sub_fine, sub_coarse):
    ratio = float(sub_fine) / sub_ref
    none = dict(rel_l2=None, scheme_norm=None)
    out["order"] = {}
    for c in sorted(G_):
        if c > csub:
            out["diff_fine"][str(c)] = dict(none, note="after the sub-window: not measured")
            out["diff_coarse"][str(c)] = dict(none, note="after the sub-window: not measured")
            out["order"][str(c)] = dict(rel_l2=None, scheme_norm=None)
            continue
        e_f, e_c = out["diff_fine"][str(c)], out["diff_coarse"][str(c)]
        out["order"][str(c)] = {k: (math.log(e_c[k] / e_f[k]) / math.log(ratio)
                                    if (e_f[k] and e_c[k] and e_f[k] > 0 and e_c[k] > 0) else None)
                                for k in ("rel_l2", "scheme_norm")}
    Ts = str(csub)
    eT, pT = out["diff_fine"][Ts], out["order"][Ts]
    floor = eT["rel_l2"] is not None and eT["rel_l2"] < S.FLOOR_REL
    good = all(p is not None and S.P_LO <= p <= S.P_HI for p in pT.values())
    rich = {k: (8.0 / 7.0) * eT[k] for k in ("rel_l2", "scheme_norm") if eT[k] is not None}
    out["self_convergence"] = dict(
        verdict="PASS" if good else ("PASS (round-off floor)" if floor else "FLAG"),
        at="the sub-window end c = %d h_RK3 (of W = %d)" % (csub, window), c_sub=csub,
        order_at_T=pT, h4_vs_h8_at_T=eT, h2_vs_h4_at_T=out["diff_coarse"][Ts],
        richardson_err_h4_at_T=rich, ol_rule_err_h8_at_T={k: eT[k] / 7.0 for k in ("rel_l2", "scheme_norm")
                                                           if eT[k] is not None},
        richardson_err_h4_extrapolated_to_T={k: v * window / float(csub) for k, v in rich.items()},
        extrapolation_rule="ESTIMATE: linear growth of the reference error in time, e(T) ~ e(C_SUB) x W / C_SUB",
        rule=SUB_RULE + "; verdict: p in [%g, %g] (both norms) or |h4 - h8| < %g rel l2" % (S.P_LO, S.P_HI,
                                                                                           S.FLOOR_REL))
    lw = [v for v in out["live_wave_over_alpha0"].values() if v is not None]
    out["live_wave_over_alpha0_max"] = max(lw) if lw else None
