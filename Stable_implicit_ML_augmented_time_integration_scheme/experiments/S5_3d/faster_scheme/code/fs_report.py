"""fs_report.py -- the faster-scheme job's tables (no jax).  Per (case, dt), never pooled:
  - every arm side by side (the imported g10 controls of job 27911326 and this job's arms): error at T in BOTH norms,
    cost in f-eq (counts x L40S unit prices of job 27564772, bn.price_row -> hfa_report.flat_run; HEADLINE = total minus
    the start ramp, the start in its own column, the total beside), fallbacks, E^-1 actions per step;
  - each arm / the g10 control with the same net (plain -> g10 plain, net -> g10 net 14ac168d): cost ratios (headline,
    total) and error ratios (both norms);
  - each arm vs ARK3 at exact equal error (integer N*, N* - 1 both measured), cold and warm, each norm;
  - the waste split: E^-1 actions (real solves) in rejected full attempts, in failed pieces, in kept pieces;
  - the audit (arms with the audit on): R1 rejection reasons; R2 kept formula steps' true local error / estimate; R3
    pieces' true local error vs the stop bound and e_piece; R4 the contraction boundary (attempt rate vs acoustic CFL);
    the audit's own check (h_RK3/2 vs h_RK3/4 flow);
  - the lever-2 probes: order-audit errors and slopes (whole domain / outside the kink mask), mask shares, the
    smoothness slopes, the census; the pre-registered verdict;
  - the records of job 27911326 (leaf histogram, sum h^5, stop-error sums, inexact counts, skips, per-field errors);
  - checks: preset record g10 and the locked knobs on every row (the arm's own switch excepted); costs priced; an
    exact ARK3 N* never has a larger error than ours; completeness; identity verdicts; this job's rows from the
    identity-proven tree.
Writes OUT/md/FASTER_SCHEME.md and OUT/csv/fs_rows.csv, fs_pairs.csv, fs_audit.csv, fs_probes.csv.
    python -B fs_report.py --out OUT --price-root P [--final]
Exit 0; 1 when a check failed (listed in the md)."""
import argparse
import csv
import glob
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import fs as FS  # noqa: E402
import g10_report as GR  # noqa: E402  (checks_of, the locked values)
import bn_report as BR  # noqa: E402  (ark3_rows / match_rows)

B, H, C = FS.B, FS.H, FS.C
WINDOW = 2000
EXPECT_N = GR.EXPECT_N
FIELDS = FS.FIELDS
CTRL_LABEL = {"g10_plain": "g10 plain Picard (job 27911326)", "g10_net__w14ac168d": "g10 + net 14ac168d (job 27911326)"}
VAR_WORDS = {"audit": "g10 plain + audit (record only)", "rq": "retry from the largest rate",
             "rs": "pieces sized from the rate", "rqrs": "both lever-3 switches (declared bundle)",
             "eta": "looser solves (eta 0.3)", "pth": "looser piece stop (theta 0.3)"}
ORDER = ["g10_plain", "fs_audit_plain", "fs_rq_plain", "fs_rs_plain", "fs_rqrs_plain", "fs_eta_plain", "fs_pth_plain",
         "g10_net__w14ac168d", "fs_rq_net__w14ac168d", "fs_rs_net__w14ac168d", "fs_rqrs_net__w14ac168d"]
EXPECT_ARMS = ORDER[1:7] + ORDER[8:]
SWITCH_KNOBS = {"eta": {"inexact_eta": 0.3}, "pth": {"piece_theta": 0.3}}


def g(x, f="%.3g"):
    return (f % float(x)) if FS.fin(x) else "-"


def label(aid):
    if aid in CTRL_LABEL:
        return CTRL_LABEL[aid]
    k = aid[3:].split("_")[0]
    return "%s, %s" % (VAR_WORDS.get(k, k), "net 14ac168d" if "_net" in aid else "plain")


def control_for(aid):
    return "g10_net__w14ac168d" if "_net" in aid else "g10_plain"


def acts(led):
    return sum(int(v) for k, v in (led or {}).items() if str(k).endswith("solve_r"))


def waste(r):
    """E^-1 actions (real solves) by destination, from the per-step attempt and piece ledgers"""
    w = dict(att_rej=0, att_kept=0, pc_bad=0, pc_ok=0, n_pc_bad=0, n_pc_ok=0, n_att_rej=0)
    for s in r.get("steps_detail") or []:
        for al in s.get("attempt_ledgers") or []:
            k = "att_kept" if al.get("accepted") else "att_rej"
            w[k] += acts(al.get("ledger"))
            if k == "att_rej":
                w["n_att_rej"] += 1
        for p in s.get("pieces") or []:
            k = "pc_ok" if p.get("ok") else "pc_bad"
            w[k] += acts(p.get("ledger"))
            w["n_" + k] += 1
    tot = sum(acts(v) for k, v in (r.get("ledger_by_comp") or {}).items() if k != "start")
    w["actions_excl_start"] = tot
    for k in ("att_rej", "pc_bad", "pc_ok", "att_kept"):
        w[k + "_share"] = (w[k] / tot) if tot else None
    return w


def q3(xs):
    xs = sorted(x for x in xs if FS.fin(x))
    if not xs:
        return None
    return (xs[0], xs[len(xs) // 2], xs[-1], len(xs))


def _own(err):
    """the scheme's own norm (fixed u0 weights: the norm of e_est / e_piece / the stop bound); the reference-scaled
    scheme norm only when the own norm was not recorded (review item 2: never mix the two in one ratio)"""
    if not err:
        return None, None
    if FS.fin(err.get("own")):
        return float(err["own"]), "own"
    return (float(err["scheme"]) if FS.fin(err.get("scheme")) else None), "reference-scaled"


def _reason(s):
    """R1 class of a fallen-back step from the STRUCTURED attempt record (review item 19), else its message"""
    atts = s.get("attempts") or []
    rs = str((atts[-1].get("reason") if atts else None) or "")
    msg = str(s.get("fallback_reason") or "")
    if "_SkipAttempt" in msg or "attempt skipped" in msg:
        return "skipped (switch 5)"
    if rs:
        return {"rate_gt1": "rate > 1", "slow": "slow passes", "rate_nonfinite": "non-finite rate"}.get(rs, rs)
    if "retry from uH" in msg:
        return "retry guard"
    if "did not contract" in msg or "do not contract" in msg:
        return "did not contract"
    if "inadmissible" in msg or "non-finite" in msg:
        return "non-finite / inadmissible"
    return msg[:40] or "unknown"


def audit_summary(r):
    """R1-R4 of one audited row (each per this (case, dt) only)"""
    sd = r.get("steps_detail") or []
    reasons = {}
    r2, r2_all, r3b, r3e, r4, chk = [], [], [], [], [], []
    n_over = n_p = n_err = 0
    norms = set()
    for s in sd:
        a = s.get("audit") or {}
        if a.get("audit_error"):
            n_err += 1
        if s.get("fell_back"):
            k = _reason(s)
            reasons[k] = reasons.get(k, 0) + 1
        mac = a.get("macro") or {}
        c_ = mac.get("check")
        if c_ and FS.fin((c_.get("flow_diff") or {}).get("rel_l2")):
            er = (mac.get("err") or {}).get("rel_l2")
            chk.append(c_["flow_diff"]["rel_l2"] / er if FS.fin(er) and er > 0 else None)
        te, nm = _own(mac.get("err"))
        if not s.get("fell_back") and FS.fin(mac.get("e_est")) and FS.fin(te) and float(mac["e_est"]) > 0:
            norms.add(nm)
            r2_all.append(te / float(mac["e_est"]))
            if mac.get("history_clean"):             # review item 5: history without member pieces
                r2.append(te / float(mac["e_est"]))
        cfl = a.get("acoustic_cfl_start")             # R4: EVERY attempt of the step (kept and rejected; review 9)
        if FS.fin(cfl):
            for at in s.get("attempts") or []:
                qs = [float(p_["rate_tested"]) for p_ in at.get("passes") or [] if FS.fin(p_.get("rate_tested"))]
                if qs:
                    r4.append((float(cfl), max(qs)))
        for p in s.get("pieces") or []:
            pa = p.get("audit") or {}
            if not p.get("ok") or pa.get("failed") or not pa.get("err"):   # review item 8: inadmissible = not kept
                n_err += int(bool(pa.get("audit_error")))
                continue
            n_p += 1
            te, nm = _own(pa["err"])
            norms.add(nm)
            if FS.fin(pa.get("stop_bound_FqD")) and FS.fin(te) and te > 0:
                r3b.append(float(pa["stop_bound_FqD"]) / te)
                n_over += int(float(pa["stop_bound_FqD"]) < 0.01 * te)
            if FS.fin(pa.get("e_piece")) and FS.fin(te) and float(pa["e_piece"]) > 0:
                r3e.append(te / float(pa["e_piece"]))
            c_ = pa.get("check")
            if c_ and FS.fin(c_.get("flow_diff_over_err")):
                chk.append(c_["flow_diff_over_err"])
    pts = [(c_, q) for c_, q in r4 if c_ > 0]
    k = (sum(c_ * q for c_, q in pts) / sum(c_ * c_ for c_, _ in pts)) if pts else None   # rate ~ k CFL (LSQ, origin)
    nrej = sum(reasons.values()) - reasons.get("skipped (switch 5)", 0)
    rate_share = (sum(v for kk, v in reasons.items() if kk in ("rate > 1", "did not contract", "slow passes",
                                                                 "non-finite rate")) / nrej) if nrej > 0 else None
    return dict(reasons=reasons, rate_rejection_share=rate_share, r2=q3(r2), r2_all_histories=q3(r2_all),
                r2_share_below_0p1=(sum(1 for x in r2 if x < 0.1) / len(r2)) if r2 else None, r3_bound_over_true=q3(r3b),
                r3_share_overconverged=(n_over / len(r3b)) if r3b else None, r3_true_over_epiece=q3(r3e),
                n_pieces_audited=n_p, r4_n=len(pts), r4_rate_per_cfl=k, r4_cfl_at_rate1=(1.0 / k) if k else None,
                check_max=max([x for x in chk if FS.fin(x)], default=None), n_checks=len([x for x in chk if FS.fin(x)]),
                norms_used=sorted(x for x in norms if x), n_audit_errors=n_err)


def probe_rows(out):
    rows, verdict = [], {}
    for p in sorted(glob.glob(os.path.join(FS.jroot(out), "probes", "*.json"))):
        r = C.load(p)
        case = r.get("case")
        # review item 7: a formula probe that fell back is NOT the formula: kept as a row, excluded from the slopes
        oa = [x for x in r.get("order_audit") or [] if x.get("err") and not x.get("error")]
        sm = {x["c0"]: x for x in r.get("smoothness") or []}
        for kind in ("formula", "member"):
            for c0 in FS.PROBE_C0:
                S = sorted((x for x in oa if x["kind"] == kind and x["c0"] == c0), key=lambda x: x["dt_over_h"])
                prev = None
                for x in S:
                    m = x.get("mask") or {}
                    y = dict(case=case, kind=kind, c0=c0, dt_over_h=x["dt_over_h"], err_rel_l2=x["err"]["rel_l2"],
                             err_scheme=x["err"]["scheme"], rel_all=m.get("rel_all"), rel_out_mask=m.get("rel_out_mask"),
                             mask_volume_share=m.get("mask_volume_share"), mask_error_share=m.get("mask_error_share"),
                             fell_back=x.get("fell_back"), solves_rel_true_max=x.get("solves_rel_true_max"))
                    for f_ in FIELDS:
                        y["rel_" + f_] = x["err"].get("rel_" + f_)
                    usable = not x.get("fell_back")
                    y["used_in_slopes"] = usable
                    if usable and prev is not None:
                        lr = math.log(x["dt_over_h"] / prev["dt_over_h"])
                        for nm in ("rel_all", "rel_out_mask", "err_rel_l2"):
                            a_, b_ = prev.get(nm), y.get(nm)
                            y["slope_" + nm] = (math.log(b_ / a_) / lr) if (FS.fin(a_) and FS.fin(b_) and a_ > 0 and
                                                                          b_ > 0) else None
                    rows.append(y)
                    if usable:
                        prev = y
                # pre-registered (PLAN §1 D2): the slope over dt/h 2 -> 8 (whole domain and outside the ONE mask of
                # this c0), the mask's error share over its volume share at dt/h 8, AND the smoothness probe: most
                # large entries inside the mask have a time slope < 2 (and more than outside it)
                x2 = next((y for y in rows if y["case"] == case and y["kind"] == kind and y["c0"] == c0 and
                           y["dt_over_h"] == 2 and y["used_in_slopes"]), None)
                x8 = next((y for y in rows if y["case"] == case and y["kind"] == kind and y["c0"] == c0 and
                           y["dt_over_h"] == 8 and y["used_in_slopes"]), None)
                if not (x2 and x8):
                    verdict[(case, kind, c0)] = dict(note="no usable dt/h 2 and 8 pair")
                    continue
                sl = {nm: (math.log(x8[nm] / x2[nm]) / math.log(4.0)) if FS.fin(x2[nm]) and FS.fin(x8[nm]) and
                      x2[nm] > 0 and x8[nm] > 0 else None for nm in ("rel_all", "rel_out_mask")}
                lim = 4.5 if kind == "member" else 5.0
                ratio = (x8["mask_error_share"] / x8["mask_volume_share"]) if FS.fin(x8["mask_error_share"]) and \
                    FS.fin(x8["mask_volume_share"]) and x8["mask_volume_share"] > 0 else None
                order_rule = bool((FS.fin(sl["rel_all"]) and sl["rel_all"] <= 3.5 and FS.fin(sl["rel_out_mask"]) and
                                   sl["rel_out_mask"] >= lim) or (FS.fin(ratio) and ratio >= 5.0))
                cells = (sm.get(c0) or {}).get("cells") or {}
                si = (cells.get("in_mask") or {}).get("share_slope_below_2")
                so = (cells.get("out_mask") or {}).get("share_slope_below_2")
                smooth_rule = bool(FS.fin(si) and si > 0.5 and (not FS.fin(so) or si > so))
                verdict[(case, kind, c0)] = dict(slope_all=sl["rel_all"], slope_out=sl["rel_out_mask"],
                                                 mask_error_over_volume=ratio, order_rule=order_rule,
                                                 smooth_in_mask_share_slope_below_2=si,
                                                 smooth_out_mask_share_slope_below_2=so, smooth_rule=smooth_rule,
                                                 kink_verdict=order_rule and smooth_rule)
        for x in r.get("smoothness") or []:
            verdict[(case, "smooth", x["c0"])] = dict(slopes=[s_.get("slope") for s_ in x.get("slopes") or []],
                                                      cells=x.get("cells"))
        for x in r.get("census") or []:
            verdict[(case, "census", x.get("c0"))] = {k: x.get(k) for k in (
                "c_from", "c_to", "n_state_pairs", "pairs_with_any_flip", "flips_total_by_direction",
                "mask_volume_share")}
        for x in r.get("skipped") or []:
            verdict[(case, "skipped", x.get("c0"))] = x
    return rows, verdict


def report(a):
    from integrators.scheme import rhem3 as R3
    B._rep()
    bad = []
    runs = [r for r in B.load_runs(a.out, WINDOW) if str(r.get("arm_id", "")).startswith(("g10_", "fs_"))]
    ark = BR.ark3_rows(a.out)
    mt = BR.match_rows(a.out)
    pc = {}

    def ark_feq(case, var, N):
        k = (case, var, N)
        if k not in pc:
            r = ark.get((case, WINDOW, var, N))
            pc[k] = B.price_row(r, a.price_root)[0] if r is not None else None
        return pc[k]
    rows, aud_rows = [], []
    for r in runs:
        aid = r["arm_id"]
        tot, cs, head, status, _fr = B.price_row(r, a.price_root)
        if status != "ok":
            bad.append("%s %s N %s: cost %s" % (r["case"], aid, r["N"], status))
        var = aid[3:].split("_")[0] if aid.startswith("fs_") else None
        for b_ in GR.checks_of(r, R3):
            knob = b_.split()[2] if b_.startswith("floor knob ") else None
            if var in SWITCH_KNOBS and knob in SWITCH_KNOBS[var]:
                continue                                   # the arm's own switch (lever 4)
            bad.append("%s %s N %s: %s" % (r["case"], aid, r["N"], b_))
        so = r.get("scheme_options") or {}
        want_sw = dict(FS.SWITCH.get(var, ({}, ""))[0]) if var and var != "audit" else {}
        for k_, v_ in want_sw.items():
            got = so.get(k_) if k_ in so else (r.get("floor_knobs") or {}).get(k_)
            if got != v_:
                bad.append("%s %s N %s: switch %s = %r, the arm needs %r" % (r["case"], aid, r["N"], k_, got, v_))
        for k_ in ("skip_qhat", "piece_size"):          # every other fs arm keeps the g10 default of the new options
            if aid.startswith("fs_") and k_ not in want_sw and so.get(k_) != R3.OPTIONS[k_]:
                bad.append("%s %s N %s: option %s = %r, not the default" % (r["case"], aid, r["N"], k_, so.get(k_)))
        sd = r.get("steps_detail") or []
        cn = r.get("counters") or {}
        nact = int(cn.get("n_actions") or 0)
        st_act = sum(int(n) for k, n in ((r.get("ledger_by_comp") or {}).get("start") or {}).items() if k == "solve_r")
        ss = r.get("stop_error_sum") or {}
        fb = (r.get("err_T_fields_bands") or {}).get("per_field") or {}
        w = waste(r)
        x = dict(case=r["case"], arm_id=aid, arm=label(aid), N=int(r["N"]), dt=r.get("dt"),
                 dt_over_h_rk3=r.get("dt_over_h_rk3"), cfl_max=r.get("acoustic_cfl_max"), completed=r.get("completed"),
                 status=r.get("status"), broke_reason=r.get("broke_reason"), eps_rel_l2=r.get("err_T_rel_l2"),
                 eps_scheme=r.get("err_T_scheme_norm"), feq_headline=head, feq_start=cs, feq_total=tot,
                 cost_status=status, fallbacks=r.get("nsubfb"), formula_steps=len(sd),
                 kept=sum(1 for s_ in sd if not s_.get("fell_back") and not s_.get("failed")),
                 actions_per_step_approx=((nact - st_act) / len(sd)) if sd else None,
                 leaf_hist=json.dumps(r.get("leaf_hist_dt_over_h") or {}), leaf_sum_h5=r.get("leaf_sum_h5"),
                 stop_sum_start=ss.get("start"), stop_sum_pieces=ss.get("pieces"), stop_sum_formula=ss.get("formula"),
                 n_solves_inexact=r.get("n_solves_inexact"), inexact_tol_min=r.get("inexact_tol_min"),
                 inexact_tol_max=r.get("inexact_tol_max"), skip_counts=json.dumps(r.get("skip_counts") or {},
                                                                                  sort_keys=True),
                 piece_size_d=json.dumps(_size_hist(sd)), code_commit=r.get("code_commit"), job=r.get("job"),
                 imported=aid in CTRL_LABEL, **{"waste_" + k: v for k, v in w.items()})
        for f_ in FIELDS:
            x["eps_field_%s" % f_] = (fb.get(f_) or {}).get("rel")
        for norm, ek in (("rel_l2", "eps_rel_l2"), ("scheme", "eps_scheme")):
            for v in ("cold", "warm"):
                m = mt.get((aid, r["case"], int(r["N"]), norm, v))
                tag = "%s_%s" % (norm, v)
                if m is None:
                    x["ark3_%s_verdict" % tag] = "not searched"
                    continue
                Ns = m.get("N_star")
                exact = (str(m.get("verdict", "")).startswith("exact") or (
                    m.get("broke_N_star_minus_1") and m.get("N_star") and FS.fin(m.get("err_N_star")))) and \
                    not m.get("non_monotone")
                fa = ark_feq(r["case"], v, int(Ns)) if Ns else None
                x.update({"ark3_%s_N_star" % tag: Ns, "ark3_%s_err_N_star" % tag: m.get("err_N_star"),
                          "ark3_%s_N_star_minus_1" % tag: m.get("N_star_minus_1"),
                          "ark3_%s_err_N_star_minus_1" % tag: m.get("err_N_star_minus_1"),
                          "ark3_%s_feq_N_star" % tag: fa, "ark3_%s_exact" % tag: bool(exact),
                          "ark3_%s_verdict" % tag: m.get("verdict"),
                          "ratio_%s" % tag: (head / fa) if (FS.fin(head) and FS.fin(fa) and fa > 0) else None})
                if exact and Ns and FS.fin(x[ek]) and FS.fin(m.get("err_N_star")) and float(m["err_N_star"]) > float(
                        x[ek]):
                    bad.append("%s %s N %s %s: ARK3 N* err %.4g > ours %.4g" % (r["case"], aid, r["N"], tag,
                                                                               m["err_N_star"], x[ek]))
        rows.append(x)
        if any((s_.get("audit") is not None) for s_ in sd):
            au = audit_summary(r)
            au.update(case=r["case"], arm_id=aid, N=int(r["N"]), dt_over_h_rk3=r.get("dt_over_h_rk3"))
            aud_rows.append(au)
            if FS.fin(au.get("check_max")) and au["check_max"] > 0.05:
                bad.append("%s %s N %s: audit check: flow h/2 vs h/4 differs by %.3g of the measured local error "
                           "(> 5 %%)" % (r["case"], aid, r["N"], au["check_max"]))
    rows.sort(key=lambda x: (x["case"], -x["N"], ORDER.index(x["arm_id"]) if x["arm_id"] in ORDER else 99))
    byk = {(x["case"], x["N"], x["arm_id"]): x for x in rows}
    pairs = []
    for x in rows:
        if x["arm_id"] in CTRL_LABEL:
            continue
        p = byk.get((x["case"], x["N"], control_for(x["arm_id"])))
        q = dict(case=x["case"], N=x["N"], dt_over_h_rk3=x["dt_over_h_rk3"], arm_id=x["arm_id"], arm=x["arm"],
                 control=control_for(x["arm_id"]), both_completed=bool(p and p["completed"] and x["completed"]))
        for nm, k in (("cost", "feq_headline"), ("cost_total", "feq_total"), ("err_rel_l2", "eps_rel_l2"),
                      ("err_scheme", "eps_scheme")):
            a_, b_ = x.get(k), (p or {}).get(k)
            q["%s_ratio" % nm] = (float(a_) / float(b_)) if (p and FS.fin(a_) and FS.fin(b_) and float(b_) > 0) else None
        pairs.append(q)
    have = {(x["arm_id"], x["case"], x["N"]) for x in rows}
    for aid in EXPECT_ARMS + list(CTRL_LABEL):
        for case, Ns in EXPECT_N.items():
            for N in Ns:
                if (aid, case, N) not in have:
                    err_ = glob.glob(os.path.join(FS.jroot(a.out), "runs", aid, "%s_N%04d.error.json" % (case, N)))
                    bad.append("%s %s N %d: MISSING row%s" % (case, aid, N, " (an .error.json exists)" if err_ else ""))
    if getattr(a, "final", False):
        for x in rows:
            if x["completed"]:
                for tag in ("rel_l2_cold", "scheme_cold", "rel_l2_warm", "scheme_warm"):
                    if x.get("ark3_%s_verdict" % tag) == "not searched":
                        bad.append("%s %s N %d: ARK3 %s not searched" % (x["case"], x["arm_id"], x["N"], tag))
    idr = [C.load(p) for p in sorted(glob.glob(os.path.join(FS.jroot(a.out), "identity", "*.json")))]
    for r in idr:
        if r.get("verdict") != "PASS":
            bad.append("identity %s %s N %s: %s" % (r.get("case"), r.get("arm_id"), r.get("N"), r.get("verdict")))
    if not idr:
        bad.append("no identity record")
    commits = {r.get("code_commit") for r in idr}
    for x in rows:
        if not x["imported"] and idr and x.get("code_commit") not in commits:
            bad.append("%s %s N %d: code commit %s is not the identity tree %s" % (x["case"], x["arm_id"], x["N"],
                                                                                 x.get("code_commit"), sorted(commits)))
        if x["imported"] and x.get("job") != FS.G10_JOB:
            bad.append("%s %s N %d: a control row not from job %s" % (x["case"], x["arm_id"], x["N"], FS.G10_JOB))
    # every audit row is ALSO an identity check (review item 6: the full rule, fs.judge = counts, ledger, per-step
    # counters and pieces, errors bit-equal, switches): the audit arm vs job 27911326's plain row at every rung
    rowk = {(r["case"], int(r["N"]), r["arm_id"]): r for r in runs}
    for x in rows:
        if x["arm_id"] == "fs_audit_plain":
            p = rowk.get((x["case"], x["N"], "g10_plain"))
            v_ = FS.judge(p, rowk[(x["case"], x["N"], "fs_audit_plain")], "g10_plain")[0] if p is not None else "NONE"
            if v_ != "PASS":
                bad.append("%s fs_audit_plain N %d: errors / counts not bit-equal to job %s's g10 plain row (%s)" % (
                    x["case"], x["N"], FS.G10_JOB, v_))
    prows, pverdict = probe_rows(a.out)
    os.makedirs(os.path.join(a.out, "csv"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "md"), exist_ok=True)
    flat_aud = [dict({k: (json.dumps(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in au.items()})
                for au in aud_rows]
    for nm, L in (("fs_rows.csv", rows), ("fs_pairs.csv", pairs), ("fs_audit.csv", flat_aud), ("fs_probes.csv", prows)):
        keys = []
        for x in L:
            for k in x:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, "csv", nm), "w", newline="", encoding="utf-8") as fh:
            w_ = csv.DictWriter(fh, fieldnames=keys or ["empty"], restval="not recorded")
            w_.writeheader()
            for x in L:
                w_.writerow(x)
    md(a.out, rows, pairs, aud_rows, prows, pverdict, idr, bad)
    print("[fs_report] %d rows, %d pairs, %d audited rows, %d probe rows, %d identity record(s), %d check failure(s)" % (
        len(rows), len(pairs), len(aud_rows), len(prows), len(idr), len(bad)))
    return 1 if bad else 0


def _size_hist(sd):
    h = {}
    for s in sd:
        d = (s.get("fs") or {}).get("piece_size_d")
        if d is None:
            continue
        h[str(d)] = h.get(str(d), 0) + 1
    return h


def _ark(x, tag):
    v = x.get("ark3_%s_verdict" % tag)
    if v in (None, "not searched"):
        return "not searched"
    if not x.get("ark3_%s_exact" % tag):
        return "no exact pair (%s)" % (v or "")[:60]
    return "N* %s, ARK3 f-eq %s, **%s**" % (x["ark3_%s_N_star" % tag], g(x["ark3_%s_feq_N_star" % tag], "%.0f"),
                                             g(x.get("ratio_%s" % tag)))


def _q(t):
    return "-" if not t else "%s / %s / %s (n %d)" % (g(t[0]), g(t[1]), g(t[2]), t[3])


def md(out, rows, pairs, aud, prows, pverdict, idr, bad):
    L = ["# Faster-scheme campaign, first job: per (case, Δt) tables (3-D, 64³, window 2000 h_RK3)", "",
         "Spec FASTER_SCHEME_CAMPAIGN v1; plan experiments/S5_3d/faster_scheme/PLAN.md. Every arm = the LOCKED g10 rules "
         "+ ONE switch (one declared bundle). Controls = job 27911326's g10 rows (byte-identical imports). Cost = counts "
         "× L40S unit prices (job 27564772) in f-eq; feature builds and bookkeeping excluded; rejected attempts paid; "
         "**headline excludes the start**, the start and the total beside it; the audit is record only and never "
         "priced. Equal error = exact integer search, each norm on its own; cold = ARK3 as stored, warm = "
         "warm-started stage solves. Nothing is pooled.", "", "## Identity", ""]
    for r in idr:
        L.append("- %s %s N %s: **%s** (errors bit-equal %s, %d differing field(s), options equal %s; vs job %s row "
                 "%s)" % (r.get("case"), r.get("arm_id"), r.get("N"), r.get("verdict"), r.get("errors_bit_equal"),
                          len(r.get("diffs") or []), (r.get("options_compared") or {}).get("equal"),
                          r.get("stored_job"), r.get("stored_arm_id")))
    if not idr:
        L.append("- no identity record")
    L.append("")
    for case in ("KHr_64", "TGVL_64"):
        S = [x for x in rows if x["case"] == case]
        if not S:
            continue
        L += ["## %s" % case, "", "### Runs", "",
              "| N | Δt/h_RK3 | arm | CFL max | status | ε rel l2 / scheme | f-eq headline | start | total | fallbacks / "
              "steps | actions / step | action shares: rejected full attempts / failed pieces / kept pieces |", "|" + "---|" * 12]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s / %s | %s | %s | %s | %s / %s | %s | %s / %s / %s |" % (
                x["N"], g(x["dt_over_h_rk3"], "%.4g"), x["arm"], g(x["cfl_max"]),
                "ok" if x["completed"] else "BROKE: %s" % (x.get("broke_reason") or "")[:40], g(x["eps_rel_l2"]),
                g(x["eps_scheme"]), g(x["feq_headline"], "%.0f"), g(x["feq_start"], "%.0f"), g(x["feq_total"], "%.0f"),
                x["fallbacks"], x["formula_steps"], g(x["actions_per_step_approx"]), g(x["waste_att_rej_share"], "%.2f"),
                g(x["waste_pc_bad_share"], "%.2f"), g(x["waste_pc_ok_share"], "%.2f")))
        L += ["", "### Each arm ÷ the g10 control with the same net (same Δt)", "",
              "| N | Δt/h_RK3 | arm | control | cost (headline) | cost (total) | error rel l2 | error scheme |",
              "|---|---|---|---|---|---|---|---|"]
        for q in [q for q in pairs if q["case"] == case]:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
                q["N"], g(q["dt_over_h_rk3"], "%.4g"), q["arm"], q["control"], g(q["cost_ratio"]),
                g(q["cost_total_ratio"]), g(q["err_rel_l2_ratio"]), g(q["err_scheme_ratio"])))
        L += ["", "### Each arm vs ARK3 at exact equal error (ratio = our headline ÷ ARK3 f-eq at N*)", "",
              "| N | Δt/h_RK3 | arm | cold, rel l2 | cold, scheme | warm, rel l2 | warm, scheme |",
              "|---|---|---|---|---|---|---|"]
        for x in S:
            L.append("| %d | %s | %s | %s | %s | %s | %s |" % (
                x["N"], g(x["dt_over_h_rk3"], "%.4g"), x["arm"], _ark(x, "rel_l2_cold"), _ark(x, "scheme_cold"),
                _ark(x, "rel_l2_warm"), _ark(x, "scheme_warm")))
        A = [au for au in aud if au["case"] == case]
        if A:
            L += ["", "### Audit (true local error, record only)", "",
                  "R1 = why full steps fell back; R2 = kept formula steps whose two previous steps did not fall back, "
                  "one-step defect from the exact flow of u_n ÷ the estimate (the scheme's own norm; min / median / "
                  "max); R3 = kept pieces, the stop's remaining-error bound q/(1−q)‖D‖ ÷ the true local "
                  "error, and true ÷ e_piece; R4 = rejected attempts, largest pass rate ≈ k × acoustic CFL (least "
                  "squares through 0) and the CFL where the rate reaches 1. Check = the exact flow at h_RK3/2 vs "
                  "h_RK3/4, ÷ the measured local error.", "",
                  "| N | Δt/h_RK3 | arm | R1 reasons | share by rate | R2 true ÷ estimate (clean history) | R2 share "
                  "< 0.1 | R3 bound ÷ "
                  "true | R3 share over-converged | R3 true ÷ e_piece | R4 n, CFL at rate 1 | check max |",
                  "|" + "---|" * 12]
            for au in sorted(A, key=lambda y: (y["arm_id"], -y["N"])):
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s, %s | %s |" % (
                    au["N"], g(au["dt_over_h_rk3"], "%.4g"), label(au["arm_id"]), json.dumps(au["reasons"]),
                    g(au["rate_rejection_share"], "%.2f"), _q(au["r2"]), g(au["r2_share_below_0p1"], "%.2f"),
                    _q(au["r3_bound_over_true"]), g(au["r3_share_overconverged"], "%.2f"), _q(au["r3_true_over_epiece"]),
                    au["r4_n"], g(au["r4_cfl_at_rate1"]), g(au["check_max"])))
        P = [y for y in prows if y["case"] == case]
        if P:
            L += ["", "### Lever 2 probes: one step from exact reference states", "",
                  "Local error of ONE step (rel l2, per-field-normalised rms) over the whole domain and outside the kink "
                  "mask (cells within %d cells of a face whose face-average normal velocity changes sign during the "
                  "step); slope vs the previous Δt. Smooth theory: member 5, formula 6." % FS.MASK_DILATE, "",
                  "| kind | c0 | Δt/h_RK3 | err rel l2 | slope | rms all | slope | rms outside mask | slope | mask "
                  "volume share | mask error share | fell back | solve rel max |", "|" + "---|" * 13]
            for y in P:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    y["kind"], y["c0"], y["dt_over_h"], g(y["err_rel_l2"]), g(y.get("slope_err_rel_l2"), "%.2f"),
                    g(y["rel_all"]), g(y.get("slope_rel_all"), "%.2f"), g(y["rel_out_mask"]),
                    g(y.get("slope_rel_out_mask"), "%.2f"), g(y["mask_volume_share"], "%.3f"),
                    g(y["mask_error_share"], "%.3f"), y.get("fell_back"), g(y.get("solves_rel_true_max"))))
        V = {k: v for k, v in pverdict.items() if k[0] == case}
        if V:
            L += ["", "Pre-registered reading (PLAN §1 D2): order rule = (slope 2→8 over the whole domain ≤ 3.5 AND "
                  "outside the mask ≥ 4.5 member / 5 formula) OR the mask holds ≥ 5× its volume share of the error "
                  "at Δt/h 8; smooth rule = more than half of the large entries inside the mask have a time slope "
                  "< 2 (and more than outside); kink verdict = order rule AND smooth rule. Formula probes that fell "
                  "back are listed but excluded from the slopes.", ""]
            for k in sorted(V, key=str):
                L.append("- %s %s c0 %s: %s" % (k[0], k[1], k[2], json.dumps(V[k], default=str)))
        L.append("")
    L += ["Every column of every row is in csv/fs_rows.csv (pairs fs_pairs.csv, audit fs_audit.csv, probes "
          "fs_probes.csv).", "", "## Checks", ""]
    L += ["- %s" % b for b in bad] if bad else ["- 0 check failures."]
    with open(os.path.join(out, "md", "FASTER_SCHEME.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    return report(a)


if __name__ == "__main__":
    sys.exit(main())
