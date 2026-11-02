"""fb_1b_nogpu.py -- section 1B of experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md v1, NO GPU: the e_prev cascade read off
the stored items of job 27483236 (run_highq, laptop copy).  Reads only; prints one row per (cell, step) and a summary per
cell, writes one json.

    <jax venv python> -B fb_1b_nogpu.py <run_highq dir> <run_reuse dir (prices)> <out.json>

Per step it reads (item json, c3d.measure_step / completed_only, branch cost3d-like-1d e358c11c):
  completed.picard.counts / reason   plain Picard's production step as paid (its rejected first-step attempt: 'pass|f'
                                     passes; reason = the StepFail text, kind in parentheses)
  series.picard.D                    the 60-pass plain Picard series from the SAME start u_P (no stop / reject rule): the
                                     per-pass rate D_k / D_(k-1) at the full dt, i.e. whether Picard contracts at all
  series.picard_nn2.log              the net arm's attempt-0 passes and the pass that rejected it
  counts.c_P / c_PN                  the counted series passes (each with its E^-1 solves), priced by the case table
Question (spec 1B): is the attempt-0 rejection after a fallback caused by the missing history (first-step strictness:
max(0.98, 2 crate_p) instead of rule 6 / slow passes, no u_Q / u_H retry) or by rate > 1 itself?  The history rules (g7,
e_prev present, rational start, no net) would reject at the first pass with rate > 1 (rule 6) or the 4th slow pass in
(0.98, 1]; this script applies them to the same series and reports where they reject.
Cost (estimate only, spec: the skip rule is NOT built): the rejected attempt's passes priced pass by pass from c_P
(plain) / c_PN + the rejected last pass (net arm); predictor + first-step estimate = their ledger components + 2 E^-1
actions at the pass-0 solve price."""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for _d in (SI, os.path.join(SI, "experiments", "S5_3d", "cost_like_1d", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import c3d_report as R  # noqa: E402

CELLS = ["KHr_64__30", "KHr_64__40", "TGVL_64__50", "KHr_64__25"]


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def rates(D):
    return [D[k] / D[k - 1] for k in range(1, len(D)) if fin(D[k]) and fin(D[k - 1]) and D[k - 1] > 0]


def history_reject(r):
    """(pass, why) at which the g7 rules WITH a history (rule 6 / slow cap, no net) reject the series, or (None, None)"""
    slow = 0
    for k, x in enumerate(r, start=1):
        if x > 1.0:
            return k, "rate > 1 (%.3f)" % x
        if x > 0.98:
            slow += 1
            if slow > 3:
                return k, "slow cap"
    return None, None


def main(run, reuse, out_json):
    J = os.path.join(run, "json", "cost_breakeven_3d_like_1d")
    out = {}
    last_cp = None
    for cell in CELLS:
        sel = json.load(open(os.path.join(J, "select", "hq__%s.json" % cell)))
        items = sorted(glob.glob(os.path.join(J, "picard_loop1", "items", "hq__%s__step*.json" % cell)),
                       key=lambda p: int(p.rsplit("step", 1)[1][:-5]))
        rows = []
        tot = dict(plain=0.0, nn2=0.0)
        att = dict(plain=0.0, nn2=0.0)
        skip = dict(plain=0.0, nn2=0.0)
        for p in items:
            it = json.load(open(p))
            prices, _ = R.load_prices(reuse, it)
            sp = R.nn_specs(it)
            cp, cn = it["completed"]["picard"], it["completed"]["picard_nn2"]
            D = (it.get("series", {}).get("picard", {}) or {}).get("D") or []
            r = rates(D)
            cnt = cp["counts"]
            npa = int(cnt.get("pass|f", 0))
            rate_rej = r[npa - 2] if 2 <= npa <= len(r) + 1 else float("nan")
            hk, hw = history_reject(r)
            ic = it.get("counts") or {}
            cP = ic.get("c_P") or last_cp                # the no-root item (KHr 1.534e-2 step 4) has no series
            last_cp = cP
            P = [R.price_set(c, prices, sp)["f"] for c in cP]
            att_f = sum(P[:npa]) if len(P) >= npa else float("nan")
            comp = {c: R.price_set({k: v for k, v in cnt.items() if k.split("|", 1)[0] == c}, prices, sp)["f"]
                    for c in ("pred", "est")}
            einv1 = R.price_set({k: v for k, v in cP[0].items() if k.startswith("einv|")}, prices, sp)["f"]
            pe_f = comp["pred"] + comp["est"] + 2.0 * einv1
            full = R.price_set(cnt, prices, sp)["f"]
            full_n = R.price_set(cn["counts"], prices, sp)["f"]
            natt_f = float("nan")
            if ic.get("c_PN") is not None:
                natt_f = sum(R.price_set(c, prices, sp)["f"] for c in ic["c_PN"]) + (
                    R.price_set(ic["picard_nn2_rejected_last_pass"], prices, sp)["f"]
                    if ic.get("picard_nn2_rejected_last_pass") else 0.0)
            tot["plain"] += full
            tot["nn2"] += full_n
            if it.get("after_fallback"):
                if fin(att_f):
                    att["plain"] += att_f
                    skip["plain"] += att_f + pe_f
                if cn.get("kind") == "fallback" and fin(natt_f):
                    att["nn2"] += natt_f
                    skip["nn2"] += natt_f + pe_f
            lg = (it.get("series", {}).get("picard_nn2", {}) or {}).get("log") or []
            net_rej = None
            for j, e in enumerate(lg):
                if e.get("reject"):
                    Dp = lg[j - 1].get("D") if j > 0 else None
                    num = e.get("D") if e.get("D") is not None else e.get("d")
                    net_rej = dict(k=j, why=e["reject"], rate=(num / Dp) if (fin(num) and fin(Dp) and Dp > 0) else None)
            rows.append(dict(step=it["step"], after_fallback=bool(it.get("after_fallback")), plain_kind=cp["kind"],
                             plain_reason=cp.get("reason"), net_attempt0_reason=it["attempt0"]["reason"],
                             plain_attempt_passes=npa, rate_at_reject=rate_rej, series_passes=len(D),
                             series_rates_le1=sum(1 for x in r if x <= 1.0), series_n_rates=len(r),
                             series_rate_median=(sorted(r)[len(r) // 2] if r else float("nan")),
                             first_rate=(r[0] if r else float("nan")), history_reject_pass=hk, history_reject_why=hw,
                             history_rejects_same_pass=(hk is not None and hk == npa - 1),
                             net_reject=net_rej, f_plain=full, f_nn2=full_n, f_attempt_plain=att_f,
                             f_attempt_nn2=natt_f, f_pred_est=pe_f))
        out[cell] = dict(dt=sel.get("dt"), q_map=sel.get("q_map"), rho_max=sel.get("rho_max"), rows=rows, total=tot,
                         attempt_after_fallback=att, skip_rule_saving=skip,
                         share_attempt={k: att[k] / tot[k] for k in tot}, share_skip={k: skip[k] / tot[k] for k in tot})
        print("== %s dt %.4g q_map %.3f: attempt share after a fallback plain %.1f %% / NN2 %.1f %%; skip-attempt-0 "
              "saving plain %.1f %% / NN2 %.1f %%" % (cell, sel["dt"], sel["q_map"], 100 * att["plain"] / tot["plain"],
                                                     100 * att["nn2"] / tot["nn2"], 100 * skip["plain"] / tot["plain"],
                                                     100 * skip["nn2"] / tot["nn2"]))
        for x in rows:
            print("  step %d after_fb %s plain %s | rate at reject %.3f | series median %.2f (%d of %d rates <= 1) | "
                  "history rules: %s at pass %s (same pass %s) | net %s" % (
                      x["step"], x["after_fallback"], (x["plain_reason"] or "")[-30:], x["rate_at_reject"],
                      x["series_rate_median"], x["series_rates_le1"], x["series_n_rates"], x["history_reject_why"],
                      x["history_reject_pass"], x["history_rejects_same_pass"], x["net_reject"]))
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
