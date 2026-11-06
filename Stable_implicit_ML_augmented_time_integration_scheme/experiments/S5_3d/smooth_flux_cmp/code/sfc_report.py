"""sfc_report.py -- the smooth-flux comparator tables (no jax): foc_report.py's tables UNCHANGED (per case, never pooled:
our runs, RK3 / RK4 stability limits, order tables, cost at equal error keyed by eps, every run vs every comparator,
records, retimes, checks) on this job's OUT, with the reuse section replaced by the smooth-flux section (d per case,
start state, the in-job references and their self-convergence, the f wall ratio) and these extra checks:
  - every case's reference record is complete and smooth; its self-convergence verdict is PASS (else listed);
  - EVERY arm row and EVERY comparator run carries row['smooth_flux'] with the case's d (repr-equal) and the
    sha256 of the case's reference record (a run on the production flux, or on another d, is a failure);
  - the live max wave speed of the smooth reference relative to the window's stored alpha0 (record only: the flux's
    dissipation is local, so this is a note when > 1, never a failure).
The stock-flux identity GATE's verdict records are copied (bytes) from --gate-out into OUT first (foc_report reads them).
Writes OUT/md/SMOOTH_FLUX_CMP.md (and foc_report's csv/ files).
    python -B sfc_report.py --out OUT --price-root P --gate-out SG [--final]
Exit 0; 1 when a check failed (listed in the md)."""
import argparse
import glob
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import sfc as S  # noqa: E402
import foc_report as FR  # noqa: E402  (sfc put fourth_order_cmp/code on sys.path)

F, H, C, B = S.F, S.H, S.C, S.B
MD_FOC = "FOURTH_ORDER_CMP.md"
MD = "SMOOTH_FLUX_CMP.md"


def g(x, f="%.3g"):
    return FR.g(x, f)


def records(out):
    """{case: (record, sha256) or None}"""
    rs = {}
    for c in F.ALL:
        p = H.ref_json(out, c)
        rs[c] = (C.load(p), B.sha(p)) if os.path.exists(p) else None
    return rs


def run_files(out):
    """every arm row and comparator run of this OUT (complete json only): (path, row)"""
    j = F.jroot(out)
    pats = [os.path.join(j, "runs", "*", "*_N*.json"), os.path.join(j, "cmp", "*", "*__T*", "N*.json"),
            os.path.join(j, "ark3", "*", "N*.json"), os.path.join(j, "retime_out", "*", "*.json"),
            os.path.join(out, "retime_out", "json", F.CAMP, "runs", "*", "*_N*.json")]
    out_ = []
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            if p.endswith((".error.json", ".attempts.json")) or not B._complete_json(p):
                continue
            out_.append((p, C.load(p)))
    return out_


def smooth_checks(out, final=False):
    """(check failures, notes, section lines)"""
    bad, notes, L = [], [], []
    rs = records(out)
    L += ["## Smooth flux, start state, references (this job; nothing reused from the production-flux jobs)", "",
          "- Flux (every method, every reference): %s. Upwind-5 reconstruction unchanged; the HLLC branch switches are "
          "gone, so f is C-infinity in u." % S.RULE_FLUX,
          "- d: %s. The same number in every process of the case, proved by an f / J f fingerprint at the start "
          "(rel diff <= %g) and carried on every row. %s." % (S.RULE_D, S.FP_TOL, S.RULE_ALPHA),
          "- Positivity limiters (interpolation + flux limiter) ON in every case, as in production: order-loss job 3 "
          "(28030008) found f non-finite at the first strong- / weak-heater state with them off.",
          "- Start: the stored u0 + %d h_RK3 of RK3 at h_RK3/4 under the smooth flux (the switch-on transient); t0 shifted "
          "by %d h_RK3; the windows and the step-count ladders are unchanged." % (S.WARM_H, S.WARM_H),
          "- Reference: RK3 at h_RK3/4 from that start over the window, every %d h_RK3 + T; self-convergence by RK3 at "
          "h/8 and h/2 from the same start (observed order at T must lie in [%g, %g])." % (S.GRID_EVERY, S.P_LO, S.P_HI),
          "- Costs: the locked L40S unit prices (job 27564772's tables, the production f) — the smooth f's own wall is "
          "recorded beside (ratio below), never used as a price.", "",
          "| case | d | alpha0 (record) | states sampled (c 0..T) | wave speed at stored u0 / alpha0 | live max / alpha0 (reference) "
          "| |h4−h8| at T rel l2 / scheme | |h2−h4| at T rel l2 | order at T rel l2 / scheme | verdict | f wall smooth / "
          "stock |", "|" + "---|" * 11]
    alpha = {}
    for c, x in rs.items():
        if x is None:
            bad.append("%s: no reference record" % c)
            L.append("| %s | not recorded | | | | | | | | MISSING | |" % F.ALL[c]["words"])
            continue
        r, rsha = x
        sf, sc = r.get("smooth_flux") or {}, r.get("self_convergence") or {}
        if not (r.get("complete") and sf):
            bad.append("%s: the reference record is not a complete smooth-flux record" % c)
            continue
        alpha[c] = (sf.get("d_repr"), rsha)
        if sf.get("d_repr") is None:
            bad.append("%s: the reference record carries no flux parameter d" % c)
        if not str(sc.get("verdict", "")).startswith("PASS"):
            bad.append("%s: reference self-convergence %s (order at T %s)" % (c, sc.get("verdict"), sc.get("order_at_T")))
        lw = sf.get("live_wave_over_alpha0_max")
        if lw is not None and lw > 1.0:
            notes.append("%s: the live max wave speed of the smooth reference reaches %.4g x the stored window's alpha0 "
                         "(record only: the flux's dissipation is the local smooth wave speed)" % (c, lw))
        e8, e2, p = sc.get("h4_vs_h8_at_T") or {}, sc.get("h2_vs_h4_at_T") or {}, sc.get("order_at_T") or {}
        fw = sf.get("f_wall_s") or {}
        L.append("| %s | %s | %s | %d | %s | %s | %s / %s | %s | %s / %s | %s | %s |" % (
            F.ALL[c]["words"], g(sf.get("d"), "%.6g"), g(sf.get("alpha0"), "%.6g"), len(sf.get("samples") or []),
            g((sf.get("wave_at_stored_u0") or 0) / sf["alpha0"] if sf.get("alpha0") else None, "%.4g"), g(lw, "%.4g"),
            g(e8.get("rel_l2")), g(e8.get("scheme_norm")), g(e2.get("rel_l2")), g(p.get("rel_l2"), "%.2f"),
            g(p.get("scheme_norm"), "%.2f"), sc.get("verdict"), g(fw.get("ratio_smooth_over_stock"), "%.3f")))
    n_ok, n_bad = 0, 0
    for p, r in run_files(out):
        c = r.get("case")
        if c not in alpha:
            continue
        s = r.get("smooth_flux") or {}
        if not (s.get("installed") and alpha[c][0] is not None and s.get("d_repr") == alpha[c][0]
                and s.get("record_sha256") == alpha[c][1]):
            n_bad += 1
            if n_bad <= 20:
                bad.append("%s: NOT on the case's smooth flux (d %s, record %s): %s" % (
                    c, s.get("d_repr"), str(s.get("record_sha256"))[:12], os.path.relpath(p, out)))
        else:
            n_ok += 1
    if n_bad > 20:
        bad.append("... %d runs not on the case's smooth flux in all" % n_bad)
    L += ["", "- Runs carrying the case's smooth-flux tag (d + record sha256): %d; without: %d." % (n_ok, n_bad)]
    L += ["- Stock-flux identity GATE (the tree reproduces job 27564772's / 27818706's rows bit for bit on the "
          "production flux, before any smooth run): see the identity stage below."]
    L += ["- The problem's norm weights (Prob3D.w) are those of the stored u0, one fixed norm per case for every method."]
    L += ["- Note: %s" % n for n in notes]
    return bad, notes, L


def rewrite(out, L_sf, extra_bad):
    p_foc = os.path.join(out, "md", MD_FOC)
    txt = open(p_foc, encoding="utf-8").read()
    lines = txt.split("\n")
    i = lines.index("## Reuse vs new")
    j = lines.index("## Identity stage")
    head = ["# Fourth-order comparators against g10 Picard at full T, SMOOTH convective flux (64³, upwind-5 "
            "reconstruction, Rusanov flux with a smooth local wave speed)", ""]
    body = lines[2:i] + L_sf + [""] + lines[j:]
    if extra_bad:
        k = body.index("## Checks")
        rest = [x for x in body[k + 1:] if x and x != "- 0 check failures."]
        body = body[:k + 1] + [""] + ["- %s" % b for b in extra_bad] + rest
    body = [x.replace("Spec FOURTH_ORDER_COMPARATORS v2.", "Spec FOURTH_ORDER_COMPARATORS v2 + corrections, rerun on "
                      "the smooth flux (coordinator order 5 Nov; smooth_flux_cmp/LOG.md).") for x in body]
    with open(os.path.join(out, "md", MD), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(head + body) + "\n")
    os.remove(p_foc)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--price-root", required=True)
    ap.add_argument("--gate-out", default=None)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    if a.gate_out:
        S.collect_identity(a.gate_out, a.out)
    rc = FR.main_report(argparse.Namespace(out=a.out, price_root=a.price_root, old_rk3=None, final=a.final))
    bad, _notes, L = smooth_checks(a.out, a.final)
    rewrite(a.out, L, bad)
    print("[sfc_report] %d smooth-flux check failure(s); md/%s" % (len(bad), MD))
    return 1 if (rc or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
