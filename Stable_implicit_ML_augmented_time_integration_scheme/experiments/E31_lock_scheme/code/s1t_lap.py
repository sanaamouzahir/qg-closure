"""E31 trimmed Stage 1 (spec v2.4 section 5.0): laptop CPU checks of the new arm '+herm2' (two Hermite half-steps).
E35's laptop machinery is IMPORTED, never edited (e35_common.bootstrap / base_install, e35_checks.idrun); every E35
output root is re-pointed into experiments/E31_lock_scheme/results/S1T_lap (nothing is written into E35 or E36).

  python s1t_lap.py idS <out.json>                    switch-off identity: TGVm_64 10x (ramp + 1 step), no option, the
                                                      runner's default path; compared bitwise with E35's fingerprints
                                                      of the previous runner (E35 results/checks/id/TGVm_64_x10_a.json)
  python s1t_lap.py run <case> <M> <nint> <starter> <out.json> [inject]
                                                      short march on the exact-product base (+e36: chord tangent x2 +
                                                      exact slope), linear weights, starter in ramp | hermite | herm2;
                                                      every step fingerprinted (Hermite / half-steps included); per
                                                      step f-count law; for herm2 the carried slope q_a is compared
                                                      with a fresh J f(u_a) (the 'no extra f' claim); inject = 'b' forces
                                                      half-step b to report failure (fallback test)
  python s1t_lap.py eval                              verdicts -> results/S1T_lap/checks.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
import e35_common as C      # noqa: E402  (sets JAX_PLATFORMS=cpu before any jax import)

OUTR = os.path.join(E31, "results", "S1T_lap")
C.E35 = OUTR
C.DATA = os.path.join(OUTR, "data")
C.RESULTS = OUTR
C.STEPDIR = os.path.join(C.DATA, "steps")
E35_ID = os.path.join(EXP, "E35_robustness_cost_arms", "results", "checks", "id", "TGVm_64_x10_a.json")


def e36_on(R31, cx):
    """The E36 part of run_entry for '+e36' on a linear case (no 1b wrappers): tangent cost, exact-slope start
    quotient (counted only inside the charged start), instruments."""
    R31.E36.update(xtan=True, xslope=True, on=True, mech=False, lin=False, start_tan=0)
    R31.FW.update(on=False, hllc=False, jC=None)
    tcost = R31.tangent_cost(cx)
    R31.E36["unit"] = tcost

    def jf_tan(u, fu):
        if R31.E36.get("count_start"):
            R31.E36["start_tan"] += 1
        return cx.ops._jC(u, fu)
    cx.jf = jf_tan
    R31.INSTR["on"] = True
    try:
        ins = R31.install_instruments36(cx, hllc=False)
    except Exception as ex:                       # noqa: BLE001  fail-soft as in run_entry
        R31.INSTR["on"] = False
        ins = {"instrument_unavailable": str(ex)[:200]}
    return {"tangent_cost": tcost, "instruments": ins}


def job_idS(outp):
    import e35_checks as K
    return K.idrun("TGVm_64", 10, 2, "base", outp)


def job_run(case, M, nint, starter, outp, inject=None):
    R31 = C.bootstrap("s1t_%s_x%s_%s%s" % (case, M, starter, "_inj" + inject if inject else ""))
    cx, binfo = C.base_install(R31, case, "linear")
    binfo["e36"] = e36_on(R31, cx)
    if starter in ("hermite", "herm2"):
        R31.HERM["coef"], R31.HERM["set"] = R31.hermite_coef(R31.SET), R31.SET
        R31.HERM["conv"] = False
    fps, laws, carried = [], [], {}
    orig = R31.run_one_step

    def wrapper(S, cx_, hist, dt, mem, e_hist, j, M_):
        out = orig(S, cx_, hist, dt, mem, e_hist, j, M_)
        u, fu, q, info, mo, rec, st = out
        fp = R31.step_fingerprint(u, fu, q, rec, mo, info)
        fp["dt_over_unit"] = dt / cx_.S.h_rk3
        fp["hermite_weights_on"] = bool(R31.HERM["on"])
        fps.append(fp)
        return out
    R31.run_one_step = wrapper
    orig_hs = R31.hermite_step

    def hs(S, cx_, u0, h, M_, eid, tag, hist0=None):
        out, rec, nf, hist = orig_hs(S, cx_, u0, h, M_, eid, tag, hist0)
        if tag == "herm2_a":                           # the 'carried pair' claim: q_a == fresh J f(u_a), bitwise
            u, fu, q = out[0], out[1], out[2]
            import numpy as np
            f_fresh = R31.Z.S6.sync(cx_.ops._f(u))
            q_fresh = R31.Z.S6.sync(cx_.ops._jC(u, fu))
            a, b = np.asarray(q), np.asarray(q_fresh)
            carried["f_a_bitwise_fresh"] = bool(np.asarray(fu).tobytes() == np.asarray(f_fresh).tobytes())
            carried["q_a_bitwise_fresh_tangent"] = bool(a.tobytes() == b.tobytes())
            carried["q_a_rel_diff"] = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        laws.append({"tag": tag, "nf_hist": nf, "f_law": rec.get("f_law"), "n_f": rec.get("n_f"),
                     "n_tan": rec.get("n_tan"), "clause": rec.get("stop_fired"), "passes": rec.get("passes")})
        if inject and tag == "herm2_" + inject:      # TEST ONLY: half-step reports failure -> fallback path
            rec = dict(rec, failed=True, stop_fired="INJECTED_TEST")
        return out, rec, nf, hist
    R31.hermite_step = hs
    t0 = time.perf_counter()
    eid = "S1TLAP|%s|x%s|%s" % (case, M, starter)
    row = R31.march(cx, case, M, nint, eid, "base", starter, set())
    st = row.get("start") or {}
    acc = R31.e36_accounting(row, R31.CASES31[case]["fam"], binfo["e36"]["tangent_cost"])
    res = {"case": case, "M": M, "nint": nint, "starter": starter, "inject": inject, "status": row.get("status"),
           "completed": row.get("completed"), "fingerprints": fps, "hermite_step_laws": laws, "carried": carried,
           "start": {k: st.get(k) for k in ("starter", "f_start", "f_hermite_hist", "fallback_fired",
                                            "fallback_half_step", "fallback_clause", "err", "err_half", "resets",
                                            "half_size_over_unit", "f_herm2_failed", "ramp_sizes_over_unit")},
           "start_one_step_steps": acc.get("start_one_step_steps"), "e36_accounting": acc,
           "totals_f_law": (row.get("totals") or {}).get("f_law"),
           "totals_f_law_herm2": (row.get("totals") or {}).get("f_law_herm2_steps"),
           "step_laws": [(s.get("j"), (s.get("f_law") or {}).get("ok")) for s in row.get("steps") or []],
           "errs": row.get("errs"), "e36_start_tan": R31.E36.get("start_tan"), "base_info": binfo,
           "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(), "code_sha256": C.code_shas()}
    C.atomic_json(outp, res)
    print("RUN %s x%s %s inj=%s: status %s steps %d laws %s carried %s peak %.2f GB" % (
        case, M, starter, inject, row.get("status"), len(fps), [x["f_law"]["ok"] for x in laws if x["f_law"]],
        carried, res["peak_rss_gb"] or -1))
    return 0


def job_eval():
    J = lambda n: json.load(open(os.path.join(OUTR, n))) if os.path.exists(os.path.join(OUTR, n)) else None
    out = {}
    a, b = J("idS_TGVm_64_x10.json"), json.load(open(E35_ID))
    if a:
        out["switch_off_identity_vs_previous_runner"] = {"bitwise": a["fingerprints"] == b["fingerprints"],
                                                         "n_steps": len(a["fingerprints"]),
                                                         "previous_runner_sha": b["code_sha256"].get("e31_run.py"),
                                                         "this_runner_sha": a["code_sha256"].get("e31_run.py")}
    he, h2 = J("run_TGVm_64_x10_hermite.json"), J("run_TGVm_64_x20_herm2.json")
    if he and h2:
        # half-step a of herm2 at 20x IS the Hermite step of +hermite at 10x (same u0, same h = 10 units): bitwise
        fa = [f for f in h2["fingerprints"] if f["hermite_weights_on"]]
        fh = [f for f in he["fingerprints"] if f["hermite_weights_on"]]
        out["herm2_a_equals_hermite_step_at_half_M"] = {
            "bitwise": bool(fa and fh and fa[0] == fh[0]),
            "keys_differing": sorted(k for k in (fh[0] if fh else {}) if fa and fh and fa[0].get(k) != fh[0].get(k))}
    for n in ("run_TGVm_64_x20_herm2.json", "run_TGVm_64_x10_herm2.json", "run_TGVm_64_x10_herm2_injb.json"):
        r = J(n)
        if not r:
            continue
        laws = [x for x in r["hermite_step_laws"]]
        out[n[:-5]] = {"status": r["status"], "completed": r["completed"],
                       "hermite_step_laws_ok": [bool((x["f_law"] or {}).get("ok")) for x in laws],
                       "march_laws_ok": r["totals_f_law"], "herm2_law_summary": r["totals_f_law_herm2"],
                       "carried": r["carried"], "fallback_fired": r["start"]["fallback_fired"],
                       "fallback_half_step": r["start"]["fallback_half_step"], "f_start": r["start"]["f_start"],
                       "start_one_step_steps": r["start_one_step_steps"], "errs": r["errs"],
                       "n_dt_half_steps": sum(1 for f in r["fingerprints"] if f["hermite_weights_on"])}
    ok = []
    if "switch_off_identity_vs_previous_runner" in out:
        ok.append(out["switch_off_identity_vs_previous_runner"]["bitwise"])
    if "herm2_a_equals_hermite_step_at_half_M" in out:
        ok.append(out["herm2_a_equals_hermite_step_at_half_M"]["bitwise"])
    for k in ("run_TGVm_64_x20_herm2", "run_TGVm_64_x10_herm2"):
        if k in out:
            o = out[k]
            ok.append(o["completed"] and all(o["hermite_step_laws_ok"]) and o["march_laws_ok"]["held"] ==
                      o["march_laws_ok"]["checked"] and o["herm2_law_summary"]["held"] == 2 and
                      o["herm2_law_summary"]["f_start_check"] is True and o["carried"].get("q_a_bitwise_fresh_tangent")
                      is True and not o["fallback_fired"])
    if "run_TGVm_64_x10_herm2_injb" in out:
        o = out["run_TGVm_64_x10_herm2_injb"]
        ok.append(bool(o["completed"] and o["fallback_fired"] and o["fallback_half_step"] == "b"))
    out["n_checks"] = len(ok)
    out["PASS"] = bool(ok) and all(ok) and len(ok) == 5
    C.atomic_json(os.path.join(OUTR, "checks.json"), out)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["PASS"] else 1


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "idS":
        return job_idS(a[1])
    if a[0] == "run":
        M = float(a[2])
        return job_run(a[1], int(M) if M == int(M) else M, int(a[3]), a[4], a[5], a[6] if len(a) > 6 else None)
    if a[0] == "eval":
        return job_eval()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
