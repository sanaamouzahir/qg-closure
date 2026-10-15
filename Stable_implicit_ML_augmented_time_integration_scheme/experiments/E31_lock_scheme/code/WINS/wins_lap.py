"""E31 WINS lane: laptop CPU checks of the runner switches +e1f03 / +e1f1 / +fftpc (code/WINS/wins_arms.py).
E35's laptop machinery is IMPORTED, never edited (e35_common.bootstrap / base_install, e35_checks.idrun), as in
code/s1t_lap.py; every output goes to experiments/E31_lock_scheme/results/WINS_lap.

  python wins_lap.py unit <out.json>                       pure python: option parsing, x1_run import with the
                                                           environment restored, arm table
  python wins_lap.py idS <out.json>                        switch-off identity: TGVm_64 10x (ramp + 1 step), no
                                                           option, compared bitwise with E35's fingerprints of the
                                                           previous runner (E35 results/checks/id/TGVm_64_x10_a.json)
  python wins_lap.py run <case> <M> <nint|full> <arm> <out.json>
                                                           march on the FD base (as the X1 cells), linear upwind-5,
                                                           arm in base | e1f03 | e1f1 | fftpc | e1f1+fftpc, installed by
                                                           wins_arms.install (the function run_entry calls)
  python wins_lap.py eval                                  verdicts -> results/WINS_lap/checks.json
The arm is installed after O.install_set here (e35 base_install's post_base hook) and before it in run_entry: both
hooks act before the step class is built (e10_prec.install looks up o1_gpu.make_mheat_r2 at step construction; the
E1 factor patches E1Rule.shat, read at every pass), so the order is immaterial; recorded.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.dirname(HERE)
E31 = os.path.dirname(E31C)
EXP = os.path.dirname(E31)
OUTR = os.path.join(E31, "results", "WINS_lap")
E35_ID = os.path.join(EXP, "E35_robustness_cost_arms", "results", "checks", "id", "TGVm_64_x10_a.json")
X1E = os.path.join(EXP, "X1_autonomous_improvements", "results", "entries")
sys.path.insert(0, HERE)
import wins_arms as W       # noqa: E402  (pure python)

# X1 results this lane must reproduce through the runner switch (X1 results/entries, laptop CPU, FD base)
TARGETS = {
    "TGVm_64_x10_e1f1": {"x1": "X1__TGVm_64__x10__e1f1.json", "x1_base": "X1__TGVm_64__x10__base.json",
                         "f_total": 780, "f_base": 1122, "err_end": 7.068e-9},
    "TGVL_64_x10_fftpc": {"x1": "X1__TGVL_64__x10__fftpc.json", "x1_base": "X1__TGVL_64__x10__base.json",
                          "f_total": 660, "cg_per_Minv": 12.0, "cg_per_Minv_base": 40.8},
}


def _e35():
    sys.path.insert(0, os.path.join(EXP, "E35_robustness_cost_arms", "code"))
    import e35_common as C      # sets JAX_PLATFORMS=cpu before any jax import
    C.E35 = OUTR
    C.DATA = os.path.join(OUTR, "data")
    C.RESULTS = OUTR
    C.STEPDIR = os.path.join(C.DATA, "steps")
    return C


def job_unit(outp):
    out = {}
    assert W.split_opts(["e36", "e1f1"]) == (["e1f1"], ["e36"])
    assert W.split_opts(["e36", "lin"]) == ([], ["e36", "lin"])
    assert W.split_opts(["fftpc", "e36", "e1f1"]) == (["e1f1", "fftpc"], ["e36"])     # composable, canonical order
    for bad in (["e1f1", "e1f03"], ["fftpc", "fftpc"]):
        try:
            W.split_opts(bad)
            raise RuntimeError("accepted %r" % bad)
        except AssertionError:
            pass
    out["split_opts"] = "ok"
    before = dict(os.environ)
    os.environ.pop("JAX_PLATFORMS", None)
    before = dict(os.environ)
    x1, rev = W.x1_module()
    out["x1_import_env_changes_reverted"] = rev
    out["env_identical_after_import"] = dict(os.environ) == before
    assert out["env_identical_after_import"] and "JAX_PLATFORMS" in rev, rev
    assert callable(x1.install_variant) and callable(x1.install_fftpc)
    out["arms"] = W.ARMS
    out["PASS"] = True
    _dump(outp, out)
    print(json.dumps(out, indent=1))
    return 0


def _dump(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


def job_idS(outp):
    _e35()
    import e35_checks as K
    return K.idrun("TGVm_64", 10, 2, "base", outp)


def job_run(case, M, nint, arm, outp):
    C = _e35()
    R31 = C.bootstrap("wins_%s_x%s_%s" % (case, M, arm), hot=(case == "HOT_64"))
    desc = {}

    def post(cx):
        if arm != "base":
            desc.update(W.install(R31, arm.split("+")))
        return desc
    cx, binfo = C.base_install(R31, case, "linear", post_base=post)
    if nint == "full":
        nint = R31.n_intervals(case, M, "OURS", "base")
    t0 = time.perf_counter()
    row = R31.march(cx, case, M, int(nint), "WINSLAP|%s|x%s|%s" % (case, M, arm), "base", "ramp", set())
    t = row.get("totals") or {}
    res = {"case": case, "M": M, "nint": nint, "arm": arm, "desc": desc, "status": row.get("status"),
           "completed": row.get("completed"), "f_total": t.get("f_total"), "f_start": t.get("f_start"),
           "f_steps": t.get("f_steps"), "err_end": row.get("err_end"), "heat_cg_per_Minv": t.get("heat_cg_per_Minv"),
           "passes": t.get("passes"), "inner_its": t.get("inner_its"), "f_law": t.get("f_law"),
           "clauses": t.get("clauses"), "wall_s": time.perf_counter() - t0, "peak_rss_gb": C.peak_rss_gb(),
           "code_sha256": dict(C.code_shas(), **{"wins_arms.py": C.sha_file(os.path.join(HERE, "wins_arms.py"))})}
    _dump(outp, res)
    print("RUN %s x%s %s: status %s f %s err %s cg/M %s peak %.2f GB" % (
        case, M, arm, res["status"], res["f_total"], res["err_end"], res["heat_cg_per_Minv"], res["peak_rss_gb"] or -1))
    return 0


def job_eval():
    J = lambda n: json.load(open(os.path.join(OUTR, n))) if os.path.exists(os.path.join(OUTR, n)) else None
    out, ok = {}, []
    a = J("idS_TGVm_64_x10.json")
    if a:
        b = json.load(open(E35_ID))
        out["switch_off_identity"] = {"bitwise": a["fingerprints"] == b["fingerprints"], "n_steps": len(a["fingerprints"]),
                                      "previous_runner_sha": b["code_sha256"].get("e31_run.py"),
                                      "this_runner_sha": a["code_sha256"].get("e31_run.py")}
        ok.append(out["switch_off_identity"]["bitwise"])
    u = J("unit.json")
    if u:
        out["unit"] = u.get("PASS")
        ok.append(bool(u.get("PASS")))
    for k, tg in TARGETS.items():
        r = J("run_%s.json" % k)
        if not r:
            continue
        x1 = json.load(open(os.path.join(X1E, tg["x1"])))["row"]
        x1t = x1.get("totals") or {}
        d = {"status": r["status"], "f_total": r["f_total"], "x1_f_total": x1t.get("f_total"),
             "err_end": r["err_end"], "x1_err_end": x1.get("err_end"),
             "heat_cg_per_Minv": r["heat_cg_per_Minv"], "x1_heat_cg_per_Minv": x1t.get("heat_cg_per_Minv"),
             "f_law": r["f_law"]}
        same_f = r["f_total"] == x1t.get("f_total") == tg["f_total"]
        rel_e = abs(r["err_end"] - x1["err_end"]) / x1["err_end"] if r.get("err_end") and x1.get("err_end") else None
        d["f_equal_x1_and_target"] = same_f
        d["err_rel_diff_vs_x1"] = rel_e
        good = same_f and rel_e is not None and rel_e < 1e-6
        if "cg_per_Minv" in tg:
            d["cg_per_Minv_equal_x1"] = abs(r["heat_cg_per_Minv"] - x1t["heat_cg_per_Minv"]) < 1e-9
            good = good and d["cg_per_Minv_equal_x1"] and round(r["heat_cg_per_Minv"], 1) == tg["cg_per_Minv"]
        if "err_end" in tg:
            good = good and abs(r["err_end"] - tg["err_end"]) / tg["err_end"] < 1e-3
        d["PASS"] = bool(good)
        out[k] = d
        ok.append(bool(good))
    out["n_checks"] = len(ok)
    out["PASS"] = bool(ok) and all(ok) and len(ok) == 4
    _dump(os.path.join(OUTR, "checks.json"), out)
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["PASS"] else 1


def main():
    a = sys.argv[1:]
    if not a:
        raise SystemExit(__doc__)
    if a[0] == "unit":
        return job_unit(a[1])
    if a[0] == "idS":
        return job_idS(a[1])
    if a[0] == "run":
        M = float(a[2])
        return job_run(a[1], int(M) if M == int(M) else M, a[3] if a[3] == "full" else int(a[3]), a[4], a[5])
    if a[0] == "eval":
        return job_eval()
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
