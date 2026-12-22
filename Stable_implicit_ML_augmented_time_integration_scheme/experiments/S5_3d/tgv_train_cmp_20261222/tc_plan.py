"""tc_plan.py -- the plan of the TGV TRAINING-case comparator job (22 Dec, Sanaa's go): ARK3 / ARK4 / RK3 on the 15
HERMES TGV training cases (herm_hermes configs/training/cases.yaml, role train: the 10 twod/tgv2d_* + the 5
threed/kappa0_tgv_*), each on the EXACT case the HERM / HERMES training data used: the same setup record (start state,
h_RK3, window W), the same warmed smooth-flux start and the same RK3 h_RK3/4 reference (built by the lab's tg2 /
step-probe v2 jobs, read from their build roots on ORCD scratch; copied, sha-checked, into this job's folder).
Pure python, no jax.  plan.json (committed beside this file) = build(<fetched records>); the job's stage phase checks the
staged records against the shas in it.
Order (Sanaa 22 Dec): most diffusive / stiffest first, by S = h_ac / h_RK3 = lambda_max(J) / lambda_ac at the setup
start (ljc._stiffness: 40 power iterations seed 7001; the setup record's stiffness_start), the same measurement
lean_two_jobs/code/ljc.py and cs16/cs_case.py make (unchanged between 1995ba89 and the deployed tree).
Methods (cmp20's comparator path, cmp20_cmp unchanged, wrapped by tc_cmp.py):
  RK3   cmp20_cmp's 'explicit' kind: stability search from N_first = W (dt = h_RK3 = 0.9 x the power-iteration edge),
        walk /1.04 or x1.04, bisection to N_s / N_unstable <= 1.004; then the band N_s x 1.01, x 1.03 and the ladder
        N_s x 1.5, x 2.25 while a norm is above cmp20's FLOOR_STOP 5e-10
  ARK3 / ARK4 (warm-started GMRES, cmp20's VARIANT_NEW) 'arkladder' (tc_cmp.py): N_start from lk_job's ARK span in
        acoustic steps (dt = 10.2 / 15.7 h_ac, h_ac = 0.9 x 2.51 / lambda_ac); COARSE walk N / 1.3 while stable (max 6)
        -- or, if N_start is not stable, x 1.3 until stable (max 16): the stability edge, bracketed; FINE walk from the
        finest stable rung until rel l2 <= stop_err = max(1e-9, 3 x the reference floor) (the floor: the reference's
        Richardson error estimate at T, rel l2), each next N by the measured local order of the last two rungs
        (clamped x1.3 .. x3), at most 12 fine rungs, capped at cmp20_plan.NCAP
Guards: ltj's finiteness guard + a rho / p <= 0 stop ONLY (tc_cmp.py: cmp20's 10x growth guard and ark3.march's 1e6
blow-up test are switched off in memory; nothing on disk changes).
    python -B tc_plan.py build --fetch DIR [--write]     (DIR = the fetched build roots, layout as on scratch)
    python -B tc_plan.py show"""
import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = "/orcd/scratch/orcd/010/sanaamz"
OUT_ROOT = SCR + "/paper_anchored_herm/tgv_train_cmp_1"
PLAN = os.path.join(HERE, "plan.json")
H_FAC = 0.9 * 2.51                       # ljc.H_FAC (h = 0.9 x 2.51 / |lambda|)
TARGETS = (1e-6, 1e-7, 1e-8, 1e-9)       # cmp20_plan.TARGETS
FLOOR_STOP = 5e-10                       # cmp20_plan.FLOOR_STOP (the explicit ladder's stop)
NCAP = {"ark3": 6000, "ark4": 4000}      # cmp20_plan.NCAP
VARIANT = "warm"                         # cmp20_plan.VARIANT_NEW
ARK_START = {"ark3": 10.2, "ark4": 15.7}  # lk_job.ARK_SPAN coarse end, in acoustic steps h_ac
ARK_STOP_MIN, FLOOR_X = 1e-9, 3.0
COARSE_K, COARSE_MAX, UP_MAX = 1.3, 6, 16
FINE_KMIN, FINE_KMAX, FINE_MAX = 1.3, 3.0, 12
PMIN, PMAX = 1.0, 5.0

# the build roots (ORCD scratch; each read-only here) and how their children were launched
SRC = {
    "big1": dict(rel="big1/tg2_A_train", tree="46b248feb926ebbbd9d23af5e865f22edc3e9bad", chain="tg2", registry=None,
                 words="big1 TGV 2-D training build (tg2_job, 3 Dec)"),
    "v2_A_1": dict(rel="herm_step_probe/v2_A_1/build", tree="a52a271181396401d14c0521487068c497c78b87", chain="sp_v2",
                   registry="herm_step_probe/v2_A_1/v2_registry.json", words="step-probe v2 build A (spec v2)"),
    "v2_B_1": dict(rel="herm_step_probe/v2_B_1/build", tree="5f12bcf46febdfd406435691c412f52ef1e82e01", chain="sp_v2",
                   registry="herm_step_probe/v2_B_1/v2_registry.json", words="step-probe v2 build B (spec v2)"),
    "v2_D_2": dict(rel="herm_step_probe/v2_D_2/build", tree="5ef72d52f73405604bf2179316a78da9ccebfd0b", chain="sp_v2",
                   registry="herm_step_probe/v2_D_2/v2_registry.json", words="step-probe v2 build D (spec v2)"),
}
# cases.yaml name -> (lab label, dim, grid, source build)
CASES = (
    ("twod/tgv2d_k0p2", "TG2k0p2_64", 2, 64, "big1"),
    ("twod/tgv2d_k0p317", "TG2k0p317_64", 2, 64, "big1"),
    ("twod/tgv2d_k0p8", "TG2k0p8_64", 2, 64, "big1"),
    ("twod/tgv2d_const_D1_64", "TG2k3p0129em03c_64", 2, 64, "v2_D_2"),
    ("twod/tgv2d_rho_D0p01_64", "TG2k3p5000em05r_64", 2, 64, "v2_A_1"),
    ("twod/tgv2d_rho_D1_64", "TG2k3p4667em03r_64", 2, 64, "v2_D_2"),
    ("twod/tgv2d_rho_D3_64", "TG2k1p0400em02r_64", 2, 64, "v2_A_1"),
    ("twod/tgv2d_rho_D3_256", "TG2k2p6000em03r_256", 2, 256, "v2_B_1"),
    ("twod/tgv2d_t3_D0p1_64", "TG2k1p0651em04_64", 2, 64, "v2_A_1"),
    ("twod/tgv2d_t3_D10_128", "TG2k1p7511em02_128", 2, 128, "v2_B_1"),
    ("threed/kappa0_tgv_const_D1", "TGVk1p9741em03c_64", 3, 64, "v2_A_1"),
    ("threed/kappa0_tgv_rho_D0p01", "TGVk2p4000em05r_64", 3, 64, "v2_A_1"),
    ("threed/kappa0_tgv_rho_D3", "TGVk7p1000em03r_64", 3, 64, "v2_A_1"),
    ("threed/kappa0_tgv_t3_D0p1", "TGVk7p6043em05_64", 3, 64, "v2_A_1"),
    ("threed/kappa0_tgv_t3_D10", "TGVk2p5000em02_64", 3, 64, "v2_A_1"),
)
REF_REL = "ref_out/json/halves_fullT_vs_ark3_3d/reference/%s.json"
SETUP_REL = "cases/%s/setup.json"

# wall model (seconds per step, measured PACKED on the L40S; ARK warm): 3-D 64^3 = cmp20 run_2 TGVk0p8_64 (RK3 N 18472
# 1722 s, ARK3 N 5867 10362 s, ARK4 N 3481 9596 s); 2-D = the Lecoanet slab comparators (64 x 128 x 5: ARK3 N 1973
# 935 s, ARK4 1470 s; 256 x 512 x 5: ARK3 N 1274 1736 s, RK3 N 16300 3132 s) scaled to the TG2 N x N x 5 cells
STEP_S = {(3, 64): dict(rk3=0.093, ark3=1.77, ark4=2.76),
          (2, 64): dict(rk3=0.03, ark3=0.40, ark4=0.65),
          (2, 128): dict(rk3=0.05, ark3=0.60, ark4=0.95),
          (2, 256): dict(rk3=0.10, ark3=1.00, ark4=1.60)}
# ARK accuracy model for the ESTIMATE only (the job measures): 3-D TGVk0p8_64 (cmp20 run_2): ARK3 rel l2 1.6e-9 at dt
# 3.15 h_RK3 (order ~2.8), ARK4 1.07e-9 at 5.3 h_RK3 (order ~3.2)
ACC = {"ark3": (1.6e-9, 3.15, 2.8), "ark4": (1.07e-9, 5.3, 3.2)}
PACK, MARGIN, SEG_H = 4, 1.5, 11.5


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def floor_of(ref):
    """the reference floor at T: Richardson error of the h/4 reference, extrapolated to T where the record has it
    (its self-convergence legs cover c <= 2000 only), else at T; rel l2 and scheme norm"""
    sc = ref.get("self_convergence") or {}
    ex, at = sc.get("richardson_err_h4_extrapolated_to_T") or {}, sc.get("richardson_err_h4_at_T") or {}
    out = {}
    for k in ("rel_l2", "scheme_norm"):
        v = ex.get(k) if isinstance(ex.get(k), (int, float)) else at.get(k)
        out[k] = float(v) if isinstance(v, (int, float)) else None
    out["rule"] = ("richardson_err_h4_extrapolated_to_T" if ex else "richardson_err_h4_at_T")
    out["verdict"] = sc.get("verdict")
    return out


def ark_n_start(W, h, lam_ac, scheme, ncap):
    h_ac = H_FAC / float(lam_ac)
    return min(int(ncap), max(3, int(math.ceil(W * h / (ARK_START[scheme] * h_ac))))), h_ac


def ark_final_est(W, stop_err, scheme):
    e0, d0, p = ACC[scheme]
    dt_h = d0 * (stop_err / e0) ** (1.0 / p)
    return max(3, int(math.ceil(W / dt_h)))


def est_case(c):
    s = STEP_S[(c["dim"], c["grid"])]
    W = c["W"]
    rk3_steps = 9 * 0.9 * W + (1.01 + 1.03 + 1.5 + 2.25) * 0.9 * W     # ~9 search probes + band + ladder
    out = dict(rk3=rk3_steps * s["rk3"])
    for sch in ("ark3", "ark4"):
        nf = min(ark_final_est(W, c["stop_err"], sch), NCAP[sch])
        ns = c["ark"][sch]["N_start"]
        out[sch] = (2.2 * max(nf, ns) + 3.0 * ns) * s[sch]
    out["total"] = sum(out.values())
    return out


def build(fetch):
    cases, tasks, regs = {}, [], {}
    for yname, lab, dim, grid, src in CASES:
        S = SRC[src]
        sp = os.path.join(fetch, S["rel"], SETUP_REL % lab)
        rp = os.path.join(fetch, S["rel"], REF_REL % lab)
        st, rf = json.load(open(sp)), json.load(open(rp))
        if not (st.get("complete") and rf.get("complete")):
            raise SystemExit("tc_plan: %s setup / reference record not complete" % lab)
        stf = st["stiffness_start"]
        lam_max, lam_ac = float(stf["lambda_max_J"]), float(stf["lambda_ac"])
        W, h = int(st["window"]), float(st["h_rk3"])
        if int(rf["window"]) != W or abs(float(rf["h_rk3"]) - h) > 1e-15 * h:
            raise SystemExit("tc_plan: %s reference window / h differ from the setup record" % lab)
        fl = floor_of(rf)
        stop = max(ARK_STOP_MIN, FLOOR_X * (fl["rel_l2"] or 0.0))
        reg = None
        if S["registry"]:
            R = json.load(open(os.path.join(fetch, os.path.dirname(S["rel"]), "v2_registry.json")))
            if lab not in R:
                raise SystemExit("tc_plan: %s not in %s's registry" % (lab, src))
            reg = R[lab]
            if lab in regs and regs[lab] != reg:
                raise SystemExit("tc_plan: %s registry entries differ" % lab)
            regs[lab] = reg
        c = dict(group="cs16", flow="TG2" if dim == 2 else "TGV", yaml=yname, dim=dim, grid=grid, src=src,
                 src_root=SCR + "/" + S["rel"], src_tree=S["tree"], chain=S["chain"], registry=reg,
                 kappa0=float(st["kappa0"]), chi=float(st.get("chi") or st["kappa0"]), N=grid, W=W, h=h,
                 t0_setup=float(st["t0"]), t0_warm=float(rf["t0"]), T_end=float(rf["T"]),
                 lam_max=lam_max, lam_ac=lam_ac, lam_diff=float(stf["lambda_diff"]), S=lam_max / lam_ac,
                 h_ac=H_FAC / lam_ac, floor_rel_l2=fl["rel_l2"], floor_scheme=fl["scheme_norm"],
                 floor=max(x for x in (fl["rel_l2"], fl["scheme_norm"]) if x is not None), floor_rule=fl["rule"],
                 ref_verdict=fl["verdict"], stop_err=stop, floor_limited=stop > ARK_STOP_MIN,
                 setup_sha256=sha_file(sp), ref_record_sha256=sha_file(rp), setup_code_commit=st.get("code_commit"),
                 ref_code_commit=rf.get("code_commit"), n_state=5 * grid ** dim * (5 if dim == 2 else 1), ark={})
        for sch in ("ark3", "ark4"):
            n0, _ = ark_n_start(W, h, lam_ac, sch, NCAP[sch])
            c["ark"][sch] = dict(N_start=n0, dt_start_over_h_ac=ARK_START[sch], ncap=NCAP[sch])
        cases[lab] = c
    order = sorted(cases, key=lambda k: (-cases[k]["S"], k))
    for i, lab in enumerate(order):
        c = cases[lab]
        c["order"] = i + 1
        c["est_s"] = est_case(c)
        pri = (len(order) - i) * 1e7
        tasks.append(dict(id="rk3_cold__%s" % lab, kind="explicit", case=lab, scheme="rk3", variant="cold", N_first=c["W"],
                          est_wall_s=c["est_s"]["rk3"], priority=pri + c["est_s"]["rk3"], order=i + 1))
        for sch in ("ark3", "ark4"):
            tasks.append(dict(id="%s_%s__%s" % (sch, VARIANT, lab), kind="arkladder", case=lab, scheme=sch,
                              variant=VARIANT, N_start=c["ark"][sch]["N_start"], ncap=NCAP[sch], stop_err=c["stop_err"],
                              est_wall_s=c["est_s"][sch], priority=pri + c["est_s"][sch], order=i + 1))
    tot = sum(t["est_wall_s"] for t in tasks)
    crit = max(c["est_s"]["ark3"] + c["est_s"]["ark4"] + c["est_s"]["rk3"] for c in cases.values()) / 2.0
    run_s = max(tot / PACK, max(t["est_wall_s"] for t in tasks))
    tab_s = 15 * 1200.0                          # one alone price table per case (~20 min each, wp16 / cmp20 tables)
    wall_h = (run_s + tab_s + 1800.0) / 3600.0
    est = dict(process_s=tot, process_hours=tot / 3600.0, pack=PACK, runs_wall_h=run_s / 3600.0,
               longest_task_h=max(t["est_wall_s"] for t in tasks) / 3600.0, critical_case_h=crit / 3600.0,
               tables_h=tab_s / 3600.0, wall_h=wall_h, margin=MARGIN, wall_with_margin_h=wall_h * MARGIN,
               segment_h=SEG_H, n_segments=int(math.ceil(wall_h * MARGIN / SEG_H)),
               model="per-step walls STEP_S (measured packed) x planned / estimated steps; runs / PACK parallel; "
                     "ARK final rung by the ACC model (3-D TGVk0p8 rates); RK3 ~ 9 search probes + band + ladder")
    return dict(targets=list(TARGETS), floor_stop=FLOOR_STOP, variant_new=VARIANT, ncap=NCAP, out_root=OUT_ROOT,
                cases=cases, order=order, tasks=tasks, registry=regs, srcs=SRC, estimate=est,
                rules=dict(order="S = lambda_max / lambda_ac at the setup start, descending (stiffest first)",
                           ark=__doc__.split("ARK3 / ARK4 (warm")[1].split("Guards:")[0].strip(),
                           guard="ltj finiteness guard + rho / p <= 0 only (tc_cmp.py)",
                           stop_err="max(1e-9, 3 x reference floor rel l2)",
                           coarse=dict(k=COARSE_K, max=COARSE_MAX, up_max=UP_MAX),
                           fine=dict(kmin=FINE_KMIN, kmax=FINE_KMAX, max=FINE_MAX, pmin=PMIN, pmax=PMAX)),
                note="TGV training-case comparator plan (cmp20 format, group cs16; tc_plan.py)")


def show(P):
    print("%-3s %-22s %-28s %8s %6s %10s %10s %9s %6s %6s %7s" % (
        "ord", "label", "cases.yaml", "S", "W", "h_RK3", "floor_rel", "stop_err", "N3_0", "N4_0", "est_h"))
    for lab in P["order"]:
        c = P["cases"][lab]
        print("%-3d %-22s %-28s %8.3f %6d %10.4g %10.3g %9.3g %6d %6d %7.2f" % (
            c["order"], lab, c["yaml"], c["S"], c["W"], c["h"], c["floor_rel_l2"], c["stop_err"],
            c["ark"]["ark3"]["N_start"], c["ark"]["ark4"]["N_start"], c["est_s"]["total"] / 3600.0))
    print(json.dumps(P["estimate"], indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "show"))
    ap.add_argument("--fetch", default=None)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        P = build(a.fetch)
        if a.write:
            with open(PLAN, "w") as fh:
                json.dump(P, fh, indent=1, sort_keys=True)
        show(P)
        return 0
    show(json.load(open(PLAN)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
