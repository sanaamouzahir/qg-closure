"""E10 GPU job (spec/SPEC.md).  Imports jax only inside run_group -> Slurm GPU jobs only, NEVER the login node.
    python e10_gpu.py --group <entry id>   run that entry (one fresh process per entry; skipped if recorded)
    python e10_gpu.py --remaining          number of unrecorded entries (no jax)
    python e10_gpu.py --groups             entry ids in run order (no jax)
    python e10_gpu.py --gate-status        pass | fail | missing (no jax)
Order: the gate entry first; e10_chain.slurm stops before the matrix unless --gate-status prints "pass".

Lockstep design (declared in the report): on every cell the production baseline B (e8_step.Step8, E8 configuration,
arm S0) marches; at every step each variant starts from the SAME history (B's u_{n-1}, u_n, f's), carrying only its own
cross-step memory (item 4a recycle vectors, item 4b last correction, item 5 stored FD quotients).  So
|u_{n+1} - u_{n+1}^B| / |u_{n+1}^B| is measured from the same state at every step, as the spec asks.  Reference =
E8's: RK3 at dt/ceil(M) accumulated from the start u_n (step 1's error is the one-step error from the same state).
Norm = E8's (RMS over the 5 fields of RMS over cells of x / max|u_n,field|).
E8 code is imported READ-ONLY from ../../E8_implicit_slope_first_march/code; its module-level output paths are
redirected in memory to E10 (nothing is written into E8's folders).
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
E10 = os.path.dirname(HERE)
E8_CODE = os.path.join(os.path.dirname(E10), "E8_implicit_slope_first_march", "code")
RES = os.path.join(E10, "results")
ENT = os.path.join(RES, "entries")
STEPS = os.path.join(RES, "steps")
LOGS = os.path.join(E10, "logs")

COST_L, COST_LK = 0.055, 0.012            # E8 worker constants (t_f units of one L and one L_kappa application)
GATE_ID = "G|Q1a_128|x20"
ZN_PER_H = {"Q1a_128": {"FD": 0.0058}, "TGVr_64": {"FD": 0.107, "AD": 0.178}, "B2_64": {"FD": 0.36}}  # E8 gate Arnoldi

VARIANTS = {
    "B": {"prod": "S0", "desc": "baseline: E8 production step (arm S0)"},
    "V1": {"items": (1,), "desc": "item 1 (Krylov space kept across passes, GCRO)"},
    "V12": {"items": (1, 2), "desc": "items 1+2 (linear residual between true residuals)"},
    "V125": {"items": (1, 2, 5), "desc": "items 1+2+5 (extrapolated pass-0 slope)"},
    "V123": {"items": (1, 2, 3), "desc": "items 1+2+3 (one FD product per vector)"},
    "V1235": {"items": (1, 2, 3, 5), "desc": "items 1+2+3+5"},
    "V12-4a-5": {"items": (1, 2), "rec": ("4a", 5), "desc": "items 1+2+4a, k = 5"},
    "V12-4a-10": {"items": (1, 2), "rec": ("4a", 10), "desc": "items 1+2+4a, k = 10"},
    "V12-4a-20": {"items": (1, 2), "rec": ("4a", 20), "desc": "items 1+2+4a, k = 20"},
    "V12-4b": {"items": (1, 2), "rec": ("4b",), "desc": "items 1+2+4b (predictor shifted by last correction)"},
    "Vall-4a-5": {"items": (1, 2, 3, 5), "rec": ("4a", 5), "desc": "items 1+2+3+4a(k=5)+5"},
    "Vall-4a-10": {"items": (1, 2, 3, 5), "rec": ("4a", 10), "desc": "items 1+2+3+4a(k=10)+5"},
    "Vall-4a-20": {"items": (1, 2, 3, 5), "rec": ("4a", 20), "desc": "items 1+2+3+4a(k=20)+5"},
    "Vall-4b": {"items": (1, 2, 3, 5), "rec": ("4b",), "desc": "items 1+2+3+4b+5"},
    "P1": {"prod": "P1", "desc": "one pass, tau_in 1e-5, error-based acceptance (arm S2), production step"},
    "V13": {"items": (1, 3), "desc": "items 1+3 (gate only: lag contraction at fixed tau_in)"},
}
HEATER_V = ["B", "V1", "V12", "V125", "V123", "V1235", "V12-4a-5", "V12-4a-10", "V12-4a-20", "V12-4b",
            "Vall-4a-5", "Vall-4a-10", "Vall-4a-20", "Vall-4b", "P1"]
OTHER_V = [v for v in HEATER_V if not v.startswith("Vall")]
CELLS = [("C|Q1a_128|x20|n10", "Q1a", 128, 20.0, 10, HEATER_V),
         ("C|Q1a_128|x30|n10", "Q1a", 128, 30.0, 10, HEATER_V),
         ("C|TGVr_64|x2|n10", "TGVr", 64, 2.0, 10, OTHER_V),
         ("C|B2_64|x1|n10", "B2", 64, 1.0, 10, OTHER_V),
         ("C|Q1a_128|x20|n50|best", "Q1a", 128, 20.0, 50, None)]
SKIPPED_AFTER_E9 = ["Taylor-Green 64^3 at M = 4 and 8 (items 3 and 4, V-all): need E9 (sound in L)"]


def plan():
    return [GATE_ID] + [c[0] for c in CELLS]


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def remaining():
    return sum(0 if done(e) else 1 for e in plan())


def gate_status():
    if not done(GATE_ID):
        return "missing"
    try:
        return "pass" if json.load(open(epath(GATE_ID)))["row"].get("status") == "pass" else "fail"
    except Exception:
        return "fail"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg):
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, "progress.log"), "a") as fh:
        fh.write("%s %s\n" % (_now(), msg))
    print(msg, flush=True)


# ================================================================================================ jax part
def _jax_imports(redirect=True):
    global np, P, C, S6, S8, WK, FM, R, jax, jnp, f_, _n2, E
    if E8_CODE not in sys.path:
        sys.path.insert(0, E8_CODE)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import numpy as np
    import e8_paths as P
    if redirect:
        for k, v in (("RESULTS_DIR", RES), ("ENTRIES_DIR", os.path.join(RES, "e8_redirect_entries")),
                     ("HIST_DIR", os.path.join(RES, "e8_redirect_histories")),
                     ("STEPS_DIR", os.path.join(RES, "e8_redirect_steps")), ("ATTEMPTS_DIR", os.path.join(RES, "attempts")),
                     ("CLAIMS_DIR", os.path.join(RES, "claims")), ("LOGS_DIR", LOGS),
                     ("PROGRESS_LOG", os.path.join(LOGS, "e8_redirect.log")), ("REPORT_DIR", os.path.join(E10, "report")),
                     ("STOP_FILE", os.path.join(RES, "STOP"))):
            setattr(P, k, v)                               # in-memory redirect: E8 files never written
    import e6_core as C
    import e8_scheme as S6
    import e8_step as S8
    import e8_worker as WK
    import e8_formulas as FM
    import e10_reuse as R
    from e8_scheme import f_, _n2
    import jax
    import jax.numpy as jnp
    E = C.E


def write(eid, row, ent_dir=None):
    d = ent_dir or ENT
    os.makedirs(d, exist_ok=True)
    rec = {"entry_id": eid, "row": WK._py(row), "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now(),
           "code_sha256": provenance()}
    p = os.path.join(d, eid.replace("|", "__") + ".json")
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    log("recorded %s status=%s" % (eid, row.get("status")))


def write_step(eid, k, rec, steps_dir=None):
    d = os.path.join(steps_dir or STEPS, eid.replace("|", "__"))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "step_%03d.json" % k)
    with open(p + ".tmp", "w") as fh:
        json.dump(WK._py(rec), fh, indent=1, default=str)
    os.replace(p + ".tmp", p)


def prod_cfg(kind):
    if kind == "S0":
        return P.cfg(P.NEW)
    if kind == "P1":
        return P.cfg(P.NEW, arm="S2", tau_in=1e-5)
    raise ValueError(kind)


def _orth_derived(its, cycles, m=10):
    """MGS vector operations of FGMRES(m) for 'its' iterations in 'cycles' cycles, full cycles assumed except the last."""
    if not its:
        return 0
    full = max(cycles - 1, 0)
    rest = its - full * m
    if rest < 0:
        full, rest = its // m, its % m
    return full * (m * (m + 1) // 2) + rest * (rest + 1) // 2


def prod_step(cx, hist, dt, kind):
    """Production Step8 (B = arm S0; P1 = arm S2, tau_in 1e-5).  Returns (u, f, q, info_summary, st)."""
    c = prod_cfg(kind)
    st = S8.Step8(cx, hist, dt, c)
    u1, f1, q1, info = st.run(phase_diag=False)
    passes, nA = info["m_outer"], info["n_A"]
    ng = 1 + passes
    cats = {"res_base": ng, "res_slope": ng, "prod1": nA, "prod2": nA, "refresh": 0}
    pin = info.get("pred") or {}
    ndiagL = 2 if c["arm"] in ("S0", "S1", "T9") else 1      # pred_check5 (+ e_hist when it is a diagnostic)
    outer = []
    for o in info["outer"]:
        its = o.get("fgmres_its") or 0
        cyc = (o.get("n_A") or 0) - its
        outer.append({"k": o["k"], "new_vectors": its, "cycles": cyc, "orth": _orth_derived(its, cyc),
                      "G_true": o["G_norm"], "contraction_true": o.get("ratio"), "fgmres_status": o.get("fgmres_status"),
                      "rhs": "true", "delta_norm": o.get("delta_norm")})
    s = {"status": info["status"], "stop_fired": info["stop_fired"], "m_outer": passes, "G0": info["G0"],
         "G_norms_true": info["G_norms"], "G_final_over_G0": info["G_final_over_G0"], "outer": outer,
         "n_true_G": ng, "dist_uP": info.get("dist_uP"), "phases_s": info["phases_s"], "t_step_s": info["t_step_s"],
         "n_f": info["n_f"], "f_by_purpose": cats, "f_split_consistent": bool(2 * ng + 2 * nA == info["n_f"]),
         "n_f_diag": 0, "n_L": info["n_L"] - ndiagL, "n_L_diag": ndiagL, "n_A": nA, "n_Minv": info["n_Minv"],
         "A_s": info["A_s"], "Minv_s": info["Minv_s"], "new_vectors_per_pass": [o["new_vectors"] for o in outer],
         "new_vectors_total": sum(o["new_vectors"] for o in outer), "orth_total": sum(o["orth"] for o in outer),
         "orth_note": "derived from its and cycles (full restart cycles assumed except the last)",
         "cg_solves": 5 * info["n_Minv"] + int(pin.get("pc_cg_solves", 0)),
         "cg_its_total": int(info.get("cg_its_total") or 0) + int(pin.get("pc_cg_its_total", 0)),
         "cg_its_heat": int(info.get("cg_its_total") or 0), "n_Lk": info["n_Lk"], "capped": info.get("capped"),
         "stalled": info.get("stalled"), "e_est2_u0": info.get("e_est2_u0"),
         "S2_thr_per_pass": [o.get("thr_S2") for o in info["outer"]], "arm": c["arm"], "tau_in": c["tau_in"]}
    return u1, f1, q1, s, st


def var_step(cx, name, hist, dt, mem, hook_maker=None, track=False):
    v = VARIANTS[name]
    if "prod" in v:
        u, f, q, s, st = prod_step(cx, hist, dt, v["prod"])
        return u, f, q, s, {}, st
    st = R.StepR(cx, hist, dt, P.cfg(P.NEW), {"items": v["items"], "rec": v.get("rec"), "track": track})
    if hook_maker is not None:
        st.hook = hook_maker(st)
    u, f, q, info, out = st.run(mem)
    for k in ("pred",):
        info.pop(k, None)
    return u, f, q, info, out, st


def cost_of(s):
    return s["n_f"] + COST_L * s["n_L"] + COST_LK * s["n_Lk"]


def lean(s, t_f):
    """Per-step record of one variant (drops bulky fields)."""
    out = {k: s.get(k) for k in ("status", "stop_fired", "m_outer", "G0", "G_final_over_G0", "G_norms_true",
                                 "n_true_G", "accept_fail_after_linear_stop", "n_f", "f_by_purpose", "n_f_diag",
                                 "f_split_consistent", "n_L", "n_L_diag", "n_Lk", "n_A", "n_Minv", "cg_solves",
                                 "cg_its_total", "cg_its_heat", "new_vectors_per_pass", "new_vectors_total",
                                 "orth_total", "t_step_s", "phases_s", "A_s", "Minv_s", "capped", "stalled",
                                 "dist_uP", "kept_final", "kept_cap_pairs", "kept_cap_hit", "item5_applied",
                                 "item4b_applied", "refresh", "harmonic", "diag", "acceptance_checks", "e_est2_u0",
                                 "S2_thr_per_pass", "arm", "tau_in")}
    out["outer"] = [{k: o.get(k) for k in ("k", "rhs", "rhs_norm", "new_vectors", "cycles", "orth", "kept_at_start",
                                            "proj_ratio", "inner_final_rel", "G_lin", "G_true", "G_true_counted",
                                            "chord_defect", "contraction_true", "thr", "thr_after", "delta_norm",
                                            "fgmres_status", "identity_mismatch_rel", "identity_roundoff_floor_rel",
                                            "remainder_N_rel", "remainder_Ndot_rel", "lin_residual_rel")}
                    for o in s.get("outer", [])]
    out["cost_tf_counted"] = cost_of(s)
    out["t_step_over_tf"] = s["t_step_s"] * 1e3 / t_f
    return out


def zl_extreme(cx, un, dt):
    r = WK._arnoldi_ritz(lambda v: dt * cx.ops._jG(un, v), un, 40, 7001)
    return {"zL_extreme": r["extreme"], "zL_extreme_abs": r["extreme_abs"], "ritz_rel_residual": r["extreme_rel_residual"],
            "steps": r["steps"]}


def rho_lag_pred(zn_abs, zl):
    """Spec formula (|z_N|^2/8)/(1 + (29/48)|z_N|) and the scalar-model ratio |W_d(z_L) z_N (z_L + z_N)| / |E(z_L) -
    W_{n+1}(z_L) z_N| (coordinator note 2), max over the phase of z_N, at z_L = 0 and at the measured z_L extreme."""
    W8 = sys.modules["e8_weights"]
    spec = (zn_abs ** 2 / 8.0) / (1.0 + (29.0 / 48.0) * zn_abs)
    th = np.linspace(0.0, 2.0 * np.pi, 721)
    out = {"zN_abs": zn_abs, "spec_formula": spec}
    for lab, z in (("zL=0", 0.0), ("zL=extreme", zl)):
        zN = zn_abs * np.exp(1j * th)
        num = np.abs(FM._pv(W8.WD, z) * zN * (z + zN))
        den = np.abs(FM._pv(W8.ECO, z) - FM._pv(W8.WNP1, z) * zN)
        out["scalar_" + lab] = float(np.max(num / den))
    out["zL_used"] = zl
    return out


def additivity_hook_maker(store, n_rand=3, relation_cols=3, seed=10):
    """Item-1 checks on the FIRST restart cycle of pass 1: (a) relation |A z_j - (V H_bar + C B) e_j| / |A z_j| for
    random columns (fresh FD products: lesson-L008 tautology, kept as a storage check); (b) additivity of the stored
    relation |A(Z y) - (A Z) y| / |(A Z) y| for the actual y and n_rand random y (coordinator note 3)."""
    def maker(st):
        w = st.norm.w

        def As_diag(zs):
            return st.Aparts(zs / w, diag=True)[0] * w

        def hook(d):
            rng = np.random.default_rng(seed)
            Z, V, Hb, Bm, Cs, y, k = d["Z"], d["V"], d["Hb"], d["Bm"], d["C"], d["y"], d["k"]
            cols = sorted(int(x) for x in rng.choice(k, size=min(relation_cols, k), replace=False))
            rel = []
            for j in cols:
                Az = As_diag(Z[j])
                recon = R.lincomb(Hb[:, j], V)
                if Cs:
                    recon = R.lincomb(Bm[:, j], Cs, acc=recon)
                rel.append({"col": j, "rel": R.l2(Az - recon) / R.l2(Az)})
            add = []
            ys = [("actual", y)] + [("random%d" % i, rng.standard_normal(k)) for i in range(n_rand)]
            for lab, yy in ys:
                AZy = R.lincomb(Hb @ yy, V)
                if Cs:
                    AZy = R.lincomb(Bm @ yy, Cs, acc=AZy)
                A_Zy = As_diag(R.lincomb(yy, Z))
                add.append({"y": lab, "rel": R.l2(A_Zy - AZy) / R.l2(AZy)})
            store.update({"relation": rel, "relation_max": max(x["rel"] for x in rel), "additivity": add,
                          "additivity_actual": add[0]["rel"], "additivity_max": max(x["rel"] for x in add), "k": k,
                          "f_diag_used": 2 * (len(cols) + len(ys)) if 3 not in st.items else len(cols) + len(ys)})
        return hook
    return maker


def init_mem(name, hist0):
    v = VARIANTS[name]
    m = {}
    if 5 in v.get("items", ()):
        m["q"] = [np.asarray(hist0["Jfn"])]
    return m


# ------------------------------------------------------------------------------------------------ gate
def run_gate(cx, M, sg="Q1a_128"):
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    un1 = cx.S.u
    hist0 = cx.start_hist(un1, cx.march_rk3(un1, ns, dt / ns))
    out = {"M": M, "dt": dt, "h_rk3": h, "t_f_ms": cx.t_f, "slope": "FD (c = 1e-7), production"}
    ub, fb, qb, sb, stb = prod_step(cx, hist0, dt, "S0")
    nrm = stb.norm
    tau = sb["G_final_over_G0"]
    nub = nrm(ub)
    corr = nrm(ub - stb.uP)
    out["B"] = lean(sb, cx.t_f)
    out["tau_stop"] = tau
    runs = {}

    def cmp_(name, u, s):
        dd = nrm(u - ub)
        runs[name] = dict(lean(s, cx.t_f), inv=dd / nub, inv_over_corr=dd / corr, inv_pass=bool(dd / nub <= 10 * tau),
                          inv_corr_pass=bool(dd / corr <= 10 * tau))

    store = {}
    u, f, q, s, _, st = var_step(cx, "V1", hist0, dt, init_mem("V1", hist0), hook_maker=additivity_hook_maker(store))
    cmp_("V1", u, s)
    out["item1_relation_and_additivity"] = store
    u, f, q, s, _, st = var_step(cx, "V12", hist0, dt, init_mem("V12", hist0), track=True)
    cmp_("V12", u, s)
    ident = [{k: o.get(k) for k in ("k", "rhs", "identity_mismatch_rel", "identity_roundoff_floor_rel",
                                     "remainder_N_rel", "remainder_Ndot_rel", "lin_residual_rel", "chord_defect")}
             for o in s["outer"]]
    out["item2_identity_per_pass"] = ident
    unl2 = f_(_n2(un1))
    qn1 = WK.fd_prod(cx.ops._f, un1, hist0["fn1"], hist0["fn1"], unl2)          # J f(u_{n-1}) (diagnostic, 1 f)
    mem5 = {"q": [np.asarray(qn1), np.asarray(hist0["Jfn"])]}
    for name in ("V125", "V1235"):
        u, f, q, s, _, st = var_step(cx, name, hist0, dt, dict(mem5))
        cmp_(name, u, s)
    out["item5_G0_extrap_rel_err"] = runs["V125"]["diag"].get("item5_G0_extrap_rel_err")
    for name in ("V13", "V123", "V12-4a-5", "V12-4a-10", "V12-4a-20", "V12-4b", "Vall-4a-10", "Vall-4b", "P1"):
        u, f, q, s, _, st = var_step(cx, name, hist0, dt, init_mem(name, hist0))
        cmp_(name, u, s)
    zl = zl_extreme(cx, hist0["un"], dt)
    out["zL"] = zl
    zn = ZN_PER_H.get(sg, {})
    out["rho_lag_pred"] = {k: rho_lag_pred(v * M, zl["zL_extreme"][0]) for k, v in zn.items()}
    out["contraction_measured"] = {n: [o.get("contraction_true") for o in runs[n]["outer"]] for n in ("V1", "V13", "V123", "V12")}
    out["contraction_measured"]["B"] = [o.get("contraction_true") for o in out["B"]["outer"]]
    out["runs"] = runs
    p1 = ident[0] if ident else {}
    idm = p1.get("identity_mismatch_rel")
    idf = p1.get("identity_roundoff_floor_rel")
    rel_max = store.get("relation_max")
    checks = {"item1_relation_le_1e-12": bool(rel_max is not None and rel_max <= 1e-12),
              "item1_V1_answer_le_10tau": bool(runs["V1"]["inv_pass"]),
              "item2_identity_pass1_le_1e-10": bool(idm is not None and idm <= 1e-10),
              "item2_identity_pass1_le_roundoff_floor": bool(idm is not None and idf is not None and idm <= idf),
              "B_V1_V12_ok": all(x == "ok" for x in (sb["status"], runs["V1"]["status"], runs["V12"]["status"]))}
    ok = (checks["item1_relation_le_1e-12"] and checks["item1_V1_answer_le_10tau"] and checks["B_V1_V12_ok"]
          and (checks["item2_identity_pass1_le_1e-10"] or checks["item2_identity_pass1_le_roundoff_floor"]))
    out["checks"] = checks
    out["gate_rule"] = ("pass = item-1 relation <= 1e-12 AND V1 answer within 10 tau_stop AND B, V1, V12 converged AND "
                        "item-2 identity at pass 1 <= 1e-10 (or <= its own round-off floor, declared deviation)")
    out["status"] = "pass" if ok else "fail"
    return out


# ------------------------------------------------------------------------------------------------ cells
def run_cell(cx, eid, M, nsteps, vnames, sg, steps_dir=None, warm=True):
    h = cx.S.h_rk3
    dt = M * h
    ns = WK.nsub_of(M)
    hs = dt / ns
    un1 = cx.S.u
    t0 = time.perf_counter()
    hist0 = cx.start_hist(un1, cx.march_rk3(un1, ns, hs))
    others = [v for v in vnames if v != "B"]
    warm_s = {}
    if warm:
        for v in vnames:                                         # untimed warm-up (compilation), discarded
            t1 = time.perf_counter()
            r_ = var_step(cx, v, hist0, dt, init_mem(v, hist0))
            del r_
            gc.collect()
            warm_s[v] = time.perf_counter() - t1
    mems = {v: init_mem(v, hist0) for v in others}
    hist = dict(hist0)
    uref = hist0["un"]
    zl = zl_extreme(cx, hist0["un"], dt)
    steps, status = [], "ok"
    for k in range(1, nsteps + 1):
        ub, fb, qb, sb, stb = prod_step(cx, hist, dt, "S0")
        uref_new = cx.march_rk3(uref, ns, hs)
        nrm = stb.norm
        fin = bool(S6._isfin(ub)) and sb["status"] != "nonfinite"
        tau = sb["G_final_over_G0"]
        nub = nrm(ub) if fin else None
        corr = nrm(ub - stb.uP) if fin else None
        errb = nrm(ub - uref_new) if fin else None
        rec = {"step": k, "tau_stop": tau, "err_B": errb, "B": lean(sb, cx.t_f), "runs": {}}
        rec["B"]["err"] = errb
        for v in others:
            if not fin:
                break
            store = {}
            hm = additivity_hook_maker(store) if (v == "V1" and k == 1) else None
            try:
                u, f, q, s, mo, st = var_step(cx, v, hist, dt, mems[v], hook_maker=hm)
            except Exception as ex:
                tb = traceback.format_exc()
                print(tb, flush=True)
                rec["runs"][v] = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:500], "tb": tb[-2000:]}
                mems[v] = {}
                gc.collect()
                continue
            mems[v] = mo
            ok_u = bool(S6._isfin(u))
            dd = nrm(u - ub) if ok_u else None
            err = nrm(u - uref_new) if ok_u else None
            r_ = lean(s, cx.t_f)
            r_.update(inv=(dd / nub) if dd is not None else None,
                      inv_over_corr=(dd / corr) if (dd is not None and corr) else None,
                      inv_pass=bool(dd is not None and tau is not None and dd / nub <= 10 * tau),
                      inv_corr_pass=bool(dd is not None and tau is not None and corr and dd / corr <= 10 * tau),
                      err=err, err_diff=(abs(err - errb) if err is not None else None),
                      err_ratio=(err / errb if (err is not None and errb) else None),
                      err_pass=bool(err is not None and tau is not None and abs(err - errb) <= 10 * tau * nub))
            if store:
                r_["additivity_check"] = store
            rec["runs"][v] = r_
            del u, f, q
            gc.collect()
        write_step(eid, k, rec, steps_dir)
        steps.append(rec)
        log("%s step %d B err=%s tau=%s  inv-fail: %s" % (eid, k, errb, tau, [v for v in others if v in rec["runs"]
                                                                              and not rec["runs"][v].get("inv_pass")]))
        if not fin:
            status = "nonfinite_baseline"
            break
        hist = {"un2": hist["un1"], "fn2": hist["fn1"], "un1": hist["un"], "fn1": hist["fn"], "un": ub, "fn": fb}
        uref = uref_new
        gc.collect()
    zn = ZN_PER_H.get(sg, {})
    return {"status": status, "cell": sg, "M": M, "dt": dt, "h_rk3": h, "nsub_ref": ns, "nsteps": nsteps,
            "variants": vnames, "steps": steps, "warmup_s": warm_s, "t_f_ms": cx.t_f, "unit": cx.unit,
            "zL": zl, "rho_lag_pred": {kk: rho_lag_pred(vv * M, zl["zL_extreme"][0]) for kk, vv in zn.items()},
            "rk3_cost_tf_per_step": 3.0 * M, "wall_s": time.perf_counter() - t0, "slope": "FD (c = 1e-7), production",
            "peak_mem_GB": (E.peak_bytes() or 0) / 1e9}


def pick_best(eid):
    """Best combination for the 50-step cell: among the reuse variants (not B, not P1) that passed the answer check at
    every step with status ok, the lowest mean counted cost (n_f + 0.055 n_L + 0.012 n_Lk)."""
    try:
        row = json.load(open(epath(eid)))["row"]
    except Exception:
        return None, "dependency entry missing"
    best, why = None, {}
    for v in row["variants"]:
        if v in ("B", "P1"):
            continue
        rs = [s["runs"].get(v) for s in row["steps"]]
        if not rs or any(r is None or r.get("status") != "ok" or not r.get("inv_pass") for r in rs):
            why[v] = "excluded (answer check or status)"
            continue
        c = float(np.mean([r["cost_tf_counted"] for r in rs]))
        why[v] = c
        if best is None or c < why[best]:
            best = v
    return best, why


# ------------------------------------------------------------------------------------------------ groups
def guarded(fn, *a):
    t0 = time.perf_counter()
    try:
        row = fn(*a)
    except Exception as ex:
        tb = traceback.format_exc()
        print(tb, flush=True)
        row = {"status": "OOM" if E.classify(ex) == "OOM" else "error:%s" % type(ex).__name__,
               "error": E.short_error(ex), "traceback": tb[-3000:]}
        gc.collect()
    row.setdefault("entry_wall_s", time.perf_counter() - t0)
    return row


def run_group(eid):
    if done(eid):
        return
    _jax_imports()
    log("start %s" % eid)
    if eid == GATE_ID:
        cx = WK.Ctx("Q1a", 128)
        row = guarded(run_gate, cx, 20.0, "Q1a_128")
    else:
        cell = [c for c in CELLS if c[0] == eid][0]
        _, st, gr, M, ns, vn = cell
        if vn is None:
            best, why = pick_best(CELLS[0][0])
            if best is None:
                write(eid, {"status": "not_run:no_passing_variant", "why": why})
                return
            vn = ["B", best]
        cx = WK.Ctx(st, gr)
        row = guarded(run_cell, cx, eid, M, ns, vn, "%s_%d" % (st, gr))
        if cell[5] is None:
            row["best_choice"] = {"variant": vn[1], "mean_cost_on_10_step_cell": why}
    write(eid, row)


def provenance():
    out = {}
    for d, fs in ((HERE, sorted(os.listdir(HERE))), (E8_CODE, sorted(os.listdir(E8_CODE)))):
        for f in fs:
            if f.endswith((".py", ".json", ".slurm", ".sh")) and not f.startswith("."):
                out[os.path.relpath(os.path.join(d, f), os.path.dirname(E10))] = hashlib.sha256(
                    open(os.path.join(d, f), "rb").read()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--remaining", action="store_true")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--gate-status", action="store_true")
    a = ap.parse_args()
    if a.remaining:
        print(remaining())
        return
    if a.groups:
        print(" ".join(e.replace("|", "__") for e in plan()))
        return
    if a.gate_status:
        print(gate_status())
        return
    run_group(a.group.replace("__", "|"))


if __name__ == "__main__":
    main()
