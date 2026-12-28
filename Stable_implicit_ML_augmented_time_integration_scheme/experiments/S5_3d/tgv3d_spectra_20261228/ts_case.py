"""ts_case.py -- ONE case of the 3-D spectral diagnostic (Part I theory checks spec, 28 Dec 2026, Part B), one process
(the production stack allows one case per process: nnj.case_of).  New file; nothing existing is edited or written.

What is computed (spec B2), at each state, matrix-free:
  #1 rho(L)            power iteration on L                       (ts_spec.power_ritz2)
  #2 rho(J - L)        power iteration on J v - L v               (ts_spec.power_ritz2)
  #3 max Im / max Re of the spectrum of J - L: Arnoldi, 60 vectors (ts_spec.arnoldi)
  #4 v* L v / v* v at the dominant Ritz vector of #2              (ts_spec.rayleigh; plain AND scheme-weighted)
  #5 the same quotient at the five most oscillatory Ritz vectors of #3 (one per conjugate pair)
  #6 max(|u| + c) / dx = nnj.acfl(case, u, 1) (production smax = max(c + |v|), / min dx) and the RK3 stability step
     h_RK3 of the case's SETUP RECORD (= 0.9 x 2.51 / |lambda_max(J)|, 40 power iterations at the spun-up stock start;
     the field 'h_rk3' of <LTJ_CASE_ROOT>/<case>/setup.json, the same number as the reference record's 'h_rk3').
Operators (no re-implementation): f = case.prob.f (rhs/jaxfluids_heat.Prob3D.f = ops._f), J v = jax.jvp of THAT f,
L v = case.prob.Lmake(u).apply(v) (rhs/jaxfluids_heat.L3D.apply = ops._jG(u, v), the exact heat Jacobian at u), on the
case object built by the HERM runs' own wiring, in the runs' order:
  sweep cases (cs16, item 7): hl_driver.code_paths(); cs_wire.wire(); nof.WINDOW = W; g10p.wire(); hfa.wire_case
                              (= sfc.wire_case_x: smooth flux with the record's d + ltj's smooth positivity, warmed
                              start, f / J f fingerprint against the reference record)          [hl_job10.run_cs path]
  TGC_64 (campaign7):         hl_driver.code_paths(); hl_driver.wire_case('TGC_64'); then the same       [hl_driver.run]
Env per case = hl_job8.case_env8 / hl_gpu.slurm: LTJ_CASE_ROOT, G10P_SRC_OUT, G10P_SRC_WORK of the case's run root,
G10P_PRICE_ROOT unset, IL_REC_OFF=1.  The scheme is NOT built and nothing is stepped (spec: no time stepping).
States: 'start' = the stored start state of the comparison window (the reference record's c 0 file = case.u0, sha
checked both ways); 'end' = the end-of-window state of the finest finished HERM run IF STORED.  It is not stored for any
case (every HERM-locked run ran --no-save: summary saved_states null, no state file in the run folder; checked here
again).  In its place, declared and labelled 'end_ref_T', the stored REFERENCE state at the window end (the reference
record's file at c = W, RK3 at h_RK3/4 on the same f), whose distance to the HERM end state is the run's own recorded
rel l2 error at T (column herm_err_T_rel_l2, 6e-11 .. 2e-10).  Nothing is regenerated.
Gates (refused = exit 2, nothing computed): the reference record sha = the HERM run's; fingerprint label PASS; smooth
positivity installed (sigma 0.5); h_RK3 of case = setup record = reference record; start / end files: sha256 = the
record's, array = the case's state; the HERM run complete, status ok, same reference record and t0.
    <jax py> -B ts_case.py run --case C --out OUT [--maxit-L n] [--maxit-R n] [--m n] [--tol x] [--fd-only]
Writes OUT/cases/<C>.json (atomic, once; refuses if it exists).  Exit 0 ok; 1 error; 2 refused."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
SI = os.path.dirname(os.path.dirname(S5))
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
for _d in (os.path.join(S5, "hermlocked"), HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import ts_spec as TS  # noqa: E402  (numpy only)

SCR = "/orcd/scratch/orcd/010/sanaamz"
CS16 = "/inloop1/cs16/run_1"                     # relative to SCR (the conduction sweep's run_1: cases, ref_out, ref_work)
HL1 = "/hermlocked3d/run_1"                      # campaign7's run root (TGC_64 setup record + reference)
CAMP = "halves_fullT_vs_ark3_3d"
TOL = 1e-6
MAXIT_L, MAXIT_R, ARN_M = 10000, 1500, 60
SEEDS = dict(L=7001, R=7002, A=7003, FD=7004, AL=7005)
FD_EPS = (1e-5, 1e-6)                            # central FD step, relative to |u| / |v|
CASES = {
    "TGVk0p1_64": dict(kappa0="0.1", wiring="cs", root=CS16,
                       herm="/hermlocked3d/item7_r2/runs8/herm_lock6/TGVk0p1_64/N1040/plain", N=1040,
                       herm_set="item7_r2 (hl_job8 runs8, tree 5c7c40ee)",
                       ref_sha="20eaae5a5662ffe87e763dca59417125d1c6bbf2b79c92a4a357d17c98bbb565",
                       start_sha="3680fa391a01d407de461a4cc8067245d9066162e1bb584f7f4d24610204f50d",
                       end_sha="8594b5a6bbaaef539fa908ad2d6ee22e04aa70bc947e92c0ca68d2fa82be0dbc", W=2059),
    "TGVk0p2_64": dict(kappa0="0.2", wiring="cs", root=CS16,
                       herm="/hermlocked3d/sweep10/runs10/herm_lock6/TGVk0p2_64/N1470/plain", N=1470,
                       herm_set="sweep10 (hl_job10 runs10, job 29741306, tree a4b5dcf8)",
                       ref_sha="0b2c3d6afbd62dba6e34e76e1818ffe4db826201700894fe5c8f04b11574e526",
                       start_sha="d7a666ff7c11b65f0010d789fea65604b8c9acf52a6d0ea9cf802f6bf04ee5a3",
                       end_sha="7e53d082358d2946c5342fb2acd00cf6a61d4b3140eb1e7dd48b16f038eb65ca", W=4270),
    "TGVk0p252_64": dict(kappa0="0.252", wiring="cs", root=CS16,
                         herm="/hermlocked3d/sweep10/runs10/herm_lock6/TGVk0p252_64/N1470/plain", N=1470,
                         herm_set="sweep10 (hl_job10 runs10, job 29741306, tree a4b5dcf8)",
                         ref_sha="84fe82d677005589ed0e3b5cd1e59dd73bd35bde784ee2234f485356d0a502b0",
                         start_sha="3e2c4fc6e52e5466a64081a16aa0f4dbb23ca953b3905e0bea8cb3830032234c",
                         end_sha="5696e5af87c61c492dc0cb1858c3d1a4dbbb7ff4790e6248f1edfabc9e954a57", W=5479),
    "TGVk0p317_64": dict(kappa0="0.317", wiring="cs", root=CS16,
                         herm="/hermlocked3d/sweep10/runs10/herm_lock6/TGVk0p317_64/N1470/plain", N=1470,
                         herm_set="sweep10 (hl_job10 runs10, job 29741306, tree a4b5dcf8)",
                         ref_sha="58aebc99599d400ce7c5d753172f602f211894960d7b953361f3d77663ac05a9",
                         start_sha="c89603bace41dd565e4769f086e3e6439ec448abc8de3dbc85a8a68de1cae0ff",
                         end_sha="0660d6e583b0ab69739a2081ef919d8be7ab486cff4b3f4764a2c06928175504", W=7010),
    "TGVk0p4_64": dict(kappa0="0.4", wiring="cs", root=CS16,
                       herm="/hermlocked3d/sweep10/runs10/herm_lock6/TGVk0p4_64/N1470/plain", N=1470,
                       herm_set="sweep10 (hl_job10 runs10, job 29741306, tree a4b5dcf8)",
                       ref_sha="88fdd3d72d1bda900884e3f748e6e663fd0d9de08e38da0bc8be641f0294ff75",
                       start_sha="c9fef9d6380d7756d0f68554d5c66defe365faa719f905ec93d4de0e93cdf3b5",
                       end_sha="5d30ed14c209774bf35e5d55eb4066a593ea4c282834546973982ff20a4aaa72", W=8974),
    "TGVk0p8_64": dict(kappa0="0.8", wiring="cs", root=CS16,
                       herm="/hermlocked3d/sweep10/runs10/herm_lock6/TGVk0p8_64/N1470/plain", N=1470,
                       herm_set="sweep10 (hl_job10 runs10, job 29741306, tree a4b5dcf8)",
                       ref_sha="5f9f35bc032bb09dacd9ae590ff12d3c2b29a8ec9321e81337d84d65ad4dbd5e",
                       start_sha="9673cf1394e36adf5862d7a7b88630e884648c53f0d851654c90549711ea13ca",
                       end_sha="694cc32b0cba4cc976b0c080f9aed62af42bfef95c3e3a95aceb569dd9f8f79a", W=18472),
    "TGC_64": dict(kappa0="1.242", wiring="hl", root=HL1,
                   herm="/hermlocked3d/run_1/campaign7/herm_lock6/TGC_64/N1821/plain", N=1821,
                   herm_set="campaign7 (hl_job7, job 29720246, tree ec5ea213)",
                   ref_sha="4e12d5ed18502eff224649d24dd5322cb7a1bf257a90f6c9736c67e1511a6b76",
                   start_sha="10860915487d3a16aff24d28159953fe6c4f5ac38561ebd3f6b7657028158681",
                   end_sha="d3a1d2fa78d7eb06fc479b5fe9a5593e962d8ecaaaf45fcec9a95d978ec93e70", W=29130),
}
ORDER = ("TGVk0p1_64", "TGVk0p2_64", "TGVk0p252_64", "TGVk0p317_64", "TGVk0p4_64", "TGVk0p8_64", "TGC_64")


class Refused(Exception):
    pass


def say(m):
    print("[ts_case %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def scr():
    """the scratch prefix: production SCR; a laptop / WSL fixture sets TS_SCR (records rewritten there)"""
    return os.environ.get("TS_SCR") or SCR


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson_once(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        raise Refused("%s exists: nothing is overwritten" % p)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(obj, fh, indent=1, default=_jdefault)
    os.replace(t, p)


def _jdefault(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def case_env(c):
    """hl_job8.case_env8 (sweep / item-7 cases) and hl_gpu.slurm (TGC_64): the case's run root, pricing off"""
    root = scr() + CASES[c]["root"]
    os.environ.update(LTJ_CASE_ROOT=os.path.join(root, "cases"), G10P_SRC_OUT=os.path.join(root, "ref_out"),
                      G10P_SRC_WORK=os.path.join(root, "ref_work"), IL_REC_OFF="1")
    for k in ("G10P_PRICE_ROOT", "NOF_G10_ROWS", "FOC_LASTFIELD", "LTJ_DUMP", "LTJ_MON", "LTJ_JOB"):
        os.environ.pop(k, None)
    return root


def herm_record(c):
    """the finest finished HERM run of the case: complete, status ok, reference record and t0; its end state stored?"""
    d = scr() + CASES[c]["herm"]
    s = json.load(open(os.path.join(d, "summary.json")))
    files = sorted(os.listdir(d))
    npy = [f for f in files if f.endswith((".npy", ".npz"))]
    for sub in files:
        p = os.path.join(d, sub)
        if os.path.isdir(p):
            npy += [sub + "/" + f for f in sorted(os.listdir(p)) if f.endswith((".npy", ".npz"))]
    ref = s.get("reference") or {}
    out = dict(folder=d, N=s.get("N"), completed=s.get("completed"), status=s.get("status"),
               saved_states=s.get("saved_states"), state_files=npy, t0=s.get("t0"), window=s.get("window"),
               reference_record=ref.get("record"), reference_record_sha256=ref.get("record_sha256"),
               err_T_rel_l2=s.get("err_T_rel_l2"), err_T_scheme_norm=s.get("err_T_scheme_norm"),
               tree_commit=(s.get("provenance") or {}).get("tree_commit"), herm_set=CASES[c]["herm_set"],
               summary_sha256=sha_file(os.path.join(d, "summary.json")))
    out["end_state_stored"] = bool(npy) or bool(s.get("saved_states"))
    if not (out["completed"] is True and out["status"] == "ok"):
        raise Refused("%s: the HERM run %s is not complete/ok (%r, %r)" % (c, d, out["completed"], out["status"]))
    if int(out["N"]) != int(CASES[c]["N"]) or out["reference_record_sha256"] != CASES[c]["ref_sha"]:
        raise Refused("%s: the HERM run's N / reference record (%r, %r) are not the planned ones" % (
            c, out["N"], out["reference_record_sha256"]))
    return out


# ------------------------------------------------------------------------------------------------ the production case
def build_case(c):
    """the case object of the HERM runs (module docstring), plus the gate values; one case per process"""
    root = case_env(c)
    import hl_driver as D                                     # pure python at import
    D.code_paths()
    if CASES[c]["wiring"] == "cs":
        import cs_wire
        cs_wire.wire()
        W, rec = cs_wire.window_of(c)
        wiring = "hl_job10.run_cs: hl_driver.code_paths, cs_wire.wire, nof.WINDOW, g10p.wire, hfa.wire_case (sfc)"
    else:
        W, rec = D.wire_case(c)
        wiring = "hl_driver.run: code_paths, wire_case (ltj job 'hl'), nof.WINDOW, g10p.wire, hfa.wire_case (sfc)"
    import nof
    nof.WINDOW = W
    import g10p as G1
    _L, H = G1.wire(toy=False)
    ns = argparse.Namespace(out=os.environ["G10P_SRC_OUT"], work=os.environ["G10P_SRC_WORK"], window=W)
    case, rf, rrec, rel = H.wire_case(ns, c)
    import numpy as np
    import jax
    import jax.numpy as jnp
    import spos as SP
    g = dict(wiring=wiring, root=root, window=W, setup_record=os.path.join(os.environ["LTJ_CASE_ROOT"], c, "setup.json"))
    if int(W) != int(CASES[c]["W"]):
        raise Refused("%s: window %s != planned %s" % (c, W, CASES[c]["W"]))
    g["reference_record_sha256"] = rrec.get("_record_sha256")
    if g["reference_record_sha256"] != CASES[c]["ref_sha"]:
        raise Refused("%s: reference record sha %s != the HERM run's %s" % (c, g["reference_record_sha256"],
                                                                        CASES[c]["ref_sha"]))
    sf = getattr(case, "sfc", None) or {}
    g["fingerprint_label"], g["fingerprint_rel_diff"] = sf.get("fingerprint_label"), sf.get("fingerprint_rel_diff")
    g["smooth_flux_d"] = sf.get("d_repr")
    if g["fingerprint_label"] != "PASS":
        raise Refused("%s: f / J f fingerprint against the record is %r (diff %r)" % (c, g["fingerprint_label"],
                                                                                   g["fingerprint_rel_diff"]))
    g["spos_sigma"] = SP.installed_sigma(case)
    if g["spos_sigma"] != 0.5:
        raise Refused("%s: smooth positivity not installed (sigma %r)" % (c, g["spos_sigma"]))
    h = float(case.h)
    g["h_rk3_case"], g["h_rk3_setup_record"], g["h_rk3_reference_record"] = h, float(rec["h_rk3"]), float(rrec["h_rk3"])
    if not (h == g["h_rk3_setup_record"] == g["h_rk3_reference_record"]):
        raise Refused("%s: h_RK3 case %r / setup %r / reference %r differ" % (c, h, rec["h_rk3"], rrec["h_rk3"]))
    sp = rrec["files_read_sha256"]["0"]["path"]
    ep = rrec["files_written_sha256"][str(int(W))]["path"]
    g["start_path"], g["end_path"] = sp, ep
    g["start_sha256"], g["end_sha256"] = sha_file(sp), sha_file(ep)
    if g["start_sha256"] != CASES[c]["start_sha"] or g["end_sha256"] != CASES[c]["end_sha"]:
        raise Refused("%s: start / end file sha (%s, %s) != the record's" % (c, g["start_sha256"], g["end_sha256"]))
    u0 = jnp.asarray(case.u0)
    if not np.array_equal(np.asarray(u0), np.load(sp)):
        raise Refused("%s: case.u0 is not the stored start state %s" % (c, sp))
    uT = jnp.asarray(rf.state(int(W)))
    if not np.array_equal(np.asarray(uT), np.load(ep)):
        raise Refused("%s: the reference loader's state at c %d is not %s" % (c, W, ep))
    g["t0"], g["T"] = float(case.t0), float(rrec["T"])
    if repr(float(case.t0)) != repr(float(rrec["t0"])):
        raise Refused("%s: case t0 %r != reference record t0 %r" % (c, case.t0, rrec["t0"]))
    g["kappa0_setup_record"] = rec.get("kappa0")
    g["L_mode_note"] = "rhem3 DEFAULTS L_mode 'heat' (g10p does not change it): setL -> RHEM2.setL -> prob.Lmake(u)"
    return case, u0, uT, g, (np, jax, jnp)


# ------------------------------------------------------------------------------------------------ one state
def rates(case, u):
    """(smax(u) / min dx, max kappa(u) sum_d 4 / dx_d^2, source): nnj.acfl / nnj.xnum at dt = 1 when the production
    nnj is loaded (the job: the wiring imports it); otherwise (the laptop test, where jax is imported before nnj and
    nnj refuses) the same two expressions, line for line"""
    NJ = sys.modules.get("nnj")
    if NJ is not None:
        return float(NJ.acfl(case, u, 1.0)), float(NJ.xnum(case, u, 1.0)), "nnj.acfl(case, u, 1), nnj.xnum(case, u, 1)"
    import jax.numpy as jnp
    from ml3d.fields3d import Fields
    from ml3d.features3d import sigma_sum
    if not hasattr(case, "_fields"):
        case._fields = Fields.from_context(case.cx, case.prob.w)
    a = float(case.smax(u)) / min(case.dx)
    h = float(jnp.max(case._fields.kappa(u))) * sigma_sum(case.dx)
    return a, h, "replica of nnj.acfl / nnj.xnum (nnj not loaded)"


def spectra(case, u, t, a, mods, tag):
    np, jax, jnp = mods
    prob = case.prob
    t1 = time.perf_counter()
    fcall = [0]

    def f(x):
        fcall[0] += 1
        return prob.f(x, t)
    jv_raw = jax.jit(lambda x, v: jax.jvp(lambda y: prob.f(y, t), (x,), (v,))[1])   # jax.jvp of the code's own f
    Lobj = prob.Lmake(u)                                       # rhem2.RHEM2.setL's call (L at this state)
    dot_j = jax.jit(lambda x, y: jnp.sum(x * y))
    dot = lambda x, y: float(dot_j(x, y))                      # noqa: E731  plain Euclidean inner product
    dotw = prob.dot                                            # the scheme's weighted inner product (record beside)
    Lop = TS.Counted(lambda v: Lobj.apply(v), "L")
    Jop = TS.Counted(lambda v: jv_raw(u, v), "Jv")
    Rop = TS.Counted(lambda v: Jop(v) - Lop(v), "J-L")
    shape = tuple(u.shape)

    def rvec(seed):
        return jnp.asarray(np.random.default_rng(seed).standard_normal(shape))
    out = dict(state=tag, t=float(t), shape=list(shape))
    # ---- f / J v checks: jax.jvp of f vs central FD, vs the code's own tangent (prob.jvp = ops._jC)
    v = rvec(SEEDS["FD"])
    jvv = Jop(v)
    njv = math.sqrt(dot(jvv, jvv))
    fd = []
    for e in FD_EPS:
        eps = e * math.sqrt(dot(u, u)) / math.sqrt(dot(v, v))
        d = (f(u + eps * v) - f(u - eps * v)) * (1.0 / (2.0 * eps))
        fd.append(dict(eps_rel=e, eps=eps, rel_diff=math.sqrt(dot(d - jvv, d - jvv)) / njv))
    cj = prob.jvp(u, v)
    out["jvp_check"] = dict(fd=fd, fd_rel_diff_min=min(x["rel_diff"] for x in fd),
                            vs_code_tangent_rel_diff=math.sqrt(dot(cj - jvv, cj - jvv)) / njv,
                            rule="J v = jax.jvp(case.prob.f) vs central FD (two steps) and vs case.prob.jvp (ops._jC)")
    fu = f(u)
    out["f_norm"], out["f_norm_scheme"] = math.sqrt(dot(fu, fu)), prob.norm(fu)
    out["u_norm"] = math.sqrt(dot(u, u))
    if a.fd_only:
        out["counts"] = dict(f=fcall[0], Jv=Jop.n, L=Lop.n)
        return out
    # ---- #1 rho(L)
    pL = TS.power_ritz2(Lop, rvec(SEEDS["L"]), dot, a.maxit_L, a.tol)
    aL = TS.arnoldi(Lop, rvec(SEEDS["AL"]), a.m, dot)          # cross-check of #1 (record): Arnoldi on L, same m
    smL = TS.summarize_arnoldi(aL)
    del aL["V"]
    # ---- #2 rho(J - L) and #4 (L's quotient at its dominant Ritz vector)
    pR = TS.power_ritz2(Rop, rvec(SEEDS["R"]), dot, a.maxit_R, a.tol)
    q4 = TS.rayleigh(Lop, pR["y_re"], pR["y_im"], dot)
    q4w = TS.rayleigh(Lop, pR["y_re"], pR["y_im"], dotw)
    # ---- #3 Arnoldi on J - L, #5 the five most oscillatory Ritz vectors
    ar = TS.arnoldi(Rop, rvec(SEEDS["A"]), a.m, dot)
    sm = TS.summarize_arnoldi(ar)
    q5 = []
    for i in TS.pick_oscillatory(ar["ritz"], 5):
        re, im = TS.ritz_vector(ar["V"], ar["S"][:, i])
        q = TS.rayleigh(Lop, re, im, dot)
        qw = TS.rayleigh(Lop, re, im, dotw)
        q5.append(dict(ritz_re=float(ar["ritz"][i].real), ritz_im=float(ar["ritz"][i].imag),
                       relres=float(ar["relres"][i]), res=float(ar["res"][i]),
                       rq_re=q.real, rq_im=q.imag, rq_abs=abs(q), rqw_re=qw.real, rqw_im=qw.imag, rqw_abs=abs(qw)))
    del ar["V"]
    # ---- #6 and the independent rates (production formulas)
    acoustic, heat, rate_src = rates(case, u)
    for p in (pL, pR):
        del p["y_re"], p["y_im"]
    out.update(rho_L=pL, rho_R=pR, rq4=dict(re=q4.real, im=q4.imag, abs=abs(q4)),
               rq4w=dict(re=q4w.real, im=q4w.imag, abs=abs(q4w)), arnoldi=sm, arnoldi_L=smL, rq5=q5,
               smax=float(case.smax(u)), min_dx=float(min(case.dx)), dx=[float(x) for x in case.dx],
               smax_over_dx=acoustic, heat_rate=heat, rates_source=rate_src,
               counts=dict(f=fcall[0], Jv=Jop.n, L=Lop.n, power_L_matvecs=pL["matvecs"], arnoldi_L_matvecs=smL["matvecs"],
                           power_R_matvecs=pR["matvecs"], arnoldi_matvecs=sm["matvecs"]),
               consistency=dict(
                   rhoR_power_over_arnoldi_maxabs=(pR["rho"] / sm["max_abs"]["abs"]) if sm["max_abs"]["abs"] else None,
                   rhoL_power_over_arnoldi_maxabs=(pL["rho"] / smL["max_abs"]["abs"]) if smL["max_abs"]["abs"] else None,
                   rhoL_over_heat_rate=(pL["rho"] / heat) if heat else None,
                   rhoR_over_smax_dx=(pR["rho"] / acoustic) if acoustic else None),
               wall_s=time.perf_counter() - t1)
    return out


def run(a):
    c = a.case
    if c not in CASES:
        raise Refused("case %r is not one of %s" % (c, ORDER))
    p = os.path.join(a.out, "cases", c + ".json")
    if os.path.exists(p):
        raise Refused("%s exists: nothing is overwritten" % p)
    t0 = time.perf_counter()
    hr = herm_record(c)
    case, u0, uT, g, mods = build_case(c)
    if hr["reference_record_sha256"] != g["reference_record_sha256"] or repr(float(hr["t0"])) != repr(g["t0"]):
        raise Refused("%s: the HERM run's reference / t0 (%s, %r) are not the case's (%s, %r)" % (
            c, hr["reference_record_sha256"], hr["t0"], g["reference_record_sha256"], g["t0"]))
    say("%s: case built in %.1f s (fingerprint %s %.2g, h %r, W %d)" % (c, time.perf_counter() - t0,
                                                                       g["fingerprint_label"],
                                                                       g["fingerprint_rel_diff"], g["h_rk3_case"],
                                                                       g["window"]))
    states = []
    for tag, u, t, src in (("start", u0, g["t0"], "the stored start state of the comparison window (reference record "
                                                   "c 0 = case.u0, the warmed smooth-flux start): %s" % g["start_path"]),
                           ("end_ref_T", uT, g["T"], "SUBSTITUTE: the HERM end state is not stored; the stored REFERENCE "
                                                     "state at the window end (c %d, RK3 h_RK3/4, same f): %s" % (
                                                         g["window"], g["end_path"]))):
        s = spectra(case, u, t, a, mods, tag)
        s["state_source"] = src
        s["state_sha256"] = g["start_sha256"] if tag == "start" else g["end_sha256"]
        states.append(s)
        if "rho_L" in s:
            say("%s %s: rho(L) %.6g (%s, %d it, res %.2g)  rho(J-L) %.6g (%s, %d it, res %.2g)  Arnoldi maxIm %.6g "
                "maxRe %.6g  (%.1f s)" % (c, tag, s["rho_L"]["rho"], s["rho_L"]["converged"], s["rho_L"]["iters"],
                                          s["rho_L"]["relres"], s["rho_R"]["rho"], s["rho_R"]["converged"],
                                          s["rho_R"]["iters"], s["rho_R"]["relres"], s["arnoldi"]["max_im"]["im"],
                                          s["arnoldi"]["max_re"]["re"], s["wall_s"]))
    mods_used = {}
    for name, m in list(sys.modules.items()):
        fpath = getattr(m, "__file__", None)
        if fpath and fpath.endswith(".py") and ("experiments" in fpath or "integrators" in fpath):
            try:
                mods_used[name] = dict(file=fpath, sha256=sha_file(fpath))
            except OSError:
                pass
    rec = dict(case=c, kappa0=CASES[c]["kappa0"], herm=hr, gates=g, states=states,
               settings=dict(tol=a.tol, maxit_L=a.maxit_L, maxit_R=a.maxit_R, arnoldi_m=a.m, seeds=SEEDS, fd_eps=FD_EPS,
                             fd_only=bool(a.fd_only)),
               rk3_step=dict(h_rk3=g["h_rk3_setup_record"], source="%s field h_rk3 (= reference record h_rk3; rule "
                                                                   "0.9 x 2.51 / |lambda_max(J)|, 40 power iterations "
                                                                   "at the spun-up stock start)" % g["setup_record"]),
               modules=mods_used, wall_s=time.perf_counter() - t0, job=os.environ.get("SLURM_JOB_ID"),
               node=os.environ.get("SLURMD_NODENAME"), tree=os.environ.get("TS_TREE"),
               utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        rec["device"] = str(mods[1].devices()[0])
    except Exception:                                          # noqa: BLE001
        rec["device"] = None
    wjson_once(p, rec)
    say("%s: written %s (%.1f s)" % (c, p, rec["wall_s"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--case", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--maxit-L", dest="maxit_L", type=int, default=MAXIT_L)
    r.add_argument("--maxit-R", dest="maxit_R", type=int, default=MAXIT_R)
    r.add_argument("--m", type=int, default=ARN_M)
    r.add_argument("--tol", type=float, default=TOL)
    r.add_argument("--fd-only", dest="fd_only", action="store_true")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except Refused as ex:
        say("REFUSED: %s" % ex)
        return 2
    except Exception as ex:                                    # noqa: BLE001
        say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
        return 1


if __name__ == "__main__":
    sys.exit(main())
