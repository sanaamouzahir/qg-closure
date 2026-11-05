"""lowq.py -- the low-q cells under the LOCKED g10 rules (spec experiments/S5_3d/spec/LOWQ_G10_RERUN_spec.md v1, 5 Nov;
decisions ../LOG.md): hot bump (HOT_64), strong heater (H1_64), weak heater (Q1a_64), 64^3 upwind-5, the windows, Delta t
and stored references of job 27564772 (ft3d, fullT_group_meeting_plots_3d).

Thin driver over the g10 full-run machinery (job 27911326, commit a6355ac9): every number path is hfa.py's
(arms = nnj.run_arm inside s5_run.cell with the rhem3 preset 'g10'; ARK3 = s5_run.run_ark3 + hfa.search, cold and warm,
both norms).  hfa.py is NOT changed; this file only widens its window list and wraps three of its functions in-process
(record only, never a number):
  wire_case  + the case scope and the E31 registry check (the reference the runner resolves = the stored folder used)
  watched    + the heat (diffusion) CFL of every observed state (Sanaa 5 Nov): r = dt kappa_max sum_d 1/dx_d^2 with
               kappa = lambda(T) / (rho c_p) = (the code's lambda(T) / (rho c_v)) / gamma, max over the field, the case's
               own conductivity law (ml3d.fields3d.Fields.kappa); the c_v form (the code's energy-equation
               diffusivity) beside it.  dt = the formula step.
  one_run    + the CFL maxima on the row
Adds:
  ref       (no jax) the reference record of a case from the STORED E31 h_RK3/4 files (they already reach T: no
            extension; a missing T file or folder = STOP): files + sha256, grid = every stored c in (0, T], the
            reference's own |h4 - h8| at T in rel l2 when an h8 file is stored there
  identity  ONE cell of job 27564772 (g7, plain Picard, warm start off) rerun in this tree (hfa arm plain_halves; that
            cell never falls back, so halves = ramp) and compared bit for bit with the stored row (GATE)
  rk3       the explicit RK3 comparator (s5_run.run_rk3): its stability limit (exact integer pair: N_lim finite with rel
            l2 <= 0.1 at T, N_lim - 1 not) and, for every g10 arm row, the exact integer search in both norms (hfa.search;
            no interpolation; nmax = 4 window = dt h_RK3/4)
    python -B lowq.py plan                                                                          (no jax)
    python -B lowq.py ref      --out OUT --case C                                                   (no jax)
    <jax py> -B lowq.py arms   <hfa.py arms options>          (hfa.main with the wrappers)
    <jax py> -B lowq.py ark3   <hfa.py ark3 options>
    <jax py> -B lowq.py identity --out OUT --work W --old-row P
    <jax py> -B lowq.py rk3    --out OUT --work W --case C --norm rel_l2|scheme
Exit 0 ok; 1 an item failed; 2 refused; 3 identity mismatch."""
import argparse
import copy
import glob
import math
import os
import shutil
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
for _d in (os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "beat_ark3_night", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
import hfa as H  # noqa: E402  (a3c -> c3d -> s5_run before any jax; no jax here)

C = H.C
CAMP = H.CAMPAIGN
# the cells (job 27564772: cend = window in h_RK3, Nt = step count; dt = window h / N): spec v1 'Cases'
CASES = {"HOT_64": dict(window=6200, rungs=(124, 62, 31, 16, 8, 4), words="hot bump",
                        dt=(1.615e-6, 3.230e-6, 6.461e-6, 1.252e-5, 2.504e-5, 5.007e-5),
                        h_rk3=3.2304790146553213e-08),
         "H1_64": dict(window=3393, rungs=(30, 20, 15, 11, 8), words="strong heater",
                       dt=(1.261e-3, 1.891e-3, 2.522e-3, 3.439e-3, 4.729e-3), h_rk3=1.1148977326439335e-05),
         "Q1a_64": dict(window=1010, rungs=(10, 8), words="weak heater", dt=(9.360e-3, 1.170e-2),
                        h_rk3=9.26772636030474e-05)}
REF_BASE = "/orcd/pool/005/sanaamz/E31/ref"          # E31 REFS (DXA registry): <REF_BASE>/<case>/h4_<c:06d>.npy
ID_CASE, ID_N, ID_ARM = "H1_64", 8, "plain_halves"  # job 27564772 plain_picard/H1_64_M400.json (Nt 8, no fallback)
ID_OLD_ROW = "plain_picard/H1_64_M400.json"
RK3_STAB_ERR = 0.1                                   # the stability record: finite at T with rel l2 <= 0.1
RK3_SUB = "rk3"


class Refused(Exception):
    pass


def say(msg):
    print("[lowq %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fin(x):
    return H.fin(x)


def jroot(out):
    return os.path.join(out, "json", CAMP)


def plan():
    out = []
    for c, d in CASES.items():
        for N, dt in zip(d["rungs"], d["dt"]):
            out.append((c, N, d["window"] * d["h_rk3"] / N, dt, d["window"] / float(N)))
    return out


def check_plan():
    """the step counts give the spec's Delta t (4 significant figures) with job 27564772's h_RK3"""
    bad = []
    for c, N, dt, want, _m in plan():
        if abs(dt - want) > 6e-4 * want:
            bad.append("%s N %d: dt %.6g, spec %.4g" % (c, N, dt, want))
    return bad


# ------------------------------------------------------------------------------------------------ reference (no jax)
def ref(a):
    c = a.case
    if c not in CASES:
        raise Refused("case %s is not in the scope %s" % (c, list(CASES)))
    win = CASES[c]["window"]
    final = H.ref_json(a.out, c)
    if os.path.exists(final) and C.load(final).get("complete"):
        say("ref %s: done" % c)
        return 0
    d = os.path.join(a.ref_base or REF_BASE, c)
    if not os.path.isdir(d):
        raise Refused("%s: the stored reference folder %s is missing (STOP)" % (c, d))
    cs = sorted(int(m.group(1)) for m in (H.H4_RE.match(f) for f in os.listdir(d)) if m)
    if 0 not in cs or win not in cs:
        raise Refused("%s: the stored reference under %s does not hold c 0 and T = c %d (STOP; has %s..%s)" % (
            c, d, win, cs[:1], cs[-1:]))
    grid = [x for x in cs if 0 < x <= win]
    files = {str(x): dict(path=os.path.join(d, "h4_%06d.npy" % x), sha256=H.sha256_file(
        os.path.join(d, "h4_%06d.npy" % x))) for x in [0] + grid}
    own = None
    p8 = os.path.join(d, "h8_%06d.npy" % win)
    if os.path.exists(p8):
        import numpy as np
        a4, a8 = np.load(files[str(win)]["path"]), np.load(p8)
        own = dict(rel_l2=float(np.linalg.norm((a4 - a8).ravel()) / np.linalg.norm(a8.ravel())), scheme_norm=None,
                   h8_file=p8, h8_sha256=H.sha256_file(p8),
                   note="|h4 - h8| / |h8| at T (rel l2, numpy); the scheme norm of the same is on every row (e_ref_T)")
    out = dict(case=c, words=CASES[c]["words"], base_dir=d, c_base=win, window=win, grid=grid,
               h_rk3_job27564772=CASES[c]["h_rk3"], files_read_sha256=files, own_error_at_T=own,
               own_error_at_c_base=own, complete=True,
               rule="the STORED E31 RK3 h_RK3/4 reference (job 27564772's), no extension (it reaches T); grid = every "
                    "stored c in (0, T]; the E31 runner's registry must resolve to this folder (checked at every jax stage)",
               utc=C.utc(), code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"))
    H.wjson(final, out)
    say("ref %s: %s, T = c %d, %d grid points, own |h4-h8| at T %s" % (c, d, win, len(grid),
                                                                        (own or {}).get("rel_l2")))
    return 0


# ------------------------------------------------------------------------------------------------ wrappers (record only)
_ORIG = {}


def patch():
    if _ORIG:
        return
    H.WINDOWS_ALLOWED = tuple(H.WINDOWS_ALLOWED) + tuple(sorted({d["window"] for d in CASES.values()}))
    _ORIG.update(wire_case=H.wire_case, watched=H.watched, one_run=H.one_run)
    H.wire_case, H.watched, H.one_run = wire_case_x, watched_x, one_run_x


def wire_case_x(a, name):
    if name not in CASES:
        raise H.Refused("case %s is not in the low-q scope %s" % (name, list(CASES)))
    if int(a.window or 0) != CASES[name]["window"]:
        raise H.Refused("%s: window %s, the case's is %d" % (name, a.window, CASES[name]["window"]))
    case, rf, rrec, rel = _ORIG["wire_case"](a, name)
    p = case.R31.ref_path(name, CASES[name]["window"])           # the reference the E31 runner itself resolves
    if p is None or os.path.realpath(os.path.dirname(p)) != os.path.realpath(rrec["base_dir"]):
        raise H.Refused("%s: the E31 registry resolves T to %s, not the recorded %s (STOP)" % (name, p, rrec["base_dir"]))
    if abs(float(case.h) - CASES[name]["h_rk3"]) > 1e-15 * CASES[name]["h_rk3"]:
        raise H.Refused("%s: h_RK3 %r differs from job 27564772's %r" % (name, case.h, CASES[name]["h_rk3"]))
    return case, rf, rrec, rel


def heat_cfl(case, u, dt):
    """(r_cp, r_cv, kappa_max_cv): r = dt kappa_max sum_d 1/dx_d^2, kappa_cv = lambda(T)/(rho c_v) (the code's
    ml3d Fields.kappa, the case's own conductivity law), kappa_cp = kappa_cv / gamma (c_p = gamma c_v)"""
    import jax.numpy as jnp
    import nnj as NJ
    fl = NJ.fields_of(case)
    km = float(jnp.max(fl.kappa(u)))
    s = sum(1.0 / float(d) ** 2 for d in case.dx)
    r_cv = float(dt) * km * s
    return r_cv / float(fl.g), r_cv, km


def watched_x(case, base, mon):
    run0 = _ORIG["watched"](case, base, mon)

    def run_(c_, M_, obs=None):
        if obs is None:
            return run0(c_, M_)
        dt = float(case.spec["cend"]) * case.h / round(float(case.spec["cend"]) / float(M_))

        def obs3(t, u):
            try:
                x = heat_cfl(case, u, dt)
            except Exception:                            # noqa: BLE001  a record, never a failure of the run
                x = (None, None, None)
            mon.setdefault("heat", []).append([float(t)] + list(x))
            obs(t, u)
        return run0(c_, M_, obs=obs3)
    return run_


def one_run_x(case, sname, M, N, mon, rel, extra):
    row, kind = _ORIG["one_run"](case, sname, M, N, mon, rel, extra)
    hs = mon.get("heat") or []
    rc = [x[1] for x in hs if fin(x[1])]
    rv = [x[2] for x in hs if fin(x[2])]
    row.update(heat_cfl_series=hs, heat_cfl_max=max(rc) if rc else None, heat_cfl_cv_max=max(rv) if rv else None,
               heat_cfl_rule="r = dt kappa_max (1/dx^2 + 1/dy^2 + 1/dz^2), kappa = lambda(T)/(rho c_p) = the code's "
                             "lambda(T)/(rho c_v) / gamma, max over the field, every observed state, dt = the formula "
                             "step (heat_cfl_cv_max: the same with c_v, the code's energy-equation diffusivity)",
               limiting_cfl="heat")
    return row, kind


# ------------------------------------------------------------------------------------------------ identity
def identity_path(out):
    return os.path.join(jroot(out), "identity", "%s__%s__N%04d.json" % (ID_CASE, ID_ARM, ID_N))


def _dict_rule(o, n, what, diffs):
    """every key of the stored dict equal; a key only in the rerun must be 0 (a counter that did not exist then)"""
    o, n = o or {}, n or {}
    added = []
    for k in sorted(set(o) | set(n)):
        if k in o and o[k] != n.get(k):
            diffs.append("%s[%s]: stored %r, rerun %r" % (what, k, o[k], n.get(k)))
        elif k not in o:
            if n[k] not in (0, 0.0, None, {}, []):
                diffs.append("%s[%s]: new key, rerun %r (must be 0)" % (what, k, n[k]))
            else:
                added.append(k)
    return added


def judge(old, new):
    from integrators.scheme import rhem3 as R3
    diffs, added = [], {}
    for k in ("Nt", "nsteps", "nsubfb", "n_three_step", "halvings", "f_count", "passes_per_step", "stops",
              "lands_on_T", "finite_end"):
        if old.get(k) != new.get(k):
            diffs.append("%s: stored %r, rerun %r" % (k, old.get(k), new.get(k)))
    for k in ("e_est",):                                   # floats: bit-equal (repr)
        if [repr(x) for x in old.get(k) or []] != [repr(x) for x in new.get(k) or []]:
            diffs.append("%s differs" % k)
    added["counters"] = _dict_rule(old.get("counters"), new.get("counters"), "counters", diffs)
    added["ledger"] = _dict_rule(old.get("ledger"), new.get("ledger"), "ledger", diffs)
    lo, ln = old.get("ledger_by_comp") or {}, new.get("ledger_by_comp") or {}
    for c in sorted(set(lo) | set(ln)):
        added["ledger_by_comp." + c] = _dict_rule(lo.get(c), ln.get(c), "ledger_by_comp[%s]" % c, diffs)
    bit = True
    for ko, kn in (("errors", "errors"), ("errors_rel_l2", "errors_rel_l2")):
        eo = {str(k): v for k, v in (old.get(ko) or {}).items()}
        en = {str(k): v for k, v in (new.get(kn) or {}).items()}
        if not eo or set(eo) != set(en) or any(repr(float(eo[k])) != repr(float(en[k])) for k in eo):
            bit = False
            diffs.append("%s: stored %s, rerun %s" % (ko, eo, en))
    for ko, kn in (("err_T_rel_l2", "err_T_rel_l2"), ("err_T", "err_T_scheme_norm")):
        if not (fin(old.get(ko)) and fin(new.get(kn)) and repr(float(old[ko])) == repr(float(new[kn]))):
            bit = False
            diffs.append("%s: stored %r, rerun %s %r" % (ko, old.get(ko), kn, new.get(kn)))
    so, sn = old.get("scheme_options") or {}, new.get("scheme_options") or {}
    allowed = []
    for k in sorted(set(so) | set(sn)):
        if k in so:
            if so[k] != sn.get(k):
                diffs.append("option %s: stored %r, rerun %r" % (k, so[k], sn.get(k)))
            continue
        want = R3.OPTIONS.get(k)
        if sn.get(k) == want:
            continue
        if k == "fallback_schedule" and sn.get(k) == "halves" and old.get("nsubfb") == 0 and new.get("nsubfb") == 0:
            allowed.append("fallback_schedule halves (stored tree: ramp, the option did not exist): no fallback in "
                           "either run, so the schedule never acted")
            continue
        diffs.append("option %s: not in the stored tree, rerun %r != its default %r" % (k, sn.get(k), want))
    verdict = "PASS" if (not diffs and bit) else "FAIL"
    return verdict, dict(diffs=diffs, errors_bit_equal=bit, new_zero_keys=added, allowed_option_differences=allowed)


def identity(a):
    import nnj  # noqa: F401  FIRST: nnj asserts jax is not imported yet
    patch()
    fp = identity_path(a.out)
    if os.path.exists(fp) and C.load(fp).get("verdict") in ("PASS", "FAIL"):
        r = C.load(fp)
        if r.get("code_commit") != H.code_commit():
            raise Refused("identity: stored verdict of commit %s, this tree %s" % (r.get("code_commit"), H.code_commit()))
        say("identity: done (%s)" % r["verdict"])
        return 0 if r["verdict"] == "PASS" else 3
    if not (a.old_row and os.path.isfile(a.old_row)):
        raise Refused("identity: no stored row %s" % a.old_row)
    old = C.load(a.old_row)
    if not (old.get("case") == ID_CASE and old.get("Nt") == ID_N and old.get("job") == "27564772"
            and old.get("nsubfb") == 0 and old.get("warm_start") == "off"):
        raise Refused("identity: %s is not job 27564772's %s Nt %d no-fallback warm-off row" % (a.old_row, ID_CASE, ID_N))
    oid = os.path.join(a.out, "identity_out")
    src, dst = H.ref_json(a.out, ID_CASE), H.ref_json(oid, ID_CASE)
    if not os.path.exists(src):
        raise Refused("identity: no reference record %s (run ref first)" % src)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    win = CASES[ID_CASE]["window"]
    ns = argparse.Namespace(out=oid, work=a.work, case=ID_CASE, arm=ID_ARM, net=None, expect_sha=None, Ns=str(ID_N),
                            window=str(win), grid_every=None, toy_base=None, nmax=None)
    rc = H.arms(ns)
    newp = H.run_path(oid, "%s__T%d" % (ID_ARM, win), ID_CASE, ID_N)
    if not os.path.exists(newp):
        H.wjson(fp, dict(case=ID_CASE, N=ID_N, verdict="ERROR", rc=rc, note="the rerun wrote no row"))
        return 1
    new = C.load(newp)
    verdict, rec = judge(old, new)
    rec.update(case=ID_CASE, N=ID_N, arm=ID_ARM, stored=a.old_row, stored_sha256=H.sha256_file(a.old_row),
               stored_job="27564772", rerun=newp, rerun_sha256=H.sha256_file(newp), verdict=verdict,
               code_commit=H.code_commit(), job=os.environ.get("SLURM_JOB_ID"), utc=C.utc(),
               rule="job 27564772's g7 plain-Picard cell (strong heater, N 8, warm start off, no fallback) rerun with "
                    "this tree: every count / ledger entry equal (keys new since then only at 0), errors BIT-equal (scheme "
                    "norm and rel l2 at T), every option equal (new options at their default; halves listed)")
    H.wjson(fp, rec)
    say("identity %s N %d: %s (errors bit-equal %s; %d difference(s)%s)" % (
        ID_CASE, ID_N, verdict, rec["errors_bit_equal"], len(rec["diffs"]),
        ": " + "; ".join(rec["diffs"][:4]) if rec["diffs"] else ""))
    return 0 if verdict == "PASS" else 3


# ------------------------------------------------------------------------------------------------ RK3
def rk3_path(out, case, N):
    return os.path.join(jroot(out), RK3_SUB, "%s__T%d" % (case, CASES[case]["window"]), "N%05d.json" % int(N))


def rk3_match_path(out, aid, case, N, norm):
    # NOT under match*/: bn_report.match_rows globs match*/ and would read these as ARK3 matches
    return os.path.join(jroot(out), "rk3match" if norm == "rel_l2" else "rk3match_scheme", aid,
                        "%s_N%04d.json" % (case, int(N)))


def rk3_stab_path(out, case):
    return os.path.join(jroot(out), RK3_SUB, "%s__stability.json" % case)


def _rk3_words(m):
    m["verdict"] = str(m.get("verdict", "")).replace("ARK3", "RK3")
    return m


def rk3(a):
    import nnj as NJ                                    # FIRST (no jax before it)
    patch()
    S5R = NJ.S5R
    norm = a.norm or "rel_l2"
    if norm not in ("rel_l2", "scheme"):
        raise Refused("--norm %s is not rel_l2 | scheme" % norm)
    win = CASES[a.case]["window"]
    a.window = str(win)
    case, rf, rrec, rel = H.wire_case(a, a.case)
    H.provenance(a, "rk3__%s__%s__start" % (a.case, norm), case)
    mon = H.new_mon()
    S5R.RUNNERS["rk3_lowq"] = H.watched(case, S5R.RUNNERS["rk3"], mon)
    nmax = 4 * win
    cache = {}

    def run(N):
        N = int(N)
        p = rk3_path(a.out, a.case, N)
        if not os.path.exists(p):
            att, n = H._tries(p)
            if n >= H.MAX_TRIES:
                raise Refused("RK3 N %d: code error, given up after %d attempts" % (N, n))
            M = float(case.spec["cend"]) / N
            extra = dict(case=a.case, arm="rk3", M=M, N=N, campaign=CAMP, code_commit=H.code_commit(),
                         window_h_rk3=win, job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
                         device=C.device(), path="s5_run.run_rk3 inside s5_run.cell, repeats 0",
                         reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                        record_sha256=rrec["_record_sha256"]))
            row, kind = H.one_run(case, "rk3_lowq", M, N, mon, rel, extra)
            row["dt_over_h_rk3"] = H.A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            if kind == "error":
                H._count_error(att, n)
                H.wjson(p.replace(".json", ".error.json"), row)
                raise Refused("RK3 N %d: code error %s" % (N, row.get("error") or row.get("broke_reason")))
            H.wjson(p, row)
            say("%s RK3 N %d (dt/h %.4g): %s, rel l2 %s, scheme %s, heat CFL max %s, wall %s s" % (
                a.case, N, row["dt_over_h_rk3"], "completed" if row.get("completed") else "BROKE (%s)" % str(
                    row.get("broke_reason"))[:80], row.get("err_T_rel_l2"), row.get("err_T_scheme_norm"),
                row.get("heat_cfl_max"), row.get("wall_single_s")))
        if N not in cache:
            cache[N] = C.load(p)
        return cache[N]

    def E_of(ek):
        def E(N):
            r = run(N)
            return (float(r[ek]) if (r.get("completed") and fin(r.get(ek))) else None, bool(r.get("completed")))
        return E
    try:
        sp = rk3_stab_path(a.out, a.case)
        if not os.path.exists(sp):
            m = H.search(E_of("err_T_rel_l2"), RK3_STAB_ERR, win // 2, nmax)
            m = _rk3_words(m)
            Nl = m.get("N_star")
            m.update(case=a.case, window_h_rk3=win, rule="the RK3 stability record: N_lim = the smallest step count "
                     "whose run is finite at T with rel l2 <= %g (measured), N_lim - 1 measured and not (blow-up or "
                     "rel l2 > %g); exact integer pair, started at dt = 2 h_RK3 (stable in job 27564772)" % (
                         RK3_STAB_ERR, RK3_STAB_ERR),
                     dt_lim=(win * case.h / Nl) if Nl else None, dt_lim_over_h_rk3=(win / float(Nl)) if Nl else None,
                     heat_cfl_max_at_lim=run(Nl).get("heat_cfl_max") if Nl else None, utc=C.utc())
            H.wjson(sp, m)
            say("%s RK3 stability: N_lim %s (dt/h %s): %s" % (a.case, Nl, m["dt_lim_over_h_rk3"], m["verdict"]))
        stab = C.load(sp)
        N0 = int(stab.get("N_star") or win // 2)
        ek = "err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm"
        E = E_of(ek)
        rows = []
        for p in sorted(glob.glob(os.path.join(jroot(a.out), "runs", "*", "%s_N*.json" % a.case))):
            if p.endswith((".error.json", ".attempts.json")):
                continue
            r_ = C.load(p)
            if int(r_.get("window_h_rk3") or 0) == win and str(r_.get("arm_id", "")).startswith("g10_"):
                rows.append(r_)
        if not rows:
            raise Refused("%s: no g10 arm rows yet" % a.case)
        for r in sorted(rows, key=lambda r: (r["arm_id"], -int(r["N"]))):
            if not r.get("completed") or not fin(r.get(ek)):
                continue
            mp = rk3_match_path(a.out, r["arm_id"], a.case, r["N"], norm)
            if os.path.exists(mp):
                continue
            m = _rk3_words(H.search(E, float(r[ek]), N0, nmax))
            m.update(norm=norm, comparator="rk3", case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]),
                     e_arm_rel_l2=r.get("err_T_rel_l2"), e_arm_scheme_norm=r.get("err_T_scheme_norm"), window_h_rk3=win,
                     nmax=nmax, stability_N_lim=stab.get("N_star"), utc=C.utc())
            H.wjson(mp, m)
            say("%s %s N %d (%s %.3g): RK3 N* %s (err %s), N*-1 %s (err %s); %s" % (
                a.case, r["arm_id"], r["N"], norm, r[ek], m.get("N_star"), m.get("err_N_star"), m.get("N_star_minus_1"),
                m.get("err_N_star_minus_1"), m["verdict"][:90]))
    except Refused as ex:
        say("RK3 %s: STOPPED: %s" % (a.case, ex))
        return 1
    H.provenance(a, "rk3__%s__%s__end" % (a.case, norm), case)
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("arms", "ark3"):
        patch()
        return H.main(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "ref", "identity", "rk3"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--norm", default=None)
    ap.add_argument("--old-row", default=None)
    ap.add_argument("--ref-base", default=None, help=argparse.SUPPRESS)       # tests only
    a = ap.parse_args(argv)
    a.window = None
    try:
        if a.ref_base and os.environ.get("SLURM_JOB_ID"):
            raise Refused("--ref-base is a laptop-test switch")
        if a.cmd == "plan":
            for c, N, dt, want, m in plan():
                print("%s (%s) N %d dt %.6g (spec %.4g) dt/h_RK3 %.4g window %d" % (
                    c, CASES[c]["words"], N, dt, want, m, CASES[c]["window"]))
            bad = check_plan()
            for b in bad:
                print("PLAN MISMATCH: " + b)
            return 1 if bad else 0
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "ref":
            return ref(a)
        if not a.work:
            raise Refused("--work is required")
        if a.cmd == "identity":
            return identity(a)
        if a.case not in CASES:
            raise Refused("--case %s is not in %s" % (a.case, list(CASES)))
        return rk3(a)
    except (Refused, H.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
