"""foc.py -- fourth-order comparators (RK4, ARK4) against g10 Picard at full T (spec
experiments/S5_3d/spec/FOURTH_ORDER_COMPARATORS_spec.md v2, 5 Nov; decisions ../LOG.md).  Two parts in ONE job (the five
cases run as parallel streams on one L40S, foc_stages.sh):
  lowq   hot bump (HOT_64), strong heater (H1_64), weak heater (Q1a_64) at the windows / dt of job 27564772 (the
         cancelled job 27993364's cells), plain Picard ONLY (g10), comparators RK3, RK4, ARK3 cold + warm, ARK4 cold +
         warm.
  highq  KH (KHr_64, 8 rungs) and TGV (TGVL_64, 7 rungs), window 2000 h_RK3: job 27911326's arm rows (plain Picard,
         NN2 66884ca4, NN2 14ac168d; g10, halves) and its ARK3 cold / warm searches REUSED as they are (Sanaa 5 Nov);
         new here: RK3 (to its stability limit), RK4, ARK4 cold / warm.

Thin driver over the machinery of jobs 27911326 (g10_fullrun: hfa arms / ARK3 / hfa.search, g10 identity) and 27993364
(lowq_g10: the low-q wiring, the stored references, the heat CFL, the g7 identity).  hfa.py, lowq.py, g10.py are NOT
changed: this file wraps three hfa functions in-process, on top of lowq's wrappers (record only, never a number):
  wire_case  low-q cases -> lowq.wire_case_x (scope + registry check); KH / TGV -> hfa's own (window 2000)
  watched    + the state at T of every run (the last field), captured from the runner's return
  one_run    + the last field saved on the pool (float64, np.savez_compressed) with its sha256 in the row
and adds the new runners foc_rk4 (integrators/baseline/rk4.py, s5_run.run_rk3 verbatim apart from the step) and
foc_ark4 / foc_ark4_warm (integrators/baseline/ark4.py, s5_run.run_ark3 verbatim apart from the class).
Commands
    python -B foc.py plan                                                                   (no jax)
    python -B foc.py ref      --out OUT --case C          low-q: lowq.ref (stored E31 references)  (no jax)
    python -B foc.py import   --out OUT --g10-out G --prev-out P     high-q: job 27911326's references, arm rows,
                              ARK3 runs and ARK3 exact searches, reused AS IS (byte copies)                 (no jax)
    <jax py> -B foc.py identity --out OUT --part lowq|highq ...   lowq.identity / g10.identity (GATE)
    <jax py> -B foc.py arms   <hfa arms options>                 (hfa.main with the wrappers; low q only)
    <jax py> -B foc.py ark3   <hfa ark3 options>                 (hfa.main with the wrappers; low q only)
    <jax py> -B foc.py cmp    --out OUT --work W --case C --scheme rk3|rk4|ark4 [--variant cold|warm] --norm N
    <jax py> -B foc.py retime --out OUT --work W --case C --scheme arm|rk3|rk4|ark3|ark4 [--arm A] [--variant V]
Exit 0 ok; 1 an item failed; 2 refused; 3 identity mismatch."""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(CODE)
S5 = os.path.dirname(STUDY)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "halves_fullT_vs_ark3", "code"), os.path.join(S5, "halves_fd_relstop", "code"),
           os.path.join(S5, "beat_ark3_night", "code"), os.path.join(S5, "g10_fullrun", "code"),
           os.path.join(S5, "lowq_g10", "code")):
    if _d not in sys.path:
        sys.path.insert(0, _d)
if SI not in sys.path:
    sys.path.append(SI)
import lowq as Q  # noqa: E402  (imports hfa: a3c -> c3d -> s5_run before any jax; no jax here)
import g10 as G  # noqa: E402

H = Q.H
B = G.B
C = H.C
CAMP = H.CAMPAIGN
LOWQ = {c: dict(d) for c, d in Q.CASES.items()}
HIGHQ = {"KHr_64": dict(window=2000, rungs=(100, 80, 65, 50, 40, 33, 25, 20), words="Kelvin-Helmholtz"),
         "TGVL_64": dict(window=2000, rungs=(80, 65, 50, 40, 33, 25, 20), words="Taylor-Green vortex")}
ALL = dict(LOWQ, **HIGHQ)
PART_OF = dict([(c, "lowq") for c in LOWQ] + [(c, "highq") for c in HIGHQ])
NET_A = "66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab"    # the current net
NET_B = "14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170"    # the retrained net
ARMS = {"lowq": ("g10_plain",), "highq": ("g10_plain", "g10_net__w66884ca4", "g10_net__w14ac168d")}
SCHEMES = {"rk3": dict(kind="explicit", order=3, words="RK3 (explicit SSP, 3 stages)"),
           "rk4": dict(kind="explicit", order=4, words="RK4 (classical explicit, 4 stages)"),
           "ark3": dict(kind="imex", order=3, words="ARK3 = ARS(3,4,3), linearly implicit heat"),
           "ark4": dict(kind="imex", order=4, words="ARK4(3)6L[2]SA (Kennedy-Carpenter), linearly implicit heat")}
STAB_ERR = 0.1                     # the explicit stability record: finite at T with rel l2 <= 0.1 (lowq's rule)
LF_ENV = "FOC_LASTFIELD"           # the pool folder of the last fields (outside OUT; set by the Slurm script)
G10_JOB = "27911326"


class Refused(Exception):
    pass


def say(msg):
    print("[foc %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fin(x):
    return H.fin(x)


def jroot(out):
    return os.path.join(out, "json", CAMP)


def win_of(case):
    return int(ALL[case]["window"])


def aid_of(base, case):
    w = win_of(case)
    return base if w == H.WINDOW else "%s__T%d" % (base, w)


def win_arg(case):
    """hfa's --window convention: None for the campaign window 2000, else the window as a string"""
    w = win_of(case)
    return None if w == H.WINDOW else str(w)


def plan():
    out = []
    for c, N, dt, want, m in Q.plan():
        out.append((c, "lowq", N, dt, m))
    for c, d in HIGHQ.items():
        for N in d["rungs"]:
            out.append((c, "highq", N, None, d["window"] / float(N)))
    return out


# ------------------------------------------------------------------------------------------------ wrappers
_ORIG = {}
_LAST = {}


def patch(lastfield=True):
    """lowq's three wrappers (windows widened, heat CFL), then: the case dispatcher (KH / TGV keep hfa's wire_case) and,
    with lastfield, the last-field capture + save"""
    if _ORIG:
        return
    Q.patch()
    _ORIG.update(wire_case=H.wire_case, watched=H.watched, one_run=H.one_run, provenance=H.provenance)
    H.wire_case = wire_case_x
    H.provenance = provenance_x
    if lastfield:
        H.watched, H.one_run = watched_lf, one_run_lf


def provenance_x(a, what, case=None):
    """hfa.provenance with the ARK3 variant / norm in the name: concurrent tasks of one case (ARK3 cold and warm) would
    otherwise overwrite each other's 'ark3__<case>__start' record"""
    tag = "__".join(str(x) for x in (getattr(a, "ark3_variant", None), getattr(a, "norm", None)) if x)
    return _ORIG["provenance"](a, what + ("__" + tag if tag and tag not in what else ""), case)


def wire_case_x(a, name):
    if name in LOWQ:
        return Q.wire_case_x(a, name)
    if name not in HIGHQ:
        raise H.Refused("case %s is not in the scope %s" % (name, list(ALL)))
    if a.window not in (None, "", str(H.WINDOW)):
        raise H.Refused("%s: window %s, the high-q window is %d" % (name, a.window, H.WINDOW))
    return Q._ORIG["wire_case"](a, name)


def watched_lf(case, base, mon):
    run0 = _ORIG["watched"](case, base, mon)

    def run_(c_, M_, obs=None):
        res = run0(c_, M_, obs=obs)
        if obs is not None:                              # the cold (= only) run of s5_run.cell, repeats 0
            _LAST.clear()
            _LAST.update(u=res[0], t=float(res[1]), case=case.name)
        return res
    return run_


def lf_name(row, extra, case, N):
    keys = dict(case=case.name, arm=extra.get("arm"), arm_id=extra.get("arm_id"), comparator=extra.get("comparator"),
                variant=extra.get("ark3_variant") or extra.get("variant"), N=int(N),
                window=extra.get("window_h_rk3") or int(case.spec["cend"]), net=(extra.get("net") or {}).get("sha256"))
    tag = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:10]
    lab = extra.get("arm_id") or extra.get("comparator") or extra.get("arm") or "run"
    v = keys["variant"]
    return "%s/%s%s/%s__W%d__N%05d__%s.npz" % (PART_OF.get(case.name, "x"), lab, ("__" + v) if v and v != "cold" else "",
                                                case.name, int(keys["window"]), int(N), tag), keys


def save_last_field(case, N, row, extra):
    root = os.environ.get(LF_ENV)
    if not root:
        return dict(saved=False, reason="%s not set (laptop / test)" % LF_ENV)
    u = _LAST.get("u")
    if u is None or _LAST.get("case") != case.name:
        return dict(saved=False, reason="no final state (the run raised before returning)")
    import numpy as np
    rel, keys = lf_name(row, extra, case, N)
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    a = np.asarray(u, dtype=np.float64)
    tmp = p + ".tmp.%d.npz" % os.getpid()
    np.savez_compressed(tmp, u=a, t=np.float64(_LAST["t"]))
    os.replace(tmp, p)
    return dict(saved=True, path=p, sha256=H.sha256_file(p), t=_LAST["t"], shape=list(a.shape), dtype="float64",
                format="np.savez_compressed, keys u (the conserved state at T) and t", finite=bool(np.all(np.isfinite(a))),
                keys=keys)


def one_run_lf(case, sname, M, N, mon, rel, extra):
    _LAST.clear()
    row, kind = _ORIG["one_run"](case, sname, M, N, mon, rel, extra)
    row["wall_condition"] = os.environ.get("FOC_WALL_CONDITION") or "not recorded"
    try:
        row["last_field"] = save_last_field(case, N, row, extra)
    except Exception as ex:                              # noqa: BLE001  recorded; a missing field is a report check
        row["last_field"] = dict(saved=False, reason="save failed: %s: %s" % (type(ex).__name__, str(ex)[:300]))
    _LAST.clear()
    return row, kind


# ------------------------------------------------------------------------------------------------ new runners
def run_rk4(case, M, obs=None):
    """s5_run.run_rk3 statement for statement, with the RK4 step (integrators/baseline/rk4.py)"""
    import jax
    import nnj as NJ
    from integrators.baseline import rk4 as RK
    from integrators.tools import ledger3d as LG
    S5R = NJ.S5R
    prob = case.prob
    n, dt, _ = S5R.rung(case, M, 1)
    if getattr(case, "_rk4_step", None) is None:         # one jitted step per process
        case._rk4_step = RK.make_rk4(prob._f, jit=jax.jit)
    step = case._rk4_step
    led = LG.Ledger()
    t1 = time.perf_counter()
    u = case.u0
    for k in range(1, n + 1):
        u = step(u, dt)
        RK.count_step(led, u.size)
        if obs is not None:
            obs(case.t0 + k * dt, u)
    S5R._block(u)
    wall = time.perf_counter() - t1
    ok = bool(jax.numpy.all(jax.numpy.isfinite(u)))
    return u, case.t0 + n * dt, wall, {"status": "ok" if ok else "nonfinite", "steps": n, "ledger": led.totals_by_key(),
                                       "ledger_by_comp": led.totals_by_comp(), "halvings": 0,
                                       "fused_step": "the step runs as ONE jitted kernel; its cost = the counted "
                                                     "components x prices, the measured wall is the fused wall"}


def run_ark4(case, M, obs=None, warm=False):
    """s5_run.run_ark3 statement for statement, with the ARK4 class (cold, or warm-started stage solves)"""
    import nnj as NJ
    from integrators.baseline import ark4 as A4
    S5R = NJ.S5R
    prob = case.prob
    n, dt, _ = S5R.rung(case, M, 1)
    sch = (A4.warm_class() if warm else A4.ARK4)(prob)
    H._CUR["sch"] = sch                                  # hfa._so_far: the live ledger at an exception

    def on_step(k, t, u):
        prob.take()
        if obs is not None:
            obs(t, u)

    t1 = time.perf_counter()
    res = A4.march(sch, case.u0, case.t0, dt, n, on_step=on_step)
    S5R._block(res["u"])
    wall = time.perf_counter() - t1
    return res["u"], res["t"], wall, {"status": res["status"], "steps": res["steps"], "counters": dict(sch.c),
                                      "ledger": sch.led.totals_by_key(), "halvings": 0}


def ledger_check(scheme, row):
    """the cost ledger per step = the stage count (spec: record it on every run)"""
    lg = row.get("ledger") or {}
    cn = row.get("counters") or {}
    # the steps EXECUTED (charged): ark3.march returns steps = k - 1 when step k broke, but step k was charged
    st = int(cn.get("n_steps") or row.get("steps") or 0) if scheme in ("ark3", "ark4") else int(row.get("steps") or 0)
    if st <= 0:
        return dict(ok=None, note="no completed step")
    if scheme in ("rk3", "rk4"):
        want = {"f": (3 if scheme == "rk3" else 4) * st}
        got = {"f": lg.get("f")}
    elif scheme == "ark4":
        want = {"f": 6 * st, "solve_r": 5 * st, "L_apply": 12 * st, "L_form[3d]": st}
        got = {k: lg.get(k) for k in want}
        got_c = {"f": cn.get("n_f"), "solve_r": cn.get("n_S_real"), "L_apply": cn.get("n_L"), "L_form[3d]": cn.get("n_Lform")}
        if got_c != got:
            return dict(ok=False, want=want, ledger=got, counters=got_c, steps=st)
    else:
        want = {"f": 4 * st, "solve_r": 3 * st, "L_apply": 8 * st, "L_form[3d]": st}
        got = {k: lg.get(k) for k in want}
    return dict(ok=got == want, want=want, got=got, steps=st)


# ------------------------------------------------------------------------------------------------ paths
def sub(scheme, variant):
    return scheme + ("__warm" if variant == "warm" else "")


def cmp_run_path(out, scheme, variant, case, N):
    if scheme == "ark3":                                 # hfa's own folders (the imported cache of job 27911326)
        return H.ark3_path(out, case, N, win_of(case), variant)
    return os.path.join(jroot(out), "cmp", sub(scheme, variant), "%s__T%d" % (case, win_of(case)), "N%05d.json" % int(N))


def cmp_match_path(out, scheme, variant, norm, aid, case, N):
    if scheme == "ark3":
        return H.match_path(out, aid, case, N, norm, variant)
    # NOT under match*/ (bn_report.match_rows globs match*/ and would read them as ARK3)
    return os.path.join(jroot(out), "cmpmatch", "%s__%s" % (sub(scheme, variant), norm), aid, "%s_N%04d.json" % (
        case, int(N)))


def stab_path(out, scheme, case):
    return os.path.join(jroot(out), "cmp", scheme, "%s__T%d__stability.json" % (case, win_of(case)))


def arm_rows(out, case):
    """the g10 arm rows of this part's arms for a case (this job's runs/ only)"""
    rows = []
    want = {aid_of(b, case) for b in ARMS[PART_OF[case]]}
    for p in sorted(glob.glob(os.path.join(jroot(out), "runs", "*", "%s_N*.json" % case))):
        if p.endswith((".error.json", ".attempts.json")) or not B._complete_json(p):
            continue
        r = C.load(p)
        if r.get("arm_id") in want and int(r.get("window_h_rk3") or 0) == win_of(case):
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ import (high q)
def do_import(a):
    """byte-identical copies (never overwritten, manifest) from job 27911326's OUT: the 2 reference records (checked
    equal to job 27818706's), every window-2000 ARK3 run (cold and warm), its arm rows of the 3 high-q arms and their
    ARK3 exact searches (both norms, cold and warm), each into the folder this job reads -- reused AS IS (Sanaa 5 Nov
    final scope: the KH / TGV arms are NOT rerun; no last fields for them)"""
    if not (a.out and a.g10_out and a.prev_out):
        raise Refused("import needs --out --g10-out --prev-out")
    if os.path.realpath(a.out) in (os.path.realpath(a.g10_out), os.path.realpath(a.prev_out)):
        raise Refused("--out must differ from the sources")
    man_p = os.path.join(jroot(a.out), "import", "IMPORT.json")
    man = C.load(man_p) if os.path.exists(man_p) else {"items": []}
    have = {x["rel"]: x for x in man["items"]}
    items = []
    src_j = jroot(a.g10_out)
    for c in HIGHQ:
        s = os.path.join(src_j, "reference", "%s.json" % c)
        sp = os.path.join(jroot(a.prev_out), "reference", "%s.json" % c)
        if not (os.path.isfile(s) and C.load(s).get("complete")):
            raise Refused("no complete reference record %s" % s)
        if not os.path.isfile(sp) or B.sha(s) != B.sha(sp):
            raise Refused("%s differs from job 27818706's %s" % (s, sp))
        items.append(("reference/%s.json" % c, s, "job %s reference record (= job 27818706's bytes)" % G10_JOB))
        for var in ("cold", "warm"):
            d = os.path.dirname(H.ark3_path(a.g10_out, c, 1, H.WINDOW, var))
            ps = sorted(p for p in glob.glob(os.path.join(d, "N*.json")) if os.path.basename(p)[1:-5].isdigit()
                        and B._complete_json(p))
            if len(ps) < 20:
                raise Refused("%s: only %d ARK3 %s runs in %s" % (c, len(ps), var, d))
            ref_sha = B.sha(s)
            for p in ps:
                r_ = C.load(p)
                if int(r_.get("window_h_rk3") or H.WINDOW) != H.WINDOW or (r_.get("ark3_variant") or "cold") != var:
                    raise Refused("%s: window %s / variant %s" % (p, r_.get("window_h_rk3"), r_.get("ark3_variant")))
                rs_ = (r_.get("reference") or {}).get("record_sha256")
                if rs_ is not None and rs_ != ref_sha:
                    raise Refused("%s: reference record sha %s differs" % (p, rs_[:12]))
                items.append((os.path.relpath(p, src_j).replace("\\", "/"), p,
                              "job %s ARK3 run (%s; row job %s)" % (G10_JOB, var, r_.get("job"))))
            say("import %s ARK3 %s: %d runs" % (c, var, len(ps)))
        for b_ in ARMS["highq"]:
            for N in HIGHQ[c]["rungs"]:
                p = H.run_path(a.g10_out, b_, c, N)
                if not B._complete_json(p):
                    raise Refused("job %s arm row missing: %s" % (G10_JOB, p))
                items.append(("runs/%s/%s" % (b_, os.path.basename(p)), p, "job %s arm row (reused as is: Sanaa 5 Nov)" % G10_JOB))
                for norm in ("rel_l2", "scheme"):
                    for var in ("cold", "warm"):
                        mp = H.match_path(a.g10_out, b_, c, N, norm, var)
                        if not B._complete_json(mp):
                            raise Refused("job %s ARK3 match missing: %s" % (G10_JOB, mp))
                        items.append((os.path.relpath(mp, src_j).replace("\\", "/"), mp,
                                      "job %s ARK3 exact search (%s, %s; reused as is)" % (G10_JOB, norm, var)))
    n_new = 0
    for rel, src, what in items:
        new, hs = B._copy(src, os.path.join(jroot(a.out), rel))
        if rel in have and have[rel]["sha256"] != hs:
            raise Refused("import: %s changed at the source since the first import" % rel)
        if rel not in have:
            man["items"].append(dict(rel=rel, source=src, sha256=hs, what=what))
            have[rel] = man["items"][-1]
        n_new += int(new)
    man.update(rule="byte-identical copies, never overwritten", utc=C.utc(), code_commit=H.code_commit(),
               job=os.environ.get("SLURM_JOB_ID"))
    H.wjson(man_p, man)
    say("import: %d items in the manifest (%d new this call)" % (len(man["items"]), n_new))
    return 0


# ------------------------------------------------------------------------------------------------ comparators
def _runner(scheme, variant):
    import nnj as NJ
    S5R = NJ.S5R
    if scheme == "rk3":
        return S5R.RUNNERS["rk3"]
    if scheme == "rk4":
        return run_rk4
    if scheme == "ark4":
        return (lambda c_, M_, obs=None: run_ark4(c_, M_, obs=obs, warm=True)) if variant == "warm" else run_ark4
    raise Refused("no runner for %s" % scheme)


def _ark3_runner(variant):
    """hfa.ark3's ARK3 (its warm class for variant warm, and the capture class), as s5_run.run_ark3 builds it"""
    import nnj as NJ
    from integrators.baseline import ark3 as A3m
    if variant == "warm" and not getattr(A3m.ARK3, "_hfa_warm", False):
        A3m.ARK3 = H.ark3_warm_class(A3m.ARK3)
    if not getattr(A3m.ARK3, "_hfa_capture", False):
        base_cls = A3m.ARK3

        class ARK3Cap(base_cls):
            _hfa_capture = True

            def __init__(self, *a_, **k_):
                super().__init__(*a_, **k_)
                H._CUR["sch"] = self
        A3m.ARK3 = ARK3Cap
    return NJ.S5R.RUNNERS["ark3"]


def _wire(a):
    a.window = win_arg(a.case)
    return H.wire_case(a, a.case)


def _make_E(a, scheme, variant, case, rrec, rel, mon, sname, path_of, extra_more=None):
    cache = {}

    def run(N):
        N = int(N)
        p = path_of(N)
        if not os.path.exists(p):
            att, n = H._tries(p)
            if n >= H.MAX_TRIES:
                raise Refused("%s N %d: code error, given up after %d attempts" % (scheme, N, n))
            M = float(case.spec["cend"]) / N
            extra = dict(case=a.case, arm=scheme, comparator=scheme, variant=variant, M=M, N=N, campaign=CAMP,
                         code_commit=H.code_commit(), window_h_rk3=win_of(a.case), job=os.environ.get("SLURM_JOB_ID"),
                         node=os.environ.get("SLURMD_NODENAME"), device=C.device(), solve_tol=os.environ.get("S5_SOLVE_TOL"),
                         path="foc runner %s inside s5_run.cell, repeats 0" % sname,
                         reference=dict(base_dir=rrec["base_dir"], c_base=rrec["c_base"],
                                        own_error_at_T=rrec.get("own_error_at_T"), record_sha256=rrec["_record_sha256"]))
            if scheme == "ark3":
                extra["ark3_variant"] = variant
            extra.update(extra_more or {})
            row, kind = H.one_run(case, sname, M, N, mon, rel, extra)
            row["dt_over_h_rk3"] = H.A_HU.dt_over_h_fullT(row.get("dt") or M * case.h, case.h, "fullT")
            row["break_step_index"] = (int(row.get("steps") or 0) if not row.get("completed") else None)
            row["ledger_check"] = ledger_check(scheme, row)
            if kind == "error":
                H._count_error(att, n)
                H.wjson(p.replace(".json", ".error.json"), row)
                raise Refused("%s N %d: code error %s" % (scheme, N, row.get("error") or row.get("broke_reason")))
            H.wjson(p, row)
            say("%s %s %s N %d (dt/h %.4g): %s, rel l2 %s, scheme %s, heat CFL %s, acoustic CFL %s, wall %s s" % (
                a.case, scheme, variant, N, row["dt_over_h_rk3"], "completed" if row.get("completed") else
                "BROKE (%s)" % str(row.get("broke_reason"))[:80], row.get("err_T_rel_l2"), row.get("err_T_scheme_norm"),
                row.get("heat_cfl_max"), row.get("acoustic_cfl_max"), row.get("wall_single_s")))
        if N not in cache:
            cache[N] = C.load(p)
        return cache[N]
    return run


def cmp(a):
    import nnj as NJ                                    # FIRST (no jax before it)
    patch()
    S5R = NJ.S5R
    scheme, variant, norm = a.scheme, a.variant or "cold", a.norm or "rel_l2"
    if scheme not in ("rk3", "rk4", "ark4", "ark3"):
        raise Refused("--scheme %s" % scheme)
    if variant not in ("cold", "warm") or (variant == "warm" and SCHEMES[scheme]["kind"] != "imex"):
        raise Refused("--variant %s for %s" % (variant, scheme))
    if norm not in ("rel_l2", "scheme"):
        raise Refused("--norm %s" % norm)
    if scheme == "ark3":
        raise Refused("ARK3 runs through hfa.ark3 (foc.py ark3 ...), unchanged")
    case, rf, rrec, rel = _wire(a)
    H.provenance(a, "cmp__%s__%s__%s__%s__start" % (a.case, scheme, variant, norm), case)
    mon = H.new_mon()
    sname = "foc_%s" % sub(scheme, variant)
    S5R.RUNNERS[sname] = H.watched(case, _runner(scheme, variant), mon)
    win = win_of(a.case)
    nmax = int(a.nmax or 4 * win)                       # dt = h_RK3 / 4 (the reference's own step)
    run = _make_E(a, scheme, variant, case, rrec, rel, mon, sname,
                  lambda N: cmp_run_path(a.out, scheme, variant, a.case, N))

    def E_of(ek):
        def E(N):
            r = run(N)
            return (float(r[ek]) if (r.get("completed") and fin(r.get(ek))) else None, bool(r.get("completed")))
        return E
    try:
        N0_stab = None
        if SCHEMES[scheme]["kind"] == "explicit":
            sp = stab_path(a.out, scheme, a.case)
            if not os.path.exists(sp):
                m = H.search(E_of("err_T_rel_l2"), STAB_ERR, max(3, win // 2), nmax)
                m["verdict"] = str(m.get("verdict", "")).replace("ARK3", scheme.upper())
                Nl = m.get("N_star")
                m.update(case=a.case, scheme=scheme, window_h_rk3=win, nmax=nmax,
                         rule="the %s stability record: N_lim = the smallest step count whose run is finite at T with "
                              "rel l2 <= %g (measured), N_lim - 1 measured and not (blow-up or rel l2 > %g); exact "
                              "integer pair, started at dt = 2 h_RK3 (lowq's RK3 rule)" % (scheme.upper(), STAB_ERR,
                                                                                         STAB_ERR),
                         dt_lim=(win * case.h / Nl) if Nl else None, dt_lim_over_h_rk3=(win / float(Nl)) if Nl else None,
                         heat_cfl_max_at_lim=run(Nl).get("heat_cfl_max") if Nl else None,
                         acoustic_cfl_max_at_lim=run(Nl).get("acoustic_cfl_max") if Nl else None, utc=C.utc())
                H.wjson(sp, m)
                say("%s %s stability: N_lim %s (dt/h %s): %s" % (a.case, scheme, Nl, m["dt_lim_over_h_rk3"], m["verdict"]))
            N0_stab = C.load(sp).get("N_star")
        ek = "err_T_rel_l2" if norm == "rel_l2" else "err_T_scheme_norm"
        E = E_of(ek)
        rows = arm_rows(a.out, a.case)
        if not rows:
            raise Refused("%s: no arm rows yet" % a.case)
        for r in sorted(rows, key=lambda r: (r["arm_id"], -int(r["N"]))):
            if not r.get("completed") or not fin(r.get(ek)):
                continue
            mp = cmp_match_path(a.out, scheme, variant, norm, r["arm_id"], a.case, r["N"])
            if os.path.exists(mp):
                continue
            N0 = int(N0_stab) if N0_stab else int(r["N"])
            m = H.search(E, float(r[ek]), N0, nmax)
            m["verdict"] = str(m.get("verdict", "")).replace("ARK3", SCHEMES[scheme]["words"].split(" ")[0])
            m.update(norm=norm, comparator=scheme, variant=variant, case=a.case, arm_id=r["arm_id"], N_arm=int(r["N"]),
                     e_arm_rel_l2=r.get("err_T_rel_l2"), e_arm_scheme_norm=r.get("err_T_scheme_norm"), window_h_rk3=win,
                     nmax=nmax, cap_words="cap N = %d (dt = window / %d = h_RK3 / 4)" % (nmax, nmax),
                     stability_N_lim=N0_stab, start_N=N0, utc=C.utc())
            H.wjson(mp, m)
            say("%s %s N %d (%s %.3g): %s %s N* %s (err %s), N*-1 %s (err %s); %s" % (
                a.case, r["arm_id"], r["N"], norm, r[ek], scheme, variant, m.get("N_star"), m.get("err_N_star"),
                m.get("N_star_minus_1"), m.get("err_N_star_minus_1"), m["verdict"][:90]))
    except Refused as ex:
        say("%s %s %s %s: STOPPED: %s" % (a.case, scheme, variant, norm, ex))
        return 1
    H.provenance(a, "cmp__%s__%s__%s__%s__end" % (a.case, scheme, variant, norm), case)
    return 0


def retime_path(out, method, case):
    return os.path.join(jroot(out), "retime", method, "%s.json" % case)


def mid_rung(case):
    r = ALL[case]["rungs"]
    return int(r[len(r) // 2])


def retime(a):
    """one rung per (case, method) rerun ALONE on the GPU after every stream has finished (Sanaa 5 Nov: the campaign
    walls are measured under sharing).  Our arms: the middle rung of the ladder (--scheme arm --arm <hfa arm>);
    comparators: their N* for plain Picard's middle rung (rel l2 search), else the explicit stability limit.  Written
    to retime/<method>/<case>.json with the wall and its condition 'alone'; the run itself goes to retime_out/ (never
    read as a campaign row)."""
    import nnj as NJ
    os.environ["FOC_WALL_CONDITION"] = "alone (retime stage: no other process on the GPU)"
    if os.environ.get(LF_ENV):                          # its fields apart: never overwrite a campaign run's field
        os.environ[LF_ENV] = os.path.join(os.environ[LF_ENV], "retime")
    patch()
    N_mid = mid_rung(a.case)
    if a.scheme == "arm":
        aid = aid_of(H.arm_id(a.arm, a.expect_sha or ""), a.case)
        method = aid
        rp = retime_path(a.out, method, a.case)
        if os.path.exists(rp):
            return 0
        oid = os.path.join(a.out, "retime_out")
        src, dst = H.ref_json(a.out, a.case), H.ref_json(oid, a.case)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            import shutil
            shutil.copyfile(src, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        ns = argparse.Namespace(out=oid, work=a.work, case=a.case, arm=a.arm, net=a.net, expect_sha=a.expect_sha,
                                Ns=str(N_mid), window=win_arg(a.case), grid_every=None, toy_base=None, nmax=None)
        H.arms(ns)
        newp = H.run_path(oid, aid, a.case, N_mid)
        campp = H.run_path(a.out, aid, a.case, N_mid)
    else:
        variant = a.variant or "cold"
        method = sub(a.scheme, variant)
        rp = retime_path(a.out, method, a.case)
        if os.path.exists(rp):
            return 0
        mp = cmp_match_path(a.out, a.scheme, variant, "rel_l2", aid_of("g10_plain", a.case), a.case, N_mid)
        N = (C.load(mp).get("N_star") if os.path.exists(mp) else None)
        if not N and a.scheme in ("rk3", "rk4") and os.path.exists(stab_path(a.out, a.scheme, a.case)):
            N = C.load(stab_path(a.out, a.scheme, a.case)).get("N_star")
        if not N:
            H.wjson(rp, dict(case=a.case, method=method, note="no N* and no stability limit: not retimed"))
            return 0
        S5R = NJ.S5R
        case, rf, rrec, rel = _wire(a)
        mon = H.new_mon()
        sname = "foc_retime_" + method
        S5R.RUNNERS[sname] = H.watched(case, _ark3_runner(variant) if a.scheme == "ark3" else _runner(a.scheme, variant),
                                       mon)
        newp = os.path.join(jroot(a.out), "retime_out", method, "%s__N%05d.json" % (a.case, int(N)))
        run = _make_E(a, a.scheme, variant, case, rrec, rel, mon, sname, lambda N_: newp, dict(retime=True))
        run(N)
        campp = cmp_run_path(a.out, a.scheme, variant, a.case, N)
    if not os.path.exists(newp):                        # no run: nothing recorded, so a requeue retries it
        say("retime %s %s: no run written (%s)" % (a.case, method, newp))
        return 1
    r = C.load(newp)
    c_ = C.load(campp) if os.path.exists(campp) else {}
    H.wjson(rp, dict(case=a.case, method=method, N=r.get("N"), wall_alone_s=r.get("wall_single_s"),
                     wall_shared_s=c_.get("wall_single_s"), wall_shared_condition=c_.get("wall_condition"),
                     errors_equal_to_campaign_run=bool(c_) and repr(c_.get("err_T_rel_l2")) == repr(r.get("err_T_rel_l2")),
                     run=newp, campaign_run=campp if c_ else None, utc=C.utc(),
                     note="walls include the JIT compile of the process's first run of this shape (by-product, never "
                          "a cost)"))
    say("retime %s %s N %s: alone %s s, shared %s s" % (a.case, method, r.get("N"), r.get("wall_single_s"),
                                                       c_.get("wall_single_s")))
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("arms", "ark3"):
        patch()
        return H.main(argv)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("plan", "ref", "import", "identity", "cmp", "retime"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--case", default=None)
    ap.add_argument("--part", default=None)
    ap.add_argument("--scheme", default=None)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--norm", default=None)
    ap.add_argument("--g10-out", default=None)
    ap.add_argument("--prev-out", default=None)
    ap.add_argument("--old-row", default=None)
    ap.add_argument("--N", default=None)
    ap.add_argument("--net", default=None)
    ap.add_argument("--expect-sha", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--nmax", default=None, help=argparse.SUPPRESS)          # tests only
    a = ap.parse_args(argv)
    a.window = None
    try:
        if a.nmax and os.environ.get("SLURM_JOB_ID"):
            raise Refused("--nmax is a test switch")
        if a.cmd == "plan":
            for c, part, N, dt, m in plan():
                print("%s %s (%s) N %d dt/h_RK3 %.4g window %d" % (part, c, ALL[c]["words"], N, m, win_of(c)))
            bad = Q.check_plan()
            for b_ in bad:
                print("PLAN MISMATCH: " + b_)
            return 1 if bad else 0
        if not a.out:
            raise Refused("--out is required")
        if a.cmd == "ref":
            if a.case not in LOWQ:
                raise Refused("ref is the low-q reference record (high q: import)")
            return Q.main(["ref", "--out", a.out, "--case", a.case])
        if a.cmd == "import":
            return do_import(a)
        if a.cmd == "identity":
            if a.part == "lowq":
                return Q.main(["identity", "--out", a.out, "--work", a.work, "--old-row", a.old_row])
            if a.part == "highq":
                return G.main(["identity", "--out", a.out, "--prev-out", a.prev_out, "--work", a.work, "--case", a.case,
                               "--N", a.N, "--net", a.net, "--expect-sha", a.expect_sha])
            raise Refused("--part lowq | highq")
        if not (a.work and a.case in ALL):
            raise Refused("--work and --case (one of %s) are required" % list(ALL))
        return {"cmp": cmp, "retime": retime}[a.cmd](a)
    except (Refused, H.Refused, Q.Refused, G.Refused, B.Refused) as e:
        print("REFUSED: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
