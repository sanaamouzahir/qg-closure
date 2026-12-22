"""pp_table.py -- the V2 component price table of each 2-D paper-anchored comparator case (Lecoanet KH, drho/rho0 = 1,
256 x 512 x 5: C0, C1, C2, C3, V1, C4, C5), ALONE on one L40S, one case per process (Sanaa 22 Dec: price the HERM vs
ARK3 / ARK4 comparisons of comparator job paa_job2_run_3 with the solves included).
ADDITIVE (new folder).  Every number comes from an existing, unchanged function:
  context    paa_comparators_20261218/pa_ark.build -- the comparator job's own pinned context (pa_ctx.make_ctx with the
             campaign's h_RK3, flux_d, rescaled coefficient, the ref_h leg's norm weights sha-checked, u(0) compared BIT
             FOR BIT with the campaign's state_t0) and pa_ark.dt_check (comparator dt == HERM meta dt, repr).  HERM and
             ARK run on this same problem (jaxfluids_heat.make_problem(cx, cx.norm_weights): lk_valid.herm_scheme and
             pa_ark.child_ark build it the same way).
  protocol   = paper_anchored_herm_20261206/pa_vtable.py (the paper-anchored V2 table: lowq_recost/code/rcs.py V2
             functions state_keys, time_keys, solve_family, stats; wp16/wp_table.summarise + its axpy[n/2..n/8] keys),
             written in wp_table's table format so that hermlocked/hl_v2price.WPPrice (HERM) and cmp20_price.price_new /
             wp_report.price_run (ARK) price the run ledgers unchanged.
Differences from pa_vtable (declared):
  states     the campaign's SAVED ref_h2 states at t <= the case's compare time (C0: 0, 2, 4, 6, 8 = 5 states; the other
             cases ran to t 4: 0, 2, 4 = 3 states), FLOW ROWS ONLY ([:5]; family C states carry 2 dye rows that neither
             HERM's scheme nor the comparators step) -- pa_vtable loaded the whole array (family A has no dye)
  rungs      the case's rungs in pa_ark.JOB2 (C0, C1: 0-3; others 0-2), N = the ladder's step count to t 8 (ref_h meta
             rungs[r][3], = the HERM meta n_steps that hl_v2price binds), dt = rungs[r][1] EXACTLY (not 8 / N)
  families   hermes_r / hermes_c (G1, G2) at every rung, PLUS ark3_r (ARK3's diagonal A3G) and ark4_r (A4G) at every
             rung (the same dt: the comparators ran at the HERM rung's dt), tolerances rcs.FAM_TOLS[method] (wp_table's
             rule for the cmp20 tables), plus the RK3 / RK4 fused steps at the reference h (wp_table's step keys)
  net        none: HERM and ARK have no net.  The C0 HERMES rows (hh job, net-augmented) are NOT priced by this table
             (its net is not in this tree); nn fields written as 0 with key 'nn[none]' (pa_vtable's rule)
  alone      nvidia-smi compute apps must list no other process before jax starts and only this process at the end
             (recorded in the table; rc 6 otherwise)
    python -B pp_table.py plan  --src-root S --out OUT                  (CPU, no jax: OUT/plan.json; rc 2 if refused)
    <jax py> -B pp_table.py table --case C --out OUT [--dry]            (GPU, one case)
    python -B pp_table.py check --out OUT                               (CPU, no jax: OUT/checks/check.json)
    python -B pp_table.py alone --out OUT                               (nvidia-smi only: rc 6 unless the card is empty)
Exit 0 ok; 2 refused; 4 failed; 6 not alone on the card."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(HERE)
PAA = os.path.join(S5, "paa_comparators_20261218")
PA = os.path.join(S5, "paper_anchored_herm_20261206")
for _d in (os.path.join(S5, "lowq_recost", "code"), os.path.join(S5, "nn2_inloop1", "wp16"), PA, PAA, HERE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
SRC_ROOT = "/orcd/scratch/orcd/010/sanaamz/paper_anchored_herm"
CASES = ("C0", "C1", "C2", "C3", "V1", "C4", "C5")
W = 8.0                                   # the ladder's N counts steps to t 8 (ref_h meta rungs[r][3])
COMPARE_T = {"C0": 8.0}                   # every other 2-D case is compared at t 4 (PA_T_END cut, 9 Dec)
MIN_STATES = 3
METHODS_ALL = ("hermes", "ark3", "ark4")


def say(m):
    print("[pp_table %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def wjson(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    t = p + ".tmp.%d" % os.getpid()
    with open(t, "w") as fh:
        json.dump(o, fh, indent=1, default=lambda v: (float(v) if hasattr(v, "__float__") else str(v)))
    os.replace(t, p)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sname(t):
    """the campaign's state file name (pa_run.save_state / pa_vtable's fallback rule)"""
    return "state_t%s.npy" % ("%g" % t).replace(".", "p")


def job2_rows():
    """the 2-D rows of the comparator job's own task list (pa_ark.JOB2): (campaign, case, rungs, t_end)"""
    import pa_ark as PK
    return [r for r in PK.JOB2 if r[1] in CASES]


def case_plan(src_root, cid, rows=None):
    """the table plan of one case from the campaign's json records only (no jax): rungs (N, dt), states, ref h"""
    import pa_ark as PK
    rows = rows if rows is not None else job2_rows()
    mine = [r for r in rows if r[1] == cid]
    if len(mine) != 1:
        return dict(case=cid, why=["%s: %d rows in pa_ark.JOB2" % (cid, len(mine))])
    camp, _c, rungs, t_end = mine[0]
    src = os.path.join(src_root, camp)
    why = []
    rm = rjson(os.path.join(src, "runs", cid, "ref_h", "meta.json"), {}) or {}
    rg = rm.get("rungs") or []
    out_rungs = []
    for r in rungs:
        if r >= len(rg):
            why.append("%s rung %d: not in the ref_h meta rungs" % (cid, r))
            continue
        cfl, dt, n_out, N = rg[r]
        dt, N = float(dt), int(N)
        if abs(N * dt - W) > 1e-9 * W:
            why.append("%s rung %d: N %d x dt %r != %g" % (cid, r, N, dt, W))
        hm = os.path.join(src, "runs", cid, "rung%d" % r, "meta.json")
        if os.path.isfile(hm):
            why += PK.dt_check(src, cid, r, hm)
            h = rjson(hm, {}) or {}
            if int(h.get("n_steps", -1)) != N:
                why.append("%s rung %d: HERM meta n_steps %s != ladder N %d" % (cid, r, h.get("n_steps"), N))
        else:
            why.append("%s rung %d: no HERM meta %s" % (cid, r, hm))
        out_rungs.append(dict(rung=int(r), cfl=float(cfl), dt=dt, dt_repr=repr(dt), N=N))
    tc = COMPARE_T.get(cid, 4.0)
    if abs(float(t_end) - tc) > 1e-12:
        why.append("%s: JOB2 t_end %g != compare time %g" % (cid, t_end, tc))
    sdir = os.path.join(src, "runs", cid, "ref_h2")
    sm = rjson(os.path.join(sdir, "meta.json"), {}) or {}
    states = [dict(t=float(t), file=os.path.join(sdir, sname(float(t)))) for t in (sm.get("t_save") or [])
              if float(t) <= tc + 1e-12 and os.path.isfile(os.path.join(sdir, sname(float(t))))]
    if len(states) < MIN_STATES:
        why.append("%s: %d saved ref_h2 states <= t %g (need >= %d)" % (cid, len(states), tc, MIN_STATES))
    if not states or states[0]["t"] != 0.0:
        why.append("%s: no ref_h2 state at t 0" % cid)
    href = float(rm.get("dt", "nan"))
    Nref = int(round(W / href)) if href > 0 else None
    return dict(case=cid, campaign=camp, src=src, t_compare=tc, rungs=out_rungs, states=states,
                ref=dict(dt=href, N=Nref, rule="RK3 / RK4 fused steps at the reference h (ref_h meta dt), labelled N = 8 / h"),
                families=["%s@N%d" % (fam, ru["N"]) for ru in out_rungs for fam in ("hermes_r", "hermes_c", "ark3_r", "ark4_r")],
                why=why)


def plan(a):
    rows = job2_rows()
    P = dict(cases={c: case_plan(a.src_root, c, rows) for c in CASES}, src_root=a.src_root, W=W,
             utc=time.strftime("%FT%TZ", time.gmtime()), job2_rows=[list(r[:2]) + [list(r[2]), r[3]] for r in rows])
    why = [w for c in P["cases"].values() for w in c["why"]]
    P["ok"] = not why
    wjson(os.path.join(a.out, "plan.json"), P)
    for c, p in P["cases"].items():
        say("%s: %s rungs %s, %d states, %d families %s" % (c, p.get("campaign"), [r["rung"] for r in p.get("rungs", [])],
                                                           len(p.get("states", [])), len(p.get("families", [])),
                                                           p["why"] or "ok"))
    return 0 if P["ok"] else 2


# ------------------------------------------------------------------------------------------------ alone on the card
def _smi(args):
    try:
        r = subprocess.run(["nvidia-smi"] + args + ["--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return [[x.strip() for x in ln.split(",")] for ln in r.stdout.splitlines() if ln.strip()]


def my_uuids(rows, cvd):
    """the UUIDs of this job's card(s): nvidia-smi rows [index, uuid] filtered by CUDA_VISIBLE_DEVICES when it names
    indices (a node without the device cgroup lists every card); None when the indices cannot be matched"""
    if not rows:
        return None
    idx = [x.strip() for x in (cvd or "").split(",") if x.strip()]
    if not idx or len(rows) == 1:
        return [r[1] for r in rows] if len(rows) == 1 or not idx else None
    if all(i.isdigit() for i in idx):
        got = [r[1] for r in rows if r[0] in idx]
        return got if len(got) == len(idx) else None
    got = [r[1] for r in rows if r[1] in idx]                 # CUDA_VISIBLE_DEVICES given as UUIDs
    return got if len(got) == len(idx) else None


def gpu_apps():
    """[(pid, used MiB)] of every compute process on THIS job's card(s); None when unreadable"""
    mine = my_uuids(_smi(["--query-gpu=index,uuid"]), os.environ.get("CUDA_VISIBLE_DEVICES"))
    apps = _smi(["--query-compute-apps=gpu_uuid,pid,used_memory"])
    if mine is None or apps is None:
        return None
    return [(int(p[1]), p[2]) for p in apps if len(p) >= 3 and p[0] in mine and p[1].isdigit()]


def alone_ok(apps, me=None):
    """the card holds no compute process other than `me` (None: none at all); unreadable = not ok"""
    if apps is None:
        return False
    return all(me is not None and pid == me for pid, _m in apps)


def alone(a):
    apps = gpu_apps()
    ok = alone_ok(apps)
    say("alone check: %s apps %s" % ("OK" if ok else "NOT ALONE", apps))
    return 0 if ok else 6


# ------------------------------------------------------------------------------------------------ the table (GPU)
def table(a):
    tag = "dry" if a.dry else "main"
    tj = os.path.join(a.out, "tables", "%s__%s.json" % (a.case, tag))
    if os.path.exists(tj) and (rjson(tj, {}) or {}).get("complete"):
        say("table exists %s" % tj)
        return 0
    P = rjson(os.path.join(a.out, "plan.json"))
    if not P or not P.get("ok"):
        say("REFUSED: no ok plan.json in %s" % a.out)
        return 2
    pl = P["cases"][a.case]
    apps0 = gpu_apps()
    if not alone_ok(apps0):
        say("STOP: not alone on the card before jax: %s" % apps0)
        return 6
    keep = {k: os.environ.get(k) for k in ("XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION")}
    import pa_ark as PK                           # tree root first on sys.path + the integrators guard (pa_ark, 18 Dec)
    import lk_ctx as LC
    LC.enable_x64()
    import rcs as R
    for k, v in keep.items():                     # rcs sets these at import: the job's own values stay (pa_vtable)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    import wp_table as WT
    import numpy as np
    import jax
    import jax.numpy as jnp
    from integrators.tools import ledger3d as LG, prices3d as PZ
    from integrators.scheme import rhem3 as R3
    from integrators.baseline import ark3 as A3m, ark4 as A4m, rk3 as RK, rk4 as RK4
    from integrators.rhs import jaxfluids_heat as JH
    r0 = pl["rungs"][0]
    row = dict(task="pp_table:%s:%d" % (a.case, r0["rung"]), src=pl["src"], case=a.case, rung=r0["rung"],
               t_end=pl["t_compare"])
    cx, U0, dt0, _n_out, meta = PK.build(row, a.out)
    if not meta["ok"] or repr(dt0) != r0["dt_repr"]:
        say("REFUSED: context differs from the campaign's: %s (dt %r vs plan %s)" % (meta["checks"], dt0, r0["dt_repr"]))
        return 2
    prob = JH.make_problem(cx, cx.norm_weights)
    shifts = {"G1": float(R3.G1), "G2": complex(R3.G2), "A3G": float(A3m.G), "A4G": float(A4m.G)}
    if a.dry:
        tols = {k: v[:2] for k, v in R.FAM_TOLS.items()}
        reps, nrep, rounds = 2, 3, 1
        st_list, rungs = pl["states"][:1], pl["rungs"][:1]
    else:
        tols, reps, nrep, rounds = dict(R.FAM_TOLS), R.SOLVE_REPS, R.REP_N, R.REP_ROUNDS
        st_list, rungs = pl["states"], pl["rungs"]
    states = []
    for s in st_list:
        arr = np.load(s["file"])
        u = jnp.asarray(arr[:5])
        if tuple(u.shape) != tuple(U0.shape):
            say("REFUSED: state %s shape %s != u(0) %s" % (s["file"], u.shape, U0.shape))
            return 2
        states.append(("t%g" % s["t"], s["t"], u, dict(file=s["file"], sha256=sha(s["file"]), rows=int(arr.shape[0]))))
    same_t0 = bool(np.array_equal(np.asarray(states[0][2]), np.asarray(U0)))
    if not same_t0:
        say("REFUSED: ref_h2 state_t0 flow rows differ from the pinned u(0)")
        return 2
    case = argparse.Namespace(prob=prob, u0=U0, h=1.0)
    s3 = RK.make_rk3(prob._f, jit=jax.jit)
    s4 = RK4.make_rk4(prob._f, jit=jax.jit)
    href, Nref = float(pl["ref"]["dt"]), int(pl["ref"]["N"])
    t0 = time.perf_counter()
    per_state = []
    for nm, c, u, info in states:
        ts1 = time.perf_counter()
        keys, f0 = R.state_keys(case, u, None, LG, jnp, jax, {})
        n = int(u.size)
        uf, ff = u.reshape(-1), f0.reshape(-1)
        for dv in WT.AXPY_DIV[1:]:
            m = n // dv
            xa, ya = uf[:m] + 0.0, ff[:m] + 0.0
            keys[LG.vkey("axpy", m)] = (lambda xa=xa, ya=ya: xa + 0.3 * ya)
        res = R.time_keys(keys, LG, n=nrep, rounds=rounds)
        sk = {"step[rk3]@N%d" % Nref: (lambda u=u: s3(u, href)), "step[rk4]@N%d" % Nref: (lambda u=u: s4(u, href))}
        res.update(R.time_keys(sk, LG, n=min(nrep, R.STEP_REP_N), rounds=rounds))
        fams = {}
        for ru in rungs:
            for meth in METHODS_ALL:
                for fam, gname, kind in WT.METHODS[meth]:
                    fx = R.solve_family(prob, u, shifts[gname], ru["dt"], kind, LG, jnp, reps=reps, tols=tols[meth])
                    fx.update(scheme=meth, N=ru["N"], rung=ru["rung"], dt_repr=ru["dt_repr"], shift_name=gname,
                              shift=repr(shifts[gname]))
                    fams["%s@N%d" % (fam, ru["N"])] = fx
        zero = dict(mean=0.0, sd=0.0, median=0.0, min=0.0, max=0.0, n=0, cv=0.0)
        nn = dict(measured=zero, measured_call_with_projection=zero, arith_s=0.0, b_axpy_s=None, a_axpy_s=None,
                  axpy_points=None, points=int(u[0].size), feq_measured=0.0, feq_arith=0.0)
        per_state.append(dict(state=nm, c=c, keys=res, fams=fams, nn=nn, state_file=info,
                              wall_s=time.perf_counter() - ts1))
        say("%s %s: f %.4g s, %d families, %.0f s" % (a.case, nm, res["f"]["mean"], len(fams), per_state[-1]["wall_s"]))
    bad = [(st["state"], k) for st in per_state for k, v in st["keys"].items()
           if not (R.fin(v.get("mean")) and v["mean"] > 0)]
    bad += [(st["state"], fk) for st in per_state for fk, fx in st["fams"].items()
            if not all(R.fin(p["t_med_s"]) and p["t_med_s"] > 0 for p in fx["points"])]
    if bad:
        say("FAILED: non-finite or non-positive timings %s" % bad[:10])
        return 4
    agg = WT.summarise(per_state, R)
    apps1 = gpu_apps()
    alone = dict(before_jax=apps0, at_end=apps1, pid=os.getpid(), ok=alone_ok(apps1, os.getpid()),
                 rule="nvidia-smi compute apps: none before jax, only this pid at the end")
    rec = dict(complete=True, case=a.case, tag=tag, dry=bool(a.dry), gpu=PZ.gpu_model(),
               utc=time.strftime("%FT%TZ", time.gmtime()), job=os.environ.get("SLURM_JOB_ID"),
               node=os.environ.get("SLURMD_NODENAME"), W=W, h_rk3=1.0, coef=meta["checks"]["coef"],
               nu=meta["checks"]["nu"], context_checks=meta["checks"], ref_h2_t0_equals_u0=same_t0,
               dts={"hermes": {str(r["N"]): r["dt"] for r in rungs}, "ark3": {str(r["N"]): r["dt"] for r in rungs},
                    "ark4": {str(r["N"]): r["dt"] for r in rungs}, "rk3": {str(Nref): href}, "rk4": {str(Nref): href}},
               rungs=rungs, samples=dict(rule="saved ref_h2 states, flow rows [:5], t <= %g" % pl["t_compare"],
                                         times=[s[1] for s in states], files=[s[3] for s in states]),
               nn_net=dict(key="nn[none]", rule="HERM / ARK: no net (C0 HERMES rows not priced by this table)"),
               per_state=per_state, summary=agg, wall_s=time.perf_counter() - t0, alone=alone,
               tree_commit=_commit(), plan_sha256=sha(os.path.join(a.out, "plan.json")),
               protocol=dict(rcs="lowq_recost/code/rcs.py V2 functions: state_keys, time_keys, solve_family, stats; "
                                 "wp_table.summarise / AXPY_DIV / METHODS (pa_vtable's composition)",
                             tols={k: list(tols[k]) for k in METHODS_ALL}, reps=reps, rep_n=nrep, rounds=rounds))
    if not alone["ok"]:
        wjson(tj + ".not_alone.json", rec)
        say("STOP: another process on the card at the end: %s" % apps1)
        return 6
    wjson(tj, rec)
    if not a.dry:
        ag = os.path.join(a.out, "tables", "agree.json")
        d = rjson(ag, {}) or {}
        d[a.case] = {}                                # per-rung own fits (pa_vtable's rule; no one-fit agreement)
        wjson(ag, d)
    say("%s -> %s (%.0f s)" % (a.case, tj, rec["wall_s"]))
    return 0


def _commit():
    root = os.environ.get("S5_CODE_ROOT") or os.path.dirname(os.path.dirname(S5))
    try:
        with open(os.path.join(root, "COMMIT.txt")) as fh:
            return fh.readline().strip()
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------ check (CPU)
def check_table(T, pl):
    """problems of one finished table against its plan (no jax)"""
    why = []
    if not (T or {}).get("complete") or T.get("dry"):
        return ["no complete main table"]
    fams = (T.get("summary") or {}).get("fams") or {}
    for fk in pl["families"]:
        d = fams.get(fk)
        if not d:
            why.append("family %s missing" % fk)
            continue
        for mode in ("cold", "joint"):
            for p in ("a", "b", "c2"):
                v = ((d.get(mode) or {}).get(p) or {}).get("mean")
                if not (isinstance(v, (int, float)) and math.isfinite(v)):
                    why.append("%s %s.%s not finite" % (fk, mode, p))
        su = (d.get("setup") or {}).get("mean")
        if not (isinstance(su, (int, float)) and math.isfinite(su)):
            why.append("%s setup not finite" % fk)
    keys = (T.get("summary") or {}).get("keys") or {}
    for k in ("f", "f_fd", "L_apply", "L_form[3d]", "axpy[n=3276800]", "scale[n=3276800]", "vop[n=3276800]",
              "norm[n=3276800]", "admissible"):
        if k not in keys:
            why.append("key %s missing" % k)
    fs = [st["keys"]["f"]["mean"] for st in T.get("per_state", [])]
    if len(fs) != len(pl["states"]):
        why.append("%d states timed, plan %d" % (len(fs), len(pl["states"])))
    if fs and max(fs) > 2.0 * min(fs):
        why.append("f time spread across states > 2x (%s): crowded card?" % fs)
    if not (T.get("alone") or {}).get("ok"):
        why.append("alone check not ok")
    if "L40S" not in str(T.get("gpu")):
        why.append("not an L40S: %s" % T.get("gpu"))
    return why


def check(a):
    P = rjson(os.path.join(a.out, "plan.json"), {}) or {}
    import pp_price as PP
    res = {}
    for c in CASES:
        pl = P["cases"][c]
        T = rjson(os.path.join(a.out, "tables", "%s__main.json" % c), {}) or {}
        why = check_table(T, pl)
        pr = None
        if not why:
            pr = PP.missing_report(a.out, c, pl, P.get("src_root", SRC_ROOT))
            why += pr["why"]
        res[c] = dict(ok=not why, why=why, priced_check=pr,
                      sha256=(sha(os.path.join(a.out, "tables", "%s__main.json" % c)) if T else None))
        say("check %s: %s" % (c, why or "ok"))
    ok = all(v["ok"] for v in res.values())
    wjson(os.path.join(a.out, "checks", "check.json"), dict(ok=ok, cases=res, utc=time.strftime("%FT%TZ", time.gmtime())))
    return 0 if ok else 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "table", "check", "alone"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", default=None)
    ap.add_argument("--src-root", default=SRC_ROOT)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        return plan(a)
    if a.cmd == "check":
        return check(a)
    if a.cmd == "alone":
        return alone(a)
    if a.case not in CASES:
        raise SystemExit("pp_table: --case must be one of %s" % (CASES,))
    return table(a)


if __name__ == "__main__":
    sys.exit(main())
