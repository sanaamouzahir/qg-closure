"""hm_c0_run.py -- locked HERMES on 2-D C0 (Lecoanet KH, drho/rho0 = 1, 256 x 512), beside the HERM C0 campaign run
(Sanaa 10 Dec ~20:30).  Code: the herm_hermes repo (env HH_ROOT = a pinned checkout; HH_COMMIT its commit), used as a
library and not modified:
  case    herm_hermes.cases.paper_anchored.build("C0", rung, coef 2e-5)  (the repo port of pa_ctx / pa_spec; the rung
          dt = 0.1 / ceil(0.1 max(c+|u|)(u0) / (min dx CFL)), CFL 0.5 / 0.35 / 0.25 / 0.18 = the campaign's)
  scheme  herm_hermes.cli.make_scheme("hermes", case, HH_ROOT/configs, corrector_params=NET): rules hermes_lock_20261208
          (lock spec 8 Dec, rules 1-15), configs/schemes/hermes.yaml gate (0.4 < q <= 2.5, k >= 2, pieces FALSE = Sanaa's
          8 Dec ruling: pieces run plain HERM), uncoupled n2w12 (565); base = HERMND = rhem3 g10p + lock6 (exit rule
          B = 19 ON, start tolerance 3e-10, quintic predictor, start ramp1d), the same scheme as the lab pa_run C0 runs
  dye     herm_hermes.cases.twod.dye.Dye, advanced beside the flow on every accepted interval (as pa_run.child_herm)
Resume = the campaign's convention: a rolling checkpoint of the state (flow + dye) on every 0.1 time grid point; a resumed
segment restarts the scheme from that state with the start ramp (pa_run does the same).  The case is always rebuilt from
u(0) (norm weights, flux d and h_rk3 from u(0), as the campaign's meta.json pins them), the dt is the rung's.
Phases:
  gate   --out RUN --lab ROOT --net-a P --net-b P [--sha-a S --sha-b S]: G1 repo HERM = lab pa HERM, C0 production grid,
         3 steps, bit for bit (the repo's own identity driver); G2 HERMES with the zero corrector = HERM bit for bit over
         G2_STEPS steps of the coarsest rung; G3 both networks load (565 params) and their file sha256 match; G4 price of
         one fire in f evaluations, timed alone on this card.  Writes RUN/gate/gate.json; any failure -> rc 3.
  child  --out RUN --arm A|B --rung r --net P: one run t 0 -> 8 (resumable), RUN/runs/C0/hermes<arm>_rung<r>/
  pool   --out RUN --net-a P --net-b P: every unfinished child, packed on one GPU (2 x measured peak + 1 GiB each)
  post   --out RUN --herm RUN_HERM: errors against the campaign's references at t = 2, 4, 6, 8 + the comparison table
Field files: state_t<T>.npy = [rho, rho u, rho v, rho w, E, rho c, rho] (pa_run's layout, so pa_fig8 reads them)."""
import argparse
import glob
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

# the case of THIS process (env HM_CASE, default C0; Sanaa 11 Dec: HERMES on the C1/C2/C3/V1 rungs of HERM job 32465900).
# The coefficients are the HERM campaign tasks' meta.json "coef" (= herm_hermes paper_anchored.COEF_MEASURED); a child
# with HM_HERM_RUN set refuses to run unless its dt and coef equal the HERM task's meta.json (same dt, same start state)
COEF_TAB = {"C0": 2e-05, "C1": 0.012588192330117326, "C2": 0.06294096165058664, "C3": 0.012595111175284595,
            "V1": 0.012594762197215326}
CID = os.environ.get("HM_CASE") or "C0"
COEF = COEF_TAB[CID]
N_SCALE = float(os.environ.get("HM_TEST_NSCALE") or 1.0)      # smoke tests only (the job script unsets both)
T_END = float(os.environ.get("HM_TEST_TEND") or os.environ.get("HM_T_END") or 8.0)   # HM_T_END: production cut (4 for C1-V1)
CKPT_DT = 0.1
T_SAVE = tuple(x for x in (0.0, 2.0, 4.0, 6.0, 8.0) if x <= T_END + 1e-9)
T_ERR = tuple(x for x in (2.0, 4.0, 6.0, 8.0) if x <= T_END + 1e-9)
ARMS = ("A", "B")
G2_STEPS = int(os.environ.get("HM_G2_STEPS", "40"))
PEAK_GB, PAD_GB, CARD_FRAC, NPROC_MAX = 2.7, 1.0, 0.90, 9
PEAK_GB = float(os.environ.get("HM_PEAK_GB") or PEAK_GB)           # measured per-process peak (packing: 2 x peak + 1 GiB)
NPROC_MAX = int(os.environ.get("HM_NPROC_MAX") or NPROC_MAX)


def tasks_of():
    """HM_TASKS = "C1:0,1,2,3;C2:0,1,2;..." (case: rungs); default: this process's case, rungs 0-3"""
    spec = os.environ.get("HM_TASKS") or ("%s:0,1,2,3" % CID)
    out = []
    for part in [x for x in spec.split(";") if x]:
        c, rs = part.split(":")
        if c not in COEF_TAB:
            raise SystemExit("hm_c0: case %s unknown" % c)
        out += [(c, int(r)) for r in rs.split(",") if r != ""]
    return out
HERE = os.path.dirname(os.path.abspath(__file__))
# PARKED (coordinator 11 Dec, not deployed): HM_EXACT_RESUME=1 -> the checkpoint also stores the integrator's full
# cross-step state (hm_exact_resume.cap_state: multistep history u/f at n-2, n-1, first flag, plain scheme attributes,
# ledger, lock counters) and a resume RESTORES it (no start ramp); the witness comparison after the first resume must
# then be bitwise, else the task stops (resume_fail.json, rc 6 -> pool rc 6 -> job exit 3, no requeue).  Default off =
# the campaign's convention (ramp resume, identical to pa_run HERM).
EXACT = os.environ.get("HM_EXACT_RESUME") == "1"
STOP = {"flag": False}


class ResumeMismatch(Exception):
    pass


def _term(sig, frm):
    STOP["flag"] = True


def hh_paths():
    root = os.environ["HH_ROOT"]
    src = os.path.join(root, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def wjson(p, obj):
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, p)


def rjson(p, default=None):
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sname(t):
    return "state_t%s.npy" % (("%g" % t).replace(".", "p"))


def tdir(out, arm, rung, cid=None):
    return os.path.join(out, "runs", cid or CID, "hermes%s_rung%d" % (arm, rung))


def build_case(rung):
    hh_paths()
    from herm_hermes.cases import paper_anchored as PA
    return PA.build(CID, rung=int(rung), coef=COEF, n_scale=N_SCALE)


def make_integ(case, net):
    """net: a weights path (HERMES), 'zero' (HERMES with the zero corrector) or None (plain HERM, herm_nd)"""
    root = hh_paths()
    from herm_hermes import cli
    cfg = os.path.join(root, "configs")
    if net is None:
        return cli.make_scheme("herm_nd", case, cfg)[0]
    return cli.make_scheme("hermes", case, cfg, corrector_params=(None if net == "zero" else net))[0]


def net_info(path):
    hh_paths()
    from herm_hermes.correctors import n2
    P, arch = n2.load_params(path)
    return dict(path=os.path.abspath(path), sha256_file=sha_file(path), arch=arch, n_params=int(n2.n_params(P)),
                checksum_weights=n2.checksum(P))


def same_bits(x, y):
    """bit-for-bit array identity for any dtype (floats, ints, bools, strings): same dtype, shape and bytes.  Stricter
    than array_equal (also tells -0.0 from 0.0 and NaN payloads apart); never raises on non-float arrays (incident
    11 Dec: np.array_equal(..., equal_nan=True) raised TypeError on a non-float G1 key, job 32591465)"""
    x, y = np.asarray(x), np.asarray(y)
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def max_abs_diff(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape or not np.issubdtype(x.dtype, np.number) or not np.issubdtype(y.dtype, np.number):
        return None
    return float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.size else 0.0


def to_np(x):
    return np.asarray(x)


# ------------------------------------------------------------------------------------------------ child
def child(a):
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGUSR1, _term)
    hh_paths()
    import jax
    import jax.numpy as jnp
    from herm_hermes.cases.twod import dye as DY
    from herm_hermes.core import StepFailure
    d = tdir(a.out, a.arm, a.rung)
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(os.path.join(d, "end.json")):
        return 0
    case = build_case(a.rung)
    dt = float(case.dt)
    hr = os.environ.get("HM_HERM_RUN")
    if hr:
        hm_ = rjson(os.path.join(hr, "runs", CID, "rung%d" % int(a.rung), "meta.json"))
        if not hm_ or hm_.get("dt_repr") != repr(dt) or float(hm_.get("coef")) != COEF:
            wjson(os.path.join(d, "fail.json"), dict(why="dt or coef differ from the HERM task", herm=hr,
                                                     herm_dt=(hm_ or {}).get("dt_repr"), dt=repr(dt),
                                                     herm_coef=(hm_ or {}).get("coef"), coef=COEF))
            return 4
    integ = make_integ(case, a.net)
    desc = integ.describe()
    meta_p = os.path.join(d, "meta.json")
    meta = rjson(meta_p)
    if meta is None:
        meta = dict(case=CID, arm=a.arm, rung=int(a.rung), cfl=case.meta["cfl"], dt=dt, dt_repr=repr(dt), t_end=T_END,
                    t_save=list(T_SAVE), coef=COEF, n_scale=N_SCALE, h_rk3=case.meta["h_rk3"], flux_d=case.meta["flux_d"],
                    lambda_max=case.meta["lambda_max"], net=net_info(a.net),
                    lock=dict(rule_version=desc.get("rule_version"), gate=desc.get("gate"),
                              net_checksum=desc.get("net_checksum"), exit_rule=desc.get("exit_rule"),
                              exit_budget=desc.get("exit_budget"), flags=desc.get("flags")),
                    hh_root=os.environ["HH_ROOT"], hh_commit=os.environ.get("HH_COMMIT"),
                    lab_tree=os.environ.get("HM_TREE"), scheme="HERMES (herm_hermes lock) on HERMND",
                    dye="herm_hermes.cases.twod.dye.Dye beside the flow", resume="checkpoint every 0.1 + start ramp")
        wjson(meta_p, meta)
    elif abs(float(meta["dt"]) - dt) > 0.0 or meta["net"]["sha256_file"] != sha_file(a.net):
        raise SystemExit("hm_c0: dt or network differ from this task's meta.json")
    D = DY.Dye(jax, jnp, case.meta["context"].ops.sc.dx)
    ck = rjson(os.path.join(d, "ckpt.json"))
    CAP = None
    if ck:
        p = os.path.join(d, "ckpt.npy")
        if sha_file(p) != ck["sha256"]:
            raise SystemExit("hm_c0: checkpoint sha mismatch")
        if EXACT:
            import hm_exact_resume as XR
            ps = os.path.join(d, "ckpt_state.pkl")
            if not ck.get("state_sha256") or not os.path.isfile(ps) or sha_file(ps) != ck["state_sha256"]:
                raise SystemExit("hm_c0: exact resume asked but the checkpoint has no valid integrator state")
            with open(ps, "rb") as fh:
                CAP = XR.loads(fh.read())
        U = np.load(p)
        u, q, t, k = jnp.asarray(U[:5]), jnp.asarray(U[5:]), float(ck["t"]), int(ck["k"])
    else:
        u = case.u0
        q = DY.initial_augmented(np, jnp, u)[5:]
        t, k = 0.0, 0
    wit_p, wit_j = os.path.join(d, "witness.npy"), os.path.join(d, "witness.json")
    W_prev = None
    if ck and os.path.isfile(wit_j) and os.path.isfile(wit_p):
        wj = rjson(wit_j)
        if wj and abs(float(wj["ckpt_t"]) - t) < 0.5 * dt and int(wj["ckpt_k"]) == k and sha_file(wit_p) == wj["sha256"]:
            W_prev = (np.load(wit_p), wj)
    seg = os.path.join(d, "seg_%02d" % len(glob.glob(os.path.join(d, "seg_*"))))
    os.makedirs(seg)
    wjson(os.path.join(seg, "start.json"), dict(t0=t, k0=k, resumed=bool(ck), job=os.environ.get("SLURM_JOB_ID"),
                                                restart=os.environ.get("SLURM_RESTART_COUNT"),
                                                utc=time.strftime("%FT%TZ", time.gmtime())))
    fs = open(os.path.join(seg, "steps.jsonl"), "w", buffering=1)
    fp = open(os.path.join(seg, "passes.jsonl"), "w", buffering=1)
    f_of = case.problem.f
    box = dict(u=u, f=f_of(u, t), t=t)

    def advance(u1, f1, t1, kk):
        """the dye over [box t, t1] with the flow at both ends (pa_run.child_herm's advance); then the saves at the
        Fig. 8 times and the rolling checkpoint on the 0.1 grid, from this accepted state"""
        nonlocal q
        h = float(t1) - float(box["t"])
        if h > 0.0:
            q = D.step(q, box["u"], box["f"], u1, f1, h)
        box.update(u=u1, f=f1, t=float(t1))
        for ts in on_grid(float(t1), T_SAVE):
            np.save(os.path.join(d, sname(ts)), np.concatenate([to_np(u1), to_np(q)]))
        if on_grid(float(t1), [CKPT_DT * round(float(t1) / CKPT_DT)]):
            if save_ck(u1, float(t1), kk) is not False:
                box.update(wk=kk + 2, wct=float(t1), wck=kk)
        if kk == box.get("wk"):
            V = np.concatenate([to_np(u1), to_np(q)])
            if ck and not box.get("cmp_done"):
                box["cmp_done"] = True
                cmp = dict(t=float(t1), k=kk, ckpt_t=box["wct"], ckpt_k=box["wck"], witness=W_prev is not None)
                if W_prev is not None:
                    Wv, wj = W_prev
                    cmp.update(witness_seg=wj.get("seg"), witness_t=wj.get("t"), witness_k=wj.get("k"),
                               bitwise=same_bits(V, Wv), max_abs=max_abs_diff(V, Wv),
                               max_abs_ch=[max_abs_diff(V[c], Wv[c]) for c in range(V.shape[0])],
                               rel_l2_flow=float(np.linalg.norm(V[:5] - Wv[:5]) / np.linalg.norm(Wv[:5])),
                               same_step=(int(wj.get("k", -1)) == kk))
                wjson(os.path.join(seg, "resume_cmp.json"), cmp)
                if EXACT and cmp.get("witness") and not cmp.get("bitwise"):
                    wjson(os.path.join(d, "resume_fail.json"), cmp)
                    raise ResumeMismatch("exact resume not bitwise at t %.6f" % float(t1))
            np.save(wit_p + ".tmp.npy", V)
            os.replace(wit_p + ".tmp.npy", wit_p)
            wjson(wit_j, dict(t=float(t1), k=kk, ckpt_t=box["wct"], ckpt_k=box["wck"], sha256=sha_file(wit_p),
                              seg=os.path.basename(seg)))

    def log(rec, kk, kind):
        row = rec.as_row()
        row.update(seg=os.path.basename(seg), k=kk, row=kind, ledger=rec.ledger, piece_levels=rec.piece_levels)
        fs.write(json.dumps(row, default=str) + "\n")
        for p in rec.passes:
            pr = p.as_dict()
            pr.update(seg=os.path.basename(seg), k=kk, t=rec.t, accepted=rec.accepted, kind=rec.kind)
            fp.write(json.dumps(pr, default=str) + "\n")

    def save_ck(uu, tt, kk):
        extra = {}
        if EXACT:
            import hm_exact_resume as XR
            S_ = integ._S
            if S_ is None or abs(float(S_["t"]) - tt) >= 0.5 * dt:
                return False                                # a start-ramp state: the integrator is already past it
            ps = os.path.join(d, "ckpt_state.pkl")
            cap = XR.cap_state(integ)
            with open(ps + ".tmp", "wb") as fh:
                fh.write(XR.dumps(cap))
            os.replace(ps + ".tmp", ps)
            extra = dict(state_sha256=sha_file(ps), state_skipped=sorted(cap["skipped"]), exact=True)
        U = np.concatenate([to_np(uu), to_np(q)])
        p = os.path.join(d, "ckpt.npy")
        np.save(p + ".tmp.npy", U)
        os.replace(p + ".tmp.npy", p)
        wjson(os.path.join(d, "ckpt.json"), dict(t=tt, k=kk, sha256=sha_file(p), seg=os.path.basename(seg), **extra))

    def on_grid(tt, grid):
        return [g for g in grid if abs(tt - g) < 0.5 * dt]

    status, err, w0 = "running", None, time.time()
    try:
        if CAP is not None:
            u, t = XR.put_state(integ, CAP, jnp)
            S = integ._S
            if abs(t - float(ck["t"])) >= 0.5 * dt or not same_bits(to_np(S["u"]), U[:5]):
                raise SystemExit("hm_c0: restored integrator state does not match the checkpoint")
            box.update(u=S["u"], f=S["f"], t=t, wk=k + 2, wct=t, wck=k)
        else:
            u, t, srecs = integ.start(u, t, dt)
            S = integ._S
            for j, (tt, key) in enumerate(((float(S["t"]) - 2.0 * dt, "q"), (float(S["t"]) - dt, "m"), (float(S["t"]), ""))):
                advance(S["u" + key], S["f" + key], tt, k + j)
            for r in srecs:
                log(r, k, "start")
            k += 2
        while t < T_END - 0.5 * dt and not STOP["flag"]:
            u, rec = integ.step(u, t, dt)
            t = rec.t + rec.dt
            k += 1
            S = integ._S
            log(rec, k, "step")
            advance(S["u"], S["f"], float(S["t"]), k)
        status = "term" if STOP["flag"] and t < T_END - 0.5 * dt else "ok"
    except StepFailure as ex:
        status, err = "failed", str(ex)
    except ResumeMismatch as ex:
        status, err = "resume_mismatch", str(ex)
    fs.close()
    fp.close()
    end = dict(status=status, err=err, t_reached=float(t), k=k, wall_s=time.time() - w0,
               ledger_total=dict(integ.ledger.counts()), lock_counts=getattr(integ, "lock_counts", {}),
               utc=time.strftime("%FT%TZ", time.gmtime()), exit_rule=desc.get("exit_rule"),
               rule_version=desc.get("rule_version"))
    wjson(os.path.join(seg, "end.json"), end)
    if status == "term":
        return 75
    if status == "resume_mismatch":
        return 6
    if status != "ok":
        wjson(os.path.join(d, "fail.json"), end)
        return 4
    wjson(os.path.join(d, "end.json"), dict(end, rc=0))
    return 0


# ------------------------------------------------------------------------------------------------ gate
def gate(a):
    hh_paths()
    import jax
    import jax.numpy as jnp
    g = os.path.join(a.out, "gate")
    os.makedirs(g, exist_ok=True)
    res = dict(utc=time.strftime("%FT%TZ", time.gmtime()), gpu=str(jax.devices()[0]), hh_commit=os.environ.get("HH_COMMIT"))
    ok = True
    # G1 repo HERM = lab pa HERM (C0, production grid, 3 steps, bit for bit), the repo's identity driver
    drv = os.path.join(os.environ["HH_ROOT"], "tests", "identity", "jaxfluids_driver.py")
    args = json.dumps(dict(cid=CID, coef=COEF, n_scale=float(os.environ.get("HM_G1_NSCALE", "1.0")), dye=1))
    outs = {}
    env = dict(os.environ, HERM_HERMES_SOURCE_ND=a.lab, PYTHONPATH=os.path.join(os.environ["HH_ROOT"], "src"))
    for side in ("lab", "repo"):
        outs[side] = os.path.join(g, "g1_%s.npz" % side)
        with open(os.path.join(g, "g1_%s.log" % side), "w") as fh:
            rc = subprocess.call([sys.executable, "-B", drv, side, "pa", args, "3", outs[side]], env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
        if rc:
            res["G1"] = dict(ok=False, why="%s side rc %d" % (side, rc))
            ok = False
    if "G1" not in res:
        L, R = np.load(outs["lab"]), np.load(outs["repo"])
        bad = [k for k in sorted(set(L.files) | set(R.files))
               if k not in L.files or k not in R.files or L[k].shape != R[k].shape
               or not same_bits(L[k], R[k])]
        res["G1"] = dict(ok=not bad, differ=bad, keys=sorted(L.files), herm_npass=L["herm_npass"].tolist(),
                         max_abs=dict((k, max_abs_diff(L[k], R[k])) for k in bad if k in L.files and k in R.files),
                         dtypes=dict((k, str(L[k].dtype)) for k in L.files))
        ok &= not bad
    # G2 HERMES with the zero corrector = HERM, coarsest rung, G2_STEPS steps (fallbacks included where they occur)
    case = build_case(0)
    dt = float(case.dt)
    runs = {}
    for name, net in (("herm", None), ("zero", "zero")):
        integ = make_integ(case, net)
        u, t, _ = integ.start(case.u0, 0.0, dt)
        us, npass, fall = [to_np(u)], [], 0
        for _ in range(G2_STEPS):
            u, rec = integ.step(u, t, dt)
            t = rec.t + rec.dt
            us.append(to_np(u))
            npass.append(rec.n_passes)
            fall += int(rec.decision == "fallback")
        runs[name] = dict(u=np.stack(us), npass=npass, fall=fall, lock=getattr(integ, "lock_counts", {}),
                          desc=integ.describe())
    same = bool(np.array_equal(runs["herm"]["u"], runs["zero"]["u"])) and runs["herm"]["npass"] == runs["zero"]["npass"]
    res["G2"] = dict(ok=same, steps=G2_STEPS, fallback_steps=runs["herm"]["fall"], passes=int(sum(runs["herm"]["npass"])),
                     zero_lock_counts=runs["zero"]["lock"], rule_version=runs["zero"]["desc"].get("rule_version"),
                     gate=runs["zero"]["desc"].get("gate"), exit_rule=runs["zero"]["desc"].get("exit_rule"))
    ok &= same
    # G3 networks
    res["G3"] = {}
    for arm, p, want in [x for x in (("A", a.net_a, a.sha_a), ("B", a.net_b, a.sha_b)) if x[0] in arms_of(a)]:
        if not p:
            res["G3"][arm] = dict(ok=False, why="no network given")
            ok = False
            continue
        try:
            ni = net_info(p)
            good = ni["n_params"] == 565 and ni["arch"] == "n2w12" and (not want or ni["sha256_file"].startswith(want))
            res["G3"][arm] = dict(ni, ok=good, want=want)
        except Exception as ex:  # noqa: BLE001
            res["G3"][arm] = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
            good = False
        ok &= good
    # G4 price of one fire in f, timed alone on this card (the fire of arm A on the C0 state)
    try:
        from herm_hermes.correctors import n2
        P, _ = n2.load_params(a.net_b if "B" in arms_of(a) else a.net_a)
        fire = n2.fire_fn(P, "slab")
        u0 = case.u0
        f = case.problem.f
        dk = f(u0, 0.0) * dt
        dp = 0.5 * dk
        jax.block_until_ready(f(u0, 0.0))
        jax.block_until_ready(fire(dk, dp))

        def tmed(fn, n=40):
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                jax.block_until_ready(fn())
                ts.append(time.perf_counter() - t0)
            return float(np.median(ts))
        tf, tn = tmed(lambda: f(u0, 0.0)), tmed(lambda: fire(dk, dp))
        res["G4"] = dict(ok=True, f_s=tf, fire_s=tn, fire_in_f=tn / tf, gpu=str(jax.devices()[0]))
    except Exception as ex:  # noqa: BLE001
        res["G4"] = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
        ok = False
    res["ok"] = bool(ok)
    wjson(os.path.join(g, "gate.json"), res)
    print(json.dumps({k: (v.get("ok") if isinstance(v, dict) and "ok" in v else v) for k, v in res.items()}))
    return 0 if ok else 3


# ------------------------------------------------------------------------------------------------ pool
def card_gb():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        return float(o.decode().split()[0]) / 1024.0
    except Exception:  # noqa: BLE001
        return 46.0


def pool(a):
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGUSR1, _term)
    if not (rjson(os.path.join(a.out, "gate", "gate.json"), {}) or {}).get("ok"):
        raise SystemExit("hm_c0: gate not ok")
    nets = dict(A=a.net_a, B=a.net_b)
    todo = [(c, arm, r) for (c, r) in sorted(tasks_of(), key=lambda x: -x[1]) for arm in arms_of(a)
            if not os.path.isfile(os.path.join(tdir(a.out, arm, r, c), "end.json"))
            and not os.path.isfile(os.path.join(tdir(a.out, arm, r, c), "fail.json"))]
    card = card_gb()
    fr = min(CARD_FRAC, (2.0 * PEAK_GB + PAD_GB) / card)
    running, plan = {}, []
    os.makedirs(os.path.join(a.out, "log"), exist_ok=True)
    while todo or running:
        for key, (p, fh) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                fh.close()
                del running[key]
                with open(os.path.join(a.out, "log", "pool.jsonl"), "a") as f2:
                    f2.write(json.dumps(dict(task=key, rc=rc, utc=time.strftime("%FT%TZ", time.gmtime()))) + "\n")
                if rc == 6:
                    for key2, (p2, fh2) in running.items():
                        p2.send_signal(signal.SIGTERM)
                    for key2, (p2, fh2) in running.items():
                        p2.wait()
                    wjson(os.path.join(a.out, "done_pool.json"), dict(ok=False, resume_mismatch=key))
                    return 6
        if STOP["flag"]:
            for key, (p, fh) in running.items():
                p.send_signal(signal.SIGTERM)
            for key, (p, fh) in running.items():
                p.wait()
            return 75
        while todo and len(running) < NPROC_MAX and (len(running) + 1) * fr <= CARD_FRAC:
            c, arm, r = todo.pop(0)
            key = "%s%d" % (arm, r) if c == "C0" else "%s_%s%d" % (c, arm, r)
            env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="%.3f" % fr,
                       HM_CASE=c)
            fh = open(os.path.join(a.out, "log", "task_%s.log" % key), "a")
            p = subprocess.Popen([sys.executable, "-B", os.path.abspath(__file__), "child", "--out", a.out, "--arm", arm,
                                  "--rung", str(r), "--net", nets[arm]], env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[key] = (p, fh)
            plan.append(dict(task=key, frac=fr, utc=time.strftime("%FT%TZ", time.gmtime())))
            wjson(os.path.join(a.out, "log", "packing.json"), dict(card_gb=card, launched=plan))
        time.sleep(10)
    bad = ["%s_%s%d" % (c, arm, r) for (c, r) in tasks_of() for arm in arms_of(a)
           if not os.path.isfile(os.path.join(tdir(a.out, arm, r, c), "end.json"))]
    wjson(os.path.join(a.out, "done_pool.json"), dict(ok=not bad, not_finished=bad))
    return 0 if not bad else 4


# ------------------------------------------------------------------------------------------------ post (CPU)
def arms_of(a):
    """the arms of this job (--arms, comma list; Sanaa 10 Dec ~21:00: the GPU job runs arm B only)"""
    arms = [x for x in (a.arms or ",".join(ARMS)).split(",") if x]
    if any(x not in ARMS for x in arms):
        raise SystemExit("hm_c0: arms %s not in %s" % (arms, ARMS))
    return arms


def read_jsonl(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass                                        # a line cut by a kill
    return rows


def hermes_totals(d, price):
    st = read_jsonl(sorted(glob.glob(os.path.join(d, "seg_*", "steps.jsonl"))))
    ps = read_jsonl(sorted(glob.glob(os.path.join(d, "seg_*", "passes.jsonl"))))
    full = [r for r in st if r.get("row") == "step"]
    lock = {}
    wall, f, nn = 0.0, 0, 0
    for e in sorted(glob.glob(os.path.join(d, "seg_*", "end.json"))):
        j = rjson(e, {})
        wall += float(j.get("wall_s") or 0)
        for kk, v in (j.get("lock_counts") or {}).items():
            lock[kk] = lock.get(kk, 0) + int(v)
    for r in st:
        for op, n in (r.get("ledger") or {}).items():
            if op == "f" or op.endswith("|f") or op.endswith("|f_fd") or op == "f_fd":
                f += int(n)
            if op.startswith("nn"):
                nn += int(n)
    n = max(1, len(full))
    fired = sum(1 for p in ps if p.get("fired"))
    return dict(steps=len(full), passes=sum(int(r.get("n_passes") or 0) for r in full),
                passes_per_step=sum(int(r.get("n_passes") or 0) for r in full) / n,
                fires=fired, fires_per_step=fired / n, fallback_steps=sum(1 for r in full if r.get("decision") == "fallback"),
                fallback_pct=100.0 * sum(1 for r in full if r.get("decision") == "fallback") / n,
                max_piece_depth=max([int(r.get("fallback_depth") or 0) for r in full] or [0]),
                net_rejects=int(lock.get("fire_rejects", 0) + lock.get("after_rejects", 0)), lock_counts=lock,
                f=f, nn=nn, f_eq=f + (nn * price if price else 0), wall_h=wall / 3600.0)


def post(a):
    out = a.out
    price = (rjson(os.path.join(out, "gate", "gate.json"), {}) or {}).get("G4", {}).get("fire_in_f")
    rows = []
    import hm_resumes
    for (cid, r) in tasks_of():
        refs = os.path.join(a.herm, "runs", cid)
        for arm in [x for x in arms_of(a)]:
            d = tdir(out, arm, r, cid)
            m = rjson(os.path.join(d, "meta.json"), {})
            row = dict(case=cid, arm="HERMES-" + arm, rung=r, cfl=m.get("cfl"), dt=m.get("dt"),
                       done=os.path.isfile(os.path.join(d, "end.json")))
            rs_out = os.path.join(out, "report", "resumes")
            for lbl, td in (("HERMES%s_%s_rung%d" % (arm, cid, r), d), ("HERM_%s_rung%d" % (cid, r),
                                                                        os.path.join(refs, "rung%d" % r))):
                try:
                    if os.path.isdir(td):
                        rr = hm_resumes.one(td, lbl, rs_out, 5)
                        row["resumes_" + lbl.split("_")[0]] = dict(n=rr["n_resumes"], tables=rr["tables"])
                except Exception as ex:                       # record-only: never blocks the table
                    row["resumes_err_" + lbl.split("_")[0]] = "%s: %s" % (type(ex).__name__, ex)
            if os.path.isdir(d):
                row.update(hermes_totals(d, price))
                rc_ = [dict(rjson(f_, {}) or {}, seg=os.path.basename(os.path.dirname(f_)))
                       for f_ in sorted(glob.glob(os.path.join(d, "seg_*", "resume_cmp.json")))]
                row["resume_cmp"] = rc_
                row["resume_bitwise"] = (all(bool(c.get("bitwise")) for c in rc_ if c.get("witness")) if rc_ else None)
            for t in T_ERR:
                ph, pr, pu = (os.path.join(refs, "ref_h", sname(t)), os.path.join(refs, "ref_h2", sname(t)),
                              os.path.join(d, sname(t)))
                if os.path.isfile(pr) and os.path.isfile(pu):
                    R = np.load(pr)[:5]
                    nr = float(np.linalg.norm(R))
                    row["err_t%g" % t] = float(np.linalg.norm(np.load(pu)[:5] - R)) / nr
                    if os.path.isfile(ph):
                        row["floor_t%g" % t] = (8.0 / 7.0) * float(np.linalg.norm(np.load(ph)[:5] - R)) / nr
            rows.append(row)
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    wjson(os.path.join(out, "report", "hermes_c0.json"), dict(price_fire_in_f=price, rows=rows))
    print(json.dumps(rows, default=str)[:3000])
    return 0


def resumetest(a):
    """in-job exact-resume test (PARKED with HM_EXACT_RESUME): rung 0 of this process's case, 7 straight steps vs 5
    steps -> cap_state -> bytes -> a NEW integrator -> 2 steps; bitwise or rc 3.  Writes RUN/gate/resumetest.json."""
    hh_paths()
    import jax.numpy as jnp
    import hm_exact_resume as XR
    case = build_case(0)
    dt = float(case.dt)
    net = a.net_b or a.net_a

    def make():
        return make_integ(case, net), case.u0, 0.0, dt
    try:
        res = XR.selftest(make, jnp, int(os.environ.get("HM_RT_A", "5")), int(os.environ.get("HM_RT_B", "2")), to_np)
    except Exception as ex:
        res = dict(ok=False, why="%s: %s" % (type(ex).__name__, ex))
    res.update(case=CID, rung=0, net=net, utc=time.strftime("%FT%TZ", time.gmtime()))
    os.makedirs(os.path.join(a.out, "gate"), exist_ok=True)
    wjson(os.path.join(a.out, "gate", "resumetest.json"), res)
    print(json.dumps(res, default=str)[:3000])
    return 0 if res.get("ok") else 3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("gate", "child", "pool", "post", "resumetest"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--rung", type=int)
    ap.add_argument("--net")
    ap.add_argument("--net-a")
    ap.add_argument("--net-b")
    ap.add_argument("--sha-a", default="")
    ap.add_argument("--sha-b", default="")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--lab")
    ap.add_argument("--herm")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return dict(gate=gate, child=child, pool=pool, post=post, resumetest=resumetest)[a.phase](a)


if __name__ == "__main__":
    sys.exit(main())
