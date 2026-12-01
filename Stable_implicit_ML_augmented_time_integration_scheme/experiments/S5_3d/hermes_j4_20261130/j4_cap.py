"""j4_cap.py -- S-cap (TO_LANE_051 section 2): capture, in a MARCHED corrected run, the states the solver visits.
New file; no existing file is edited (j4_sc / j4_sc5 / j4_sx / hn_inloop / eq_passes / v2_rec / v2_stageb and every
solver file are imported as they are).  Exit rule ON on every run.

  runs (9)   the corrector under ALT, gate 0.4, through its EXISTING child; the stencil is a LAUNCH VALUE:
               A-L1 -> S-cheap's child (j4_sc.run_child, arm C2: J4a's A-L1.npz)
               C-5  -> S-c5's child   (j4_sc5.run_child, arm K1: CF2's C-5.npz, tercile weight sets)
             on the fit rungs KHr_64 N 192, 203, 215 and TGVk0p2_64 N 147, 156, 165, and (diagnosis only, 'H' in every
             file, never in a fit) KHk0p0336_64 N 192;
             plus two plain HERM runs, scalars only, no array: KHk0p0336_64 N 192 and KHr_64 N 192 (hn_inloop's own
             path, arm HERM, the command the ladder j2r2 ran).
  capture    every third step (step % 3 == 0), the FIRST full attempt of the step (v2_rec.install, arm A's recorder,
             unchanged, with this file's pick): the first fire k_f, the plain pass k_f + 1, every later fire.  Per
             captured pass: the deployed d_k and d_(k-1) (the stencil's inputs as the solver feeds them), D_(k-1), the c
             applied, the iterate, u* of the step and d_tight (layout: README_CAP below; FROM_LANE_067 b).  Record only:
             one outer sch.step wrapper keeps the state the step returns (the accepted state, also when the step was
             redone in pieces).
  u*         after the march, on the live scheme, by arm A's route (v2_stageb.ustar, class M / L as S-X3), with its
             FULL log kept (ustar_log.jsonl: FROM_LANE_067 a); only when it gives no label, one more start: Newton from
             the state the step accepted, same settings (TO_LANE_052 rulings 1-2).  A step without a label writes no
             array (ruling 4).  d_tight = v2_unroll.phi_forward (tight solves).
  scalars    per captured step: |u_accepted - u*|_S and |u_start - u*|_S beside e_ref and the last residual norm of
             the attempt (steps.csv); per captured pass: r with both targets, u* - u - d_dep and u* - u - d_tight
             (records.csv).
  bytes      before the first array: the driver's estimate from the reference runs' passes.csv (refuse above 32 GB,
             exit 2); each child's actual bytes claimed from the job's ledger (done/bytes_ledger.json, flock): a claim
             that would pass 32 GB writes no array (reported).
  checks     gating: (1) the capture does not change the run: each captured run == the same arm's run on that rung in
             S-cheap (A-L1) / S-c5 (C-5), and each HERM run == the ladder's HERM run (j4_sx.identity: passes / pieces /
             steps CSVs without timing columns, the ledger, the errors); (2) at every captured fire the c recomputed
             OFFLINE (numpy, from the stored inputs) == the stored c to 1e-6 (relative, S-norm); (3) every stored field
             array finite.  Any failure: no DONE, exit 5.
Writes only NIGHT/cap/<AL1|C5>.  No pricing (the runs are the reference runs again; their prices exist).
    python j4_cap.py run ... --child sc|sc5|plain --every 3 --budget DIR [--held-out]          (child, one run)
    python j4_cap.py all   --night NIGHT --stencil A-L1|C-5 [--sc sc] [--sc5 sc5] [--j2 j2r2] [--cf CF] [--cf2 CF2]
                           [--smoke-only] [--cpus 16]                                                  (driver)
    python j4_cap.py check --dir CAPDIR --stencil A-L1|C-5 [--cf CF] [--cf2 CF2]          (checks 2, 3 of one folder)
    python j4_cap.py plan  --night NIGHT --stencil A-L1|C-5                            (prints the runs, writes nothing)"""
import argparse
import contextlib
import csv
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (no jax: j4_sx -> hn_inloop; the tree root and the solver folders on sys.path)
import j4_sc5 as SC5  # noqa: E402  (no jax at import)

SX, HI, J = SC.SX, SC.HI, SC.J
LABEL = "S-cap"
RULE = "exit rule ON"
FIT = [("KHr_64", 192), ("KHr_64", 203), ("KHr_64", 215), ("TGVk0p2_64", 147), ("TGVk0p2_64", 156), ("TGVk0p2_64", 165)]
H_RUNG = ("KHk0p0336_64", 192)                           # diagnosis only: 'H' in every file, never in a fit
CAP_RUNGS = FIT + [H_RUNG]
HERM_RUNGS = [("KHk0p0336_64", 192), ("KHr_64", 192)]    # plain HERM, scalars only
HELD = {H_RUNG[0]}
EVERY = 3
CAP_GB = 32.0
NPROC_MAX = 5                                            # host memory: <= 5 children at once (FROM_LANE_067 b)
SMOKE_CAP, SMOKE_CAP_STEPS, SMOKE_FROM = ("KHr_64", 215), 31, 21   # TO_LANE_052 ruling 5: steps 21, 24, 27, 30
SMOKE_LABEL_MIN = 3                                      # of the four: fewer labelled (either route) -> STOP
SMOKE_HERM, SMOKE_STEPS = ("KHr_64", 192), 7             # HERM's path, captured steps 0, 3, 6
C_TOL = 1e-6
STENCIL_ARM = {"A-L1": "C2", "C-5": "K1"}               # launch value -> the arm of S-cheap / S-c5 (their settings)
STENCIL_TAG = {"A-L1": "AL1", "C-5": "C5"}
AL1_SHA_PREFIX = "084780b8"
NVEC = 5 * 64 ** 3
S8, S4 = NVEC * 8, NVEC * 4
KINDS = ("first_fire", "plain_after", "later_fire")
FIELD_RE = re.compile(r"^(ustar|(d|c|e|u|dt|Dp)_\d\d)$")         # the stored FIELDS; every other key is a scalar
README_CAP = """S-cap capture (TO_LANE_051 section 2).  One npz per captured step (step % 3 == 0, first full attempt).
Passes: the first fire k_f, the plain pass k_f + 1, every later fire (ks, kinds).
  ustar        u* of the step (float64).  Only labelled steps have a file (TO_LANE_052 ruling 4); route and residual:
               ustar_rule (steps.csv: ustar_route present | newton_from_accepted, ustar_res_over_nu); the full log of
               the label route of every captured step: ustar_log.jsonl
  d_KK         the DEPLOYED d_k of pass KK, stored once per pass: every captured pass and every pass k - 1 of a fire.
               float64 when it is a fire's input (KK a fire or KK + 1 a fire), else float32 (slots_d, slots_f64)
  c_KK         the c the solver applied at fire KK (float32)
  e_KK         u* - u_KK at fire KK (float32: 7 digits of the error itself); the iterate u_KK = ustar - e_KK
  dt_KK        d_tight at the iterate of captured pass KK (v2_unroll.phi_forward, tight solves; float32)
  Dp_KK        D_(k-1) of pass KK, ONLY when it is not given by the rule below (Dprev_rule_ok_KK = 0)
  nd_KK        |d_k|_S the loop read (the nd handed to the stencil at a fire); fire_index_KK, tercile_KK, c42_KK (C-5)
Rule (checked in the job, flags Dprev_eq_dprev_KK / Dprev_rule_ok_KK): at a fire D_(k-1) = d_(k-1) (ALT: the pass before
a fire is plain); at k_f + 1: d_(k-1) = d_kf and D_(k-1) = d_kf + c_kf.  Iterate at k_f + 1: u_kf + d_kf + c_kf.
Targets: e_dep = u* - u - d_dep (what the solver's update leaves), e_tight = u* - u - d_tight (the stored records'
definition); r = |e - c|_S / |e|_S at a fire.  The scalars of records.csv / steps.csv are computed in the job from the
float64 host arrays.  heldout = 'H': diagnosis only, never in a fit.
"""


def say(m):
    print("[j4_cap %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ pure pieces
def pick_cap(att):
    """v2_rec pick: the first fire k_f, the plain pass k_f + 1 (if the attempt went on), every later fire"""
    P = att["passes"]
    F = [int(p["k"]) for p in P if p.get("net_on")]
    if not F:
        return []
    out = [F[0]] + ([F[0] + 1] if F[0] + 1 < len(P) else []) + F[1:]
    return sorted(set(out))


def want_every(every, first=0):
    return lambda st: st is not None and int(st) % int(every) == 0 and int(st) >= int(first or 0)


def kinds_of(ks, fires):
    f0 = fires[0] if fires else None
    return ["first_fire" if k == f0 else ("later_fire" if k in fires else "plain_after") for k in ks]


def d_slots(ks, fires):
    """the passes whose deployed d is stored (once): every captured pass and every k - 1 of a fire; -> {k: is_f64}"""
    sl = set(ks) | {k - 1 for k in fires}
    return {k: bool(k in fires or (k + 1) in fires) for k in sorted(sl)}


def bytes_step(ks, fires, labelled, nvec=NVEC):
    """the bytes one captured step writes (FROM_LANE_067 b); D_(k-1) stored only if its rule fails (not counted)"""
    s8, s4 = nvec * 8, nvec * 4
    if not fires:
        return 0
    b = sum(s8 if f64 else s4 for f64 in d_slots(ks, fires).values())
    b += len(fires) * s4                                 # c
    b += len(fires) * (s4 if labelled else s8)           # e (labelled) or u (unlabelled)
    b += len(ks) * s4                                    # d_tight
    b += s8 if labelled else 0                           # ustar
    return b


def bytes_step_max(ks, fires, nvec=NVEC):
    """the most a captured step can write: labelled (an unlabelled step writes no array: TO_LANE_052 ruling 4)"""
    return bytes_step(ks, fires, True, nvec)


def _truth(x):
    return str(x).strip() in ("1", "True", "true", "1.0")


def first_attempts(rows):
    """passes.csv rows -> {step: [rows of the first FULL attempt of that step]} (the 'solve' column is the attempt)"""
    first, att = {}, {}
    for r in rows:
        if r.get("kind") != "full":
            continue
        st = int(r["step"])
        first.setdefault(st, r["solve"])
        if r["solve"] == first[st]:
            att.setdefault(st, []).append(r)
    return att


def estimate_run(passes_csv, every=EVERY):
    """the capture of one rung predicted from a run's passes.csv (the reference run: check 1 makes it the same run)"""
    with open(passes_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    att = first_attempts(rows)
    out = dict(steps=0, steps_fired=0, records=0, fires=0, first_fires=0, plain_after=0, later_fires=0, bytes=0)
    for st, P in sorted(att.items()):
        if st % every:
            continue
        out["steps"] += 1
        F = [int(r["k"]) for r in P if _truth(r.get("net_on"))]
        ks = pick_cap(dict(passes=[dict(k=int(r["k"]), net_on=_truth(r.get("net_on"))) for r in P]))
        if not F:
            continue
        kk = kinds_of(ks, F)
        out["steps_fired"] += 1
        out["records"] += len(ks)
        out["fires"] += len(F)
        out["first_fires"] += kk.count("first_fire")
        out["plain_after"] += kk.count("plain_after")
        out["later_fires"] += kk.count("later_fire")
        out["bytes"] += bytes_step_max(ks, F)
    out["gb"] = out["bytes"] / 1e9
    return out


def fire_index_map(passes_csv):
    """{(step, k): global fire number (1-based, the order of the run's fires = Sc5Corr's log 'fire')} for the first full
    attempt of each step; every row with net_on counts, in file order"""
    with open(passes_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    first, n, out = {}, 0, {}
    for r in rows:
        if r.get("kind") == "full":
            first.setdefault(int(r["step"]), r["solve"])
        if _truth(r.get("net_on")):
            n += 1
            if r.get("kind") == "full" and r["solve"] == first.get(int(r["step"])):
                out[(int(r["step"]), int(r["k"]))] = n
    return out


def nrmS(a, w):
    """|a|_S = sqrt(sum_f w_f^2 sum a_f^2) (Prob3D.norm); w None: the plain 2-norm (the numpy toy)"""
    a = np.asarray(a, np.float64)
    if w is None or a.ndim < 2 or np.asarray(w).size != a.shape[0]:
        return math.sqrt(float(np.sum(a * a)))
    w2 = np.asarray(w, np.float64).reshape(-1) ** 2
    return math.sqrt(float(np.sum(w2 * np.sum(a.reshape(a.shape[0], -1) ** 2, axis=1))))


def c_al1(W, sigma, offs, d, dp):
    """numpy, OFFLINE: A-L1's c (j4_taskp.roll_fn / hn_inloop.lin_c_fn's formula, the 'max' scaling)"""
    d, dp = np.asarray(d, np.float64), np.asarray(dp, np.float64)
    sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
    b = sd[:, None, None, None]
    x = np.concatenate([d / b, dp / b], axis=0)
    c = np.zeros_like(d)
    j = 0
    for g in range(10):
        for ax, o in offs:
            xs = x[g] if ax is None else np.roll(x[g], -o, axis=ax)
            c = c + np.asarray(W)[:, j][:, None, None, None] * xs[None]
            j += 1
    return (np.asarray(sigma) * sd)[:, None, None, None] * c


def c_c5(Weff_b, w, offs, d, dp, nd):
    """numpy, OFFLINE: C-5's c with the weight set Weff_b (j4_sc5.smap's formula, the S-norm scaling)"""
    d, dp = np.asarray(d, np.float64), np.asarray(dp, np.float64)
    w = np.asarray(w, np.float64).reshape(-1)
    sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
    bb = sd[:, None, None, None]
    x = np.concatenate([d / bb, dp / bb], axis=0)
    a = w * sd / float(nd)
    s = float(nd) / w
    c = np.zeros_like(d)
    j = 0
    for g in range(10):
        for ax, o in offs:
            xs = x[g] if ax is None else np.roll(x[g], -o, axis=ax)
            c = c + (np.asarray(Weff_b)[:, j] * a[g % 5])[:, None, None, None] * xs[None]
            j += 1
    return s[:, None, None, None] * c


def cmap_of(stencil, cf=None, cf2=None):
    """the offline map of a stencil, from its file: f(z, k) -> c at fire k of the npz z"""
    if stencil == "A-L1":
        st = SC.load_stencil("A-L1", cf)
        return lambda z, k: c_al1(st["W"], st["sigma"], st["offs"], z["d_%02d" % k], z["d_%02d" % (k - 1)])
    if stencil == "C-5":
        st = SC5.load_stencil5("C-5", cf2)

        def f(z, k):
            b = int(z["tercile_%02d" % k])
            if not 0 <= b < st["nb"]:
                raise ValueError("fire %d: no tercile stored (%d)" % (k, b))
            return c_c5(st["Weff"][b], z["w"], st["offs"], z["d_%02d" % k], z["d_%02d" % (k - 1)], float(z["nd_%02d" % k]))
        return f
    raise SystemExit("j4_cap: stencil %r is not A-L1 or C-5" % stencil)


def is_field(key):
    return bool(FIELD_RE.match(key))


def check_file(p, cmap, tol=C_TOL):
    """checks 2 and 3 of one npz: every stored field array finite; at every fire the offline c == the stored c"""
    z = np.load(p, allow_pickle=False)
    w = z["w"] if "w" in z.files and z["w"].size else None
    if w is not None and not np.all(np.isfinite(w)):
        w = None
    out = dict(file=os.path.basename(p), finite=True, nonfinite=[], fires=[], c_max_rel=0.0, c_ok=True)
    for k in z.files:
        if is_field(k) and not (np.issubdtype(z[k].dtype, np.floating) and np.all(np.isfinite(z[k]))):
            out["finite"] = False
            out["nonfinite"].append(k)
    for k in [int(x) for x in np.asarray(z["fires"]).reshape(-1)]:
        try:
            c_off = cmap(z, k)
            cs = np.asarray(z["c_%02d" % k], np.float64)
            rel = nrmS(c_off - cs, w) / max(nrmS(cs, w), 1e-300)
        except Exception as ex:                          # noqa: BLE001  a fire that cannot be recomputed fails
            rel, why = float("inf"), "%s: %s" % (type(ex).__name__, str(ex)[:200])
            out.setdefault("why", []).append(why)
        out["fires"].append(dict(k=k, rel=rel))
        out["c_max_rel"] = max(out["c_max_rel"], rel)
        out["c_ok"] = out["c_ok"] and rel <= tol
    out["ok"] = out["finite"] and out["c_ok"]
    return out


def check_dir(capdir, cmap, tol=C_TOL):
    files = sorted(f for f in os.listdir(capdir) if f.startswith("step") and f.endswith(".npz")) if os.path.isdir(capdir) else []
    rows = [check_file(os.path.join(capdir, f), cmap, tol) for f in files]
    fires = sum(len(r["fires"]) for r in rows)
    return dict(dir=capdir, files=len(rows), fires=fires, finite=all(r["finite"] for r in rows),
                c_ok=all(r["c_ok"] for r in rows), c_max_rel=max([r["c_max_rel"] for r in rows] or [0.0]),
                bad=[r for r in rows if not r["ok"]][:20], ok=all(r["ok"] for r in rows), tol=tol)


# ================================================================================================ the byte ledger
@contextlib.contextmanager
def _locked(path):
    import fcntl
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def claim(ledger, key, nbytes, cap_gb=CAP_GB):
    """claim nbytes for key (a run folder) from the job's ledger: refused if the job's total would pass cap_gb.
    A key claimed again replaces its old claim.  -> (granted, total_bytes_after)"""
    with _locked(ledger):
        led = J.rjson(ledger, {}) or {}
        others = sum(v for k, v in led.items() if k != key)
        if others + int(nbytes) > cap_gb * 1e9:
            return False, others
        led[key] = int(nbytes)
        tmp = ledger + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(led, fh, indent=1, sort_keys=True)
        os.replace(tmp, ledger)
        return True, others + int(nbytes)


# ================================================================================================ capture (child)
def _host(a):
    return None if a is None else np.asarray(a, dtype=np.float64)


def install_acc(K, BOX):
    """record only: an outer sch.step wrapper that keeps the state the step RETURNS (the accepted state, full or
    pieces) in the v2_rec capture of the same step call (matched by v2_rec's own step-call counter)"""
    ACC = dict(err=[], kept=0)
    inst0 = K.install

    def install_(sch, rec, *aa, **kw):
        out = inst0(sch, rec, *aa, **kw)
        s = out if out is not None else sch
        step0 = s.step

        def step(S, dt, tight=False):
            res = step0(S, dt, tight=tight)
            try:
                if BOX["caps"]:
                    key = next(reversed(BOX["caps"]))
                    cap = BOX["caps"][key]
                    if cap.get("n_step_call") == BOX["n_step_calls"] and "u_acc" not in cap:
                        S2 = res[0] if isinstance(res, tuple) else res
                        cap["u_acc"] = _host(S2["u"])
                        ACC["kept"] += 1
            except Exception as ex:                      # noqa: BLE001  record only: never breaks the run
                if len(ACC["err"]) < 20:
                    ACC["err"].append("%s: %s" % (type(ex).__name__, str(ex)[:300]))
            return res
        s.step = step
        return out
    K.install = install_
    return ACC


def _jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))


def start_of(cap):
    """the start of the present route (S-X3's): the attempt's last state"""
    ks = sorted(cap["keep"])
    return cap["u_last"] if cap["u_last"] is not None else (cap["keep"][ks[-1]]["u"] if ks else cap["u0"])


def label_two_routes(cap, present, newton_from):
    """TO_LANE_052 rulings 1-2: the present route (arm A's v2_stageb.ustar, class M / L as S-X3); only when it gives no
    label, ONE more start: Newton from the state the step accepted (cap['u_acc']: the full step's end state, or the
    pieces' result), same iteration cap and tolerance (the label criterion is unchanged).  When that state is bit for
    bit the start the present route's Newton already used (an accepted full step: u_acc == u_last), the extra start
    would repeat the same computation: it is not run and the log says so.  -> (u* or None, info with route, rule)"""
    us, ui = present(cap)
    ui = dict(ui, route="present" if us is not None else None)
    if us is not None:
        return us, ui
    ua = cap.get("u_acc")
    if ua is None:
        ui["extra"] = dict(run=False, why="no accepted state kept")
        return None, ui
    s0 = start_of(cap)
    if s0 is not None and np.array_equal(ua, s0) and "newton" in (ui.get("log") or {}):
        ui["extra"] = dict(run=False, why="the accepted state is the start the present route's Newton used (same cap, "
                                          "same tolerance): the same computation")
        return None, ui
    u2, xi = newton_from(cap, ua)
    ui["extra"] = dict(xi, run=True, start=("pieces' result" if cap["outcome"] != "accepted" else "accepted state"))
    if u2 is None:
        return None, ui
    ui.update(route="newton_from_accepted", method="newton", rule="newton_1e-11_from_accepted", label_ok=True,
              res_over_nu=xi.get("res_over_nu"))
    return u2, ui


def label_real(sch):
    """arm A's route (v2_stageb.ustar, S-X3's call) + the extra Newton start of TO_LANE_052, and d_tight
    (v2_unroll.phi_forward) on the live scheme"""
    import v2_unroll as U
    import v2_ops3d as O
    import v2_stageb as VS
    import n2d3_names as NM
    from v2_guard import scheme_guarded
    ops, C = O.Ops3D(sch), U.scheme_constants()

    def sj_of(cap):
        if "_Sj" not in cap:
            S = {k: np.asarray(v) for k, v in cap["S"].items() if k != "t"}
            Sj = {k: VS.ops_dev(v) for k, v in S.items()}
            Sj["t"] = cap["S"]["t"]
            cap["_Sj"] = Sj
        return cap["_Sj"]

    def present(cap):
        Sj = sj_of(cap)
        cls = "M" if cap["outcome"] == "accepted" else "L"
        try:
            us, ui = VS.ustar(ops, C, sch, Sj, cap["h"], VS.ops_dev(start_of(cap)), cls, cap["nu"])
        except Exception as ex:                          # noqa: BLE001  recorded: the route gave no label
            return None, dict(method=None, rule=None, label_ok=False, res_over_nu=None, cls=cls,
                              raised="%s: %s" % (type(ex).__name__, str(ex)[:300]))
        ui = dict(ui, cls=cls)
        ok = us is not None and VS.label_ok(ui)
        return (np.asarray(us, np.float64) if ok else None), ui

    def newton_from(cap, u0):
        """v2_stageb.ustar's Newton, unchanged settings: exact J.f, tight solves, warm start off, NEWTON_TOL, maxit 20,
        rtol 1e-10; converged = |Phi(u) - u| <= NEWTON_TOL (1 + |u|) (rhem3.fixed_point_full_nk)"""
        Sj = sj_of(cap)
        t0 = time.time()
        keep = (sch._fcache, sch.o.get("jf"))
        try:
            with scheme_guarded(sch, dict(solve_tol=O.TIGHT, warm_start="off")):
                sch._fcache, sch.o["jf"] = None, NM.NEWTON_JF
                try:
                    u2, info = sch.fixed_point_full_nk(Sj, cap["h"], VS.ops_dev(u0), tol=float(NM.NEWTON_TOL), maxit=20,
                                                       rtol=1e-10)
                finally:
                    sch._fcache, sch.o["jf"] = keep
        except Exception as ex:                          # noqa: BLE001
            return None, dict(status="raised %s: %s" % (type(ex).__name__, str(ex)[:200]), wall_s=time.time() - t0)
        xi = dict(status="converged" if info.get("converged") else info.get("reason", "maxit"), res=info.get("res"),
                  its=info.get("its"), gmres=info.get("gmres"), wall_s=time.time() - t0)
        if not info.get("converged"):
            return None, xi
        try:
            xi["res_over_nu"] = float(U.wnorm(U.phi_forward(ops, C, Sj, cap["h"], u2)[1], ops.w)) / float(cap["nu"])
        except Exception as ex:                          # noqa: BLE001
            xi["res_over_nu"] = None
            xi["res_note"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
        return np.asarray(u2, np.float64), xi

    def label(cap):
        return label_two_routes(cap, present, newton_from)

    def tight(cap, u):
        return np.asarray(U.phi_forward(ops, C, cap["_Sj"], cap["h"], VS.ops_dev(u))[1], np.float64)
    return label, tight


def step_scalars(cap, us, ui, w):
    P = cap["passes"]
    last = P[-1] if P else {}
    fires = [int(p["k"]) for p in P if p.get("net_on")]
    row = dict(step=None, n_step_call=cap.get("n_step_call"), attempt=cap.get("attempt"), outcome=cap["outcome"],
               reason=cap.get("reason"), accepted_by=("full" if cap["outcome"] == "accepted" else "pieces"),
               h=cap["h"], dt=cap.get("dt"), nu=cap["nu"], e_ref=cap.get("e_ref"), passes=len(P), fires=len(fires),
               first_fire_k=(fires[0] if fires else None), last_res=last.get("nds"), last_q=last.get("q"),
               q1=(P[1].get("q") if len(P) > 1 else None), label_ok=int(us is not None), ustar_cls=ui.get("cls"),
               ustar_route=ui.get("route"), ustar_method=ui.get("method"), ustar_rule=ui.get("rule"),
               ustar_res_over_nu=ui.get("res_over_nu"), ustar_wall_s=ui.get("wall_s"),
               ustar_extra_run=int(bool((ui.get("extra") or {}).get("run"))),
               ustar_extra_status=(ui.get("extra") or {}).get("status") or (ui.get("extra") or {}).get("why"),
               u_acc_found=int(cap.get("u_acc") is not None))
    if cap.get("u_acc") is not None and cap.get("u_last") is not None and cap["outcome"] == "accepted":
        row["u_acc_eq_u_last"] = int(np.array_equal(cap["u_acc"], cap["u_last"]))
    if us is not None:
        ea = nrmS(cap["u_acc"] - us, w) if cap.get("u_acc") is not None else None
        es = nrmS(cap["u0"] - us, w) if cap.get("u0") is not None else None
        el = nrmS(cap["u_last"] - us, w) if cap.get("u_last") is not None else None
        er, lr = cap.get("e_ref"), last.get("nds")
        row.update(err_accepted=ea, err_start=es, err_last_iterate=el,
                   err_accepted_over_e_ref=(ea / er if ea is not None and er else None),
                   err_accepted_over_last_res=(ea / lr if ea is not None and lr else None),
                   err_start_over_e_ref=(es / er if es is not None and er else None),
                   err_start_over_last_res=(es / lr if es is not None and lr else None))
    return row


def capture_step(cap, us, tight, w, fire_ix=None, fire_log=None, step=None):
    """-> (arrays to write, record rows, scalars of the file) of one captured step"""
    P, keep = cap["passes"], cap["keep"]
    fires = [int(p["k"]) for p in P if p.get("net_on")]
    ks = sorted(keep)
    if not fires or not ks:
        return {}, [], {}
    kinds = kinds_of(ks, fires)
    slots = d_slots(ks, fires)
    kf = fires[0]
    arr, rows = {}, []
    sc = dict(step=int(step), ks=np.array(ks, np.int64), kinds=np.array(kinds), fires=np.array(fires, np.int64),
              slots_d=np.array(sorted(slots), np.int64), slots_f64=np.array([slots[k] for k in sorted(slots)]),
              h=np.float64(cap["h"]), dt=np.float64(cap.get("dt") if cap.get("dt") is not None else np.nan),
              nu=np.float64(cap["nu"]), e_ref=np.float64(cap["e_ref"] if cap.get("e_ref") is not None else np.nan),
              w=(np.asarray(w, np.float64) if w is not None else np.zeros(0)), label_ok=np.int64(us is not None),
              outcome=np.array(cap["outcome"]), first_fire_k=np.int64(kf))
    for k in sorted(slots):                              # the deployed d of every slot, once
        src = keep[k]["d"] if k in keep else (keep[k + 1]["d_prev"] if (k + 1) in keep else None)
        if src is None:
            raise RuntimeError("step %s: d of pass %d is not held (v2_rec keeps d_prev of the passes it picked)" % (step, k))
        arr["d_%02d" % k] = np.asarray(src, np.float64 if slots[k] else np.float32)
    if us is not None:
        arr["ustar"] = np.asarray(us, np.float64)
    for k, kind in zip(ks, kinds):
        kp = keep[k]
        u, d, c = kp["u"], kp["d"], kp.get("c")
        dt = tight(cap, u)
        arr["dt_%02d" % k] = np.asarray(dt, np.float32)
        sc["nd_%02d" % k] = np.float64(P[k].get("nd"))
        if kind == "plain_after":
            ref = keep[kf]["d"] + keep[kf]["c"]
            rule = bool(np.array_equal(kp["d_prev"], keep[kf]["d"]) and np.array_equal(kp["D_prev"], ref))
            eqd = bool(np.array_equal(kp["D_prev"], kp["d_prev"]))
            sc["iterate_chain_ok_%02d" % k] = np.int64(np.array_equal(u, keep[kf]["u"] + ref))
        else:
            eqd = bool(np.array_equal(kp["D_prev"], kp["d_prev"]))
            rule = eqd
        sc["Dprev_eq_dprev_%02d" % k] = np.int64(eqd)
        sc["Dprev_rule_ok_%02d" % k] = np.int64(rule)
        if not rule:
            arr["Dp_%02d" % k] = np.asarray(kp["D_prev"], np.float64)
        if k in fires:
            arr["c_%02d" % k] = np.asarray(c, np.float32)
            arr["e_%02d" % k] = np.asarray(us - u, np.float32)
            fi = (fire_ix or {}).get((int(step), k))
            sc["fire_index_%02d" % k] = np.int64(fi if fi is not None else -1)
            lg = (fire_log or {}).get(fi) if fi is not None else None
            sc["tercile_%02d" % k] = np.int64(int(lg["tercile"]) if lg and lg.get("tercile") not in (None, "") else -1)
            sc["c42_%02d" % k] = np.float64(float(lg["c42"]) if lg and lg.get("c42") not in (None, "") else np.nan)
            sc["log_match_%02d" % k] = np.int64(bool(lg) and int(float(lg["it"])) == k and
                                                abs(float(lg["nd"]) - float(P[k].get("nd"))) <= 1e-15 * float(P[k].get("nd")))
        p = P[k]
        row = dict(step=step, k=k, kind=kind, outcome=cap["outcome"], reason=cap.get("reason"), q=p.get("q"),
                   q_d=p.get("q_d"), q_gate=p.get("q_gate"), net_on=int(bool(p.get("net_on"))), nd_loop=p.get("nd"),
                   nd_stop=p.get("nds"), norm_d_dep=nrmS(d, w), norm_d_tight=nrmS(dt, w),
                   c7_rel=float(np.linalg.norm(dt - d) / max(np.linalg.norm(d), 1e-300)),
                   Dprev_eq_dprev=int(eqd), Dprev_rule_ok=int(rule), label_ok=int(us is not None))
        if k in fires:
            row.update(norm_c=nrmS(c, w), fire_index=int(sc["fire_index_%02d" % k]), tercile=int(sc["tercile_%02d" % k]),
                       c42=float(sc["c42_%02d" % k]))
        if us is not None:
            e_dep, e_tight = us - u - d, us - u - dt
            row.update(norm_e_dep=nrmS(e_dep, w), norm_e_tight=nrmS(e_tight, w), norm_ustar_minus_u=nrmS(us - u, w))
            if k in fires:
                row.update(r_dep=nrmS(e_dep - c, w) / max(row["norm_e_dep"], 1e-300),
                           r_tight=nrmS(e_tight - c, w) / max(row["norm_e_tight"], 1e-300))
        rows.append(row)
    return arr, rows, sc


def read_fire_log(d):
    p = os.path.join(d, "sc5_fires.csv")
    rows = SC5.read_fires(p)
    if not rows:
        return None
    return {int(r["fire"]): r for r in rows}


def after_march(a, BOX, ACC, d, label_fn=None, tight_fn=None, write=True):
    """u*, d_tight, the scalars and the arrays of every captured step; the byte claim BEFORE the first array"""
    capdir = os.path.join(d, "cap")
    os.makedirs(capdir, exist_ok=True)
    held = "H" if a.held_out else ""
    meta = dict(case=a.case, N=int(a.N), arm=a.arm, child=a.child, stencil=getattr(a, "stencil", None) or "", heldout=held,
                exit=a.exit, rule=RULE)
    stat = dict(meta, want_every=int(a.every), got=sorted(BOX["caps"]), rec_err=BOX["err"], acc_err=ACC["err"],
                acc_kept=ACC["kept"], ok=False)
    if held:
        for p in (d, capdir):
            with open(os.path.join(p, "HELD_OUT_H.txt"), "w") as fh:
                fh.write("%s is HELD OUT (H): diagnosis only; the records of this folder never enter a fit (TO_LANE_051 "
                         "section 2).\n" % a.case)
    if BOX["sch"] is None:
        stat["why"] = "no scheme captured"
        return stat
    if label_fn is None:
        label_fn, tight_fn = label_real(BOX["sch"])
    w = BOX["caps"][next(iter(BOX["caps"]))]["w"] if BOX["caps"] else None
    pcsv = os.path.join(d, "passes.csv")
    fire_ix = fire_index_map(pcsv) if (a.child != "plain" and os.path.exists(pcsv)) else {}
    fire_log = read_fire_log(d) if a.child == "sc5" else None
    steps, recs, files, logs = [], [], [], []
    for n in sorted(BOX["caps"]):
        cap = BOX["caps"][n]
        us, ui = label_fn(cap)
        logs.append(dict(meta, step=n, ui=_jsonable({k: v for k, v in ui.items() if k != "series"})))
        row = dict(meta, **step_scalars(cap, us, ui, w))
        row["step"] = n
        steps.append(row)
        if a.child == "plain" or us is None:            # TO_LANE_052 ruling 4: no label -> no array (scalars + log only)
            cap.pop("_Sj", None)
            continue
        arr, rr, sc = capture_step(cap, us, tight_fn, w, fire_ix, fire_log, step=n)
        cap.pop("_Sj", None)
        recs += [dict(meta, **r) for r in rr]
        if arr:
            files.append((n, arr, sc))
    nbytes = sum(sum(v.nbytes for v in arr.values()) for _, arr, _ in files)
    granted, total = (claim(os.path.join(a.budget, "bytes_ledger.json"), os.path.realpath(d), nbytes, a.cap_gb)
                      if (write and nbytes) else (True, None))
    rep = dict(meta, steps=len(steps), files=len(files), records=len(recs), bytes=nbytes, gb=nbytes / 1e9,
               granted=granted, job_total_bytes_after=total, cap_gb=a.cap_gb,
               rule="the job's bytes (all runs, smoke included) may not pass %.0f GB; computed before the first array"
                    % a.cap_gb)
    print("[j4_cap] SIZE (before the first array): %s" % json.dumps(rep, default=str), flush=True)
    J.wjson(os.path.join(capdir, "size_report.json"), rep)
    HI._wcsv(os.path.join(capdir, "steps.csv"), steps or [dict(meta, empty=1)])
    HI._wcsv(os.path.join(capdir, "records.csv"), recs or [dict(meta, empty=1)])
    with open(os.path.join(capdir, "ustar_log.jsonl"), "w") as fh:
        for x in logs:
            fh.write(json.dumps(x, default=str) + "\n")
    with open(os.path.join(capdir, "README.txt"), "w") as fh:
        fh.write(README_CAP)
    stat.update(size=rep, labelled=sum(int(r["label_ok"]) for r in steps), steps=len(steps), records=len(recs))
    if not granted:
        stat["why"] = "the byte claim would pass %.0f GB: no array written" % a.cap_gb
        J.wjson(os.path.join(capdir, "cap_stat.json"), stat)
        return stat
    if write:
        for n, arr, sc in files:
            np.savez(os.path.join(capdir, "step%05d.npz" % n), heldout=np.array(held), case=np.array(a.case),
                     N=np.int64(a.N), arm=np.array(a.arm), stencil=np.array(meta["stencil"]),
                     **sc, **{"ustar_rule": np.array(str(next((l["ui"].get("rule") for l in logs if l["step"] == n), "")))},
                     **arr)
    stat["ok"] = not BOX["err"] and not ACC["err"]
    J.wjson(os.path.join(capdir, "cap_stat.json"), stat)
    return stat


def run_child(a):
    import hl_driver as D
    D.code_paths()
    import nof_core as K
    import v2_rec as R
    BOX = R.install(K, want_every(a.every, a.steps_from), pick=(None if a.child == "plain" else pick_cap))
    ACC = install_acc(K, BOX)
    if a.child == "sc":
        rc = SC.run_child(a)                             # S-cheap's child, unchanged (A-L1, arm C2's settings)
    elif a.child == "sc5":
        rc = SC5.run_child(a)                            # S-c5's child, unchanged (C-5, arm K1's settings)
    else:
        rc = HI.run_one(a)                               # hn_inloop's own path (plain HERM: the ladder's command)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    try:
        st = after_march(a, BOX, ACC, d)
    except Exception as ex:                              # noqa: BLE001  recorded: the run itself is not lost
        st = dict(ok=False, why="raised %s: %s" % (type(ex).__name__, str(ex)[:300]))
        os.makedirs(os.path.join(d, "cap"), exist_ok=True)
        J.wjson(os.path.join(d, "cap", "cap_stat.json"), st)
    say("capture %s N %s: %s" % (a.case, a.N, {k: st.get(k) for k in ("ok", "steps", "labelled", "records", "why")}))
    return rc


# ================================================================================================ driver
def tag_stencil(stencil):
    if stencil not in STENCIL_ARM:
        raise SystemExit("j4_cap: the stencil (launch value) is A-L1 or C-5 (got %r)" % stencil)
    return STENCIL_TAG[stencil]


def job_dir(a):
    return os.path.join(a.night, "cap", tag_stencil(a.stencil))


def arm_tag(aid):
    """S-cheap's tag_of with S-c5's arm table (C2 -> C2_AL1_ALT_g0p4_exiton, K1 -> K1_C5_ALT_g0p4_exiton)"""
    with SC._swapped(ARM=SC5.arm5()):
        return SC.tag_of(aid)


def child_of(a, H, case, N, max_steps=None, plain=False, steps_from=None):
    """(cmd, env, base) of one run: S-cheap's / S-c5's / hn_inloop's command, this file as the script"""
    if plain:
        cmd, env, base = SC.cmd_of(a, H, case, N, max_steps=max_steps, plain="HERM")
        child = "plain"
    elif a.stencil == "A-L1":
        cmd, env, base = SC.cmd_of(a, H, case, N, aid="C2", max_steps=max_steps)
        child = "sc"
    else:
        with SC._swapped(ARM=SC5.arm5()):               # S-c5's own way: its arm table in S-cheap's names
            cmd, env, base = SC5.cmd_of5(a, H, case, N, aid="K1", max_steps=max_steps)
        child = "sc5"
    cmd = list(cmd)
    cmd[2] = os.path.join(CODE, "j4_cap.py")
    cmd += ["--child", child, "--every", str(EVERY), "--budget", os.path.join(H, "done"), "--cap-gb", str(CAP_GB)]
    if case in HELD:
        cmd += ["--held-out"]
    if steps_from:
        cmd += ["--steps-from", str(int(steps_from))]
    return cmd, env, base


def plan(a, H):
    out = []
    for c, N in CAP_RUNGS:
        cmd, env, base = child_of(a, H, c, N)
        out.append(("cap_%s_%s_N%04d" % (STENCIL_TAG[a.stencil], c, N), "cap", c, N, cmd, env, base))
    for c, N in HERM_RUNGS:
        cmd, env, base = child_of(a, H, c, N, plain=True)
        out.append(("herm_%s_N%04d" % (c, N), "HERM", c, N, cmd, env, base))
    return out


def cap_run_dir(base, case, N, smoke=False):
    """the attempt folder of a run that finished its capture (cap/cap_stat.json), the latest; None if none"""
    import glob
    import hl_driver as D
    dirs = [D.run_folder(t, HI.ARM, case, N) + ("_smoke" if smoke else "") for t in sorted(glob.glob(os.path.join(base, "a*")))]
    ok = [x for x in dirs if os.path.exists(os.path.join(x, "hl_records", "runs.csv"))
          and os.path.exists(os.path.join(x, "cap", "cap_stat.json"))]
    return ok[-1] if ok else None


def ref_dir(a, case, N, plain=False):
    """the reference run of check 1 (read only): the ladder's HERM (plain), S-cheap's C2 (A-L1), S-c5's K1 (C-5)"""
    if plain:
        return SX.j2_run(a, "HERM", case, N)
    sub = a.sc if a.stencil == "A-L1" else a.sc5
    return HI.run_dir(SX.base_of(os.path.join(a.night, sub), arm_tag(STENCIL_ARM[a.stencil])), case, N)


def reads(a):
    n = a.night
    return [n, os.path.join(n, "cap"), os.path.join(n, a.sc), os.path.join(n, a.sc5), os.path.join(n, a.j2),
            os.path.join(n, "lin"), os.path.join(n, "j4a"), SC.cf_dir(a), os.path.join(n, "af"), SC5.cf2_dir(a)]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if not h.startswith(os.path.realpath(os.path.join(a.night, "cap")) + os.sep):
        say("STOP: the output folder %s is not under NIGHT/cap" % H)
        raise SystemExit(2)


def stencil_guard(a):
    """A-L1: J4a's file, sha256 084780b8...; C-5: S-c5's own guard (full sha256 + the tercile edges).  exit 2"""
    if a.stencil == "A-L1":
        p = os.path.join(SC.cf_dir(a), "W", "A-L1.npz")
        sha = SC.sha256(p) if os.path.exists(p) else None
        if not sha or not sha.startswith(AL1_SHA_PREFIX):
            say("STOP: %s is not J4a's A-L1 (sha256 %s, required %s...)" % (p, sha, AL1_SHA_PREFIX))
            raise SystemExit(2)
        st = SC.load_stencil("A-L1", SC.cf_dir(a))
    else:
        st = SC5.load_stencil5("C-5", SC5.cf2_dir(a))
    return dict(stencil=a.stencil, path=st["path"], sha256=st["sha256"], n_off=len(st["offs"]))


def refs_and_estimate(a, H):
    """check-1 references present for every run (else STOP 2) and the byte estimate from the capture rungs' reference
    passes.csv (STOP 2 above 32 GB).  done/bytes_estimate.json"""
    rows, miss = [], []
    for c, N in CAP_RUNGS:
        r = ref_dir(a, c, N)
        p = r and os.path.join(r, "passes.csv")
        if not p or not os.path.exists(p):
            miss.append("%s N %d (%s)" % (c, N, r))
            continue
        e = estimate_run(p)
        rows.append(dict(case=c, N=N, heldout=("H" if c in HELD else ""), ref=r, **e))
    for c, N in HERM_RUNGS:
        r = ref_dir(a, c, N, plain=True)
        if not r or not os.path.exists(os.path.join(r, "passes.csv")):
            miss.append("HERM %s N %d (%s)" % (c, N, r))
    if miss:
        say("STOP: the reference runs of check 1 are missing: %s" % miss)
        raise SystemExit(2)
    tot = sum(r["bytes"] for r in rows)
    smoke_b = max([r["bytes"] / max(r["steps"], 1) for r in rows] or [0]) * 4
    est = dict(rows=rows, total_bytes=tot, total_gb=tot / 1e9, smoke_gb_max=smoke_b / 1e9, cap_gb=CAP_GB,
               ok=(tot + smoke_b) <= CAP_GB * 1e9, rule="per captured step the bytes of a labelled step (an unlabelled one writes none) "
               "(FROM_LANE_067 b); the reference run is this run (check 1)")
    J.wjson(os.path.join(H, "done", "bytes_estimate.json"), est)
    HI._wcsv(os.path.join(H, "report", "cap_bytes_estimate.csv"), rows)
    say("byte estimate: %.2f GB (+ smoke <= %.2f GB), cap %.0f GB" % (est["total_gb"], est["smoke_gb_max"], CAP_GB))
    if not est["ok"]:
        say("STOP: the estimate is above %.0f GB: nothing run" % CAP_GB)
        raise SystemExit(2)
    return est


def _cmap(a):
    return cmap_of(a.stencil, SC.cf_dir(a), SC5.cf2_dir(a))


def _peak(case, N, d, rc):
    try:
        r, _ = SC.J8.checks_of(None, case, HI.ARM, N, d, rc, True)
    except Exception as ex:                              # noqa: BLE001
        r = dict(failed=["checks raised %s: %s" % (type(ex).__name__, ex)], peak_bytes=None)
    return r


def smoke(a, H):
    """TO_LANE_052 ruling 5: the capture child on KHr_64 N 215, 31 steps, capturing steps 21, 24, 27, 30: at least 3 of
    the 4 labelled (either route), checks 2 and 3 on what it wrote, at least one captured fire; else STOP before the runs
    (its ustar_log.jsonl stays in its run folder, named in smoke_FAILED.json).  Beside it HERM's path on KHr_64 N 192, 7
    steps (scalars).  The prefix against the reference run is recorded (not gating)"""
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    res, ok, procs = dict(tree_commit=J.tree(), runs=[]), True, []
    for key, (c, N), plain, ms, sf in (("cap", SMOKE_CAP, False, SMOKE_CAP_STEPS, SMOKE_FROM),
                                       ("herm", SMOKE_HERM, True, SMOKE_STEPS, 0)):
        cmd, env, base = child_of(a, H, c, N, max_steps=ms, plain=plain, steps_from=sf)
        lg = open(os.path.join(H, "log", "smoke_%s.log" % key), "a")
        procs.append((key, c, N, plain, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    cmap = _cmap(a)
    peaks = []
    for key, c, N, plain, cmd, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, c, N) + "_smoke"
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = _peak(c, N, d, rc)
        peaks.append(r.get("peak_bytes") or 0)
        g = bool(J.nof_accept(d, rc)[0] and st.get("ok"))
        row = dict(run=key, case=c, N=N, rc=rc, dir=d, cap_ok=st.get("ok"), steps=st.get("steps"),
                   labelled=st.get("labelled"), records=st.get("records"), why=st.get("why"), failed=r.get("failed"))
        if not plain:
            ch = check_dir(os.path.join(d, "cap"), cmap)
            sr = HI._rcsv(os.path.join(d, "cap", "steps.csv")) if os.path.exists(os.path.join(d, "cap", "steps.csv")) else []
            lab = {int(x["step"]): int(x["label_ok"]) for x in sr if x.get("step") not in (None, "")}
            want = list(range(SMOKE_FROM, SMOKE_CAP_STEPS, EVERY))
            nl = sum(lab.get(s_, 0) for s_ in want)
            row.update(check23=ch, label_steps=want, labelled_of_four=nl, label_by_step=lab,
                       ustar_log=os.path.join(d, "cap", "ustar_log.jsonl"),
                       label_gate="%d of %d labelled (need >= %d)" % (nl, len(want), SMOKE_LABEL_MIN))
            g = g and ch["ok"] and ch["fires"] >= 1 and nl >= SMOKE_LABEL_MIN
        try:
            row["prefix_vs_reference"] = SX.prefix_compare(ref_dir(a, c, N, plain=plain), d)
        except Exception as ex:                          # noqa: BLE001  record only
            row["prefix_vs_reference"] = dict(ok=None, why="%s: %s" % (type(ex).__name__, str(ex)[:200]))
        row["ok"] = g
        ok = ok and g
        res["runs"].append(row)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None)
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s" % ("OK" if ok else "STOP"))
    return res


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = max(1, min(nproc, NPROC_MAX, int(a.cpus)))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes (host memory: <= %d)" % (mf, nproc, NPROC_MAX))
    tasks = []
    for i, (tid, kind, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: cap_run_dir(base, c, N) is not None))
    return cs.run_dag(H, tasks, nproc, "S-cap, %d runs" % len(tasks))


def tables(a, H):
    """the three gating checks per run, the run table, all steps / records together.  -> list of failures"""
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    cmap = _cmap(a)
    runs_, steps, recs, bad = [], [], [], []
    for tid, kind, c, N, cmd, env, base in plan(a, H):
        plain = kind == "HERM"
        d = cap_run_dir(base, c, N)
        row = dict(run=tid, case=c, N=N, arm=("HERM" if plain else STENCIL_ARM[a.stencil]),
                   stencil=("" if plain else a.stencil), heldout=("H" if c in HELD else ""), rule=RULE, dir=d)
        if d is None:
            row.update(ok=False, why="no finished run")
            bad.append(tid + ": no finished run")
            runs_.append(row)
            continue
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = ref_dir(a, c, N, plain=plain)
        idn = SX.identity(r, d)                          # r4.cmp_dirs (passes / pieces / steps, ledger) + the errors
        pc = (idn.get("passes.csv") or {}).get("identical")
        row.update(reference=r, check1_identity=bool(idn.get("ok")), check1_passes_csv_identical=pc,
                   check1_detail=json.dumps(idn, default=str)[:1500], cap_ok=st.get("ok"), why=st.get("why"),
                   steps=st.get("steps"), labelled=st.get("labelled"), records=st.get("records"),
                   gb=(st.get("size") or {}).get("gb"), granted=(st.get("size") or {}).get("granted"))
        g = bool(idn.get("ok")) and pc is True and bool(st.get("ok"))
        if not plain:
            ch = check_dir(os.path.join(d, "cap"), cmap)
            row.update(files=ch["files"], fires=ch["fires"], check2_c_ok=ch["c_ok"], check2_c_max_rel=ch["c_max_rel"],
                       check3_finite=ch["finite"])
            g = g and ch["ok"] and bool((st.get("size") or {}).get("granted"))
            J.wjson(os.path.join(d, "cap", "checks23.json"), ch)
        row["ok"] = g
        if not g:
            bad.append("%s: identity %s (passes.csv %s), capture %s, c check %s, finite %s" % (
                tid, idn.get("ok"), pc, st.get("ok"), row.get("check2_c_ok"), row.get("check3_finite")))
        runs_.append(row)
        for f, acc in (("steps.csv", steps), ("records.csv", recs)):
            p = os.path.join(d, "cap", f)
            if os.path.exists(p):
                acc += [dict(x, run=tid) for x in HI._rcsv(p) if not x.get("empty")]
    HI._wcsv(os.path.join(rep, "cap_runs.csv"), runs_)
    HI._wcsv(os.path.join(rep, "cap_steps_all.csv"), steps or [dict(empty=1)])
    HI._wcsv(os.path.join(rep, "cap_records_all.csv"), recs or [dict(empty=1)])
    J.wjson(os.path.join(rep, "cap_status.json"), dict(label=LABEL, stencil=a.stencil, rule=RULE, failed=bad,
                                                       runs=len(runs_), tree_commit=J.tree(), checks=(
        "1: the run == the reference run (S-cheap C2 / S-c5 K1 / the ladder's HERM): j4_sx.identity; "
        "2: offline c == stored c to %g (S-norm, relative); 3: every stored field array finite" % C_TOL)))
    say("tables: %d runs, failed %s" % (len(runs_), bad))
    return bad


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables", "check", "plan"))
    ap.add_argument("--night")
    ap.add_argument("--stencil", choices=tuple(STENCIL_ARM) + ("LIN5", "LADDER", "C-3"))
    ap.add_argument("--sc", default="sc")
    ap.add_argument("--sc5", default="sc5")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--cf")
    ap.add_argument("--cf2")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--dir")
    # the child (the arguments of hn_inloop / S-cheap / S-c5's children, then this file's)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on", "off"))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--check-fires", action="store_true")
    ap.add_argument("--child", choices=("sc", "sc5", "plain"))
    ap.add_argument("--every", type=int, default=EVERY)
    ap.add_argument("--steps-from", type=int, default=0)
    ap.add_argument("--budget")
    ap.add_argument("--cap-gb", type=float, default=CAP_GB)
    ap.add_argument("--held-out", action="store_true")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "run":
        if a.child is None or not a.budget:
            raise SystemExit("j4_cap run: --child and --budget are required")
        if a.child != "plain" and a.stencil not in STENCIL_ARM:
            raise SystemExit("j4_cap run: the capture child's stencil is A-L1 or C-5 (got %r)" % a.stencil)
        return run_child(a)
    if a.cmd == "check":
        r = check_dir(a.dir, _cmap(a))
        print(json.dumps(r, default=str, indent=1))
        return 0 if r["ok"] else 5
    if a.stencil not in STENCIL_ARM:
        raise SystemExit("j4_cap: --stencil A-L1 or C-5 (the launch value)")
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = os.path.relpath(H, a.night)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    J.wjson(os.path.join(H, "done", "cap_stencil.json"), stencil_guard(a))
    refs_and_estimate(a, H)
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
