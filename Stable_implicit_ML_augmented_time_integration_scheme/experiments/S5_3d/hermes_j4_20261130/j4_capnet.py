"""j4_capnet.py -- CapBoth: in-loop data generation for BOTH arms in one job (Sanaa's direct orders, 2 Dec 2026:
17:45 "add the network arm", 17:50 "both arms as one job", 18:05 "two arms, one with the linear map update, and the other
one with the network update", 18:45 GO with three changes, both arms identically: (a) capture EVERY fire on EVERY step,
(b) a byte cap per arm (64 GB ordered; 90 GB ruled 19:15 after the estimate: 87.0 GB), (c) keep the relaxed label rule (Newton's last iterate within 1e-10)).  New file; no existing
file is edited: S-cap-T3 (j4_capt3), S-cap (j4_cap), S-stop (j4_ss), S-cheap (j4_sc) and S-net's entry (j4_snet_entry)
are imported and run unchanged; the capture rule is changed IN MEMORY in the child process only (all_fires below).

  arms       --which al1: A-L1 (J4a's file, sha256 084780b8...) under T3 -> NIGHT/cap_t3 (+ S-cap-T3's two HERM runs, its
             own command, unchanged but --cap-gb); check 1 vs S-stop's A3 runs (the ladder's HERM).
             --which net: NET-LS (NN-OOL LS seed 2: R-1 frozen + MLP 70-32-32-5 SiLU, L_log; sha256 2b0038c8...) under T3
             -> NIGHT/cap_net, installed as j4_snet_entry installs it (extend(): j4_sc.load_stencil / StencilCorr ->
             NetCorr; run_with_box: snet_check.json); check 1 vs S-net's NETT3 runs (NIGHT/snet_2).
             Both: ALT, gate 0.4, exit rule ON, stop variant T3 (j4_ss's wrappers), the seven capture rungs of S-cap-T3.
  capture    (a) every step's first full attempt is captured; on steps n % 3 == 0 as S-cap (first fire, the plain pass
             after it, every later fire: j4_cap.pick_cap); on every other step its fires only (no plain pass).  A step
             without a fire writes no array (as before); captured steps without a fire off the n % 3 grid are dropped
             before labelling (no record, no label work).  HERM runs: unchanged (every third step, scalars only).
             Implemented by binding j4_cap.want_every / pick_cap / after_march for the call of j4_capt3.run_child
             (all_fires), restored after.  The child flag --all-fires turns it on (the job's runs and smokes all have it).
  labels     S-cap-T3's route, unchanged: v2_stageb.ustar (1e-11) then S-cap's extra start, then (c) rule a): the last
             Newton iterate kept when the run ends at maxit 20 with a finite residual <= 1e-10 (1 + |u|).
  bytes      (b) per arm 90 GB (--cap-gb 90 on every command: the ledger NIGHT/<arm>/done/bytes_ledger.json refuses a
             run's arrays above it); the estimate from the reference run's passes.csv with this capture rule; refused
             above 90 GB (exit 2) before any run.  Resume: a run's claim is keyed by its attempt folder; at the start
             of each driver segment the claims of attempt folders without cap/cap_stat.json (interrupted runs, rerun
             in a new attempt folder) are removed (reconcile_ledger; recorded in done/ledger_reconcile.json), so a
             resumed run is never counted twice.  Their files are left on disk (nothing deleted) and listed.
  checks     gating (any failure: no DONE for that arm, exit 5; the other arm is not touched): (1) run == reference
             (j4_sx.identity, passes.csv identical); (2) offline c == stored c to 1e-6 (A-L1: j4_cap.cmap_of; NET-LS:
             cmap_net = numpy features + numpy R-1 (j4_cap.c_al1) + j4_nn's network forward on float32 features, numpy
             float64 forward recorded only); (3) every stored array finite; T3 (j4_capt3.t3_ok); NET-LS: snet_check.json
             names NetCorr and the pinned sha256.
  timing     NET-LS's fire alone on the card = S-net's time step (j4_snet.py time with SNET_SUB=cap_net), run by the slurm
             after both smokes, before any run.  Run walls are SHARED-GPU walls (report/capboth_walls.csv, flagged).
  memory     S-net's memory gate (NET-LS); the packing ('pack'): per arm the per-process cap from its own smoke peak
             (J.caps), slots 2 + 2 (<= 4 children in all: host memory, every-step capture holds about 220 MB per step
             until the march ends = up to about 47 GB per child, FROM_LANE_067 b's rule), sum (cap x card + 512 MiB)
             <= 0.9 card, else fewer, else exit 6.
    python j4_capnet.py run ... --stencil A-L1|NET-LS --cf DIR --child sc --variant T3 --all-fires --budget DIR ...
    python j4_capnet.py all     --night NIGHT --which al1|net [--smoke-only] [--cpus n]
    python j4_capnet.py time    --night NIGHT          (NET-LS: S-net's timing, solo; cap_net/done/sc_timing.json)
    python j4_capnet.py pack    --night NIGHT [--cpus 16]   (prints 'N1 N2': processes of arm al1 / arm net)
    python j4_capnet.py walls | tables | plan --night NIGHT [--which al1|net]
    python j4_capnet.py estimate --passes P1 [P2 ...]                     (offline, this capture rule; writes nothing)
    python j4_capnet.py check   --dir CAPDIR --stencil A-L1|NET-LS --cf DIR"""
import contextlib
import csv
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_capt3 as CT3  # noqa: E402  (no jax at import)
import j4_snet_entry as E  # noqa: E402  (no jax at import)

CAP, SS, SC, SX, HI, J = CT3.CAP, CT3.SS, CT3.SC, CT3.SX, CT3.HI, CT3.J
NN = E.NN
THIS = os.path.abspath(__file__)
SNET_PY = os.path.join(CODE, "j4_snet.py")
LABEL = "CapBoth"
RULE = CT3.RULE                                          # "exit rule ON"
VARIANT = CT3.VARIANT                                    # "T3"
EVERY = CT3.EVERY                                        # 3: the grid of the plain-after records (and of HERM)
CAP_GB = 90.0                                            # (b) per arm (Sanaa's ruling 2 Dec ~19:15, option A)
CAP_RUNGS, HELD = CT3.CAP_RUNGS, CT3.HELD
NPROC_TOTAL = 4                                          # both arms together (host memory, every-step capture)
ARM1_SLOTS = 2
SNET_SUB = "snet_2"                                      # S-net's finished job 31354338 (FROM_LANE_094)
SN_TABLE_SHA = "0e2eda5f9460b28cf062587f9dbb1b5258f982d0b598bc400ef4496966c1d6d6"   # report/sn_table.csv, ORCD == laptop
TAG_NET = "NETT3_NETLS_ALT_g0p4_exiton"                  # == j4_snet.tag_sn("NETT3") (test 1)
TAG_AL1 = "A3_AL1_ALT_g0p4_exiton_T3"                    # == j4_ss.tag_ss("A3") (test 1)
ARMS = {"al1": dict(sub="cap_t3", stencil="A-L1", tag=TAG_AL1, herm=True, ref="S-stop A3"),
        "net": dict(sub="cap_net", stencil=E.NET, tag=TAG_NET, herm=False, ref="S-net NETT3")}
SUB_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
# The probe stop (2 Dec ~20:30, superseding 1e-5): max |c_stored - c_offline(default precision)| / max |c_stored| >= 1e-3
# on any fire.  Why 1e-3: the network term is computed with float32 matmuls, on the L40S at TF32 by default (inputs
# rounded to 10 mantissa bits, unit roundoff 2^-10 ~ 9.8e-4); two TF32 paths (the solver's jitted, fused fire and the
# eager offline forward) legitimately differ by reduction order / fusion at that level; the network term is ~0.17 of
# max |c|, so ~1e-4 relative on c is expected - measured 6.3e-5 to 2.7e-4 (S-norm) in job 31400399's smoke.  A real
# wiring bug (wrong weights, wrong inputs or d slots, wrong scaling sd) changes c at O(1e-2) or more (the network term
# alone is ~0.17; dropping it gives 0.13, test 4).  1e-3 sits between the two.
PROBE_STOP = 1e-3


def sub_of(which):
    """the arm's output folder under NIGHT; the network arm's from env CAPNET_SUB (default cap_net; 2 Dec 2026 ~20:00:
    the network arm alone writes NIGHT/cap_net_2 so it never meets job 31400399's NIGHT/cap_net); one plain name"""
    if which != "net":
        return ARMS[which]["sub"]
    v = os.environ.get("CAPNET_SUB", "") or ARMS["net"]["sub"]
    if not SUB_RE.match(v) or v in (".", "..") or v == ARMS["al1"]["sub"]:
        say("STOP: CAPNET_SUB=%r is not one plain folder name of its own" % v)
        raise SystemExit(2)
    return v


SMOKE_CAP, SMOKE_CAP_STEPS, SMOKE_FROM = CT3.SMOKE_CAP, CT3.SMOKE_CAP_STEPS, CT3.SMOKE_FROM   # KHr_64 N 215, 31, 21
SMOKE_LABEL_MIN = CT3.SMOKE_LABEL_MIN                    # of the four n % 3 == 0 steps 21, 24, 27, 30
SMOKE_T3, SMOKE_T3_STEPS = CT3.SMOKE_T3, CT3.SMOKE_T3_STEPS
SMOKE_HERM, SMOKE_HERM_STEPS = CT3.SMOKE_HERM, CT3.SMOKE_STEPS
SMOKE_EXTRA_STEPS = 13                                   # smoke bytes: steps 21-30 of the capture smoke + 3 of the T3 check
C_TOL = CAP.C_TOL
CTX_MIB = 512
SHARED_FLAG = "SHARED GPU: both arms side by side on one L40S (up to %d processes); not a solo wall" % NPROC_TOTAL


def say(m):
    print("[j4_capnet %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ (a) the capture rule
def on_grid(step, every=EVERY, first=0):
    return step is not None and int(step) >= int(first or 0) and int(step) % int(every) == 0


def fires_of(att):
    return [int(p["k"]) for p in att["passes"] if p.get("net_on")]


def pick_all_fires(every=EVERY, pick0=None):
    """steps on the n % every grid: S-cap's pick (first fire, plain after, later fires); any other step: its fires"""
    pick0 = pick0 or CAP.pick_cap

    def pick(att):
        if on_grid(att.get("step"), every):
            return pick0(att)
        return sorted(set(fires_of(att)))
    return pick


@contextlib.contextmanager
def all_fires(every=EVERY):
    """j4_cap's want_every / pick_cap / after_march bound for one call of j4_capt3.run_child (module globals it reads at
    call time), restored after: every step >= first wanted; the pick above; before after_march the steps off the grid
    without a fire are dropped (no record, no label)"""
    w0, p0, a0 = CAP.want_every, CAP.pick_cap, CAP.after_march

    def want_every(every_, first=0):
        return lambda st: st is not None and int(st) >= int(first or 0)

    def after_march(a, BOX, ACC, d, label_fn=None, tight_fn=None, write=True):
        drop = [n for n, c in BOX["caps"].items()
                if not on_grid(n, every) and not any(p.get("net_on") for p in c["passes"])]
        for n in drop:
            BOX["caps"].pop(n, None)
        BOX["all_fires_dropped"] = len(drop)
        return a0(a, BOX, ACC, d, label_fn=label_fn, tight_fn=tight_fn, write=write)
    CAP.want_every, CAP.pick_cap, CAP.after_march = want_every, pick_all_fires(every, p0), after_march
    try:
        yield
    finally:
        CAP.want_every, CAP.pick_cap, CAP.after_march = w0, p0, a0


def estimate_run(passes_csv, every=EVERY, first=0):
    """this capture rule's bytes / records predicted from a run's passes.csv (j4_cap.estimate_run's counting, unchanged
    pieces: first_attempts, pick_cap, kinds_of, bytes_step_max = every captured step labelled)"""
    with open(passes_csv, newline="") as fh:
        rows = list(csv.DictReader(fh))
    att = CAP.first_attempts(rows)
    out = dict(steps=0, steps_fired=0, records=0, fires=0, fire_records=0, first_fires=0, plain_after=0, later_fires=0,
               bytes=0)
    pick = pick_all_fires(every)
    for st, P in sorted(att.items()):
        if st < first:
            continue
        F = [int(r["k"]) for r in P if CAP._truth(r.get("net_on"))]
        if not F:
            out["steps"] += int(on_grid(st, every))
            continue
        out["steps"] += 1
        ks = pick(dict(step=st, passes=[dict(k=int(r["k"]), net_on=CAP._truth(r.get("net_on"))) for r in P]))
        kk = CAP.kinds_of(ks, F)
        out["steps_fired"] += 1
        out["records"] += len(ks)
        out["fires"] += len(F)
        out["fire_records"] += kk.count("first_fire") + kk.count("later_fire")
        out["first_fires"] += kk.count("first_fire")
        out["plain_after"] += kk.count("plain_after")
        out["later_fires"] += kk.count("later_fire")
        out["bytes"] += CAP.bytes_step_max(ks, F)
    out["gb"] = out["bytes"] / 1e9
    return out


def estimate_rows(paths):
    rows = []
    for c, N, p in paths:
        e = estimate_run(p)
        rows.append(dict(case=c, N=N, heldout=("H" if c in HELD else ""), ref=os.path.dirname(p), **e))
    tot = sum(r["bytes"] for r in rows)
    smoke_b = max([r["bytes"] / max(r["steps_fired"], 1) for r in rows] or [0]) * SMOKE_EXTRA_STEPS
    return dict(rows=rows, total_bytes=tot, total_gb=tot / 1e9, smoke_gb_max=smoke_b / 1e9, cap_gb=CAP_GB,
                ok=(tot + smoke_b) <= CAP_GB * 1e9, records=sum(r["records"] for r in rows),
                fire_records=sum(r["fire_records"] for r in rows),
                rule="every fire of every step's first full attempt + the plain pass after the first fire on n %% 3 == 0 "
                     "steps, every captured step counted labelled (an unlabelled one writes none); smoke: %d steps at "
                     "the largest mean per fired step" % SMOKE_EXTRA_STEPS)


# ================================================================================================ the child
def install_net(a):
    """S-net's binding, in this process: the weights guard (exit 2), --check, j4_sc's names -> the network"""
    E.CHECK["on"] = bool(a.check)
    E.load_params(a.cf or "")
    E.extend()


def drop_stale_claims(ledger, base, tail, own):
    """before a run starts: remove from the arm's ledger the claims of EARLIER attempts of the SAME run (same base, same
    <case>/N tail, another attempt folder) that never finished their capture (no cap/cap_stat.json).  One run of a rung
    is live at a time in an arm (cs.run_dag), so such a claim belongs to a dead attempt; claims of other runs (possibly
    in flight) are never touched.  -> list of removed (key, bytes)"""
    if not os.path.exists(ledger):
        return []
    base, own = os.path.realpath(base), os.path.realpath(own)
    out = []
    with CAP._locked(ledger):
        led = J.rjson(ledger, {}) or {}
        for k in list(led):
            if (k != own and k.startswith(base + os.sep) and k.endswith(os.sep + tail)
                    and not os.path.exists(os.path.join(k, "cap", "cap_stat.json"))):
                out.append((k, led.pop(k)))
        if out:
            tmp = ledger + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(led, fh, indent=1, sort_keys=True)
            os.replace(tmp, ledger)
    return out


def stale_before_run(a):
    import hl_driver as D
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    tail = os.path.relpath(d, a.out_root)
    gone = drop_stale_claims(os.path.join(a.budget, "bytes_ledger.json"), os.path.dirname(a.out_root), tail, d)
    if gone:
        say("ledger: removed %d stale claim(s) of earlier attempts of this run: %s" % (len(gone), gone))
    return gone


def run_child(a):
    stale_before_run(a)

    def call():
        if a.all_fires:
            with all_fires(a.every):
                return CT3.run_child(a)
        return CT3.run_child(a)
    if a.stencil == E.NET:
        install_net(a)
        return E.run_with_box(call, a)
    return call()


# ================================================================================================ offline map (check 2)
def feats_np(d, dp):
    """numpy: (sd (5,), X (n, 70) float64) -- A-L1's 70 columns (j4_nn.feats_full's order: field group, then offset)"""
    d, dp = np.asarray(d, np.float64), np.asarray(dp, np.float64)
    sd = np.maximum(np.max(np.abs(d), axis=(1, 2, 3)), 1e-300)
    b = sd[:, None, None, None]
    F10 = np.concatenate([d / b, dp / b], axis=0)
    cols = [F10[g] if ax is None else np.roll(F10[g], -o, axis=ax) for g in range(10) for ax, o in E.OFF7]
    return sd, np.stack(cols, axis=-1).reshape(-1, NN.NFEAT)


def net_np64(P, X32):
    """record only: the network's forward in numpy float64 on the float32 features"""
    h = np.asarray(X32, np.float64)
    for W, b in P[:-1]:
        z = h @ np.asarray(W, np.float64) + np.asarray(b, np.float64)
        h = z / (1.0 + np.exp(-z))
    W, b = P[-1]
    return h @ np.asarray(W, np.float64) + np.asarray(b, np.float64)


def cmap_net(cf, np64=False, precision=None, device=None):
    """the offline map of NET-LS from the pinned file under cf/W: f(z, k) -> c at fire k of the npz z.
    c = c_al1(W_R1, sigma 1, A-L1's offsets) [numpy, float64] + sd x g(X as float32) [j4_nn's network forward
    (make_fns(False)), called eagerly; precision: jax.default_matmul_precision for the call (None = jax's default);
    device: 'cpu' / 'gpu' (None = jax's default device); or numpy float64 with np64]"""
    P, W_R1, _, _ = E.load_params(cf)
    one = np.ones(5)
    st = {}

    def g_of(X32):
        if np64:
            return net_np64(P, X32)
        jax, jnp = NN.jx()
        if "g" not in st:
            st["dev"] = jax.devices(device)[0] if device else jax.devices()[0]
            st["g"] = NN.make_fns(False, None, "log")[0]
            st["P"] = jax.device_put(E.device_params(P), st["dev"])
        ctx = jax.default_matmul_precision(precision) if precision else contextlib.nullcontext()
        with ctx, jax.default_device(st["dev"]):
            return np.asarray(st["g"](st["P"], jax.device_put(jnp.asarray(X32), st["dev"])), np.float64)

    def f(z, k):
        d, dp = z["d_%02d" % k], z["d_%02d" % (k - 1)]
        if d.dtype != np.float64 or dp.dtype != np.float64:
            raise ValueError("fire %d: d / d_prev not stored in float64 (%s, %s)" % (k, d.dtype, dp.dtype))
        c1 = CAP.c_al1(W_R1, one, E.OFF7, d, dp)
        sd, X = feats_np(d, dp)
        y = g_of(X.astype(np.float32))
        return c1 + (sd[:, None] * y.T).reshape(c1.shape)
    f.device = lambda: str(st.get("dev")) if st.get("dev") is not None else ("numpy" if np64 else None)
    return f


PROBE_PATHS = (("default", dict()), ("highest", dict(precision="highest")), ("cpu", dict(device="cpu")),
               ("np64", dict(np64=True)))


def probe_dir(capdir, cf, max_rows=400):
    """check 2 of the network arm, RECORD ONLY (ruling 2 Dec ~20:00), and the precision probe: for every stored fire,
    the independent offline map along four paths (jax default matmul precision on the default device = the GPU in the
    job; precision 'highest'; the CPU; numpy float64) against the stored c: S-norm relative (check 2's measure), max
    |diff| and max |diff| / max |c|.  ok = the default path's max |diff| / max |c| below PROBE_STOP (1e-3) on every fire
    (else the stored c is not what the solver's map gives: STOP); tf32_confirmed (record) = the 'highest' path farther
    from the stored c than the default path and >= 1e-5 (S-norm)"""
    files = sorted(f for f in os.listdir(capdir) if f.startswith("step") and f.endswith(".npz")) if os.path.isdir(capdir) else []
    maps = {n: cmap_net(cf, **kw) for n, kw in PROBE_PATHS}
    rows, mx = [], {n: dict(rel_S=0.0, abs=0.0, rel_max=0.0) for n, _ in PROBE_PATHS}
    for fn in files:
        z = np.load(os.path.join(capdir, fn), allow_pickle=False)
        w = z["w"] if "w" in z.files and z["w"].size and np.all(np.isfinite(z["w"])) else None
        for k in [int(x) for x in np.asarray(z["fires"]).reshape(-1)]:
            cs = np.asarray(z["c_%02d" % k], np.float64)
            r = dict(file=fn, k=k, max_abs_c=float(np.max(np.abs(cs))))
            for n, _ in PROBE_PATHS:
                try:
                    dlt = maps[n](z, k) - cs
                    v = dict(rel_S=CAP.nrmS(dlt, w) / max(CAP.nrmS(cs, w), 1e-300), abs=float(np.max(np.abs(dlt))))
                    v["rel_max"] = v["abs"] / max(r["max_abs_c"], 1e-300)
                except Exception as ex:                  # noqa: BLE001  recorded; the default path failing stops
                    v = dict(rel_S=float("inf"), abs=float("inf"), rel_max=float("inf"),
                             why="%s: %s" % (type(ex).__name__, str(ex)[:200]))
                r[n] = v
                for q in ("rel_S", "abs", "rel_max"):
                    mx[n][q] = max(mx[n][q], v[q])
            rows.append(r)
    dflt, hi = mx["default"]["rel_max"], mx["highest"]["rel_S"]
    return dict(dir=capdir, files=len(files), fires=len(rows), max=mx, rows=rows[:max_rows],
                devices={n: maps[n].device() for n, _ in PROBE_PATHS}, stop_tol=PROBE_STOP,
                ok=bool(rows) and dflt < PROBE_STOP,
                tf32_confirmed=bool(rows) and hi >= 1e-5 and hi > mx["default"]["rel_S"],
                rule="RECORD ONLY except: the default path (the solver's matmul precision) with max |diff| / max |c| >= %g "
                     "on any fire -> STOP (the stored c is not what we think; TF32 differences are ~1e-4)" % PROBE_STOP)


def finite_dir(capdir):
    """check 3 alone (every stored field array finite): j4_cap.check_dir with the stored c as its own map"""
    return CAP.check_dir(capdir, lambda z, k: np.asarray(z["c_%02d" % k], np.float64))


def cmap_of(which, a, H, np64=False):
    if which == "net":
        return cmap_net(H, np64)
    return CAP.cmap_of("A-L1", SC.cf_dir(a))


# ================================================================================================ paths, commands
def arm_dir(a, which):
    return os.path.join(a.night, sub_of(which))


def cf_of(a, which):
    return arm_dir(a, "net") if which == "net" else SC.cf_dir(a)


def set_cap(cmd, gb=CAP_GB):
    cmd = list(cmd)
    cmd[cmd.index("--cap-gb") + 1] = str(gb)
    return cmd


def cmd_cap(a, which, case, N, max_steps=None, check=False, probe=False, steps_from=None):
    """(cmd, env, base): S-cap-T3's capture command (j4_capt3.cmd_t3) with this file as the script, the arm's stencil and
    cf, its run folders, --cap-gb CAP_GB and --all-fires"""
    H = arm_dir(a, which)
    base = SX.base_of(H, ARMS[which]["tag"], bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SS.HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd[2] = THIS
    cmd += ["--stencil", ARMS[which]["stencil"], "--cf", cf_of(a, which), "--child", "sc", "--variant", VARIANT]
    cmd += (["--check"] if check else [])
    cmd += ["--every", str(EVERY), "--budget", os.path.join(H, "done"), "--cap-gb", str(CAP_GB), "--all-fires"]
    cmd += (["--held-out"] if case in HELD else []) + (["--steps-from", str(int(steps_from))] if steps_from else [])
    cmd += (["--tight-probe"] if probe else [])
    return cmd, env, base


def cmd_herm(a, case, N, max_steps=None):
    """S-cap-T3's HERM command (j4_capt3.cmd_herm, its own script), --cap-gb CAP_GB"""
    cmd, env, base = CT3.cmd_herm(a, arm_dir(a, "al1"), case, N, max_steps=max_steps)
    return set_cap(cmd), env, base


def plan(a, which):
    out = [("%s_%s_N%04d" % ("capt3" if which == "al1" else "capnet", c, N), "cap", c, N) + cmd_cap(a, which, c, N)
           for c, N in CAP_RUNGS]
    if ARMS[which]["herm"]:
        out += [("herm_%s_N%04d" % (c, N), "HERM", c, N) + cmd_herm(a, c, N) for c, N in CT3.HERM_RUNGS]
    return out


def ref_dir(a, which, case, N, plain=False):
    """check 1's reference (read only): S-stop's A3 / the ladder's HERM (al1), S-net's NETT3 (net)"""
    if which == "al1":
        return CT3.ref_dir(a, case, N, plain=plain)
    return HI.run_dir(SX.base_of(os.path.join(a.night, a.snet), TAG_NET), case, N)


def reads(a):
    n = a.night
    return [n, os.path.join(n, a.snet), os.path.join(n, "sstop"), os.path.join(n, a.j2), os.path.join(n, "lin"),
            os.path.join(n, "j4a"), SC.cf_dir(a), os.path.join(n, "nn_ool_4"), os.path.join(n, "af"),
            os.path.join(n, "d1"), os.path.join(n, "sc"), os.path.join(n, "cap"), os.path.join(n, "snet")] + (
        [os.path.join(n, ARMS["net"]["sub"])] if sub_of("net") != ARMS["net"]["sub"] else [])


def out_guard(a, which, H):
    h = os.path.realpath(H)
    other = arm_dir(a, "net" if which == "al1" else "al1")
    for r in reads(a) + [other]:
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this arm reads or the other arm's (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(arm_dir(a, which)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, sub_of(which)))
        raise SystemExit(2)


# ================================================================================================ guards
def weights_guard(a, H):
    out, miss = {}, []
    for nm, p in (("params_source", os.path.join(a.night, E.PARAMS_SRC)), ("params_copy", E.params_path(H))):
        sha = SC.sha256(p) if os.path.exists(p) else None
        out[nm] = dict(file=p, sha256=sha)
        if sha != E.PARAMS_SHA:
            miss.append("%s has sha256 %s; pinned %s" % (p, sha, E.PARAMS_SHA))
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    return out


def snet_guard(a):
    """S-net done, its table the one read on the laptop (sha256), NETT3 ok with fires on the seven rungs (its own rows)"""
    S = os.path.join(a.night, a.snet)
    tab = os.path.join(S, "report", "sn_table.csv")
    miss = []
    if not os.path.exists(os.path.join(S, "done", "DONE")):
        miss.append("S-net not done (%s)" % os.path.join(S, "done", "DONE"))
    sha = SC.sha256(tab) if os.path.isfile(tab) else None
    if sha != SN_TABLE_SHA:
        miss.append("S-net's table %s sha256 %s (required %s)" % (tab, sha, SN_TABLE_SHA))
    rows = HI._rcsv(tab) if sha else []
    for c, N in CAP_RUNGS:
        r = [x for x in rows if x.get("arm_id") == "NETT3" and x.get("case") == c and str(x.get("N")) == str(N)]
        if not r or not CAP._truth(r[0].get("ok")) or int(float(r[0].get("fires") or 0)) < 1:
            miss.append("NETT3 %s N %d: no ok row with fires in sn_table.csv" % (c, N))
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    return dict(sn_table=tab, sha256=sha)


def arm_guards(a, which, H):
    if which == "net":
        return dict(weights=weights_guard(a, H), snet=snet_guard(a))
    return dict(stencil=CT3.stencil_guard(a), sstop=CT3.sstop_guard(a))


def refs_and_estimate(a, which, H):
    paths, miss = [], []
    for c, N in CAP_RUNGS:
        r = ref_dir(a, which, c, N)
        p = r and os.path.join(r, "passes.csv")
        if not p or not os.path.exists(p):
            miss.append("%s %s N %d (%s)" % (ARMS[which]["ref"], c, N, r))
            continue
        paths.append((c, N, p))
    if ARMS[which]["herm"]:
        for c, N in CT3.HERM_RUNGS:
            r = ref_dir(a, which, c, N, plain=True)
            if not r or not os.path.exists(os.path.join(r, "passes.csv")):
                miss.append("HERM %s N %d (%s)" % (c, N, r))
    if miss:
        say("STOP: the reference runs of check 1 are missing: %s" % miss)
        raise SystemExit(2)
    est = estimate_rows(paths)
    est["reference"] = ARMS[which]["ref"]
    J.wjson(os.path.join(H, "done", "bytes_estimate.json"), est)
    HI._wcsv(os.path.join(H, "report", "capboth_%s_bytes_estimate.csv" % which), est["rows"])
    say("byte estimate (%s passes.csv, every fire of every step): %.2f GB, %d records (%d fire records) (+ smoke <= "
        "%.2f GB), cap %.0f GB" % (ARMS[which]["ref"], est["total_gb"], est["records"], est["fire_records"],
                                   est["smoke_gb_max"], CAP_GB))
    if not est["ok"]:
        say("STOP: the estimate is above %.0f GB: nothing run" % CAP_GB)
        raise SystemExit(2)
    return est


def snet_check_of(d, want_check):
    ck = (J.rjson(os.path.join(d, E.CHECK_FILE), {}) if d else {}) or {}
    ok = ck.get("net") == E.NET and ck.get("params_sha256") == E.PARAMS_SHA and ck.get("corr_class") == "NetCorr"
    if want_check:
        ok = ok and bool(ck.get("check_ok"))
    return bool(ok), ck


def snet_step(a, H, name):
    """S-net's own step (j4_snet.py memgate | time), unchanged, pointed at NIGHT/cap_net (SNET_SUB)"""
    env = dict(os.environ, SNET_SUB=sub_of("net"))
    with open(os.path.join(H, "log", "snet_%s.log" % name), "a") as lg:
        return subprocess.call([J.PY, "-B", SNET_PY, name, "--night", a.night], cwd=J.SI, env=env, stdout=lg,
                               stderr=subprocess.STDOUT)


def reconcile_ledger(H):
    """the arm's byte ledger (j4_cap.claim's file) without the claims of attempt folders that never finished their capture
    (no cap/cap_stat.json: the run was interrupted after its claim; cs.run_dag reruns it in a new attempt folder, which
    claims again).  Under the ledger's lock; run at the start of every driver segment, when no child of the arm runs.
    -> record (also appended to done/ledger_reconcile.json)"""
    led_p = os.path.join(H, "done", "bytes_ledger.json")
    rec = dict(time=time.strftime("%c"), job=os.environ.get("SLURM_JOB_ID"), segment=os.environ.get("SLURM_RESTART_COUNT"),
               removed=[], kept=0)
    if not os.path.exists(led_p):
        return rec
    with CAP._locked(led_p):
        led = J.rjson(led_p, {}) or {}
        keep = {}
        for k, v in led.items():
            if os.path.exists(os.path.join(k, "cap", "cap_stat.json")):
                keep[k] = v
            else:
                files = sorted(f for f in os.listdir(os.path.join(k, "cap"))) if os.path.isdir(os.path.join(k, "cap")) else []
                rec["removed"].append(dict(key=k, bytes=v, files_left_on_disk=files[:50], n_files=len(files)))
        rec["kept"] = len(keep)
        if rec["removed"]:
            tmp = led_p + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(keep, fh, indent=1, sort_keys=True)
            os.replace(tmp, led_p)
    if rec["removed"]:
        lp = os.path.join(H, "done", "ledger_reconcile.json")
        J.wjson(lp, (J.rjson(lp, []) or []) + [rec])
        say("ledger: %d interrupted claim(s) removed (%s GB), %d kept" % (
            len(rec["removed"]), sum(x["bytes"] for x in rec["removed"]) / 1e9, rec["kept"]))
    return rec


# ================================================================================================ smoke
def smoke_items(a, which):
    c, N = SMOKE_CAP
    cmd1, env1, _ = cmd_cap(a, which, c, N, max_steps=SMOKE_CAP_STEPS, probe=True, steps_from=SMOKE_FROM)
    c2, N2 = SMOKE_T3
    cmd2, env2, _ = cmd_cap(a, which, c2, N2, max_steps=SMOKE_T3_STEPS, check=True)
    out = [("cap", c, N, "cap", cmd1, env1), ("t3check", c2, N2, "t3check", cmd2, env2)]
    if ARMS[which]["herm"]:
        c3, N3 = SMOKE_HERM
        cmd3, env3, _ = cmd_herm(a, c3, N3, max_steps=SMOKE_HERM_STEPS)
        out.append(("herm", c3, N3, "herm", cmd3, env3))
    return out


def smoke(a, which, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    res, ok, procs = dict(tree_commit=J.tree(), label=LABEL, arm=which, rule=RULE, runs=[]), True, []
    for key, c, N, kind, cmd, env in smoke_items(a, which):
        lg = open(os.path.join(H, "log", "smoke_%s.log" % key), "a")
        procs.append((key, c, N, kind, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    peaks, cmap = [], None
    for key, c, N, kind, cmd, pr, lg in procs:
        rc = pr.wait()
        lg.close()
        d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, c, N) + "_smoke"
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = CAP._peak(c, N, d, rc)
        peaks.append(r.get("peak_bytes") or 0)
        g = bool(J.nof_accept(d, rc)[0] and st.get("ok"))
        row = dict(run=key, case=c, N=N, rc=rc, dir=d, cap_ok=st.get("ok"), steps=st.get("steps"),
                   labelled=st.get("labelled"), records=st.get("records"), why=st.get("why"), failed=r.get("failed"),
                   peak_bytes=r.get("peak_bytes"))
        sp = os.path.join(d, "cap", "steps.csv")
        sr = HI._rcsv(sp) if os.path.exists(sp) else []
        row["labels_by_rule"] = CT3.rules_count(sr)
        if kind in ("cap", "t3check"):
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            tok, twhy = CT3.t3_ok(ss, need_check=(kind == "t3check"), need_after_fire=(kind == "t3check"))
            if which == "net":                           # check 2 record only + the precision probe (stop rule)
                ch = finite_dir(os.path.join(d, "cap"))
                pr = probe_dir(os.path.join(d, "cap"), H)
                row.update(check2_record_only=pr, probe_ok=pr["ok"], tf32_confirmed=pr["tf32_confirmed"])
                g = g and pr["ok"]
            else:
                if cmap is None:
                    cmap = cmap_of(which, a, H)
                ch = CAP.check_dir(os.path.join(d, "cap"), cmap)
            row.update(t3_ok=tok, t3_why=twhy, t3_counts=ss.get("counts"), t3_cross_check=ss.get("cross_check"),
                       after_fire_logged=ss.get("after_fire_logged"), check23=ch)
            g = g and tok and (ch["finite"] if which == "net" else ch["ok"])
            if which == "net":
                nok, ck = snet_check_of(d, want_check=(kind == "t3check"))
                row.update(snet_check_ok=nok, snet_check=ck)
                g = g and nok
        if kind == "cap":
            want = list(range(SMOKE_FROM, SMOKE_CAP_STEPS, EVERY))
            lab = {int(x["step"]): int(x["label_ok"]) for x in sr if x.get("step") not in (None, "")}
            nl = sum(lab.get(s_, 0) for s_ in want)
            off = sorted(s_ for s_ in lab if s_ % EVERY)
            row.update(label_steps=want, labelled_of_four=nl, label_by_step=lab, off_grid_steps_captured=off,
                       label_gate="%d of %d labelled, any rule (need >= %d); steps off the n %% 3 grid captured: %d" % (
                           nl, len(want), SMOKE_LABEL_MIN, len(off)),
                       tight_probe=[{k: x.get(k) for k in ("step", "tight_probe_status", "tight_probe_res",
                                                            "tight_probe_its")} for x in sr if x.get("tight_probe_status")])
            g = g and row["check23"]["fires"] >= 1 and nl >= SMOKE_LABEL_MIN and len(off) >= 1
        try:
            row["prefix_vs_reference"] = SX.prefix_compare(ref_dir(a, which, c, N, plain=(kind == "herm")), d)
        except Exception as ex:                          # noqa: BLE001  record only
            row["prefix_vs_reference"] = dict(ok=None, why="%s: %s" % (type(ex).__name__, str(ex)[:200]))
        row["ok"] = g
        ok = ok and g
        res["runs"].append(row)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None,
               note="the smoke ran beside the other arm's smoke on the same card (shared GPU); peaks are per process")
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke (%s): %s %s" % (which, "OK" if ok else "STOP", [(x["run"], x["ok"]) for x in res["runs"]]))
    return res


# ================================================================================================ packing (both arms)
def pack_of(card_mib, arms, cpus=16, limit=None):
    """arms: [(name, peak_bytes or None, live)] -> dict(arms={name: dict(n, mf)}, ok, why).  Per arm the cap mf from its
    own peak (J.caps' rule); slots ARM1_SLOTS / the rest of NPROC_TOTAL when both live, all for one; then fewer while
    the sum of n (mf card + ctx) passes limit x card"""
    limit = float(limit if limit is not None else getattr(J, "CARD_LIMIT", 0.9))
    live = [(n, p) for n, p, lv in arms if lv]
    out, why = {n: dict(n=0, mf=None, live=False) for n, _, _ in arms}, []
    tot = max(1, min(NPROC_TOTAL, int(cpus)))
    if len(live) == 2:
        n1 = max(1, min(ARM1_SLOTS, tot - 1))
        want = {live[0][0]: n1, live[1][0]: max(1, tot - n1)}
    else:
        want = {n: tot for n, _ in live}
    for n, p in live:
        try:
            mf, nmax = J.caps(p, card_mib)
        except SystemExit as ex:
            return dict(arms=out, ok=False, why=["%s: %s" % (n, ex)], card_mib=card_mib)
        out[n] = dict(n=max(1, min(want[n], nmax)), mf=mf, live=True, n_max_alone=nmax, peak_bytes=p)

    def used():
        return sum(x["n"] * (x["mf"] * card_mib + CTX_MIB) for x in out.values() if x["live"])
    while used() > limit * card_mib:
        big = max((x for x in out.values() if x["live"]), key=lambda x: x["n"])
        if big["n"] <= 1:
            why.append("one process per arm does not fit %.2f x card" % limit)
            return dict(arms=out, ok=False, why=why, card_mib=card_mib, used_mib=used())
        big["n"] -= 1
    return dict(arms=out, ok=True, why=why, card_mib=card_mib, used_mib=used(), limit=limit, ctx_mib=CTX_MIB,
                nproc_total=NPROC_TOTAL, rule="per arm: cap mf = J.caps(own smoke peak); both live: al1 %d, net the rest "
                "of %d (host memory); fewer while sum n (mf card + %d MiB) > %.2f card" % (
                    ARM1_SLOTS, NPROC_TOTAL, CTX_MIB, limit))


def pack(a):
    import cs9
    card = cs9.card_mib()
    arms = []
    for which in ("al1", "net"):
        Hx = arm_dir(a, which)
        sm = J.rjson(os.path.join(Hx, "done", "smoke.json"), {}) or {}
        live = bool(sm.get("ok")) and not os.path.exists(os.path.join(Hx, "done", "DONE"))
        arms.append((which, sm.get("peak_bytes"), live))
    res = pack_of(card, arms, a.cpus)
    H = arm_dir(a, "net")
    os.makedirs(os.path.join(H, "done"), exist_ok=True)
    J.wjson(os.path.join(H, "done", "pack_%s_%s.json" % (os.environ.get("SLURM_JOB_ID", "x"),
                                                       os.environ.get("SLURM_RESTART_COUNT", "0"))), res)
    say("pack: %s" % json.dumps(res, default=str))
    if not res["ok"]:
        print("0 0")
        return 6
    print("%d %d" % (res["arms"]["al1"]["n"], res["arms"]["net"]["n"]))
    return 0


# ================================================================================================ runs, tables
def runs(a, which, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = max(1, min(nproc, NPROC_TOTAL, int(a.cpus)))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps (%s): mf %.3f, %d processes (the other arm beside it)" % (which, mf, nproc))
    tasks = []
    for i, (tid, kind, c, N, cmd, env, base) in enumerate(plan(a, which)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: CAP.cap_run_dir(base, c, N) is not None))
    return cs.run_dag(H, tasks, nproc, "CapBoth %s, %d runs" % (which, len(tasks)))


def wall_of(H, tid):
    p = os.path.join(H, "done", tid + ".rc")
    rows = [ln.split() for ln in open(p)] if os.path.exists(p) else []
    ok = [r for r in rows if r and r[0] == "0"]
    return float(ok[-1][-1]) if ok else None


def tables(a, which, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    cmap = cmap_of(which, a, H) if which != "net" else None
    tm = (J.rjson(os.path.join(H, "done", "sc_timing.json"), {}) or {}) if which == "net" else {}
    runs_, steps, recs, bad = [], [], [], []
    for tid, kind, c, N, cmd, env, base in plan(a, which):
        plain = kind == "HERM"
        d = CAP.cap_run_dir(base, c, N)
        row = dict(run=tid, case=c, N=N, arm=("HERM" if plain else "%s ALT gate 0.4 %s" % (ARMS[which]["stencil"], VARIANT)),
                   stencil=("" if plain else ARMS[which]["stencil"]), variant=("" if plain else VARIANT),
                   capture=("every third step (HERM)" if plain else "every fire of every step + plain after on n % 3"),
                   heldout=("H" if c in HELD else ""), rule=RULE, dir=d)
        if d is None:
            row.update(ok=False, why="no finished run")
            bad.append(tid + ": no finished run")
            runs_.append(row)
            continue
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = ref_dir(a, which, c, N, plain=plain)
        idn = SX.identity(r, d)
        pc = (idn.get("passes.csv") or {}).get("identical")
        sp = os.path.join(d, "cap", "steps.csv")
        row.update(reference=r, check1_identity=bool(idn.get("ok")), check1_passes_csv_identical=pc,
                   check1_detail=json.dumps(idn, default=str)[:1500], cap_ok=st.get("ok"), why=st.get("why"),
                   steps=st.get("steps"), labelled=st.get("labelled"), records=st.get("records"),
                   labels_by_rule=json.dumps(CT3.rules_count(HI._rcsv(sp) if os.path.exists(sp) else [])),
                   gb=(st.get("size") or {}).get("gb"), granted=(st.get("size") or {}).get("granted"),
                   wall_s_shared_gpu=wall_of(H, tid), wall_flag=SHARED_FLAG)
        g = bool(idn.get("ok")) and pc is True and bool(st.get("ok"))
        if not plain:
            ch = CAP.check_dir(os.path.join(d, "cap"), cmap) if which != "net" else finite_dir(os.path.join(d, "cap"))
            ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
            tok, twhy = CT3.t3_ok(ss)
            cnt = ss.get("counts") or {}
            row.update(files=ch["files"], fires_captured=ch["fires"], check2_c_ok=ch["c_ok"],
                       check2_c_max_rel=ch["c_max_rel"], check3_finite=ch["finite"], t3_ok=tok, t3_why="; ".join(twhy),
                       t3_after_fire=ss.get("after_fire_logged"), t3_changed=cnt.get("changed"),
                       t3_theta_removed=cnt.get("theta_removed"), t3_theta_added=cnt.get("theta_added"),
                       t3_cross_check=(ss.get("cross_check") or {}).get("ok"))
            g = g and (ch["finite"] if which == "net" else ch["ok"]) and bool((st.get("size") or {}).get("granted")) and tok
            extra = {}
            if which == "net":
                pr = probe_dir(os.path.join(d, "cap"), H)
                nok, ck = snet_check_of(d, want_check=False)
                row.update(check2_record_only=True, check2_c_ok=None, check2_c_max_rel=pr["max"]["default"]["rel_S"],
                           check2_max_abs=pr["max"]["default"]["abs"],
                           check2_max_rel_to_max_c=pr["max"]["default"]["rel_max"],
                           probe_highest_rel_S=pr["max"]["highest"]["rel_S"], probe_cpu_rel_S=pr["max"]["cpu"]["rel_S"],
                           probe_np64_rel_S=pr["max"]["np64"]["rel_S"], probe_ok=pr["ok"],
                           tf32_confirmed=pr["tf32_confirmed"], probe_devices=json.dumps(pr["devices"]),
                           snet_check_ok=nok, fires_run=ck.get("fires"),
                           params_sha256=ck.get("params_sha256"),
                           t_fire_ms_solo=(1e3 * (tm.get("seconds") or {}).get(E.NET) if (tm.get("seconds") or {}).get(E.NET) else None),
                           ratio_fire_over_N2_solo=(tm.get("ratio_to_N2") or {}).get(E.NET))
                g = g and nok and pr["ok"]
                extra["probe"] = pr
            J.wjson(os.path.join(d, "cap", "checks23.json"), dict(ch, **extra))
        row["ok"] = g
        if not g:
            bad.append("%s: identity %s (passes.csv %s), capture %s, c check %s, finite %s, T3 %s, net %s" % (
                tid, idn.get("ok"), pc, st.get("ok"), row.get("check2_c_ok"), row.get("check3_finite"), row.get("t3_ok"),
                row.get("snet_check_ok")))
        runs_.append(row)
        for f, acc in (("steps.csv", steps), ("records.csv", recs)):
            p = os.path.join(d, "cap", f)
            if os.path.exists(p):
                acc += [dict(x, run=tid) for x in HI._rcsv(p) if not x.get("empty")]
    HI._wcsv(os.path.join(rep, "capboth_%s_runs.csv" % which), runs_)
    HI._wcsv(os.path.join(rep, "capboth_%s_steps_all.csv" % which), steps or [dict(empty=1)])
    HI._wcsv(os.path.join(rep, "capboth_%s_records_all.csv" % which), recs or [dict(empty=1)])
    J.wjson(os.path.join(rep, "capboth_%s_status.json" % which), dict(
        label=LABEL, arm=which, stencil=ARMS[which]["stencil"], variant=VARIANT, rule=RULE, cap_gb=CAP_GB, failed=bad,
        runs=len(runs_), tree_commit=J.tree(), timing_solo=(tm or None), walls=SHARED_FLAG,
        params=(dict(file=E.params_path(H), sha256=E.PARAMS_SHA, source=E.PARAMS_SRC) if which == "net" else None),
        checks=("1: the run == the reference (%s; HERM: the ladder's): j4_sx.identity; 2: offline c == stored c to %g "
                "(S-norm, relative); 3: every stored field array finite; T3: variant T3, 0 violations, theta_added 0, no "
                "gate after a fire, cross-check ok%s" % (ARMS[which]["ref"], C_TOL, "; snet_check.json: NetCorr, the "
                                                         "pinned sha256; check 2 RECORD ONLY for this arm (ruling 2 Dec "
                                                         "~20:00), the precision probe stops at %g" % PROBE_STOP
                                                         if which == "net" else ""))))
    say("tables (%s): %d runs, failed %s" % (which, len(runs_), bad))
    return bad


def walls(a):
    rows = []
    for which in ("al1", "net"):
        H = arm_dir(a, which)
        for tid in [x[0] for x in plan(a, which)]:
            p = os.path.join(H, "done", tid + ".rc")
            for ln in (open(p).read().splitlines() if os.path.exists(p) else []):
                f = ln.split()
                if f:
                    rows.append(dict(arm=which, run=tid, rc=f[0], end=" ".join(f[1:-1]), wall_s=f[-1], shared_gpu=1,
                                     flag=SHARED_FLAG))
    H = arm_dir(a, "net")
    os.makedirs(os.path.join(H, "report"), exist_ok=True)
    HI._wcsv(os.path.join(H, "report", "capboth_walls.csv"), rows or [dict(empty=1, flag=SHARED_FLAG)])
    say("walls: %d rows (shared GPU)" % len(rows))
    return 0


# ================================================================================================ main
def parser():
    ap = CT3.parser()                                   # S-cap-T3's arguments, then this file's changes
    for act in ap._actions:
        if act.dest == "stencil":
            act.choices = ("A-L1", E.NET)
        elif act.dest == "child":
            act.choices = ("sc",)
        elif act.dest == "cmd":
            act.choices = ("run", "all", "tables", "check", "plan", "time", "memgate", "pack", "walls", "estimate")
        elif act.dest == "cap_gb":
            act.default = CAP_GB
    ap.add_argument("--snet", default=SNET_SUB)
    ap.add_argument("--which", choices=tuple(ARMS), default="net")
    ap.add_argument("--all-fires", action="store_true")
    return ap


def all_(a, which):
    H = arm_dir(a, which)
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already (%s)" % which)
        return 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    g = arm_guards(a, which, H)
    old = J.rjson(os.path.join(H, "done", "capboth_guard.json"))
    if old and json.dumps(old, sort_keys=True, default=str) != json.dumps(g, sort_keys=True, default=str):
        say("STOP: a file this arm reads changed since its first segment (done/capboth_guard.json)")
        return 2
    J.wjson(os.path.join(H, "done", "capboth_guard.json"), g)
    reconcile_ledger(H)
    refs_and_estimate(a, which, H)
    if which == "net" and not (J.rjson(os.path.join(H, "done", "snet_mem_gate.json"), {}) or {}).get("ok"):
        rc = snet_step(a, H, "memgate")
        if rc != 0:
            say("STOP: the memory gate refused or failed (rc %d; done/snet_mem_gate*.json, log/snet_memgate.log)" % rc)
            return 6
    sm = smoke(a, which, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY (%s): done; results in %s" % (which, os.path.join(H, "smoke", "results")))
        return 0
    if which == "net" and ((J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}).get("ratio_to_N2") or {}).get(E.NET) is None:
        say("WARNING: no solo timing yet (the slurm times before the runs); timing now, the other arm may share the card")
        snet_step(a, H, "time")
        J.wjson(os.path.join(H, "done", "timing_NOT_SOLO.json"), dict(note="timed inside 'all', possibly shared"))
    rc = runs(a, which, H, sm)
    bad = tables(a, which, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "run":
        a.sub = sub_of("net" if a.stencil == E.NET else "al1")
        if a.child != "sc" or not a.budget:
            raise SystemExit("j4_capnet run: --child sc and --budget are required")
        if a.exit != "on":
            raise SystemExit("j4_capnet run: exit rule ON only")
        if a.stencil not in ("A-L1", E.NET) or a.variant != VARIANT or not a.cf:
            raise SystemExit("j4_capnet run: the capture child is A-L1 or NET-LS under T3 with --cf (got %r, %r, %r)" % (
                a.stencil, a.variant, a.cf))
        return run_child(a)
    if a.cmd == "estimate":
        est = estimate_rows([("?", 0, p) for p in (a.passes or [])])
        print(json.dumps(dict(est, rows=[{k: r[k] for k in ("ref", "steps", "records", "fire_records", "gb")}
                                         for r in est["rows"]]), indent=1, default=str))
        return 0 if est["ok"] else 2
    if a.cmd == "check":
        r = CAP.check_dir(a.dir, cmap_net(a.cf) if a.stencil == E.NET else CAP.cmap_of("A-L1", a.cf))
        print(json.dumps(r, default=str, indent=1))
        return 0 if r["ok"] else 5
    if not a.night:
        raise SystemExit("j4_capnet: --night is required")
    which = a.which
    a.sub = sub_of(which)
    if a.cmd == "plan":
        for w in (("al1", "net") if a.which is None else (which,)):
            for x in plan(a, w):
                print(x[0], " ".join(x[4]))
        return 0
    if a.cmd == "pack":
        return pack(a)
    if a.cmd == "walls":
        return walls(a)
    if a.cmd in ("time", "memgate"):
        which = "net"
    H = arm_dir(a, which)
    out_guard(a, which, H)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = sub_of(which)
    if a.cmd == "time":
        rc = snet_step(a, H, "time")
        say("timing (solo, S-net's time step): rc %d, %s" % (rc, os.path.join(H, "done", "sc_timing.json")))
        return rc
    if a.cmd == "memgate":
        return snet_step(a, H, "memgate")
    if a.cmd == "tables":
        return 5 if tables(a, which, H) else 0
    return all_(a, which)


if __name__ == "__main__":
    sys.exit(main())
