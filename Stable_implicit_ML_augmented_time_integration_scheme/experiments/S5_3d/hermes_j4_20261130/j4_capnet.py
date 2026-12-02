"""j4_capnet.py -- S-cap-net: in-loop data generation with the NETWORK corrector (Sanaa's direct order, 2 Dec 2026
~17:45-18:05: "let's also add the network arm in there ... that way we have the in-loop training data for both arms";
"both arms as one job"; "when we are running herm, we keep two arms, one with the linear map update, and the other one
with the network update").  New file; no existing file is edited.

ARM 2 of the combined job j4_capboth.slurm.  Arm 1 (A-L1 under T3, NIGHT/cap_t3) is j4_capt3.py, run unchanged by the
same slurm, side by side on the same card.  This file is S-cap-T3 (j4_capt3) with S-net's corrector installed the way
j4_snet_entry installs it:
  child      j4_capt3.run_child, UNCHANGED (S-cap's capture v2_rec.install + j4_cap.install_acc, S-stop's T3 wrappers
             j4_ss.run_child around S-cheap's child j4_sc.run_child, then j4_cap.after_march with S-cap-T3's label route
             and columns), after j4_snet_entry's in-memory binding (extend(): j4_sc.STENCILS / load_stencil / StencilCorr
             -> NetCorr) and inside j4_snet_entry.run_with_box (snet_check.json per run).  --check (smoke T3 check only)
             = j4_snet_entry.CHECK: every fire compared with j4_nn's LS y_of (1e-4), as S-net's smoke.
  corrector  NET-LS = LS seed 2 of NN-OOL (R-1 frozen + MLP 70 -> 32 -> 32 -> 5, SiLU, L_log), the weights file pinned
             by sha256 2b0038c8... (j4_snet_entry.PARAMS_SHA), copied by the slurm to NIGHT/cap_net/W/ (sha256 checked).
  settings   ALT, gate 0.4, exit rule ON, stop variant T3 = S-net's arm NETT3 (j4_snet.tag_sn('NETT3')).
  runs (7)   the seven capture rungs of S-cap-T3 (KHr_64 N 192, 203, 215; TGVk0p2_64 N 147, 156, 165; KHk0p0336_64 N 192
             'H': diagnosis only).  No HERM runs here (arm 1 has them; HERM has no corrector).
  capture    S-cap-T3's, unchanged: every third step, first full attempt, the first fire, the plain pass after it, every
             later fire; labels with u* (S-cap's routes + TO_LANE_053 s5 a-d); same npz / csv format; byte ledger
             NIGHT/cap_net/done/bytes_ledger.json, cap 32 GB (its own; arm 1 has its own 32 GB).
  checks     gating, as S-cap-T3: (1) each run == S-net's NETT3 run of that rung (NIGHT/snet_2, read only;
             j4_sx.identity, passes.csv identical); (2) offline c == stored c to 1e-6 (S-norm, relative) with the
             network's offline map (cmap_net: numpy features + numpy R-1 (j4_cap.c_al1) + j4_nn's network forward on the
             float32 features); (3) every stored array finite; T3 (j4_capt3.t3_ok).  Record only: the same check with a
             numpy float64 forward of the network (c_max_rel_np64), the run's snet_check.json.  Any failure: no DONE,
             exit 5 (arm 1 is not touched).
  timing     the fire alone on the card = S-net's time step (j4_snet.py time, SNET_SUB=cap_net -> cap_net/done/
             sc_timing.json), run by the slurm after both smokes and before any run (no other process on the card).
             Run walls are SHARED-GPU walls (two arms side by side): report/capboth_walls.csv, flagged.
  memory     S-net's memory gate (j4_snet.py memgate, exit 6); the packing of the two arms ('pack'): per arm the
             per-process cap from its own smoke peak (J.caps, cs16's rule), slots arm 1 / arm 2 = 3 / 2 (<= 5 children
             in all, host memory, j4_cap.NPROC_MAX), sum of (cap x card + 512 MiB) <= 0.9 card, else fewer, else exit 6.
    python j4_capnet.py run ... --stencil NET-LS --cf NIGHT/cap_net --child sc --variant T3 --every 3 --budget DIR [...]
    python j4_capnet.py all     --night NIGHT [--snet snet_2] [--smoke-only] [--cpus n]
    python j4_capnet.py time    --night NIGHT          (S-net's timing, solo; cap_net/done/sc_timing.json)
    python j4_capnet.py pack    --night NIGHT [--cpus 16]   (prints 'N1 N2': the slots of arm 1 / arm 2)
    python j4_capnet.py walls   --night NIGHT          (report/capboth_walls.csv, both arms, shared-GPU flag)
    python j4_capnet.py tables  --night NIGHT
    python j4_capnet.py plan    --night NIGHT
    python j4_capnet.py check   --dir CAPDIR --cf NIGHT/cap_net"""
import json
import math
import os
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
LABEL = "S-cap-net"
RULE = CT3.RULE                                          # "exit rule ON"
SUB = "cap_net"
ARM1_SUB = CT3.SUB                                       # "cap_t3"
STENCIL = E.NET                                          # "NET-LS"
VARIANT = CT3.VARIANT                                    # "T3"
TAG = "NETT3_NETLS_ALT_g0p4_exiton"                      # == j4_snet.tag_sn("NETT3") (test 1)
SN_AID = "NETT3"
SNET_SUB = "snet_2"                                      # S-net's finished job 31354338 (FROM_LANE_094)
SN_TABLE_SHA = "0e2eda5f9460b28cf062587f9dbb1b5258f982d0b598bc400ef4496966c1d6d6"   # report/sn_table.csv, ORCD == laptop
CAP_RUNGS, HELD, EVERY, CAP_GB = CT3.CAP_RUNGS, CT3.HELD, CT3.EVERY, CT3.CAP_GB
NPROC_MAX = CT3.NPROC_MAX                                # 5 children in all (host memory), both arms together
ARM1_SLOTS = 3                                           # arm 1: 9 runs, arm 2: 7 runs
SMOKE_CAP, SMOKE_CAP_STEPS, SMOKE_FROM = CT3.SMOKE_CAP, CT3.SMOKE_CAP_STEPS, CT3.SMOKE_FROM
SMOKE_LABEL_MIN = CT3.SMOKE_LABEL_MIN
SMOKE_T3, SMOKE_T3_STEPS = CT3.SMOKE_T3, CT3.SMOKE_T3_STEPS
C_TOL = CAP.C_TOL
CTX_MIB = 512
SHARED_FLAG = "SHARED GPU: both arms side by side on one L40S (up to %d processes); not a solo wall" % NPROC_MAX


def say(m):
    print("[j4_capnet %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


# ================================================================================================ the child
def install_net(a):
    """S-net's binding, in this process: the weights guard (exit 2), --check, j4_sc's names -> the network"""
    E.CHECK["on"] = bool(a.check)
    E.load_params(a.cf or "")
    E.extend()


def run_child(a):
    install_net(a)
    return E.run_with_box(lambda: CT3.run_child(a), a)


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


def cmap_net(cf, np64=False):
    """the offline map of NET-LS from the pinned file under cf/W: f(z, k) -> c at fire k of the npz z.
    c = c_al1(W_R1, sigma 1, A-L1's offsets) [numpy, float64] + sd x g(X as float32) [j4_nn's network forward
    (make_fns(False)), or numpy float64 with np64]"""
    P, W_R1, _, _ = E.load_params(cf)
    one = np.ones(5)
    st = {}

    def g_of(X32):
        if np64:
            return net_np64(P, X32)
        if "g" not in st:
            _, jnp = NN.jx()
            st["g"] = NN.make_fns(False, None, "log")[0]
            st["P"] = E.device_params(P)
        _, jnp = NN.jx()
        return np.asarray(st["g"](st["P"], jnp.asarray(X32)), np.float64)

    def f(z, k):
        d, dp = z["d_%02d" % k], z["d_%02d" % (k - 1)]
        if d.dtype != np.float64 or dp.dtype != np.float64:
            raise ValueError("fire %d: d / d_prev not stored in float64 (%s, %s)" % (k, d.dtype, dp.dtype))
        c1 = CAP.c_al1(W_R1, one, E.OFF7, d, dp)
        sd, X = feats_np(d, dp)
        y = g_of(X.astype(np.float32))
        return c1 + (sd[:, None] * y.T).reshape(c1.shape)
    return f


# ================================================================================================ paths, guards
def job_dir(a):
    return os.path.join(a.night, SUB)


def arm1_dir(a):
    return os.path.join(a.night, ARM1_SUB)


def cmd_net(a, H, case, N, max_steps=None, check=False, probe=False, steps_from=None):
    """(cmd, env, base): S-cap-T3's capture command (j4_capt3.cmd_t3) with this file as the script, the network as the
    stencil, cf = this job's folder (the weights copy), the run folders under NIGHT/cap_net/<runs|smoke>/NETT3_..."""
    base = SX.base_of(H, TAG, bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SS.HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd[2] = THIS
    cmd += ["--stencil", STENCIL, "--cf", H, "--child", "sc", "--variant", VARIANT]
    cmd += (["--check"] if check else [])
    cmd += ["--every", str(EVERY), "--budget", os.path.join(H, "done"), "--cap-gb", str(CAP_GB)]
    cmd += (["--held-out"] if case in HELD else []) + (["--steps-from", str(int(steps_from))] if steps_from else [])
    cmd += (["--tight-probe"] if probe else [])
    return cmd, env, base


def plan(a, H):
    return [("capnet_%s_N%04d" % (c, N), "cap", c, N) + cmd_net(a, H, c, N) for c, N in CAP_RUNGS]


def snet_base(a):
    return SX.base_of(os.path.join(a.night, a.snet), TAG)


def ref_dir(a, case, N):
    """check 1's reference (read only): S-net's NETT3 run of the rung"""
    return HI.run_dir(snet_base(a), case, N)


def reads(a):
    n = a.night
    return [n, os.path.join(n, a.snet), os.path.join(n, "sstop"), os.path.join(n, "j2r2"), os.path.join(n, "lin"),
            os.path.join(n, "j4a"), os.path.join(n, "nn_ool_4"), os.path.join(n, "af"), os.path.join(n, "d1"),
            os.path.join(n, "sc"), os.path.join(n, "cap"), arm1_dir(a)]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    if h != os.path.realpath(os.path.join(a.night, SUB)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, SUB))
        raise SystemExit(2)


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
    """S-net done, its table the one read on the laptop (sha256), NETT3 ok on the seven rungs (its own rows)"""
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
        r = [x for x in rows if x.get("arm_id") == SN_AID and x.get("case") == c and str(x.get("N")) == str(N)]
        if not r or not CAP._truth(r[0].get("ok")) or int(float(r[0].get("fires") or 0)) < 1:
            miss.append("%s %s N %d: no ok row with fires in sn_table.csv" % (SN_AID, c, N))
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    return dict(sn_table=tab, sha256=sha)


def refs_and_estimate(a, H):
    paths, miss = [], []
    for c, N in CAP_RUNGS:
        r = ref_dir(a, c, N)
        p = r and os.path.join(r, "passes.csv")
        if not p or not os.path.exists(p):
            miss.append("%s %s N %d (%s)" % (SN_AID, c, N, r))
            continue
        paths.append((c, N, p))
    if miss:
        say("STOP: the reference runs of check 1 are missing: %s" % miss)
        raise SystemExit(2)
    est = CT3.estimate_rows(paths)
    est["note"] = "from S-net's NETT3 passes.csv (the reference run of check 1 is this run); cap of this arm alone"
    J.wjson(os.path.join(H, "done", "bytes_estimate.json"), est)
    HI._wcsv(os.path.join(H, "report", "capnet_bytes_estimate.csv"), est["rows"])
    say("byte estimate (S-net NETT3's passes.csv): %.2f GB (+ smoke <= %.2f GB), cap %.0f GB" % (
        est["total_gb"], est["smoke_gb_max"], CAP_GB))
    if not est["ok"]:
        say("STOP: the estimate is above %.0f GB: nothing run" % CAP_GB)
        raise SystemExit(2)
    return est


def snet_check_of(d, want_check):
    ck = (J.rjson(os.path.join(d, E.CHECK_FILE), {}) if d else {}) or {}
    ok = ck.get("net") == STENCIL and ck.get("params_sha256") == E.PARAMS_SHA and ck.get("corr_class") == "NetCorr"
    if want_check:
        ok = ok and bool(ck.get("check_ok"))
    return bool(ok), ck


# ================================================================================================ sub-steps (S-net's)
def snet_step(a, H, name):
    """S-net's own step (j4_snet.py memgate | time), unchanged, pointed at this folder (SNET_SUB=cap_net)"""
    env = dict(os.environ, SNET_SUB=SUB)
    with open(os.path.join(H, "log", "snet_%s.log" % name), "a") as lg:
        return subprocess.call([J.PY, "-B", SNET_PY, name, "--night", a.night], cwd=J.SI, env=env, stdout=lg,
                               stderr=subprocess.STDOUT)


# ================================================================================================ smoke
def smoke_items(a, H):
    c, N = SMOKE_CAP
    cmd1, env1, _ = cmd_net(a, H, c, N, max_steps=SMOKE_CAP_STEPS, probe=True, steps_from=SMOKE_FROM)
    c2, N2 = SMOKE_T3
    cmd2, env2, _ = cmd_net(a, H, c2, N2, max_steps=SMOKE_T3_STEPS, check=True)
    return [("cap", c, N, "cap", cmd1, env1), ("t3check", c2, N2, "t3check", cmd2, env2)]


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    res, ok, procs = dict(tree_commit=J.tree(), label=LABEL, rule=RULE, runs=[]), True, []
    for key, c, N, kind, cmd, env in smoke_items(a, H):
        lg = open(os.path.join(H, "log", "smoke_%s.log" % key), "a")
        procs.append((key, c, N, kind, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT), lg))
    peaks = []
    cmap = None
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
        ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
        tok, twhy = CT3.t3_ok(ss, need_check=(kind == "t3check"), need_after_fire=(kind == "t3check"))
        if cmap is None:
            cmap = cmap_net(H)
        ch = CAP.check_dir(os.path.join(d, "cap"), cmap)
        nok, ck = snet_check_of(d, want_check=(kind == "t3check"))
        row.update(t3_ok=tok, t3_why=twhy, t3_counts=ss.get("counts"), t3_cross_check=ss.get("cross_check"),
                   after_fire_logged=ss.get("after_fire_logged"), check23=ch, snet_check_ok=nok, snet_check=ck)
        g = g and tok and ch["ok"] and nok
        if kind == "cap":
            want = list(range(SMOKE_FROM, SMOKE_CAP_STEPS, EVERY))
            lab = {int(x["step"]): int(x["label_ok"]) for x in sr if x.get("step") not in (None, "")}
            nl = sum(lab.get(s_, 0) for s_ in want)
            row.update(label_steps=want, labelled_of_four=nl, label_by_step=lab,
                       label_gate="%d of %d labelled, any rule (need >= %d)" % (nl, len(want), SMOKE_LABEL_MIN),
                       tight_probe=[{k: x.get(k) for k in ("step", "tight_probe_status", "tight_probe_res",
                                                            "tight_probe_its")} for x in sr if x.get("tight_probe_status")])
            g = g and ch["fires"] >= 1 and nl >= SMOKE_LABEL_MIN
        try:
            row["prefix_vs_reference"] = SX.prefix_compare(ref_dir(a, c, N), d)
        except Exception as ex:                          # noqa: BLE001  record only
            row["prefix_vs_reference"] = dict(ok=None, why="%s: %s" % (type(ex).__name__, str(ex)[:200]))
        row["ok"] = g
        ok = ok and g
        res["runs"].append(row)
    res.update(ok=ok, peak_bytes=max(peaks) if peaks else None,
               note="the smoke ran beside arm 1's smoke on the same card (shared GPU); peaks are per process")
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s %s" % ("OK" if ok else "STOP", [(x["run"], x["ok"]) for x in res["runs"]]))
    return res


# ================================================================================================ packing (both arms)
def pack_of(card_mib, arms, cpus=16, limit=None):
    """arms: [(name, peak_bytes or None, live)] -> dict(name: dict(n, mf)), ok, why.  Per arm the cap mf from its own
    peak (J.caps' rule); slots ARM1_SLOTS / rest when both live, all NPROC_MAX for one; then fewer while the sum of
    n (mf card + ctx) passes limit x card"""
    limit = float(limit if limit is not None else getattr(J, "CARD_LIMIT", 0.9))
    live = [(n, p) for n, p, lv in arms if lv]
    out, why = {n: dict(n=0, mf=None, live=False) for n, _, _ in arms}, []
    tot = max(1, min(NPROC_MAX, int(cpus)))
    want = ({live[0][0]: min(ARM1_SLOTS, tot - 1), live[1][0]: tot - min(ARM1_SLOTS, tot - 1)} if len(live) == 2
            else {n: tot for n, _ in live})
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
                nproc_max=NPROC_MAX, rule="per arm: cap mf = J.caps(own smoke peak); both live: arm 1 %d, arm 2 the rest "
                "(<= %d children, host memory); fewer while sum n (mf card + %d MiB) > %.2f card" % (
                    ARM1_SLOTS, NPROC_MAX, CTX_MIB, limit))


def pack(a, H):
    import cs9
    card = cs9.card_mib()
    arms = []
    for name, Hx in ((ARM1_SUB, arm1_dir(a)), (SUB, H)):
        sm = J.rjson(os.path.join(Hx, "done", "smoke.json"), {}) or {}
        live = bool(sm.get("ok")) and not os.path.exists(os.path.join(Hx, "done", "DONE"))
        arms.append((name, sm.get("peak_bytes"), live))
    res = pack_of(card, arms, a.cpus)
    J.wjson(os.path.join(H, "done", "pack_%s_%s.json" % (os.environ.get("SLURM_JOB_ID", "x"),
                                                       os.environ.get("SLURM_RESTART_COUNT", "0"))), res)
    say("pack: %s" % json.dumps(res, default=str))
    if not res["ok"]:
        print("0 0")
        return 6
    print("%d %d" % (res["arms"][ARM1_SUB]["n"], res["arms"][SUB]["n"]))
    return 0


# ================================================================================================ runs, tables
def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = max(1, min(nproc, NPROC_MAX, int(a.cpus)))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes (this arm; arm 1 beside it)" % (mf, nproc))
    tasks = []
    for i, (tid, kind, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i,
                             done=lambda base=base, c=c, N=N: CAP.cap_run_dir(base, c, N) is not None))
    return cs.run_dag(H, tasks, nproc, "S-cap-net, %d runs" % len(tasks))


def wall_of(H, tid):
    rows = [ln.split() for ln in open(os.path.join(H, "done", tid + ".rc"))] if os.path.exists(
        os.path.join(H, "done", tid + ".rc")) else []
    ok = [r for r in rows if r and r[0] == "0"]
    return float(ok[-1][-1]) if ok else None


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    cmap, cmap64 = cmap_net(H), cmap_net(H, np64=True)
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json"), {}) or {}
    runs_, steps, recs, bad = [], [], [], []
    for tid, kind, c, N, cmd, env, base in plan(a, H):
        d = CAP.cap_run_dir(base, c, N)
        row = dict(run=tid, case=c, N=N, arm="%s NET-LS ALT gate 0.4 %s" % (SN_AID, VARIANT), stencil=STENCIL,
                   variant=VARIANT, heldout=("H" if c in HELD else ""), rule=RULE, dir=d)
        if d is None:
            row.update(ok=False, why="no finished run")
            bad.append(tid + ": no finished run")
            runs_.append(row)
            continue
        st = J.rjson(os.path.join(d, "cap", "cap_stat.json"), {}) or {}
        r = ref_dir(a, c, N)
        idn = SX.identity(r, d)
        pc = (idn.get("passes.csv") or {}).get("identical")
        sp = os.path.join(d, "cap", "steps.csv")
        ch = CAP.check_dir(os.path.join(d, "cap"), cmap)
        ch64 = CAP.check_dir(os.path.join(d, "cap"), cmap64, tol=float("inf"))
        ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
        tok, twhy = CT3.t3_ok(ss)
        nok, ck = snet_check_of(d, want_check=False)
        cnt = ss.get("counts") or {}
        row.update(reference=r, check1_identity=bool(idn.get("ok")), check1_passes_csv_identical=pc,
                   check1_detail=json.dumps(idn, default=str)[:1500], cap_ok=st.get("ok"), why=st.get("why"),
                   steps=st.get("steps"), labelled=st.get("labelled"), records=st.get("records"),
                   labels_by_rule=json.dumps(CT3.rules_count(HI._rcsv(sp) if os.path.exists(sp) else [])),
                   gb=(st.get("size") or {}).get("gb"), granted=(st.get("size") or {}).get("granted"),
                   files=ch["files"], fires_captured=ch["fires"], fires_run=ck.get("fires"), check2_c_ok=ch["c_ok"],
                   check2_c_max_rel=ch["c_max_rel"], c_max_rel_np64_record_only=ch64["c_max_rel"],
                   check3_finite=ch["finite"], t3_ok=tok, t3_why="; ".join(twhy),
                   t3_after_fire=ss.get("after_fire_logged"), t3_changed=cnt.get("changed"),
                   t3_theta_removed=cnt.get("theta_removed"), t3_theta_added=cnt.get("theta_added"),
                   t3_cross_check=(ss.get("cross_check") or {}).get("ok"), snet_check_ok=nok,
                   params_sha256=ck.get("params_sha256"),
                   t_fire_ms_solo=(1e3 * (tm.get("seconds") or {}).get(STENCIL, float("nan")) if tm else None),
                   ratio_fire_over_N2_solo=(tm.get("ratio_to_N2") or {}).get(STENCIL),
                   wall_s_shared_gpu=wall_of(H, tid), wall_flag=SHARED_FLAG)
        g = (bool(idn.get("ok")) and pc is True and bool(st.get("ok")) and ch["ok"]
             and bool((st.get("size") or {}).get("granted")) and tok and nok)
        J.wjson(os.path.join(d, "cap", "checks23.json"), dict(ch, np64_record_only=ch64))
        row["ok"] = g
        if not g:
            bad.append("%s: identity %s (passes.csv %s), capture %s, c check %s, finite %s, T3 %s, net %s" % (
                tid, idn.get("ok"), pc, st.get("ok"), ch["c_ok"], ch["finite"], tok, nok))
        runs_.append(row)
        for f, acc in (("steps.csv", steps), ("records.csv", recs)):
            p = os.path.join(d, "cap", f)
            if os.path.exists(p):
                acc += [dict(x, run=tid) for x in HI._rcsv(p) if not x.get("empty")]
    HI._wcsv(os.path.join(rep, "capnet_runs.csv"), runs_)
    HI._wcsv(os.path.join(rep, "capnet_steps_all.csv"), steps or [dict(empty=1)])
    HI._wcsv(os.path.join(rep, "capnet_records_all.csv"), recs or [dict(empty=1)])
    J.wjson(os.path.join(rep, "capnet_status.json"), dict(
        label=LABEL, stencil=STENCIL, variant=VARIANT, rule=RULE, failed=bad, runs=len(runs_), tree_commit=J.tree(),
        params=dict(file=E.params_path(H), sha256=E.PARAMS_SHA, source=E.PARAMS_SRC), timing_solo=tm,
        checks=("1: the run == S-net's NETT3 run (NIGHT/%s): j4_sx.identity; 2: offline c (numpy features + numpy R-1 + "
                "j4_nn's network forward on float32 features) == stored c to %g (S-norm, relative); 3: every stored field "
                "array finite; T3: variant T3, 0 violations, theta_added 0, no gate after a fire, cross-check ok; the run's "
                "snet_check.json names NET-LS, NetCorr and the pinned sha256" % (a.snet, C_TOL)),
        walls=SHARED_FLAG))
    say("tables: %d runs, failed %s" % (len(runs_), bad))
    return bad


def walls(a, H):
    """both arms' run walls (cs.run_dag's done/<task>.rc, last field), flagged as shared-GPU walls"""
    rows = []
    for arm, Hx, P in ((ARM1_SUB, arm1_dir(a), [x[0] for x in CT3.plan(a, arm1_dir(a))]),
                       (SUB, H, [x[0] for x in plan(a, H)])):
        for tid in P:
            p = os.path.join(Hx, "done", tid + ".rc")
            for ln in (open(p).read().splitlines() if os.path.exists(p) else []):
                f = ln.split()
                if f:
                    rows.append(dict(arm=arm, run=tid, rc=f[0], end=" ".join(f[1:-1]), wall_s=f[-1], shared_gpu=1,
                                     flag=SHARED_FLAG))
    HI._wcsv(os.path.join(H, "report", "capboth_walls.csv"), rows or [dict(empty=1, flag=SHARED_FLAG)])
    say("walls: %d rows (shared GPU)" % len(rows))
    return 0


# ================================================================================================ main
def parser():
    ap = CT3.parser()                                   # S-cap-T3's arguments, then this file's changes
    for act in ap._actions:
        if act.dest == "stencil":
            act.choices = (STENCIL,)
        elif act.dest == "child":
            act.choices = ("sc",)
        elif act.dest == "cmd":
            act.choices = ("run", "all", "tables", "check", "plan", "time", "memgate", "pack", "walls")
    ap.add_argument("--snet", default=SNET_SUB)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub = SUB
    if a.cmd == "run":
        if a.child != "sc" or not a.budget:
            raise SystemExit("j4_capnet run: --child sc and --budget are required")
        if a.exit != "on":
            raise SystemExit("j4_capnet run: exit rule ON only")
        if a.stencil != STENCIL or a.variant != VARIANT or not a.cf:
            raise SystemExit("j4_capnet run: the capture child is NET-LS under T3 with --cf (got %r, %r, %r)" % (
                a.stencil, a.variant, a.cf))
        return run_child(a)
    if a.cmd == "check":
        r = CAP.check_dir(a.dir, cmap_net(a.cf))
        print(json.dumps(r, default=str, indent=1))
        return 0 if r["ok"] else 5
    if not a.night:
        raise SystemExit("j4_capnet: --night is required")
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results", "W"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = SUB
    if a.cmd == "pack":
        return pack(a, H)
    if a.cmd == "walls":
        return walls(a, H)
    if a.cmd == "time":
        rc = snet_step(a, H, "time")
        say("timing (solo, S-net's time step): rc %d, %s" % (rc, os.path.join(H, "done", "sc_timing.json")))
        return rc
    if a.cmd == "memgate":
        return snet_step(a, H, "memgate")
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    g = dict(weights=weights_guard(a, H), snet=snet_guard(a))
    old = J.rjson(os.path.join(H, "done", "capnet_guard.json"))
    if old and (old.get("weights") or {}).get("params_copy", {}).get("sha256") != g["weights"]["params_copy"]["sha256"]:
        say("STOP: the weights copy changed since this job's first segment")
        return 2
    J.wjson(os.path.join(H, "done", "capnet_guard.json"), g)
    refs_and_estimate(a, H)
    if not (J.rjson(os.path.join(H, "done", "snet_mem_gate.json"), {}) or {}).get("ok"):
        rc = snet_step(a, H, "memgate")
        if rc != 0:
            say("STOP: the memory gate refused or failed (rc %d; done/snet_mem_gate*.json, log/snet_memgate.log)" % rc)
            return 6
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if (tm.get("ratio_to_N2") or {}).get(STENCIL) is None:
        say("WARNING: no solo timing yet (the slurm times before the runs); timing now, arm 1 may share the card")
        snet_step(a, H, "time")
        J.wjson(os.path.join(H, "done", "timing_NOT_SOLO.json"), dict(note="timed inside 'all', possibly shared"))
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
