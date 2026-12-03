"""j4_ilsv.py -- IL-SV: the SOLVER RETEST of in-loop training round 1 (job 31433287, output NIGHT/il_r1_b; results
FROM_LANE_103; spec FROM_LANE_097 section (d)).  Sanaa (3 Dec 2026) wants in-loop HERMES vs HERM vs Anderson numbers and
approved the two recommended maps.  The same solver setup as S-net (job 31354338, commit c4eeca81, j4_snet.py): 28 rungs,
ALT, gate 0.4, exit rule ON, each map under the present stop test AND S-stop's T3.  New file; no existing file is edited
(j4_snet, j4_snet_entry, j4_sc, j4_ss, j4_sf, j4_nn, hn_inloop and every solver file are imported as they are).

ARMS (ALT, gate 0.4, exit rule ON; the 28 rungs of hn_inloop.J2_CASES: TGVk0p2_64, TGVk0p252_64, KHr_64, KHk0p0336_64,
seven N each) -> 4 x 28 = 112 runs:
  NPO    NPO-LS (N-PO seed 0: F-X frozen + the network, trained on HERM + in-loop data), present stop test, S-cheap's
         child through j4_ilsv_entry.py sc
  NPOT3  NPO-LS under S-stop's T3 (j4_ss.run_child, its wrappers unchanged) through j4_ilsv_entry.py ss
  FPO    F-PO (the linear map refit on HERM + in-loop data, A-L1's form), present stop test
  FPOT3  F-PO under T3
REFERENCES, read and never rerun: HERM, AA1 (the ladder), C2 (the cheap stencil A-L1, present test), A3 (A-L1 under T3),
NET and NETT3 (S-net's network) -- all six rows read from S-net's own table NIGHT/snet_2/report/sn_table.csv (job
31354338; sha256 pinned SNET_TABLE_SHA; its HERM / AA1 / C2 / A3 rows equal S-stop's ss_table.csv to 1e-9, FROM_LANE_094).
ORDER INSIDE THE JOB:
 1 guards (the map files, source and copy, sha256 pinned in j4_ilsv_entry; S-net's table; the output folder)
 2 memory gate (GPU, alone; exit 6): the fire programs (NPO-LS, NPO-X, NPO-LS's --check reference, F-PO's roll map,
   F-PO's --check reference) compiled at 5 x 64^3; need = the weights + the largest program <= 0.5 x 46068 MiB
 3 smoke (one wave, KHr_64 N 203, three steps; exit 5 on any failure; S-net's smoke, this job's maps):
     FXP    S-cheap's own StencilCorr with W = N-PO's linear part F-X, sigma 1, A-L1's 7 offsets (reference)
     NPOX   this job's NetCorr with the network removed (F-X through S-net's feature path), --check (roll map, 1e-12)
     NPO    NPO-LS --check (j4_nn's LS forward on float32 features, 1e-4)      NPOT3  the same under T3 (+ j4_sf.t3_check)
     FPO    F-PO --check (j4_nn's offline linear path, 1e-12)                  FPOT3  the same under T3 (+ j4_sf.t3_check)
   IDENTITY: NPOX == FXP by j4_snet.near_identity (bit for bit, else 1e-6 relative; list cells element by element),
   fire counts equal and >= 1
 4 timing (GPU, alone, j4_taskp.med: 5 warm-ups, median of 30 blocked calls): the fire of each map as the solver calls
   it (NPO-LS: features + F-X + the network + scaling; F-PO: S-cheap's roll map), NPO-X, FX-P, the network forward alone,
   A-L1, N2 -> done/sc_timing.json; price of a fire = (t_fire / t_N2) x the case's N2 price + 1 axpy (j4_sc.fire_price);
   S-cheap's price_check on the smoke runs (both maps must price)
 5 the 112 runs (j4_sc.runs: S-cheap's packing, caps from the smoke's peak, resume)
 6 tables (report/): il_table.csv per rung (HERM, AA1, C2, A3, NET, NETT3 read; NPO, NPOT3, FPO, FPOT3: dt, C,
   C_without_fire, C_ops, C / HERM, C / AA1, C / C2, C / A3, C / NET, C / NETT3 each with the final-time error ratio
   beside it, passes per accepted full step, passes per step, accepted full steps, steps redone in pieces, rejections
   after a fire, fires per step, S-stop's stop columns), il_fire_counts.csv, il_equal_error.csv (S-net's envelope rule,
   six targets per case, over the ten methods), il_status.json (with the row identities C / ref x C_ref == C)
Writes only NIGHT/$ILSV_SUB (env, default ilsv): json and csv, plus the two map copies under W/ (written by the slurm).
    python j4_ilsv.py all     --night NIGHT [--smoke-only]
    python j4_ilsv.py memgate|time --night NIGHT
    python j4_ilsv.py tables  --night NIGHT
    python j4_ilsv.py plan    --night NIGHT                                          (prints the runs, writes nothing)"""
import argparse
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
import j4_ilsv_entry as IE  # noqa: E402  (no jax at import)
import j4_snet as SN  # noqa: E402  (S-net's driver: near_identity, envelope, cost_at, dt_of, _fl; no jax at import)

E, SC, NN, JSS, SF = IE.E, SN.SC, SN.NN, SN.JSS, SN.SF
SX, HI, J, TP = SN.SX, SN.HI, SN.J, SN.TP
THIS = os.path.abspath(__file__)
ENTRY = os.path.join(CODE, "j4_ilsv_entry.py")

SUB, LABEL, RULE = "ilsv", "IL-SV", "exit rule ON"
SUB_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
HN_ARM = "LIN_ALT_g0.4"
NPO, NPO_X, FX_P, FPO = IE.NPO, IE.NPO_X, IE.FX_P, IE.FPO
RUNGS28 = list(SC.RUNGS28)
ARMS_IL = (("NPO", NPO, "ALT", "0.4", "on", RUNGS28), ("NPOT3", NPO, "ALT", "0.4", "on", RUNGS28),
           ("FPO", FPO, "ALT", "0.4", "on", RUNGS28), ("FPOT3", FPO, "ALT", "0.4", "on", RUNGS28))
ARM_N = {x[0]: x for x in ARMS_IL}
VARIANT = {"NPOT3": "T3", "FPOT3": "T3"}
ARM_KIND = {"NPO": "sc", "NPOT3": "ss", "FPO": "sc", "FPOT3": "ss"}
CORR_CLASS = {NPO: "NpoCorr", FPO: "FpoCorr"}
SMOKE_RUNG = SN.SMOKE_RUNG                                # KHr_64 N 203, S-net's
SMOKE_STEPS = SN.SMOKE_STEPS                              # 3
# ---- S-net's table (job 31354338), read only: the six reference methods per rung
SNET_SUB = "snet_2"
SNET_TABLE = "snet_2/report/sn_table.csv"
SNET_TABLE_SHA = "0e2eda5f9460b28cf062587f9dbb1b5258f982d0b598bc400ef4496966c1d6d6"
SNET_TABLE_SHA_SOURCE = ("sha256 of the laptop copy solver_job_results_20261130/Snet_31354338/report/sn_table.csv, "
                         "sha256-equal to ORCD's (FROM_LANE_094)")
REFS_READ = ("HERM", "AA1", "C2", "A3", "NET", "NETT3")
OWN = tuple(x[0] for x in ARMS_IL)
METHODS = REFS_READ + OWN
VS = ("AA1", "C2", "A3", "NET", "NETT3")                  # the reference columns beside C / HERM on every own row
RATIOS = tuple((x, y) for x in OWN for y in ("HERM",) + VS) + (("NPO", "FPO"), ("NPOT3", "FPOT3"))
N_TARGETS = SN.N_TARGETS                                  # 6


def say(m):
    print("[j4_ilsv %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def tag_il(aid):
    """= j4_sc.tag_of under this job's arm lookup"""
    _, st, mode, gate, ex, _ = ARM_N[aid]
    return "%s_%s_%s_g%s_exit%s" % (aid, st.replace("-", ""), mode, gate.replace(".", "p"), ex)


def label_il(aid):
    _, st, mode, gate, ex, _ = ARM_N[aid]
    return "%s %s %s gate %s %s" % (aid, st, mode, gate, VARIANT.get(aid, "present stop test"))


# ================================================================================================ paths and guards
def sub_of():
    """the output sub-folder of NIGHT: env ILSV_SUB, default "ilsv"; one plain path component (the slurm checks the same)"""
    v = os.environ.get("ILSV_SUB", "") or SUB
    if not SUB_RE.match(v) or v in (".", ".."):
        say("STOP: ILSV_SUB=%r is not one plain folder name" % v)
        raise SystemExit(2)
    return v


def job_dir(a):
    return os.path.join(a.night, sub_of())


def al1_cf(a):
    return os.path.join(a.night, "j4a", "cf")


def reads(a):
    n = a.night
    return [n] + [os.path.join(n, x) for x in ("j2r2", "sc", "sstop", "lin", "j4a", "nn_ool_4", "sfit", "af", "snet",
                                              SNET_SUB, "il_r1", IE.ROUND1, "cap_t3", "cap_net_2")]


def out_guard(a, H):
    h = os.path.realpath(H)
    for r in reads(a):
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads (%s)" % (H, r))
            raise SystemExit(2)
    sub = sub_of()
    if h != os.path.realpath(os.path.join(a.night, sub)):
        say("STOP: the output folder %s is not NIGHT/%s" % (H, sub))
        raise SystemExit(2)


def guards(a, H):
    """the files this job reads, with their sha256 (done/il_reads.json).  STOP, exit 2: a constant still open, a map file
    (source or copy) not the pinned one, S-net's table not the pinned one, a file missing, a file changed between segments"""
    miss = ["constant still open: %s" % k for k in IE.open_constants()]
    out = {}
    for nm, p, want in (("npo_source", os.path.join(a.night, IE.NPO_SRC), IE.NPO_SHA),
                        ("npo_copy", IE.npo_path(H), IE.NPO_SHA),
                        ("fpo_source", os.path.join(a.night, IE.FPO_SRC), IE.FPO_SHA),
                        ("fpo_copy", IE.fpo_path(H), IE.FPO_SHA),
                        ("snet_table", os.path.join(a.night, SNET_TABLE), SNET_TABLE_SHA)):
        sha = SC.sha256(p) if os.path.exists(p) else None
        out[nm] = dict(file=p, sha256=sha)
        if not want or sha != want:
            miss.append("%s has sha256 %s; pinned %s" % (p, sha, want))
    for p in (os.path.join(a.night, "lin", "DONE"), os.path.join(a.night, "lin", "lin_W.npz"),
              os.path.join(a.night, SNET_SUB, "done", "DONE"), os.path.join(a.night, IE.ROUND1, "done", "DONE")):
        if not os.path.exists(p):
            miss.append("%s missing" % p)
    if miss:
        for m in miss:
            say("STOP: %s" % m)
        raise SystemExit(2)
    for k, p in (("ladder_lin_W", os.path.join(a.night, "lin", "lin_W.npz")),
                 ("snet_timing", os.path.join(a.night, SNET_SUB, "done", "sc_timing.json")),
                 ("A-L1", os.path.join(al1_cf(a), "W", "A-L1.npz"))):
        out[k] = dict(file=p, sha256=(SC.sha256(p) if os.path.exists(p) else None))
    p = os.path.join(H, "done", "il_reads.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in out.items()}:
        say("STOP: a file this job reads changed since its first segment (%s)" % p)
        raise SystemExit(2)
    J.wjson(p, out)
    return out


# ================================================================================================ step 2: memory gate
def mem_programs(P, W_X, W_F):
    jax, _ = NN.jx()
    S = jax.ShapeDtypeStruct
    Ps = [(S(W.shape, np.float32), S(b.shape, np.float32)) for W, b in P]
    ds = S(SN.field_shape(), np.float64)
    w70, s5 = S((5, NN.NFEAT), np.float64), S((5,), np.float64)
    return [("fire %s" % NPO, E.fire_fn(W_X, E.NET), (Ps, ds, ds)),
            ("fire %s" % NPO_X, E.fire_fn(W_X, E.NET_R1), (Ps, ds, ds)),
            ("--check reference of %s" % NPO, E.ref_fn(W_X, E.NET), (Ps, ds, ds)),
            ("fire %s (S-cheap's roll map)" % FPO, TP.roll_fn(IE.OFF7), (w70, s5, ds, ds)),
            ("--check reference of %s" % FPO, IE.fpo_ref_fn(W_F), (ds, ds))]


def memgate_step(a, card=None, frac=None):
    """-> rc 0 / 6; done/il_mem_gate.json (j4_nn.mem_gate's record), il_mem_gate_FAILED.json on failure"""
    H = job_dir(a)
    P, W_X, pn, sn = IE.load_npo(H)
    W_F, pf, sf = IE.load_fpo(H)
    resident = int(sum(W.nbytes + b.nbytes for W, b in P) + W_X.nbytes + W_F.nbytes + 5 * 8)
    res = NN.mem_gate(mem_programs(P, W_X, W_F), resident, card=card, frac=frac)
    res.update(npo=pn, npo_sha256=sn, fpo=pf, fpo_sha256=sf, field_shape=list(SN.field_shape()), cache_bytes_on_card=0,
               note="cache-free: each fire keeps its map's weights only (resident); d, d_prev, the features and the "
                    "hidden layers are the program's arguments / temporaries.  Each solver process of the packing holds "
                    "one map; the packing itself is capped from the smoke's measured peak (j4_sc.runs, J.caps)")
    J.wjson(os.path.join(H, "done", "il_mem_gate.json"), res)
    if not res["ok"]:
        J.wjson(os.path.join(H, "done", "il_mem_gate_FAILED.json"), res)
    say("memory gate: need %.3f GB (resident %.6f GB + largest program %.3f GB) vs budget %.2f GB: %s" % (
        res["need_bytes"] / 1e9, res["resident_bytes"] / 1e9, res["largest_program_bytes"] / 1e9, res["budget_bytes"] / 1e9,
        "OK" if res["ok"] else "REFUSED"))
    return 0 if res["ok"] else 6


# ================================================================================================ the run path
_SC_CMD_OF = SC.cmd_of


def cmd_child(a, H, case, N, kind, stencil, tag, max_steps=None, variant=None, check=False):
    """hn_inloop's child command (arm LIN_ALT_g0.4, exit on) with this job's entry as the script, the child named"""
    base = SX.base_of(H, tag, bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, HN_ARM, "on", HI.attempt_root(base), max_steps)
    cmd = cmd[:2] + [ENTRY, kind] + cmd[3:] + ["--stencil", stencil, "--cf", job_dir(a)]
    if kind == "ss":
        cmd += ["--child", "sc", "--variant", variant]
    if check:
        cmd += ["--check"]
    return cmd, env, base


def cmd_of_il(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """this job's arms: the entry's child (--check on smoke runs); anything else: S-cheap's cmd_of, unchanged"""
    if aid not in ARM_N:
        return _SC_CMD_OF(a, H, case, N, aid=aid, max_steps=max_steps, plain=plain, ladder=ladder)
    st = ARM_N[aid][1]
    return cmd_child(a, H, case, N, ARM_KIND[aid], st, tag_il(aid), max_steps, VARIANT.get(aid), bool(max_steps))


def arm_il():
    d = {k: v for k, v in SC.ARM.items() if k not in SC.ARM_SG}
    d.update(ARM_N)
    return d


def il():
    """S-cheap's module names bound to this job's values for the length of one call of S-cheap's own function"""
    return SC._swapped(ARMS=ARMS_IL, ARM=arm_il(), cmd_of=cmd_of_il, STENCILS=(NPO, FPO), fire_price=SC.fire_price)


def plan(a, H):
    with il():
        return SC.plan(a, H)                             # NPO, NPOT3, FPO, FPOT3 on the 28 rungs each


# ================================================================================================ step 3: smoke
SMOKE_KEYS = ("FXP", "NPOX", "NPO", "NPOT3", "FPO", "FPOT3")


def smoke_items(a, H):
    c, N = SMOKE_RUNG
    ms = SMOKE_STEPS
    it = []
    for key, st, tag, chk in (("FXP", FX_P, "FXP_ALT_g0p4_exiton_ref", False),
                              ("NPOX", NPO_X, "NPOX_ALT_g0p4_exiton_ident", True)):
        cmd, env, _ = cmd_child(a, H, c, N, "sc", st, tag, ms, None, chk)
        it.append((key, cmd, env, c, N))
    for aid in OWN:
        cmd, env, _ = cmd_of_il(a, H, c, N, aid=aid, max_steps=ms)
        it.append((aid, cmd, env, c, N))
    return it


def il_check_ok(d, stencil):
    """the run's ilsv_check.json: --check held on every fire (>= 1), the right map class and the pinned file"""
    ck = (J.rjson(os.path.join(d, IE.CHECK_FILE), {}) if d else {}) or {}
    want_cls = "NpoCorr" if stencil in (NPO, NPO_X) else "FpoCorr"
    want_sha = IE.FPO_SHA if stencil == FPO else IE.NPO_SHA
    ok = bool(ck.get("check_ok")) and ck.get("stencil") == stencil and ck.get("corr_class") == want_cls \
        and bool(want_sha) and ck.get("map_sha256") == want_sha
    return ok, ck


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    items = smoke_items(a, H)
    got = JSS._launch(H, items)
    res, ok, peaks, rows = dict(tree_commit=J.tree(), runs=[], rung=list(SMOKE_RUNG), steps=SMOKE_STEPS), True, [], {}
    for key, cmd, env, c, N in items:
        rc, d = got[key]
        r = JSS._peak(c, N, d, rc)
        peaks.append(r.get("peak_bytes") or 0)
        v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
        sv = J.rjson(os.path.join(d, "sc_variant.json"), {}) or {}
        fires = (v.get("lin_cnt") or {}).get("fires")
        st = cmd[cmd.index("--stencil") + 1]
        g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and v.get("exit_installed") and not v.get("rec_errors")
                 and sv.get("schemes", 0) >= 1 and (fires or 0) >= 1 and sv.get("map_built") and sv.get("stencil") == st)
        why = []
        if key != "FXP":
            ck_ok, ck = il_check_ok(d, st)
            g = g and ck_ok
            why += [] if ck_ok else ["%s: %s" % (IE.CHECK_FILE, {k: ck.get(k) for k in (
                "check_ok", "stencil", "corr_class", "map_sha256", "fires", "check_record")})]
        else:
            ck = J.rjson(os.path.join(d, IE.CHECK_FILE), {}) or {}
            g = g and ck.get("corr_class") == "StencilCorr" and ck.get("map_sha256") == IE.NPO_SHA
        t3 = None
        if key in VARIANT:
            t3 = SF.t3_check(d)
            g = g and t3["ok"]
        rows[key] = dict(run=key, case=c, N=N, rc=rc, ok=bool(g), dir=d, C=r.get("C"), failed=r.get("failed"),
                         peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"), exit=v.get("exit"), sc=sv,
                         il_check=ck, t3_check=t3, why=why)
        res["runs"].append(rows[key])
        ok = ok and g
    idn = SN.near_identity(rows["FXP"]["dir"], rows["NPOX"]["dir"])
    idn["fires_FXP"] = (rows["FXP"].get("lin_cnt") or {}).get("fires")
    idn["fires_NPOX"] = (rows["NPOX"].get("lin_cnt") or {}).get("fires")
    idn["ok"] = bool(idn["ok"] and idn["fires_FXP"] == idn["fires_NPOX"] and (idn["fires_FXP"] or 0) >= 1)
    ok = ok and idn["ok"]
    res.update(identity_NPOX_vs_FXP=idn, ok=bool(ok), peak_bytes=max(peaks) if peaks else None,
               fires={k: (x.get("lin_cnt") or {}).get("fires") for k, x in rows.items()})
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s (identity NPOX == FXP: %s, bitwise %s, max rel %.2e; fires %s; runs %s)" % (
        "OK" if ok else "STOP", idn["ok"], (idn["bitwise"] or {}).get("ok"), idn["max_rel"], res["fires"],
        {k: x["ok"] for k, x in rows.items()}))
    return res


# ================================================================================================ step 4: timing
def time_step(a):
    """each map's fire as the solver calls it and N2, alone on the card (j4_taskp.med) -> done/sc_timing.json (the file
    j4_sc.fire_price reads; keys NPO-LS, F-PO, ...).  S-net's time_step with this job's maps; its inputs, its N2 call"""
    H = job_dir(a)
    P, W_X, pn, sn = IE.load_npo(H)
    W_F, pf, sf = IE.load_fpo(H)
    jax, jnp = NN.jx()
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)                       # j4_sc.timing's inputs (S-net's order of draws)
    sig = jnp.asarray(rng.uniform(size=5))               # noqa: F841  (drawn to keep j4_sc.timing's random stream)
    d, dp = (jnp.asarray(rng.normal(size=SN.field_shape())) for _ in range(2))
    Pj = E.device_params(P)
    f_net, f_x = E.fire_fn(W_X, E.NET), E.fire_fn(W_X, E.NET_R1)
    T, info = {}, {}
    T[NPO] = TP.med(lambda: f_net(Pj, d, dp))
    T[NPO_X] = TP.med(lambda: f_x(Pj, d, dp))
    g_of, _ = NN.make_fns(False, None, "log")
    sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)[:, None, None, None]
    X32 = NN.feats_full(jnp.concatenate([d / sd, dp / sd], axis=0)).astype(jnp.float32)
    gj = jax.jit(g_of)
    T["network_forward_only"] = TP.med(lambda: gj(Pj, X32))
    r7 = TP.roll_fn(IE.OFF7)
    one = jnp.ones(5, jnp.float64)
    WXj, WFj = jnp.asarray(W_X, jnp.float64), jnp.asarray(W_F, jnp.float64)
    T[FX_P] = TP.med(lambda: r7(WXj, one, d, dp))
    T[FPO] = TP.med(lambda: r7(WFj, one, d, dp))
    pal1 = os.path.join(al1_cf(a), "W", "A-L1.npz")
    if os.path.exists(pal1):
        st = IE._LOAD0("A-L1", al1_cf(a))
        fa, Wa, sa = TP.roll_fn(st["offs"]), jnp.asarray(st["W"], jnp.float64), jnp.asarray(st["sigma"], jnp.float64)
        T["A-L1"] = TP.med(lambda: fa(Wa, sa, d, dp))
        info["A-L1"] = dict(file=pal1, sha256=st["sha256"])
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    PN = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26) + SN.field_shape()[1:]), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
    T["N2"] = TP.med(lambda: fn(PN, x))
    ch = SC.charge_of(len(IE.OFF7))
    info[NPO] = dict(params=pn, sha256=sn, charge_per_fire=ch, what=(
        "the solver's fire: features (A-L1's 70 columns by rolls) + F-X (float64) + the network (float32) + scaling"))
    info[NPO_X] = dict(params=pn, sha256=sn, charge_per_fire=ch, what="the same path, F-X alone (smoke identity)")
    info[FX_P] = dict(what="j4_taskp.roll_fn(A-L1's 7 offsets) with F-X (S-cheap's map; smoke reference)")
    info[FPO] = dict(file=pf, sha256=sf, charge_per_fire=ch, what="j4_taskp.roll_fn(A-L1's 7 offsets) with F-PO, sigma 1 "
                                                                   "(S-cheap's map, as the solver calls it)")
    info["network_forward_only"] = dict(what="g(P, X32) alone on prebuilt float32 features (record only)")
    snet_t = J.rjson(os.path.join(a.night, SNET_SUB, "done", "sc_timing.json")) or {}
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, stencils=info, device=str(jax.devices()[0]),
               snet_timing_read=dict(file=os.path.join(a.night, SNET_SUB, "done", "sc_timing.json"),
                                     ratio_to_N2=snet_t.get("ratio_to_N2"), seconds=snet_t.get("seconds")),
               rule="median of 30 blocked calls after 5 warm-ups, alone on the card (j4_taskp.med); N2 = j4_sc.timing's "
                    "network call; the price of a fire = ratio x the case's N2 price + 1 axpy (j4_sc.fire_price)")
    J.wjson(os.path.join(H, "done", "sc_timing.json"), out)
    say("timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


def price_check(a, H, sm):
    with il():                                           # S-cheap's price_check: NPO-LS and F-PO must both price
        return SC.price_check(a, H, sm)


def runs(a, H, sm):
    say("IL-SV: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        sum(len(x[5]) for x in ARMS_IL)))
    with il():
        return SC.runs(a, H, sm)


# ================================================================================================ step 6: tables
def snet_rows(a):
    """S-net's table (read only): {(arm id, case, N): its row} for the six reference methods; None when absent"""
    p = os.path.join(a.night, SNET_TABLE)
    if not os.path.exists(p):
        return None, p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm_id") in REFS_READ:
            out[(r["arm_id"], r["case"], int(float(r["N"])))] = {k: SC._num(v) for k, v in r.items()}
    return out, p


def snet_row(tab, src, aid, case, N):
    base = dict(label="S-net table", case=case, N=N, arm_id=aid, exit="on", rule=RULE)
    if tab is None:
        return dict(base, ok=False, status="S-net's table is missing: %s" % src)
    r = tab.get((aid, case, N))
    if r is None:
        return dict(base, ok=False, status="no row of %s in %s" % (aid, src))
    r = dict(r, N=N, read_from=src)
    r["note"] = ("READ from S-net's table (%s, job 31354338), not rerun: priced there (HERM / AA1: the ladder's records; "
                 "C2 / A3: S-cheap's / S-stop's timing; NET / NETT3: S-net's timing)" % src)
    return r


def own_row(a, H, aid, c, N, herm):
    with il():
        r = SC.own_row(a, H, aid, c, N, herm, None)
    st = ARM_N[aid][1]
    r.update(label=LABEL, stencil=st, arm=label_il(aid), exit="on", rule=RULE, variant=VARIANT.get(aid, "present"),
             note="this job's run; the fire priced at this job's card timing of the map's fire (done/sc_timing.json)")
    if r.get("status") == "no records":
        return r
    d = HI.run_dir(SX.base_of(H, tag_il(aid)), c, N)
    ck = J.rjson(os.path.join(d, IE.CHECK_FILE), {}) or {}
    want_sha = IE.FPO_SHA if st == FPO else IE.NPO_SHA
    r.update(map_sha256=ck.get("map_sha256"), corr_class=ck.get("corr_class"))
    r["ok"] = bool(r.get("ok") and bool(want_sha) and ck.get("map_sha256") == want_sha
                   and ck.get("corr_class") == CORR_CLASS[st] and ck.get("stencil") == st)
    if aid in VARIANT:                                   # S-stop's counters and its row rule (as j4_snet.own_row)
        ss = J.rjson(os.path.join(d, "sstop_variant.json"), {}) or {}
        cnt = ss.get("counts") or {}
        r.update(sstop_after_fire=ss.get("after_fire_logged"), sstop_changed=cnt.get("changed"),
                 sstop_theta_removed=cnt.get("theta_removed"), sstop_theta_added=cnt.get("theta_added"),
                 sstop_violations=ss.get("violations"), sstop_cross_check=(ss.get("cross_check") or {}).get("ok"))
        r["ok"] = bool(r["ok"] and ss.get("variant") == VARIANT[aid] and ss.get("violations") == 0
                       and cnt.get("theta_added") == 0 and (ss.get("cross_check") or {}).get("ok") is True)
    return r


FIRST = ("label", "case", "N", "dt", "arm", "arm_id", "stencil", "variant", "exit", "rule", "ok", "status", "C",
         "C_without_fire", "C_ops", "r_C", "r_eps") + tuple(x for v in VS for x in ("r_C_vs_%s" % v, "r_eps_vs_%s" % v)) + (
         "eps", "ppafs", "pps_with_start", "steps", "full_steps_accepted", "steps_fell_back", "redone_in_pieces_steps",
         "rejected_total", "rejected_after_fire", "rejected_f0", "rejected_f1", "rejected_f2", "rejected_f3",
         "rejected_f4", "rejected_f5plus", "fires", "fires_per_step", "price_fire_measured", "price_fire_ops", "n2_price",
         "t_map_ms", "ratio_map_over_N2", "ppafs_after_first_fire", "stop_theta", "stop_floor", "stop_phi_pre_floor",
         "stop_phi_pre_theta", "stop_other", "theta_after_fire", "theta_after_accel", "med_last_d_over_eref",
         "sstop_after_fire", "sstop_changed", "sstop_theta_removed", "sstop_theta_added", "sstop_violations",
         "sstop_cross_check", "map_sha256", "params_sha256")
LEGEND = dict(
    dt="the step h of the run's full attempts (passes.csv)",
    C="cost in right-hand-side evaluations (V2 pricer); NPO / NPOT3 / FPO / FPOT3: the fire at its MEASURED price (t_fire "
      "/ t_N2 x the case's N2 price + 1 axpy, this job's card timing, j4_sc.fire_price); read rows: priced in their jobs",
    C_ops="own rows: the ledger with every fire charged as A-L1's 7-offset arithmetic (charge_of(7), = sc_variant.json's "
          "charge_per_fire); NOT the price of the fire: C replaces that charge by the measured fire",
    r_C="C / C of the ladder's HERM (exit rule on), same rung; r_eps = eps / HERM's eps",
    r_C_vs_AA1="C / C of Anderson depth 1; r_eps_vs_AA1 the error ratio beside it",
    r_C_vs_C2="C / C of the cheap stencil A-L1 (ALT 0.4, present test); r_eps_vs_C2 beside it",
    r_C_vs_A3="C / C of the cheap stencil under T3; r_eps_vs_A3 beside it",
    r_C_vs_NET="C / C of S-net's network NET-LS (present test); r_eps_vs_NET beside it",
    r_C_vs_NETT3="C / C of S-net's network under T3; r_eps_vs_NETT3 beside it",
    eps="final-time relative error err_rel_l2 (the run's own record)", ppafs="passes per accepted full step",
    pps_with_start="passes per step (start passes included)", full_steps_accepted="accepted full steps",
    steps_fell_back="steps redone in pieces (the pricer's count); redone_in_pieces_steps the same from passes.csv",
    rejected_after_fire="attempts rejected after a fire; rejected_f0..f5plus by number of fires",
    fires_per_step="fires / counted steps", stop_theta="j4_ss.stop_stats on the run's passes.csv")


def equal_error(rows, methods=METHODS, ratios=RATIOS):
    """S-net's rule (j4_snet.equal_error) over this job's methods: per case the lower (eps, C) envelope of each method
    over its rungs (j4_snet.envelope), log-log interpolation (j4_snet.cost_at), N_TARGETS targets log-spaced from the
    largest over the methods of the smallest eps to the largest eps of any method"""
    _fl = SN._fl
    out = []
    for case in sorted({r["case"] for r in rows}, key=lambda c: [x for x, _ in RUNGS28].index(c)):
        P = {}
        for m in methods:
            P[m] = [(_fl(r.get("eps")), _fl(r.get("C")), int(float(r["N"]))) for r in rows
                    if r["case"] == case and r.get("arm_id") == m and r.get("ok") is True and (_fl(r.get("eps")) or 0) > 0
                    and (_fl(r.get("C")) or 0) > 0]
        base = dict(case=case, held_out=case in ("TGVk0p252_64", "KHk0p0336_64"),
                    rungs_used=json.dumps({m: len(P[m]) for m in methods}))
        if not all(P[m] for m in methods):
            out.append(dict(base, status="methods without rows: %s" % [m for m in methods if not P[m]]))
            continue
        Ev = {m: SN.envelope(P[m]) for m in methods}
        lo = max(min(p[0] for p in P[m]) for m in methods)
        hi = max(max(p[0] for p in P[m]) for m in methods)
        for i in range(N_TARGETS):
            t = math.exp(math.log(lo) + i / float(N_TARGETS - 1) * (math.log(hi) - math.log(lo))) if hi > lo else lo
            v = {m: SN.cost_at(Ev[m], t) for m in methods}
            row = dict(base, target_index=i + 1, eps_target=t)
            row.update({"C_%s" % m: v[m] for m in methods})
            for x, y in ratios:
                row["%s_over_%s" % (x, y)] = (v[x] / v[y]) if (v[x] is not None and v[y]) else None
            row.update({"envelope_rungs_%s" % m: " ".join(str(p[2]) for p in Ev[m]) for m in methods})
            row.update(eps_tightest_reached=lo, eps_loosest_reached=hi, rule=(
                "lower envelope (Pareto) per method over its rungs; log-log interpolation between envelope rungs; flat "
                "(cost of the loosest envelope rung) beyond it; nothing below the tightest; %d targets log-spaced from "
                "max over the %d methods of min eps to max over them of max eps; exit rule ON; C at measured fire "
                "price" % (N_TARGETS, len(methods))))
            out.append(row)
    return out


def identities(rows):
    """record only: on every own row, r_C_vs_X x C_X == C and r_eps_vs_X x eps_X == eps (X = HERM and the five VS)"""
    bad, n = [], 0
    for r in rows:
        if r.get("arm_id") not in OWN or not r.get("ok"):
            continue
        for x in ("HERM",) + VS:
            kc, ke = ("r_C", "r_eps") if x == "HERM" else ("r_C_vs_%s" % x, "r_eps_vs_%s" % x)
            Cx = r.get("C_HERM") if x == "HERM" else r.get("C_%s" % x)
            ex = r.get("eps_%s" % x) if x != "HERM" else None
            for k, ref, want in ((kc, Cx, r.get("C")), (ke, ex, SN._fl(r.get("eps")))):
                if r.get(k) is None or ref is None:
                    continue
                n += 1
                if abs(float(r[k]) * float(ref) - float(want)) > 1e-9 * abs(float(want)):
                    bad.append("%s %s N %s %s" % (r["arm_id"], r["case"], r["N"], k))
    return dict(checked=n, problems=bad[:20], n_problems=len(bad), ok=not bad)


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    tab, src = snet_rows(a)
    rows, bad, miss = [], [], []
    for c, N in RUNGS28:
        ref = {m: snet_row(tab, src, m, c, N) for m in REFS_READ}
        for m in REFS_READ:
            if not ref[m].get("ok"):
                miss.append("%s %s N %s: %s" % (m, c, N, ref[m].get("status")))
            rows.append(ref[m])
        for aid in OWN:
            r = own_row(a, H, aid, c, N, ref["HERM"])
            for v in VS:
                JSS.vs(r, ref[v], v)
            d = HI.run_dir(SX.base_of(H, tag_il(aid)), c, N)
            JSS.add_stops(r, d)
            r["dt"] = SN.dt_of(d)
            if not r.get("ok"):
                bad.append("%s %s N %s" % (aid, c, N))
            rows.append(r)
    rows = [dict([(k, r.get(k)) for k in FIRST] + [(k, v) for k, v in r.items() if k not in FIRST]) for r in rows]
    HI._wcsv(os.path.join(rep, "il_table.csv"), rows)
    fcols = ("case", "N", "arm_id", "attempts_total", "rejected_total", "rejected_f0", "rejected_f1", "rejected_f2",
             "rejected_f3", "rejected_f4", "rejected_f5plus", "rejected_pass_budget", "rejected_rate_gt1", "stops_status")
    HI._wcsv(os.path.join(rep, "il_fire_counts.csv"), [{k: r.get(k) for k in fcols} for r in rows])
    ee = equal_error(rows)
    HI._wcsv(os.path.join(rep, "il_equal_error.csv"), ee or [dict(empty=1)])
    idt = identities(rows)
    shas = lambda p: dict(file=p, sha256=(SC.sha256(p) if p and os.path.exists(p) else None))       # noqa: E731
    J.wjson(os.path.join(rep, "il_status.json"), dict(
        label=LABEL, rule="exit rule ON on every row", failed=bad, runs=sum(len(x[5]) for x in ARMS_IL),
        arms={x[0]: label_il(x[0]) for x in ARMS_IL}, references_read=list(REFS_READ), read_rows_missing=miss,
        columns=LEGEND, tree_commit=J.tree(), snet_table=shas(src), snet_table_pinned=SNET_TABLE_SHA,
        maps=dict(npo=dict(file=IE.npo_path(H), sha256=IE.NPO_SHA, source=IE.NPO_SRC),
                  fpo=dict(file=IE.fpo_path(H), sha256=IE.FPO_SHA, source=IE.FPO_SRC)),
        timing=J.rjson(os.path.join(H, "done", "sc_timing.json")), mem_gate=J.rjson(os.path.join(H, "done", "il_mem_gate.json")),
        equal_error_rows=len(ee), row_identities=idt,
        note="all six reference rows read from S-net's table; the stop columns of the own rows from their passes.csv"))
    say("tables: %d rows; failed %s; read rows missing %d; equal-error rows %d; identities %s" % (
        len(rows), bad, len(miss), len(ee), idt["ok"]))
    return bad


# ================================================================================================ driver
def sub_step(a, H, name, env_extra=None):
    env = dict(os.environ, **(env_extra or {}))
    cmd = [J.PY, "-B", THIS, name, "--night", a.night]
    with open(os.path.join(H, "log", "il_%s.log" % name), "a") as lg:
        return subprocess.call(cmd, cwd=J.SI, env=env, stdout=lg, stderr=subprocess.STDOUT)


def all_(a, H):
    if os.path.exists(os.path.join(H, "done", "DONE")):
        say("DONE already")
        return 0
    guards(a, H)
    if not (J.rjson(os.path.join(H, "done", "il_mem_gate.json"), {}) or {}).get("ok"):
        rc = sub_step(a, H, "memgate")
        if rc != 0:
            say("STOP: the memory gate refused or failed (rc %d; done/il_mem_gate*.json, log/il_memgate.log)" % rc)
            return 6
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if any((tm.get("ratio_to_N2") or {}).get(k) is None for k in (NPO, FPO)):
        sub_step(a, H, "time")
        tm = J.rjson(os.path.join(H, "done", "sc_timing.json")) or {}
    if any((tm.get("ratio_to_N2") or {}).get(k) is None for k in (NPO, FPO)):
        say("STOP: the timing (done/sc_timing.json) is missing: no price of a fire (log/il_time.log)")
        return 5
    if not price_check(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs(a, H, sm)
    bad = tables(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("all", "memgate", "time", "tables", "plan"))
    ap.add_argument("--night", required=True)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    a.sub, a.j2, a.sc, a.sq, a.sg, a.only, a.cf = sub_of(), "j2r2", "sc", "sq", "sg", None, None
    H = job_dir(a)
    if a.cmd == "plan":
        for x in plan(a, H):
            print(x[0], " ".join(x[4]))
        return 0
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results", "W"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    os.environ["HN_SUB"] = a.sub
    if a.cmd == "memgate":
        return memgate_step(a)
    if a.cmd == "time":
        return time_step(a)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    return all_(a, H)


if __name__ == "__main__":
    sys.exit(main())
