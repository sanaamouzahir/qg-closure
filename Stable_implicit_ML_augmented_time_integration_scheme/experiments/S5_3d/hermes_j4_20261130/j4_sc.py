"""j4_sc.py -- S-cheap (TO_LANE_023 section 3): the cheap stencil A-L1 (offsets 0, +-1: 70 features) in the solver.
Plain priced runs of the locked twin, no recorder.  No solver file is edited and no existing file of this folder is
edited (rhem3 / hermlocked / eq_passes / hn_inloop / j4_sx / j4_sq / j4_taskp / j4_model are imported as they are).

  C1  A-L1  ALT  gate 0.5                         28 rungs of the ladder (hn_inloop.J2_CASES: four cases x seven N)
  C2  A-L1  ALT  gate 0.4                         28
  C3  A-L1  ONE  gate 0.4                         28
  C4  A-L1  ALT  gate 0.5, exit rule OFF (cap 60) 28
  C5  LIN5  ALT  gate 0.5 (control)               the nine rungs of S-X4 (j4_sq.SX4_RUNGS)         -> 121 runs
Exit rule ON on every run except C4.  The stencils are J4a's closed-form fits on the five FIT cases, READ from
NIGHT/j4a/cf/W/A-L1.npz and LIN5.npz (j4_model.load_w, the trainer's own loader; never refitted; sha256 recorded).
C5 separates the change of stencil from the change of fit (the ladder used fit a of lin_W.npz).

The stencil path.  Every run goes through hn_inloop.run_one with the arm LIN_<mode>_g<gate> (its gate, fire rule,
recorder of the rate trajectories, exit rule on / off, pricing).  The ONLY difference: in the child process
eq_passes.install_corr is wrapped so that the correction object hn_inloop built (LazyLinCorr with fit a) is replaced
by StencilCorr = the same class (gate_open, correct, mode, gate, recorder, counters inherited and shared) with
  - W, sigma, offsets of the stencil file,
  - the map c = (sigma max|d_k|) (W x) built by j4_taskp.roll_fn(offsets): one periodic roll per feature, float64.
    This is hn_inloop.lin_c_fn's body with the offset list as an argument, and it is EXACTLY the function task P
    timed under the name 'A-L1' (0.55 ms): the solver-side form IS task P's roll form, not the convolution form,
  - the charge of its own arithmetic: 5 x 10 x n_off axpy + 10 scale + 1 norm + 1 axpy per fire (19 offsets: 950 axpy,
    hn_inloop's own charge; A-L1: 350).
Price of a fire (the pricer's rule, hn_inloop.price): (t_map / t_N2) x the case's measured N2 price + 1 axpy, with
t_map = the SAME jitted function the solver calls (j4_taskp.roll_fn on the file's offsets, float64, one 64^3 state) and
t_N2 = the network forward of hn_inloop.time_lin, both timed alone on the card by hn_inloop.time_lin's rule (5
warm-ups, median of 30 blocked calls; j4_taskp.med).  done/sc_timing.json.  The price of one fire of each stencil is
formed on the smoke runs by the table's own function before the 121 runs start (done/sc_price_check.json; a fault
stops the job there).
Smoke (three steps; exit 5 on failure): every run class runs and is priced; the new stencil path loaded with the
LADDER's own W (fit a of lin_W.npz, 19 offsets) == hn_inloop's LIN ONE gate 0.5 bit for bit, and the same at gate 0.4
(the gate at which S-quick's smoke fired within three steps).
Report: table A of S-quick for C1..C5 next to the reference rows, all READ (nothing recomputed or written there): the
ladder's HERM, Anderson depth 1, LIN ONE 0.4, LIN ALT 0.5 (exit on) and HERM / Anderson / LIN ONE 0.5 with the exit
rule off (for C4); S-quick's LIN ALT 0.4 (its own report/sq_table_A.csv).
Storage: scalars and the priced records only.  No field is stored.
    python j4_sc.py run --stencil A-L1|LIN5|LADDER --cf CFDIR --case C --N n --arm LIN_ALT_g0.5 --exit on|off
                        --out-root O --lin lin_W.npz [--max-steps k]                                    (child)
    python j4_sc.py time --night NIGHT [--sub sc] [--cf CFDIR]                                          (GPU, alone)
    python j4_sc.py all --night NIGHT [--sub sc] [--j2 j2r2] [--sq sq] [--cf CFDIR] [--smoke-only]      (driver)"""
import argparse
import contextlib
import csv
import hashlib
import math
import os
import subprocess
import sys
import time

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sx as SX  # noqa: E402  (numpy + hn_inloop; no jax)
import j4_sq as SQ  # noqa: E402  (no jax; SX4_RUNGS)
import j4_model as M  # noqa: E402  (no jax at import; load_w)
import j4_taskp as TP  # noqa: E402  (no jax at import; roll_fn, med)

HI, J, J8 = SX.HI, SX.J, SX.J8
RUNGS28 = [(c, N) for c, Ns in HI.J2_CASES.items() for N in Ns]
RUNGS9 = list(SQ.SX4_RUNGS)
# id, stencil, mode, gate, exit rule, rungs
ARMS = (("C1", "A-L1", "ALT", "0.5", "on", RUNGS28), ("C5", "LIN5", "ALT", "0.5", "on", RUNGS9),
        ("C2", "A-L1", "ALT", "0.4", "on", RUNGS28), ("C3", "A-L1", "ONE", "0.4", "on", RUNGS28),
        ("C4", "A-L1", "ALT", "0.5", "off", RUNGS28))          # the order = the order of the runs on the card
ARM = {x[0]: x for x in ARMS}
STENCILS = ("A-L1", "LIN5")                              # files of J4a's closed forms; 'LADDER' = fit a of lin_W.npz
LADDER = "LADDER"
REF_ON = ("HERM", "AA1", "LIN_ONE_g0.4", "LIN_ALT_g0.5")  # the ladder, exit rule on
REF_OFF = ("HERM", "AA1", "LIN_ONE_g0.5")                 # the ladder, exit rule off (next to C4)
SQ_ARM = "LIN_ALT_g0.4"                                   # S-quick's arm read as a reference
FORM = "j4_taskp.roll_fn(offsets): one periodic roll per feature, float64 (hn_inloop.lin_c_fn's body; task P's 'A-L1' form)"


def say(m):
    print("[j4_sc %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def hn_arm(mode, gate):
    return "LIN_%s_g%s" % (mode, gate)


def tag_of(aid):
    _, st, mode, gate, ex, _ = ARM[aid]
    return "%s_%s_%s_g%s_exit%s" % (aid, st.replace("-", ""), mode, gate.replace(".", "p"), ex)


def label_of(aid):
    _, st, mode, gate, ex, _ = ARM[aid]
    return "%s %s %s gate %s%s" % (aid, st, mode, gate, "" if ex == "on" else ", exit rule off")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ================================================================================================ the stencil
def cf_dir(a):
    return a.cf or os.path.join(a.night, "j4a", "cf")


def load_stencil(name, cf, lin=None, lin_key="a"):
    """numpy only.  A-L1 / LIN5: J4a's file through j4_model.load_w (W (5, 10 n_off), sigma (5,), offsets, sha256);
    LADDER: fit <lin_key> of the ladder's lin_W.npz with t1_geom's 19 offsets (the smoke identity)"""
    if name == LADDER:
        z = np.load(lin)
        W, sig = np.asarray(z["W_" + lin_key], np.float64), np.asarray(z["sigma"], np.float64)
        offs = [(ax, int(o)) for ax, o in SX.JC.TG.offsets()]      # t1_geom's 19 offsets, hn_inloop.lin_c_fn's list
        path, sha = lin, sha256(lin)
    else:
        if name not in STENCILS:
            raise SystemExit("j4_sc: stencil %r is not one of %s" % (name, STENCILS + (LADDER,)))
        path = os.path.join(cf, "W", "%s.npz" % name)
        z = np.load(path)
        if str(z["a_in"]) != "max" or str(z["s_out"]) != "max" or z["W"].shape[0] != 1:
            raise SystemExit("j4_sc: %s is not a one-bin stencil in the 'max' scaling (a_in %s, s_out %s, bins %d)" % (
                path, z["a_in"], z["s_out"], z["W"].shape[0]))
        W, sig, offs, sha = M.load_w(cf, name)
        offs = [(None if ax < 0 else int(ax), int(o)) for ax, o in offs]
    if W.shape != (5, 10 * len(offs)) or sig.shape != (5,) or not (np.all(np.isfinite(W)) and np.all(np.isfinite(sig))):
        raise SystemExit("j4_sc: %s: W %s, sigma %s for %d offsets" % (path, W.shape, sig.shape, len(offs)))
    return dict(name=name, W=W, sigma=sig, offs=offs, path=os.path.abspath(path), sha256=sha)


def charge_of(n_off):
    """the arithmetic of one fire, as hn_inloop.LinCorr.charge counts it for 19 offsets (950 axpy + 10 scale + 1 norm +
    1 axpy): one axpy per tap and field, the 10 scalings of the inputs, max|d_k|, D = d + c"""
    return dict(axpy_taps=5 * 10 * int(n_off), scale=10, norm=1, axpy_update=1)


class StencilCorr(HI.LazyLinCorr):
    """hn_inloop's correction object (gate_open, correct, fire rule: inherited, unchanged) with the stencil of a file:
    its W, sigma, offsets, the map built for those offsets and the charge of its own arithmetic.  No jax before the
    first correct() call (LazyLinCorr's rule: the solver's import chain comes first)."""

    def __init__(self, st, mode, g, rec, cnt=None):
        HI.LazyLinCorr.__init__(self, st["W"], st["sigma"], mode, g, rec)
        self.offs = [(None if ax is None else int(ax), int(o)) for ax, o in st["offs"]]
        self.name = "stencil:%s" % st["name"]
        self.charge_n = charge_of(len(self.offs))
        if cnt is not None:
            self.cnt = cnt                               # hn_inloop reports its own object's counters: the same dict

    @classmethod
    def from_lin(cls, lin, st):
        """the object that replaces hn_inloop's `lin`: same mode, gate, recorder, counters"""
        return cls(st, lin.mode, lin.g, lin.rec, cnt=lin.cnt)

    def _ensure(self):
        if not self._ready:
            import jax.numpy as jnp
            self.W, self.sigma = jnp.asarray(self.W, jnp.float64), jnp.asarray(self.sigma, jnp.float64)
            self.fn = TP.roll_fn(self.offs)
            self._ready = True

    def charge(self, sch, n):
        c = self.charge_n
        sch._V("axpy", n, c["axpy_taps"])
        sch._V("scale", n, c["scale"])
        sch._V("norm", n, c["norm"])
        sch._V("axpy", n, c["axpy_update"])


def make_install(install_corr0, build, box):
    """the wrapper put in place of eq_passes.install_corr IN THE CHILD PROCESS: hn_inloop.run_one calls it with its own
    correction object; that object is replaced (once) by build(it) and installed by eq_passes' own function"""
    def install_corr(s, corr):
        if "corr" not in box:
            box["corr"] = build(corr)
        box["schemes"] = box.get("schemes", 0) + 1
        return install_corr0(s, box["corr"])
    return install_corr


# ================================================================================================ one run (child)
def run_child(a):
    import hl_driver as D
    D.code_paths()
    import eq_passes as EP
    if not a.arm.startswith("LIN_"):
        raise SystemExit("j4_sc run: the arm is LIN_<ONE|ALT>_g<gate> (got %s)" % a.arm)
    st = load_stencil(a.stencil, a.cf, a.lin, a.lin_key)
    box = {}
    EP.install_corr = make_install(EP.install_corr, lambda lin: StencilCorr.from_lin(lin, st), box)
    rc = HI.run_one(a)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    c = box.get("corr")
    J.wjson(os.path.join(d, "sc_variant.json"), dict(
        stencil=st["name"], stencil_file=st["path"], stencil_sha256=st["sha256"], n_off=len(st["offs"]),
        offs=[[-1 if ax is None else ax, o] for ax, o in st["offs"]], features=int(st["W"].shape[1]),
        sigma=st["sigma"].tolist(), form=FORM, charge_per_fire=charge_of(len(st["offs"])), base_arm=a.arm, exit=a.exit,
        mode=(c.mode if c else None), gate=(c.g if c else None), schemes=box.get("schemes", 0),
        map_built=bool(c is not None and c._ready), cnt=(dict(c.cnt) if c else None), rc=rc))
    return rc


# ================================================================================================ the price of a fire
def timing(a):
    """the stencil maps AS THE SOLVER CALLS THEM (j4_taskp.roll_fn on each file's offsets, float64 W / sigma / d / d_prev,
    one 64^3 state) and N2 (hn_inloop.time_lin's network call), alone on the card, hn_inloop.time_lin's rule
    (j4_taskp.med: 5 warm-ups, median of 30 blocked calls).  hn_inloop's own LIN map is timed beside them."""
    H = os.path.join(a.night, a.sub)
    sts = {nm: load_stencil(nm, cf_dir(a)) for nm in STENCILS}
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)                       # hn_inloop.time_lin's inputs
    sig = jnp.asarray(rng.uniform(size=5))
    d, dp = (jnp.asarray(rng.normal(size=(5, 64, 64, 64))) for _ in range(2))
    T, info = {}, {}
    for nm, st in sts.items():
        Wj = jnp.asarray(st["W"], jnp.float64)
        fl = TP.roll_fn(st["offs"])
        T[nm] = TP.med(lambda fl=fl, Wj=Wj: fl(Wj, sig, d, dp))
        info[nm] = dict(n_off=len(st["offs"]), features=int(st["W"].shape[1]), sha256=st["sha256"], dtype=str(Wj.dtype),
                        charge_per_fire=charge_of(len(st["offs"])))
    W19 = jnp.asarray(rng.normal(size=(5, 190)))
    f19 = HI.lin_c_fn()
    T["LIN_hn_inloop"] = TP.med(lambda: f19(W19, sig, d, dp))
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26, 64, 64, 64)), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
    T["N2"] = TP.med(lambda: fn(P, x))
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, stencils=info, form=FORM,
               device=str(jax.devices()[0]), rule="median of 30 blocked calls after 5 warm-ups, alone on the card "
               "(hn_inloop.time_lin's rule, j4_taskp.med); N2 = hn_inloop.time_lin's network call",
               taskp_reference="task P (j4_taskp, J4a): A-L1 0.548 ms in this same roll form, 1.389 ms as one "
                               "convolution per axis; N2 0.712 ms")
    J.wjson(os.path.join(H, "done", "sc_timing.json"), out)
    say("timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


def apply_fire_price(row, fires, ops, n2_price, axpy, ratio):
    """C_ops = the ledger's arithmetic price (what the run charged); C_without_fire = C_ops - fires x ops;
    C = C_without_fire + fires x (ratio x N2 price + 1 axpy)  [hn_inloop.price's rule, j4_sx.fire_price]"""
    for k in ("price_fire_ops", "n2_price", "price_fire_measured", "lin_share_of_C"):
        row.pop(k, None)
    row["C"] = row["C_without_fire"] = row.get("C_ops")
    if not fires or row.get("C_ops") is None or not math.isfinite(row["C_ops"]):
        return row
    row.update(price_fire_ops=ops, n2_price=n2_price, C_without_fire=float(row["C_ops"]) - fires * ops)
    if ratio is None:
        row["C"] = None
        row["price_status"] = "no timing of this stencil (done/sc_timing.json): no cost at the measured price"
        return row
    pt = ratio * n2_price + axpy
    row.update(price_fire_measured=pt, C=row["C_without_fire"] + fires * pt)
    row["lin_share_of_C"] = fires * pt / row["C"]
    return row


def fire_price(row, H, case, N, d, stencil):
    """the fire of THIS job's stencil: its own arithmetic (the run's sc_variant.json) and its own timed ratio"""
    fires = row.get("fires")
    if not fires or row.get("C_ops") is None:
        return apply_fire_price(row, fires, None, None, None, None)
    try:
        ch = (J.rjson(os.path.join(d, "sc_variant.json"), {}) or {}).get("charge_per_fire") or {}
        tm = J.rjson(os.path.join(H, "done", "sc_timing.json"), {}) or {}
        P_ = J8.price8(None, case, N, None)
        from integrators.tools import ledger3d as LG
        ops = float(P_({("run", LG.vkey("axpy", HI.NVEC)): ch["axpy_taps"] + ch["axpy_update"],
                        ("run", LG.vkey("scale", HI.NVEC)): ch["scale"], ("run", LG.vkey("norm", HI.NVEC)): ch["norm"]}))
        ax = float(P_({("run", LG.vkey("axpy", HI.NVEC)): 1}))
        apply_fire_price(row, fires, ops, float(getattr(P_, "net_price", float("nan"))), ax,
                         (tm.get("ratio_to_N2") or {}).get(stencil))
        row.update(t_map_ms=1e3 * (tm.get("seconds") or {}).get(stencil, float("nan")),
                   ratio_map_over_N2=(tm.get("ratio_to_N2") or {}).get(stencil))
    except Exception as ex:                              # noqa: BLE001  named in the row
        row["C"] = None
        row["nof"] = "%s; stencil price raised %s: %s" % (row.get("nof"), type(ex).__name__, str(ex)[:160])
    return row


# ================================================================================================ driver
def cmd_of(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """(cmd, env, base folder).  aid: an arm of this job (this file's child); plain = (hn_inloop arm): hn_inloop's own
    child; ladder = (mode, gate): this file's child with the LADDER's W (smoke identity)"""
    if plain:
        base = SX.base_of(H, HI.tag_of(plain, "on") + "_hn_inloop", bool(max_steps))
        cmd, env = HI.child_cmd(a, case, N, plain, "on", HI.attempt_root(base), max_steps)
        return cmd, env, base
    if ladder:
        st, mode, gate, ex = LADDER, ladder[0], ladder[1], "on"
        tag = "LADDERW_%s_g%s_newpath" % (mode, gate.replace(".", "p"))
    else:
        _, st, mode, gate, ex, _ = ARM[aid]
        tag = tag_of(aid)
    base = SX.base_of(H, tag, bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, hn_arm(mode, gate), ex, HI.attempt_root(base), max_steps)
    cmd[2] = os.path.join(CODE, "j4_sc.py")
    cmd += ["--stencil", st, "--cf", cf_dir(a)]
    return cmd, env, base


def plan(a, H):
    out = []
    for aid, st, mode, gate, ex, rungs in ARMS:
        for c, N in rungs:
            cmd, env, base = cmd_of(a, H, c, N, aid)
            out.append(("%s_%s_N%04d" % (tag_of(aid), c, N), aid, c, N, cmd, env, base))
    return out


def stencils(a, H):
    """the files this job reads, with their sha256 (done/sc_stencils.json); a file that changed between two segments
    of the job is a STOP"""
    lin = os.path.join(a.night, "lin", "lin_W.npz")
    rec = {}
    for nm in STENCILS:
        st = load_stencil(nm, cf_dir(a))
        rec[nm] = dict(file=st["path"], sha256=st["sha256"], n_off=len(st["offs"]), features=int(st["W"].shape[1]),
                       offs=[[-1 if ax is None else ax, o] for ax, o in st["offs"]], sigma=st["sigma"].tolist(),
                       charge_per_fire=charge_of(len(st["offs"])), fit="J4a closed form on the five FIT cases (read, never refitted)")
    rec["ladder_lin_W"] = dict(file=os.path.abspath(lin), sha256=sha256(lin), fit="fit a (the ladder's; smoke identity "
                               "and the base object hn_inloop builds, replaced before use)")
    p = os.path.join(H, "done", "sc_stencils.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in rec.items()}:
        raise SystemExit("j4_sc: a stencil file changed since this job's first segment (%s): STOP" % p)
    J.wjson(p, rec)
    say("stencils: %s" % {k: (v.get("n_off"), v["sha256"][:12]) for k, v in rec.items()})
    return rec


SMOKE_C0, SMOKE_C1 = ("TGVk0p2_64", 156), ("KHr_64", 215)
# key, kwargs of cmd_of, rung; two waves on the card
SMOKE_RUNS = [[("hn_ONE_g0.5", dict(plain="LIN_ONE_g0.5"), SMOKE_C0), ("new_ONE_g0.5", dict(ladder=("ONE", "0.5")), SMOKE_C0),
               ("hn_ONE_g0.4", dict(plain="LIN_ONE_g0.4"), SMOKE_C0), ("new_ONE_g0.4", dict(ladder=("ONE", "0.4")), SMOKE_C0),
               ("C1", dict(aid="C1"), SMOKE_C0)],
              [("C3", dict(aid="C3"), SMOKE_C0), ("C4", dict(aid="C4"), SMOKE_C0), ("C5", dict(aid="C5"), SMOKE_C0),
               ("C1_KHr", dict(aid="C1"), SMOKE_C1)]]
IDENTITIES = (("new_path_ladder_W_vs_hn_inloop_LIN_ONE_g0p5", "hn_ONE_g0.5", "new_ONE_g0.5"),
              ("new_path_ladder_W_vs_hn_inloop_LIN_ONE_g0p4", "hn_ONE_g0.4", "new_ONE_g0.4"))


def smoke(a, H):
    mark = os.path.join(H, "done", "smoke.json")
    if (J.rjson(mark, {}) or {}).get("ok"):
        return J.rjson(mark)
    import hl_driver as D
    ms = J.SMOKE_STEPS
    res, ok, peaks, dirs, rows = dict(tree_commit=J.tree(), runs=[]), True, [], {}, {}
    for wave in SMOKE_RUNS:
        procs = []
        for key, kw, (case, N) in wave:
            cmd, env, _ = cmd_of(a, H, case, N, max_steps=ms, **kw)
            lg = open(os.path.join(H, "log", "smoke_%s.log" % key.replace(".", "p")), "a")
            procs.append((key, kw, case, N, cmd, subprocess.Popen(cmd, env=env, cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT),
                          lg))
        for key, kw, case, N, cmd, pr, lg in procs:
            rc = pr.wait()
            lg.close()
            d = D.run_folder(cmd[cmd.index("--out-root") + 1], HI.ARM, case, N) + "_smoke"
            dirs[key] = d
            try:
                r, _ = J8.checks_of(None, case, HI.ARM, N, d, rc, True)
            except Exception as ex:                      # noqa: BLE001
                r = dict(ok=False, failed=["checks raised %s: %s" % (type(ex).__name__, ex)], C=None, peak_bytes=None)
            v = J.rjson(os.path.join(d, "hn_variant.json"), {}) or {}
            g = bool(J.nof_accept(d, rc)[0] and r.get("C") is not None and not r.get("missing") and v.get("exit_installed")
                     and not v.get("rec_errors"))
            sv = J.rjson(os.path.join(d, "sc_variant.json"))
            if not kw.get("plain"):                      # this file's child: the stencil object was installed
                g = g and bool(sv) and sv.get("schemes", 0) >= 1
                fires = (v.get("lin_cnt") or {}).get("fires")
                g = g and (not fires or bool(sv.get("map_built")))
            rows[key] = dict(run=key, case=case, N=N, rc=rc, C=r.get("C"), ok=g, failed=r.get("failed"),
                             missing=r.get("missing"), peak_bytes=r.get("peak_bytes"), lin_cnt=v.get("lin_cnt"),
                             exit=v.get("exit"), eq_cnt=v.get("eq_cnt"), sc=sv, dir=d)
            res["runs"].append(rows[key])
            ok = ok and g
            peaks.append(r.get("peak_bytes") or 0)
    idn = {}
    for name, ka, kb in IDENTITIES:
        x = SX.identity(dirs[ka], dirs[kb], short=True)
        x["fires_hn_inloop"] = (rows[ka].get("lin_cnt") or {}).get("fires")
        x["fires_new_path"] = (rows[kb].get("lin_cnt") or {}).get("fires")
        idn[name] = x
        ok = ok and bool(x.get("ok")) and x["fires_hn_inloop"] == x["fires_new_path"]
    res.update(identity=idn, ok=ok, peak_bytes=max(peaks) if peaks else None,
               identity_fires=sum(int(x.get("fires_new_path") or 0) for x in idn.values()))
    J.wjson(mark if ok else os.path.join(H, "done", "smoke_FAILED.json"), res)
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), res)
    say("smoke: %s (new stencil path with the ladder's W == hn_inloop LIN ONE: %s; fires in the identity runs %s)" % (
        "OK" if ok else "STOP", {k: v.get("ok") for k, v in idn.items()}, res["identity_fires"]))
    return res


def sc_timing(a, H):
    """hn_inloop's own LIN / N2 timing (for the ladder's reference rows, as S-quick) and this job's stencil timing,
    one after the other, nothing else of this job on the card"""
    SX.lin_timing(a, H)
    if not os.path.exists(os.path.join(H, "done", "sc_timing.json")):
        with open(os.path.join(H, "log", "sc_timing.log"), "a") as lg:
            subprocess.call([J.PY, "-B", os.path.join(CODE, "j4_sc.py"), "time", "--night", a.night, "--sub", a.sub,
                             "--cf", cf_dir(a)], cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT)
    tm = J.rjson(os.path.join(H, "done", "sc_timing.json"), {}) or {}
    return all((tm.get("ratio_to_N2") or {}).get(nm) is not None for nm in STENCILS)


def price_check(a, H, sm):
    """the price of ONE fire of each stencil on the smoke's rungs, by the table's own function (fire_price: the run's
    sc_variant.json, the timing, the pricer), so that a fault of the pricing shows BEFORE the 121 runs and the price
    per fire is known at the smoke stage.  done/sc_price_check.json"""
    out, ok = [], True
    for r in sm.get("runs", []):
        sv = r.get("sc") or {}
        if sv.get("stencil") not in STENCILS or r.get("C") is None:
            continue
        row = fire_price(dict(C_ops=float(r["C"]), fires=1, nof=None), H, r["case"], r["N"], r["dir"], sv["stencil"])
        g = row.get("C") is not None and row.get("price_fire_measured") is not None
        out.append(dict(run=r["run"], case=r["case"], N=r["N"], stencil=sv["stencil"], ok=g,
                        price_fire_measured=row.get("price_fire_measured"), price_fire_ops=row.get("price_fire_ops"),
                        n2_price=row.get("n2_price"), t_map_ms=row.get("t_map_ms"),
                        ratio_map_over_N2=row.get("ratio_map_over_N2"), nof=row.get("nof")))
        ok = ok and g
    ok = ok and {x["stencil"] for x in out} == set(STENCILS)
    J.wjson(os.path.join(H, "done", "sc_price_check.json"), dict(
        ok=ok, rows=out, note="price of one fire in right-hand-side evaluations: measured = ratio x the case's N2 price + "
        "1 axpy; ops = the arithmetic the run charges"))
    say("price of a fire: %s" % [(x["stencil"], x["case"], x["price_fire_measured"]) for x in out])
    return ok


def runs(a, H, sm):
    import cs
    import cs9
    mf, nproc = J.caps(sm.get("peak_bytes"), cs9.card_mib())
    nproc = min(nproc, 9, int(a.cpus))
    os.environ["CS_MF_SOLVER"] = "%.3f" % mf
    say("caps: mf %.3f, %d processes" % (mf, nproc))
    tasks = []
    for i, (tid, aid, c, N, cmd, env, base) in enumerate(plan(a, H)):
        env = {k: x for k, x in env.items() if os.environ.get(k) != x}
        tasks.append(cs.Task(tid, cmd, env, "solver", (), 1e6 - i, done=lambda base=base, c=c, N=N: SX.run_ok(base, c, N)))
    return cs.run_dag(H, tasks, nproc, "S-cheap, %d runs" % len(tasks))


# ================================================================================================ table
def ladder_row(a, H, arm, ex, case, N):
    """one run of the ladder as a table-A row (j4_sx.ref_row: its own priced record, read only).  ex 'off': the
    ladder's exit-rule-off run of that arm, through the same function"""
    if ex == "on":
        return SX.ref_row(a, H, arm, case, N)
    j0 = SX.j2_run
    SX.j2_run = lambda a_, arm_, c_, N_: HI.run_dir(os.path.join(a_.night, a_.j2, "runs", HI.tag_of(arm_, "off")), c_, N_)
    try:
        row = SX.ref_row(a, H, arm, case, N)
    finally:
        SX.j2_run = j0
    row.update(exit="off", rule="exit rule OFF (cap 60)", label="ladder, exit rule off")
    return row


def _num(x):
    if x in (None, ""):
        return None
    if x in ("True", "False"):
        return x == "True"
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def sq_rows(a):
    """S-quick's own table (report/sq_table_A.csv, read only): {(case, N): the row of LIN ALT gate 0.4}"""
    p = os.path.join(a.night, a.sq, "report", "sq_table_A.csv")
    if not os.path.exists(p):
        return {}, p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm") == SQ_ARM:
            out[(r["case"], int(float(r["N"])))] = {k: _num(v) for k, v in r.items()}
    return out, p


def sq_row(sq, src, case, N):
    r = sq.get((case, N))
    if r is None:
        return dict(label="S-quick", arm=SQ_ARM, exit="on", rule="exit rule ON", case=case, N=N, gate="0.4", ok=False,
                    status="not run in S-quick (its nine rungs only)" if (case, N) not in RUNGS9 else
                    "no row in %s" % src)
    r = dict(r, label="S-quick", N=N)
    r["note"] = "read from S-quick's table: priced there with S-quick's own LIN / N2 timing, ratios against the ladder's HERM"
    return r


def own_row(a, H, aid, case, N, herm_on, herm_off):
    _, st, mode, gate, ex, _ = ARM[aid]
    d = HI.run_dir(SX.base_of(H, tag_of(aid)), case, N)
    row = SX.price_row(H, hn_arm(mode, gate), case, N, d, "S-cheap")
    row.update(arm=label_of(aid), arm_id=aid, stencil=st, mode=mode, gate=gate, exit=ex,
               rule="exit rule ON" if ex == "on" else "exit rule OFF (cap 60)")
    if row.get("status") != "no records":
        sv = J.rjson(os.path.join(d, "sc_variant.json"), {}) or {}
        row.update(stencil_sha256=sv.get("stencil_sha256"), n_off=sv.get("n_off"), features=sv.get("features"))
        fire_price(row, H, case, N, d, st)
        row["ok"] = bool(row.get("ok") and row.get("C") is not None and sv.get("stencil") == st and sv.get("exit") == ex)
    SX.ratios(row, herm_on)
    if ex == "off":                                      # C4: also against the ladder's HERM with the exit rule off
        x = SX.ratios(dict(row), herm_off)
        if x.get("C_HERM") is not None and herm_off and herm_off.get("ok"):
            row.update(C_HERM_exit_off=x["C_HERM"], r_C_vs_HERM_exit_off=x["r_C"],
                       r_C_without_fire_vs_HERM_exit_off=x["r_C_without_fire"], r_ppafs_vs_HERM_exit_off=x["r_ppafs"],
                       r_eps_vs_HERM_exit_off=x["r_eps"])
        else:
            row["ref_status_exit_off"] = "no HERM exit-rule-off row of the ladder"
    return row


FIRST_COLS = ("label", "case", "N", "arm", "arm_id", "stencil", "mode", "gate", "exit", "ok", "status", "C", "C_without_fire",
              "C_ops", "C_HERM", "r_C", "r_C_without_fire", "r_C_ops", "ppafs", "r_ppafs", "fires_per_step",
              "fire_k_median", "rejected_after_fire", "steps_fell_back", "steps_fell_back_HERM", "eps", "r_eps",
              "price_fire_measured", "price_fire_ops", "n2_price", "t_map_ms", "ratio_map_over_N2")
COLUMNS = dict(
    C="cost with the fire at its measured price: C_without_fire + fires x (t_map / t_N2 x the case's N2 price + 1 axpy)",
    C_without_fire="cost without any price for the fire", C_ops="cost with the fire at its arithmetic price (the run's ledger)",
    r_C="C / C of the ladder's HERM (exit rule on) on the same rung; r_C_without_fire, r_C_ops likewise",
    ppafs="passes per accepted full step", fires_per_step="fires / counted steps",
    fire_k_median="iteration of the (first) fire, median over the attempts that fired; fire_k_counts = the counts",
    rejected_after_fire="attempts rejected after a fire", steps_fell_back="steps the arm redoes in pieces",
    r_eps="error ratio: err_rel_l2 / the ladder's HERM", pps_with_start="all passes / steps (start passes included)",
    price_fire_measured="the fire's price in right-hand-side evaluations (measured)", t_map_ms="the stencil map, ms, as timed",
    r_C_vs_HERM_exit_off="C4 only: against the ladder's HERM with the exit rule off")


def tables(a, H):
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    sq, sq_src = sq_rows(a)
    rows, bad = [], []
    for c, N in RUNGS28:
        ref = {arm: ladder_row(a, H, arm, "on", c, N) for arm in REF_ON}
        off = {arm: ladder_row(a, H, arm, "off", c, N) for arm in REF_OFF}
        for arm in REF_ON[1:]:
            SX.ratios(ref[arm], ref["HERM"])
        for arm in REF_OFF[1:]:
            SX.ratios(off[arm], off["HERM"])
        rows += [ref[arm] for arm in REF_ON] + [sq_row(sq, sq_src, c, N)]
        for aid in ("C1", "C2", "C3", "C5"):
            if (c, N) in ARM[aid][5]:
                rows.append(own_row(a, H, aid, c, N, ref["HERM"], off["HERM"]))
        rows += [off[arm] for arm in REF_OFF] + [own_row(a, H, "C4", c, N, ref["HERM"], off["HERM"])]
    for r in rows:
        if r.get("label") == "S-cheap" and not r.get("ok"):
            bad.append("%s %s N %s" % (r.get("arm_id"), r["case"], r["N"]))
    rows = [dict([(k, r.get(k)) for k in FIRST_COLS] + [(k, v) for k, v in r.items() if k not in FIRST_COLS]) for r in rows]
    HI._wcsv(os.path.join(rep, "sc_table_A.csv"), rows)
    J.wjson(os.path.join(rep, "sc_status.json"), dict(
        failed=bad, runs=len([r for r in rows if r.get("label") == "S-cheap"]), columns=COLUMNS,
        arms={x[0]: label_of(x[0]) for x in ARMS}, stencils=J.rjson(os.path.join(H, "done", "sc_stencils.json")),
        timing=J.rjson(os.path.join(H, "done", "sc_timing.json")), form=FORM,
        reference="label 'ladder' / 'ladder, exit rule off': the ladder's own priced records (%s, read only), the fire of "
                  "its LIN rows at this job's hn_inloop LIN / N2 timing (done/lin_timing.json), as in S-quick; label "
                  "'S-quick': the row of %s in %s (read only)" % (os.path.join(a.night, a.j2), SQ_ARM, sq_src),
        s_quick_rows_found=len(sq)))
    say("table: %d rows (%d of this job); failed %s" % (len(rows), len([r for r in rows if r.get("label") == "S-cheap"]), bad))
    return bad


# ================================================================================================ S-gate (TO_LANE_042 section 3)
# Additions only: nothing above this line is changed and S-cheap (--job scheap, the default) runs exactly as before.
#   G1  A-L1  ALT  gate 0.3      G2  A-L1  ALT  gate 0.2      exit rule ON, the 28 rungs of S-cheap            -> 56 runs
# Same child, same stencil path, same pricing as C1 / C2 (cmd_of, run_child, StencilCorr, own_row, fire_price): the only
# new thing in a run is the gate value in hn_inloop's arm name (LIN_ALT_g0.3 / LIN_ALT_g0.2; hn_inloop.run_one reads the
# gate from the name, as S-quick's LIN_ONE_g0.3 / g0.2).  S-cheap's own functions are called with this job's lists put
# in place for the length of the call (_swapped), so that no run / smoke / price rule is written twice.
# Output NIGHT/sg: report/sg_table_A.csv (table A with C1 / C2 READ from S-cheap's table beside G1 / G2),
# report/sg_fire_counts.csv (attempts and rejections by number of fires, from each run's passes.csv), sg_status.json.
#     python j4_sc.py all|tables --job sgate --night NIGHT [--sub sg] [--sc sc] [--j2 j2r2] [--cf CFDIR] [--smoke-only]
ARMS_SG = (("G1", "A-L1", "ALT", "0.3", "on", RUNGS28), ("G2", "A-L1", "ALT", "0.2", "on", RUNGS28))
ARM_SG = {x[0]: x for x in ARMS_SG}
JOBS = ("scheap", "sgate")
AL1 = "A-L1"
AL1_SHA_PREFIX = "084780b8"                               # J4a's A-L1.npz (TO_LANE_042 section 3); a constant so a test can inject
SG_READ = ("C1", "C2")                                    # read from S-cheap's own table and run folders, never rerun
SG_ARMS4 = SG_READ + tuple(x[0] for x in ARMS_SG)
_IDK = tuple(k for _, ka, kb in IDENTITIES for k in (ka, kb))
SMOKE_RUNS_SG = [[x for w in SMOKE_RUNS for x in w if x[0] in _IDK],          # S-cheap's two identity pairs, unchanged
                 [("G1", dict(aid="G1"), SMOKE_C0), ("G2", dict(aid="G2"), SMOKE_C0)]]
FC_BINS = ("f0", "f1", "f2", "f3", "f4", "f5plus")
FC_COUNTS = (("attempts_total",) + tuple("attempts_" + b for b in FC_BINS) + ("rejected_total",)
             + tuple("rejected_" + b for b in FC_BINS) + ("rejected_pass_budget", "rejected_rate_gt1", "fires_full",
                                                          "fires_pieces", "rejected_other_reason", "attempts_last_act_other"))
FC_CHECKS = ("fc_fires_ok", "fc_rejected_after_fire_ok", "fc_steps_ok", "fc_accepted_ok", "fc_redone_ok")
FC_COLS = (("case", "N", "arm_id", "gate") + FC_COUNTS + ("rejected_f1plus", "table_fires", "table_rejected_after_fire",
           "table_steps", "table_full_steps_accepted", "table_steps_fell_back") + FC_CHECKS + ("fc_ok", "fc_status", "source"))
FC_LEGEND = dict(
    attempt="a full-step attempt: the rows of passes.csv with kind == 'full', grouped by (step, solve)",
    fires="fires of an attempt = its rows with net_on == 1; attempts_f0 .. attempts_f5plus = attempts by number of fires",
    rejected="the attempt's last pass (largest k) has act == 'reject'; rejected_pass_budget (the exit rule) / "
             "rejected_rate_gt1 from the 'reject' column of that pass; rejected_other_reason = any other value",
    fires_pieces="rows with net_on == 1 and kind != 'full'",
    fc_fires_ok="fires_full + fires_pieces == the table row's fires",
    fc_rejected_after_fire_ok="rejected_f1 + .. + rejected_f5plus == the table row's rejected_after_fire",
    fc_steps_ok="attempts_total == the table row's steps (one full attempt per step: measured on S-cheap's C1 / C2 runs of "
                "KHk0p0336_64 N 192 / 203 / 215; 'attempts = steps + rejected' does NOT hold there and is not asserted)",
    fc_accepted_ok="attempts_total - rejected_total == the table row's full_steps_accepted",
    fc_redone_ok="rejected_total == the table row's steps_fell_back",
    fc_ok="all five checks hold; a failure is recorded here and in sg_status.json, it does not stop the job")


def set_job(job):
    """the arm lookup of the job: 'sgate' adds G1 / G2 to ARM (tag_of, label_of, cmd_of, own_row); 'scheap' leaves ARM
    exactly S-cheap's (C1..C5).  ARMS, what S-cheap's plan iterates, is never changed"""
    if job not in JOBS:
        raise SystemExit("j4_sc: --job is one of %s (got %r)" % (JOBS, job))
    for k in ARM_SG:
        ARM.pop(k, None)
    if job == "sgate":
        ARM.update(ARM_SG)
    return job


@contextlib.contextmanager
def _swapped(**kw):
    """module names of S-cheap bound to this job's values for the length of one call of S-cheap's own function"""
    g = globals()
    old = {k: g[k] for k in kw}
    g.update(kw)
    try:
        yield
    finally:
        g.update(old)


def _opt_given(argv, opt):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument(opt, dest="x")
    return p.parse_known_args(list(sys.argv[1:] if argv is None else argv))[0].x is not None


def plan_of(a, H, arms):
    """S-cheap's plan() over another arm list"""
    with _swapped(ARMS=tuple(arms)):
        return plan(a, H)


def plan_sg(a, H):
    return plan_of(a, H, ARMS_SG)                        # G1 on the 28 rungs, then G2


def al1_guard(a):
    """J4a's A-L1.npz must be the file of the order (sha256 084780b8...): STOP, exit 2 otherwise"""
    p = os.path.join(cf_dir(a), "W", "%s.npz" % AL1)
    s = sha256(p) if os.path.exists(p) else None
    if not s or not s.startswith(AL1_SHA_PREFIX):
        say("STOP: %s has sha256 %s; S-gate requires J4a's A-L1 (sha256 %s...)" % (p, s, AL1_SHA_PREFIX))
        raise SystemExit(2)
    return s


def stencils_sg(a, H):
    al1_guard(a)
    return stencils(a, H)                                # A-L1, LIN5 and lin_W.npz recorded as in S-cheap (done/sc_stencils.json)


def smoke_sg(a, H):
    with _swapped(SMOKE_RUNS=SMOKE_RUNS_SG):
        return smoke(a, H)


def price_check_sg(a, H, sm):
    with _swapped(STENCILS=(AL1,)):                      # the only stencil of this job's runs
        return price_check(a, H, sm)


def runs_sg(a, H, sm):
    say("S-gate: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        sum(len(x[5]) for x in ARMS_SG)))
    with _swapped(ARMS=ARMS_SG):
        return runs(a, H, sm)


# ------------------------------------------------------------------------------------------------ S-gate: table
def sc_rows(a):
    """S-cheap's own table (report/sc_table_A.csv, read only): {(arm id, case, N): its row} for C1 and C2; None when the
    file is missing"""
    p = os.path.join(a.night, a.sc, "report", "sc_table_A.csv")
    if not os.path.exists(p):
        return None, p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm_id") in SG_READ and r.get("label") == "S-cheap":
            out[(r["arm_id"], r["case"], int(float(r["N"])))] = {k: _num(v) for k, v in r.items()}
    return out, p


def sc_row(tab, src, aid, case, N):
    _, st, mode, gate, ex, _ = ARM[aid]
    base = dict(label="S-cheap", case=case, N=N, arm=label_of(aid), arm_id=aid, stencil=st, mode=mode, gate=gate, exit=ex,
                rule="exit rule ON")
    if tab is None:
        return dict(base, ok=False, status="S-cheap's table is missing: %s" % src)
    r = tab.get((aid, case, N))
    if r is None:
        return dict(base, ok=False, status="no row of %s in %s" % (aid, src))
    r = dict(r, label="S-cheap", N=N, gate=gate)
    r["note"] = ("READ from S-cheap's table (%s), not rerun: priced there at S-cheap's own card timing, ratios to the "
                 "ladder's HERM as S-cheap formed them" % src)
    return r


def vs_aa1(row, aa1):
    """C and C_without_fire against C of the ladder's Anderson depth 1 (exit rule on) on the same rung"""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)      # noqa: E731
    if not aa1 or not aa1.get("ok") or not num(aa1.get("C")) or not aa1["C"]:
        row["ref_status_AA1"] = "no AA1 (exit rule on) row of the ladder"
        return row
    row.update(C_AA1=aa1["C"], r_C_vs_AA1=(row["C"] / aa1["C"] if num(row.get("C")) else None),
               r_C_without_fire_vs_AA1=(row["C_without_fire"] / aa1["C"] if num(row.get("C_without_fire")) else None))
    return row


# ------------------------------------------------------------------------------------------------ S-gate: fire counts
def _i(x):
    return int(float(x)) if x not in (None, "") else 0


def fire_counts(p):
    """passes.csv of one run -> the attempts and the rejections by number of fires (FC_LEGEND; the definitions of
    rej_attempts.py of FROM_LANE_043).  Counts only, nothing priced"""
    att, fires_pieces = {}, 0
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            on = 1 if _i(r.get("net_on")) == 1 else 0
            if r["kind"] != "full":
                fires_pieces += on
                continue
            x = att.setdefault((_i(r["step"]), _i(r["solve"])), [0, -1, "", ""])
            x[0] += on
            if _i(r["k"]) > x[1]:
                x[1:] = [_i(r["k"]), r.get("act") or "", r.get("reject") or ""]
    out = dict.fromkeys(FC_COUNTS, 0)
    for nf, _, act, why in att.values():
        b = FC_BINS[min(nf, 5)]
        out["attempts_total"] += 1
        out["attempts_" + b] += 1
        out["fires_full"] += nf
        if act == "reject":
            out["rejected_total"] += 1
            out["rejected_" + b] += 1
            out["rejected_pass_budget" if why == "pass_budget" else "rejected_rate_gt1" if why == "rate_gt1"
                else "rejected_other_reason"] += 1
        elif act != "stop":
            out["attempts_last_act_other"] += 1
    out["fires_pieces"] = fires_pieces
    return out


def sg_root(a, H, aid):
    """G1 / G2: this job's folder; C1 / C2: S-cheap's folder (read only)"""
    return H if aid in ARM_SG else os.path.join(a.night, a.sc)


def sg_run_dir(a, H, aid, case, N):
    """the run folder, by the table's own function (own_row's)"""
    return HI.run_dir(SX.base_of(sg_root(a, H, aid), tag_of(aid)), case, N)


def fire_count_row(a, H, aid, case, N, trow):
    row = dict.fromkeys(FC_COLS)
    row.update(case=case, N=N, arm_id=aid, gate=ARM[aid][3], fc_ok=False)
    d = sg_run_dir(a, H, aid, case, N)
    p = os.path.join(d, "passes.csv") if d else None
    row["source"] = p or os.path.join(SX.base_of(sg_root(a, H, aid), tag_of(aid)), "(no run folder)")
    if not p or not os.path.exists(p):
        row["fc_status"] = "no passes.csv"
        return row
    try:
        row.update(fire_counts(p))
    except Exception as ex:                              # noqa: BLE001  named in the row
        row["fc_status"] = "passes.csv not counted: %s: %s" % (type(ex).__name__, str(ex)[:160])
        return row
    row["rejected_f1plus"] = sum(row["rejected_" + b] for b in FC_BINS[1:])
    tv = lambda k: _num(trow.get(k)) if trow else None    # noqa: E731
    row.update(table_fires=tv("fires"), table_rejected_after_fire=tv("rejected_after_fire"), table_steps=tv("steps"),
               table_full_steps_accepted=tv("full_steps_accepted"), table_steps_fell_back=tv("steps_fell_back"))
    eq = lambda x, y: (None if not isinstance(y, (int, float)) or isinstance(y, bool) else bool(x == y))   # noqa: E731
    row.update(fc_fires_ok=eq(row["fires_full"] + row["fires_pieces"], row["table_fires"]),
               fc_rejected_after_fire_ok=eq(row["rejected_f1plus"], row["table_rejected_after_fire"]),
               fc_steps_ok=eq(row["attempts_total"], row["table_steps"]),
               fc_accepted_ok=eq(row["attempts_total"] - row["rejected_total"], row["table_full_steps_accepted"]),
               fc_redone_ok=eq(row["rejected_total"], row["table_steps_fell_back"]))
    row["fc_ok"] = all(row[k] is True for k in FC_CHECKS)
    if not row["fc_ok"]:
        row["fc_status"] = ("no table row to check against" if not trow or trow.get("status") else "; ".join(
            "%s %s" % (k, "not checked (no table value)" if row[k] is None else "FAILED") for k in FC_CHECKS if row[k] is not True))
    return row


def fire_tables(a, H, trows):
    """report/sg_fire_counts.csv: one row per (rung, arm) for C1, C2, G1, G2; report/sg_fire_counts_by_arm.csv: the
    totals per arm over the 28 rungs (a footnote aggregate; the per-rung file is the table).  Returns the rows whose
    checks did not all hold"""
    rep = os.path.join(H, "report")
    rows = [fire_count_row(a, H, aid, c, N, trows.get((aid, c, N))) for c, N in RUNGS28 for aid in SG_ARMS4]
    HI._wcsv(os.path.join(rep, "sg_fire_counts.csv"), rows)
    tot = []
    for aid in SG_ARMS4:
        mine = [r for r in rows if r["arm_id"] == aid]
        got = [r for r in mine if r["attempts_total"] is not None]
        t = dict(arm_id=aid, gate=ARM[aid][3], rungs=len(mine), rungs_counted=len(got),
                 rungs_fc_ok=sum(1 for r in mine if r["fc_ok"]))
        t.update({k: sum(r[k] for r in got) for k in FC_COUNTS})
        t["note"] = ("footnote aggregate: totals over the rungs counted (of the 28); the per-rung rows of "
                     "sg_fire_counts.csv are the table")
        tot.append(t)
    HI._wcsv(os.path.join(rep, "sg_fire_counts_by_arm.csv"), tot)
    return ["%s %s N %s: %s" % (r["arm_id"], r["case"], r["N"], r["fc_status"]) for r in rows if not r["fc_ok"]]


def tables_sg(a, H):
    """S-cheap's table A per rung with the two new gates beside C1 (0.5) and C2 (0.4): the ladder's HERM, AA1, LIN ONE
    0.4, LIN ALT 0.5 (ladder_row, as S-cheap's tables); C1, C2 READ from S-cheap's table; G1, G2 by own_row; then the
    fire counts.  Returns the failed runs of this job (G1 / G2)"""
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    sc, src = sc_rows(a)
    rows, bad, miss, trows = [], [], [], {}
    for c, N in RUNGS28:
        ref = {arm: ladder_row(a, H, arm, "on", c, N) for arm in REF_ON}
        for arm in REF_ON[1:]:
            SX.ratios(ref[arm], ref["HERM"])
        rows += [ref[arm] for arm in REF_ON]
        for aid in SG_ARMS4:
            if aid in SG_READ:
                r = sc_row(sc, src, aid, c, N)
                if r.get("status") and not r.get("ok"):
                    miss.append("%s %s N %s: %s" % (aid, c, N, r["status"]))
            else:
                r = own_row(a, H, aid, c, N, ref["HERM"], None)
                r.update(label="S-gate", note="this job's run, the fire priced at this job's card timing (done/sc_timing.json)")
                if not r.get("ok"):
                    bad.append("%s %s N %s" % (aid, c, N))
            trows[(aid, c, N)] = vs_aa1(r, ref["AA1"])
            rows.append(r)
    n_own = len([r for r in rows if r.get("label") == "S-gate"])
    rows = [dict([(k, r.get(k)) for k in FIRST_COLS] + [(k, v) for k, v in r.items() if k not in FIRST_COLS]) for r in rows]
    HI._wcsv(os.path.join(rep, "sg_table_A.csv"), rows)
    fc_bad = fire_tables(a, H, trows)
    J.wjson(os.path.join(rep, "sg_status.json"), dict(
        failed=bad, runs=n_own, s_cheap_rows_missing=miss, fire_count_checks_failed=fc_bad,
        columns=dict(COLUMNS, r_C_vs_AA1="C / C of the ladder's Anderson depth 1 (exit rule on) on the same rung; "
                     "r_C_without_fire_vs_AA1 likewise (rows C1, C2, G1, G2)",
                     note="where the row comes from and at which timing its fire is priced"),
        fire_count_columns=FC_LEGEND, arms={x: label_of(x) for x in SG_ARMS4},
        stencils=J.rjson(os.path.join(H, "done", "sc_stencils.json")),
        timing=J.rjson(os.path.join(H, "done", "sc_timing.json")), form=FORM,
        s_cheap_table=dict(file=src, sha256=(sha256(src) if sc is not None else None), rows_found=(len(sc) if sc is not None else 0),
                           runs=os.path.join(a.night, a.sc, "runs")),
        reference="label 'ladder': the ladder's own priced records (%s, read only), the fire of its LIN rows at this job's "
                  "hn_inloop LIN / N2 timing (done/lin_timing.json), as in S-cheap; label 'S-cheap' (C1, C2): the rows of "
                  "%s, read only, priced at S-cheap's card timing; label 'S-gate' (G1, G2): this job's runs, priced at this "
                  "job's card timing" % (os.path.join(a.night, a.j2), src)))
    say("S-gate table: %d rows (%d of this job); failed %s; S-cheap rows missing %d; fire-count checks not held %d" % (
        len(rows), n_own, bad, len(miss), len(fc_bad)))
    return bad


def main_sg(a, argv=None):
    """the driver of --job sgate (cmd all | tables): S-cheap's sequence with this job's lists"""
    set_job("sgate")
    if not _opt_given(argv, "--sub"):
        a.sub = "sg"
    os.environ["HN_SUB"] = a.sub
    a.only = None
    H = os.path.join(a.night, a.sub)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "tables":
        return 5 if tables_sg(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    stencils_sg(a, H)
    sm = smoke_sg(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if not sc_timing(a, H):
        say("STOP: the stencil timing (done/sc_timing.json) is missing: no price of the fire (log/sc_timing.log)")
        return 5
    if not price_check_sg(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs_sg(a, H, sm)
    bad = tables_sg(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables", "time"))
    ap.add_argument("--night")
    ap.add_argument("--sub", default="sc")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--sq", default="sq")
    ap.add_argument("--cf")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--stencil", choices=STENCILS + (LADDER,))
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on", "off"))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--job", default="scheap", choices=JOBS)          # S-gate: --job sgate (default: S-cheap, unchanged)
    ap.add_argument("--sc", default="sc")                             # S-gate: S-cheap's folder under NIGHT (read only)
    a = ap.parse_args(argv)
    if a.job == "sgate" and a.cmd in ("all", "tables"):
        return main_sg(a, argv)
    if a.cmd == "run":
        return run_child(a)
    os.environ["HN_SUB"] = a.sub
    a.only = None
    H = os.path.join(a.night, a.sub)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "time":
        return timing(a)
    if a.cmd == "tables":
        return 5 if tables(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    stencils(a, H)
    sm = smoke(a, H)
    if not sm.get("ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if not sc_timing(a, H):
        say("STOP: the stencil timing (done/sc_timing.json) is missing: no price of the fire (log/sc_timing.log)")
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


if __name__ == "__main__":
    sys.exit(main())
