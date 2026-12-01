"""j4_sc5.py -- S-c5 (TO_LANE_044 section 3): the C-5 form of the cheap stencil in the solver.  New file; no existing
file is edited (j4_sc / j4_sx / hn_inloop / eq_passes / j4_cf / j4_taskp / v2_unroll and every solver file are imported
as they are).  Exit rule ON on every run.

  K1  C-5  ALT  gate 0.4   NIGHT/af/cf2/W/C-5.npz: offsets 0, +-1 (70 features), S-norm scaling, L_log, THREE weight sets
                           by acoustic-CFL tercile (the edges of I-G4)                        the 28 rungs of the ladder
  K2  C-3  ALT  gate 0.4   NIGHT/af/cf2/W/C-3.npz: the same without the terciles (one weight set)  the 28 rungs -> 56 runs
The files are CF2's fits (job AF+CF2), READ, never refitted; their sha256 is a constant of this file (STOP, exit 2).

The run path is S-cheap's: hn_inloop.run_one with the arm LIN_ALT_g0.4, eq_passes.install_corr wrapped in the child
(j4_sc.make_install) so that hn_inloop's correction object is replaced by Sc5Corr = j4_sc.StencilCorr (hn_inloop's
LazyLinCorr: gate_open, the ALT fire rule, the no_dprev rule, the counters, the recorder call: all INHERITED, the
inherited LinCorr.correct is the code that runs) with
  (i)  the S-norm scaling of j4_cf.scales with a_in = s_out = 'S':  sd = max|d| per field, x = [d / sd, d_prev / sd],
       a = w sd / nd (input factor of the channels of field g % 5), s = nd / w (output),
       c = s (W_eff[b] (a x)),  W_eff = W sigma (j4_cf.load_fits' convention), nd = the loop's own |d|_S (handed to
       correct(): no extra norm), w = the solver's S-norm weights sch.prob_raw.w (Prob3D.norm = sqrt(sum w^2 a^2)).
       Algebraically sd and nd cancel: c_f = (1 / w_f) sum_j W_eff[f, j] w_g(j) roll(raw channel g(j)); the scales
       formula is implemented as written (it is what gating check 1 compares).
  (ii) K1 only: the weight set b = searchsorted(EDGES, c42, side='right'), c42 = log10(max_cells sum_i vel_i h / dx_i
       + 1e-12), vel = v2_unroll.axis_speeds_j(u, gamma): element [2] of v2_unroll.raw_consts_j (the record's c4[2]);
       u, h = the iterate and the step handed to correct(); dx = sch.fields.dx, gamma = sch.fields.g.
       EDGES = I-G4's (0.01330062159, 0.09604073175333333), required equal to fit_info.json['C-5']['bins_def'].
  The jitted call of a fire = cfl -> b -> W_eff[b] selected on the device -> the map (K2: the map alone).  It is what
  the solver calls and what is timed.  c42 and b are read on the host AFTER that call, for the fire log only.
  Ledger of one fire: A-L1's (350 axpy taps + 10 scale + 1 norm + 1 axpy) and, K1 only, the CFL: 31 single-field
  pointwise operations + 1 max reduction over one field, charged as 7 axpy + 1 norm of the FULL state size (CFL_RULE).
Price of a fire: (t_call / t_N2) x the case's N2 price + 1 axpy (hn_inloop.price's rule), t_call = the K1 / K2 jitted
call timed alone on the card (j4_taskp.med); done/sc5_timing.json.
Gating check 1 (before any run, CPU subprocess): the child's map == j4_cf.apply_direct with the same file on 18 stored
records (3 per tercile, fit set and H set) to 1e-12, for C-5 and C-3; done/sc5_check1.json.
Smoke: S-cheap's two identity pairs unchanged, then K1 and K2 (TGVk0p2_64 N 156) and K1 (KHr_64 N 271), three steps,
--check-fires.  Gating check 2 (TO_LANE_045 section 2): at every K1 smoke fire the tercile used == j4_cf._tercile of
the c42 written for that fire, and that c42 lies inside the range of the stored records of that rung widened by 0.03.
c42 is formed once per FIRE (not cached per attempt: MANIFEST_Sc5.md says why).
Tables: S-gate's two tables with K1, K2 beside C2 (read from S-cheap's table) and G1, G2 (read from S-gate's table when
S-gate is done), the fires per tercile of every K1 run.  Writes only NIGHT/<sub> (sc5 / sc5_smoke).
    python j4_sc5.py run --stencil C-5|C-3 --cf2 CF2DIR --case C --N n --arm LIN_ALT_g0.4 --exit on --out-root O
                         --lin lin_W.npz [--max-steps k] [--check-fires]                                 (child)
    python j4_sc5.py check1 --night NIGHT [--sub sc5] [--cf2 CF2DIR]                                     (CPU, jax)
    python j4_sc5.py time   --night NIGHT [--sub sc5] [--cf2 CF2DIR] [--cf CFDIR]                        (GPU, alone)
    python j4_sc5.py tables --night NIGHT [--sub sc5]                                                    (no card)
    python j4_sc5.py all    --night NIGHT [--sub sc5] [--sc sc] [--sg sg] [--j2 j2r2] [--smoke-only]     (driver)"""
import argparse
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

SX, HI, J, J8, TP = SC.SX, SC.HI, SC.J, SC.J8, SC.TP
RUNGS28 = SC.RUNGS28
# id, stencil, mode, gate, exit rule, rungs (j4_sc's arm format); the order = the order of the runs on the card
ARMS5 = (("K1", "C-5", "ALT", "0.4", "on", RUNGS28), ("K2", "C-3", "ALT", "0.4", "on", RUNGS28))
ARM_K = {x[0]: x for x in ARMS5}
STENCILS5 = ("C-5", "C-3")
NB = {"C-5": 3, "C-3": 1}
SHA = {"C-5": "70fe1fe32b24cd356ac88027dcff44923a45ca116e6be99f40e55d86e6ad4d8c",       # TO_LANE_044 / ORCD, 1 Dec
       "C-3": "b3d4e58a59bc98fd4e191e93b31b3cda91146a36624d0a6c8a124374a0abf937"}
EDGES = (0.01330062159, 0.09604073175333333)             # I-G4 of J4a = fit_info.json['C-5']['bins_def']
OFF7 = [(None, 0), (0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]   # = j4_cf.offs_of((1,)): columns g-major, then offset
C2 = "C2"                                                # read from S-cheap's table
G_READ = ("G1", "G2")                                    # read from S-gate's table when S-gate is done
SMOKE_K0, SMOKE_K1 = SC.SMOKE_C0, ("KHr_64", 271)        # TGVk0p2_64 N 156: tercile 1; KHr_64 N 271: tercile 0 (records)
SMOKE_RUNS5 = [list(SC.SMOKE_RUNS_SG[0]),                # S-cheap's two identity pairs, the very entries
               [("K1", dict(aid="K1"), SMOKE_K0), ("K2", dict(aid="K2"), SMOKE_K0), ("K1_KHr", dict(aid="K1"), SMOKE_K1)]]
CHECK1_TOL, CHECK1_N = 1e-12, 3
ND_TOL, W_TOL = 1e-12, 1e-9
C42_WIDEN = 0.03                                         # check 2: the stored c42 range of a rung, widened on each side
TERCILE2_NOTE = ("tercile 2 is the large steps (acoustic CFL above 10^0.0960 = 1.247: Taylor-Green N <= 147, KHr_64 N <= "
                 "197); on the 28 rungs it holds one whole rung (KHr_64 N 192) and parts of two (TGVk0p2_64 N 147: 4 of 45 "
                 "records; KHk0p0336_64 N 192: 18 of 61), so S-c5 measures the weight sets of terciles 0 and 1 almost alone")
CFL_POINTWISE, CFL_REDUCTIONS = 31, 1                    # counted in cfl_ops() below
CFL_RULE = ("the CFL of one fire = %d single-field pointwise operations (v2_unroll.axis_speeds_j: 3 div; 9 for p; 4 for "
            "c; 3 abs + 3 add; the sum over the axes: 3 x (mul, div, add)) + %d max reduction over one field (n / 5 "
            "numbers each).  Charged as ceil(%d / 5) = 7 axpy and 1 norm of the FULL state size n: the staged pricing "
            "tables hold vector prices at n, n/2, n/4, n/8 only (wp_table.AXPY_DIV) and a norm price at n only, so a key "
            "of size n / 5 would leave the run without a price.  An upper bound of the work (6.2 -> 7).  log10, + 1e-12 "
            "and the search in two edges are scalar operations: not charged.  nd: not charged (the loop computed it)"
            % (CFL_POINTWISE, CFL_REDUCTIONS, CFL_POINTWISE))
FORM5 = ("S-norm scaled roll map (j4_cf.scales, a_in = s_out = 'S'; j4_taskp.roll_fn's roll form with the input factor "
         "a = w sd / nd and the output scale nd / w), float64; C-5: weight set by acoustic-CFL tercile selected on the "
         "device inside the same jitted call")
FIRE_COLS = ("fire", "it", "qg", "nd", "c42", "tercile", "nd_check", "nd_rel_dev", "w0", "w1", "w2", "w3", "w4")


def say(m):
    print("[j4_sc5 %s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def arm5():
    """the arm lookup of this job: S-cheap's C1..C5, S-gate's G1 / G2, K1 / K2"""
    d = {k: v for k, v in SC.ARM.items() if k not in SC.ARM_SG}
    d.update(SC.ARM_SG)
    d.update(ARM_K)
    return d


def cf2_dir(a):
    return getattr(a, "cf2", None) or os.path.join(a.night, "af", "cf2")


_SC_CMD_OF = SC.cmd_of                                   # S-cheap's own (the identity pairs of the smoke go through it)


def cmd_of5(a, H, case, N, aid=None, max_steps=None, plain=None, ladder=None):
    """K1 / K2: this file's child with the stencil name and CF2's folder (--check-fires on the smoke runs); anything
    else: S-cheap's cmd_of, unchanged"""
    if aid not in ARM_K:
        return _SC_CMD_OF(a, H, case, N, aid=aid, max_steps=max_steps, plain=plain, ladder=ladder)
    _, st, mode, gate, ex, _ = ARM_K[aid]
    base = SX.base_of(H, SC.tag_of(aid), bool(max_steps))
    cmd, env = HI.child_cmd(a, case, N, SC.hn_arm(mode, gate), ex, HI.attempt_root(base), max_steps)
    cmd[2] = os.path.join(CODE, "j4_sc5.py")
    cmd += ["--stencil", st, "--cf2", cf2_dir(a)] + (["--check-fires"] if max_steps else [])
    return cmd, env, base


def root5(a, H, aid):
    """the folder that holds an arm's runs: K1 / K2 this job's; G1 / G2 S-gate's; C2 S-cheap's (both read only)"""
    if aid in ARM_K:
        return H
    return os.path.join(a.night, a.sg if aid in SC.ARM_SG else a.sc)


def sc5():
    """S-cheap's module names bound to this job's values for the length of one call of S-cheap's own function"""
    return SC._swapped(ARMS=ARMS5, ARM=arm5(), cmd_of=cmd_of5, STENCILS=STENCILS5, SMOKE_RUNS=SMOKE_RUNS5,
                       fire_price=fire_price5, sg_root=root5)


def plan5(a, H):
    with sc5():
        return SC.plan(a, H)                             # K1 on the 28 rungs, then K2


# ================================================================================================ the stencil files
def parse_edges(bins_def):
    m = re.search(r"edges\s*(\[[^\]]*\])", bins_def or "")
    return tuple(float(x) for x in json.loads(m.group(1))) if m else None


def edges_guard(cf2):
    """fit_info.json['C-5']['bins_def'] must carry exactly EDGES: STOP, exit 2 otherwise"""
    p = os.path.join(cf2, "fit_info.json")
    info = J.rjson(p)
    e = parse_edges(((info or {}).get("C-5") or {}).get("bins_def")) if info else None
    if e != EDGES:
        say("STOP: the tercile edges of %s are %s; this file's are %s" % (p, e, EDGES))
        raise SystemExit(2)
    return p


def load_stencil5(name, cf2, guard=True):
    """numpy only.  CF2's file in j4_cf.save_fits' format: W (nb, 5, 70), sigma (nb, 5), offs, a_in = s_out = 'S'.
    -> Weff (nb, 5, 70) = W sigma (j4_cf.load_fits' convention).  guard: sha256 == SHA[name] and, C-5, the edges of
    fit_info.json (exit 2)"""
    if name not in STENCILS5:
        raise SystemExit("j4_sc5: stencil %r is not one of %s" % (name, STENCILS5))
    path = os.path.join(cf2, "W", "%s.npz" % name)
    sha = SC.sha256(path) if os.path.exists(path) else None
    if guard and sha != SHA[name]:
        say("STOP: %s has sha256 %s; S-c5 requires CF2's %s (sha256 %s)" % (path, sha, name, SHA[name]))
        raise SystemExit(2)
    if sha is None:
        raise SystemExit("j4_sc5: %s is missing" % path)
    z = np.load(path)
    W, sig = np.asarray(z["W"], np.float64), np.asarray(z["sigma"], np.float64)
    offs = [(None if int(ax) < 0 else int(ax), int(o)) for ax, o in np.asarray(z["offs"])]
    if str(z["a_in"]) != "S" or str(z["s_out"]) != "S":
        raise SystemExit("j4_sc5: %s is not in the S-norm scaling (a_in %s, s_out %s)" % (path, z["a_in"], z["s_out"]))
    nb = NB[name]
    if W.shape != (nb, 5, 10 * len(offs)) or sig.shape != (nb, 5) or offs != OFF7:
        raise SystemExit("j4_sc5: %s: W %s, sigma %s, offsets %s (expected (%d, 5, 70), (%d, 5), offsets 0, +-1)" % (
            path, W.shape, sig.shape, offs, nb, nb))
    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(sig))):
        raise SystemExit("j4_sc5: %s holds a non-finite weight" % path)
    if guard and name == "C-5":
        edges_guard(cf2)
    return dict(name=name, W=W, sigma=sig, Weff=W * sig[:, :, None], offs=offs, nb=nb, path=os.path.abspath(path),
                sha256=sha, edges=(list(EDGES) if nb > 1 else None))


def cf_task(st):
    """the j4_cf-format task of the file (apply_direct's input): columns g-major then offset, S-norm scaling"""
    import j4_cf as CF
    return dict(name=st["name"], cols=CF.cols(range(10), st["offs"]), a_in="S", s_out="S")


def charge5(n_off, cfl):
    """the arithmetic of one fire: A-L1's (j4_sc.charge_of) and, with the tercile choice, the CFL (CFL_RULE)"""
    c = SC.charge_of(n_off)
    c.update(cfl_axpy=(int(math.ceil(CFL_POINTWISE / 5.0)) if cfl else 0), cfl_norm=(CFL_REDUCTIONS if cfl else 0),
             cfl_single_field_pointwise_ops=(CFL_POINTWISE if cfl else 0), cfl_max_reductions=(CFL_REDUCTIONS if cfl else 0))
    return c


def ledger_counts(ch, vkey, n=HI.NVEC):
    """charge_per_fire -> the ledger keys of one fire (what Sc5Corr.charge charges), for the pricer"""
    return {("run", vkey("axpy", n)): int(ch["axpy_taps"]) + int(ch["axpy_update"]) + int(ch.get("cfl_axpy", 0)),
            ("run", vkey("scale", n)): int(ch["scale"]),
            ("run", vkey("norm", n)): int(ch["norm"]) + int(ch.get("cfl_norm", 0))}


# ================================================================================================ the map (jax)
def tercile(c42):
    """host: the weight set of a CFL scalar (j4_cf._tercile(EDGES, 2)'s rule)"""
    return int(np.searchsorted(np.asarray(EDGES), c42, side="right"))


def tercile_j(c42):
    """device: the same rule"""
    import jax.numpy as jnp
    return jnp.searchsorted(jnp.asarray(EDGES, jnp.float64), c42, side="right")


def cfl(u, h, dx, gamma):
    """c42 = log10(max over cells of sum_i vel_i h / dx_i + 1e-12): the lines of v2_unroll.raw_consts_j that form its
    element [2], with v2_unroll.axis_speeds_j itself"""
    import jax.numpy as jnp
    import v2_unroll as VU
    vel = VU.axis_speeds_j(u, gamma)
    s = 0.0
    for i, d in enumerate(dx):
        s = s + vel[i] * h / float(d)
    return jnp.log10(jnp.max(s) + 1e-12)


def cfl_ops():
    """the single-field pointwise operations of cfl(), counted line by line (CFL_POINTWISE)"""
    return dict(v=3, p=9, c=4, speeds=6, sum_axes=9)


def smap(Wst, w, d, dp, nd, b, offs):
    """c = s (Weff[b] (a x)): j4_cf.scales with a_in = s_out = 'S' (sd = max|d| per field; x = d / sd, d_prev / sd;
    a = w sd / nd on the channels of field g % 5; s = nd / w), one periodic roll per feature (j4_taskp.roll_fn's form)"""
    import jax.numpy as jnp
    W = Wst[b]
    sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
    bb = sd[:, None, None, None]
    x = jnp.concatenate([d / bb, dp / bb], axis=0)
    a = w * sd / nd
    s = nd / w
    c = jnp.zeros_like(d)
    j = 0
    for g in range(10):
        for ax, o in offs:
            xs = x[g] if ax is None else jnp.roll(x[g], -o, axis=ax)
            c = c + (W[:, j] * a[g % 5])[:, None, None, None] * xs[None]
            j += 1
    return s[:, None, None, None] * c


def map_fn(offs):
    """jitted map(Weff_stack, w, d, dp, nd, b) -> c"""
    import jax
    offs = list(offs)
    return jax.jit(lambda Wst, w, d, dp, nd, b: smap(Wst, w, d, dp, nd, b, offs))


def composed_fn(offs, dx, gamma):
    """K1's fire, ONE jitted call: cfl -> tercile -> Weff[b] on the device -> map.  -> (c, c42, b)"""
    import jax
    offs, dx, gamma = list(offs), tuple(float(x) for x in dx), float(gamma)

    @jax.jit
    def f(Wst, w, d, dp, nd, u, h):
        c42 = cfl(u, h, dx, gamma)
        b = tercile_j(c42)
        return smap(Wst, w, d, dp, nd, b, offs), c42, b
    return f


def plain_fn(offs):
    """K2's fire: the S-scaled map with the one weight set"""
    import jax
    offs = list(offs)
    return jax.jit(lambda Wst, w, d, dp, nd: smap(Wst, w, d, dp, nd, 0, offs))


class Sc5Corr(SC.StencilCorr):
    """j4_sc.StencilCorr (hn_inloop's LazyLinCorr: gate_open, the fire rule, no_dprev, the counters, rec.note_fire, the
    fired / last_fire bookkeeping are INHERITED: the inherited LinCorr.correct runs and calls self.fn) with the C-5 /
    C-3 map as self.fn.  correct() only hands the loop's u, nd, h to that map.  No jax before the first correct()."""

    def __init__(self, st, mode, g, rec, cnt=None, check_fires=False):
        SC.StencilCorr.__init__(self, dict(name=st["name"], W=st["Weff"], sigma=np.ones(5), offs=st["offs"]), mode, g,
                                rec, cnt=cnt)
        self.name = "sc5:%s" % st["name"]
        self.nb, self.tercile = int(st["nb"]), int(st["nb"]) > 1
        self.charge_n = charge5(len(self.offs), self.tercile)
        self.check_fires = bool(check_fires)
        self.log, self._ctx, self.geom, self.w_np, self.wj, self._call = [], None, None, None, None, None

    @classmethod
    def from_lin(cls, lin, st, check_fires=False):
        """the object that replaces hn_inloop's `lin`: same mode, gate, recorder, counters"""
        return cls(st, lin.mode, lin.g, lin.rec, cnt=lin.cnt, check_fires=check_fires)

    def _ensure(self):
        if self._ready:
            return
        if self._ctx is None:
            raise RuntimeError("j4_sc5: the map is built at the first correct() (it reads the solver's weights)")
        import jax.numpy as jnp
        sch = self._ctx[0]
        w = np.asarray(sch.prob_raw.w, np.float64).reshape(-1)
        if w.shape != (5,) or not np.all(np.isfinite(w)) or not np.all(w > 0):
            raise RuntimeError("j4_sc5: the solver's S-norm weights sch.prob_raw.w are %s" % (w,))
        fl = getattr(sch, "fields", None)
        dx = None if fl is None or getattr(fl, "dx", None) is None else tuple(float(x) for x in fl.dx)
        gamma = None if fl is None or getattr(fl, "g", None) is None else float(fl.g)
        if self.tercile and (dx is None or len(dx) != 3 or gamma is None):
            raise RuntimeError("j4_sc5: the tercile choice needs sch.fields.dx (3) and sch.fields.g (got %s, %s)" % (dx, gamma))
        self.geom = dict(w=w.tolist(), dx=(None if dx is None else list(dx)), gamma=gamma)
        self.w_np = w
        self.W, self.sigma, self.wj = jnp.asarray(self.W, jnp.float64), jnp.asarray(self.sigma, jnp.float64), jnp.asarray(w)
        self._call = composed_fn(self.offs, dx, gamma) if self.tercile else plain_fn(self.offs)
        self.fn = self._fire
        self._ready = True

    def _fire(self, W, sigma, d, dp):
        """called by the inherited LinCorr.correct at a fire, in place of the plain stencil map"""
        sch, it, u, nd, qg, h = self._ctx
        if self.tercile:
            c, c42, b = self._call(W, self.wj, d, dp, float(nd), u, float(h))
            c42, b = float(c42), int(b)                  # host read, AFTER the jitted call (not in the timed call)
        else:
            c, c42, b = self._call(W, self.wj, d, dp, float(nd)), None, 0
        row = dict(fire=self.cnt["fires"] + 1, it=int(it), qg=float(qg), nd=float(nd), c42=c42, tercile=b)
        if self.check_fires:                             # smoke only: the loop's nd against the S-norm of d, recomputed
            dn = np.asarray(d, np.float64)
            ndc = math.sqrt(float(np.sum(self.w_np ** 2 * np.sum(dn.reshape(5, -1) ** 2, axis=1))))
            row.update(nd_check=ndc, nd_rel_dev=abs(float(nd) - ndc) / float(nd))
            row.update({"w%d" % i: float(self.w_np[i]) for i in range(5)})
        self.log.append(row)
        return c

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        self._ctx = (sch, it, u, nd, qg, h)
        try:
            return SC.StencilCorr.correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu)
        finally:
            self._ctx = None

    def charge(self, sch, n):
        SC.StencilCorr.charge(self, sch, n)              # 350 axpy + 10 scale + 1 norm + 1 axpy
        c = self.charge_n
        if c["cfl_axpy"]:                                # K1 only: the CFL (CFL_RULE)
            sch._V("axpy", n, c["cfl_axpy"])
            sch._V("norm", n, c["cfl_norm"])

    def per_tercile(self):
        return [sum(1 for r in self.log if r["tercile"] == b) for b in range(3)]


def write_fires(p, rows):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIRE_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else repr(float(r[k])) if isinstance(r[k], float) else r[k])
                        for k in FIRE_COLS})


def read_fires(p):
    if not p or not os.path.exists(p):
        return None
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# ================================================================================================ one run (child)
def run_child(a):
    import hl_driver as D
    D.code_paths()
    import eq_passes as EP
    if not a.arm.startswith("LIN_"):
        raise SystemExit("j4_sc5 run: the arm is LIN_<ONE|ALT>_g<gate> (got %s)" % a.arm)
    st = load_stencil5(a.stencil, a.cf2)                 # sha256 and edges guarded: exit 2
    box = {}
    EP.install_corr = SC.make_install(EP.install_corr, lambda lin: Sc5Corr.from_lin(lin, st, a.check_fires), box)
    rc = HI.run_one(a)
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    c = box.get("corr")
    write_fires(os.path.join(d, "sc5_fires.csv"), c.log if c else [])
    v = dict(stencil=st["name"], stencil_file=st["path"], stencil_sha256=st["sha256"], n_off=len(st["offs"]), nb=st["nb"],
             offs=[[-1 if ax is None else ax, o] for ax, o in st["offs"]], features=int(st["W"].shape[2]),
             edges=st["edges"], form=FORM5, charge_per_fire=charge5(len(st["offs"]), st["nb"] > 1),
             charge_rule=(CFL_RULE if st["nb"] > 1 else "no CFL: A-L1's charge"), base_arm=a.arm, exit=a.exit,
             mode=(c.mode if c else None), gate=(c.g if c else None), schemes=box.get("schemes", 0),
             map_built=bool(c is not None and c._ready), cnt=(dict(c.cnt) if c else None),
             fires_logged=(len(c.log) if c else 0), fires_per_tercile=(c.per_tercile() if c else None),
             w_used=((c.geom or {}).get("w") if c else None), dx=((c.geom or {}).get("dx") if c else None),
             gamma=((c.geom or {}).get("gamma") if c else None), check_fires=bool(a.check_fires),
             host_read="c42 and the tercile index are read on the host after the jitted call of the fire (fire log only)",
             rc=rc)
    J.wjson(os.path.join(d, "sc5_variant.json"), v)
    J.wjson(os.path.join(d, "sc_variant.json"), v)       # the name S-cheap's smoke / own_row read (same content)
    return rc


# ================================================================================================ gating check 1
def check1_one(st, fn, r, F, rms, b):
    """one record: the child's map against j4_cf.apply_direct with the same weights.  -> (max dev, L2 dev), relative"""
    import j4_cf as CF
    direct = CF.apply_direct(cf_task(st), st["Weff"][b], CF.scales(r, rms), F)
    sd = np.asarray(r["sd"], np.float64)[:, None, None, None]
    c = np.asarray(fn(st["Weff"], np.asarray(r["w"], np.float64), F[0:5] * sd, F[5:10] * sd, float(r["nd"]), b))
    return (float(np.max(np.abs(c - direct)) / np.max(np.abs(direct))),
            float(np.linalg.norm(c - direct) / np.linalg.norm(direct)))


def cf2_info(a):
    p = os.path.join(cf2_dir(a), "report", "cf2_info.json")
    info = J.rjson(p)
    if not info or not info.get("sources"):
        return None, p
    return info, p


def check1_pick(recs, binf):
    """3 records per tercile from the fit set and 3 per tercile from the H set: sorted by rid, the first 3"""
    out, short = [], []
    for s in ("fit", "H"):
        for b in range(3):
            g = sorted((r for r in recs if r["set"] == s and binf(r) == b), key=lambda r: r["rid"])[:CHECK1_N]
            if len(g) < CHECK1_N:
                short.append("%s tercile %d: %d records" % (s, b, len(g)))
            out += [(s, b, r) for r in g]
    return out, short


def check1(a):
    """CPU subprocess of the driver.  done/sc5_check1.json; rc 0 = held, 5 = not held"""
    H = os.path.join(a.night, a.sub)
    import j4_cf as CF
    import j4_data as JD
    info, ip = cf2_info(a)
    if info is None:
        say("STOP: CF2's record (%s) is missing or names no source" % ip)
        return 5
    sts = {nm: load_stencil5(nm, cf2_dir(a)) for nm in STENCILS5}
    src = JD.parse_sources(info["sources"])
    recs = JD.load(src)                                  # sealed cases are never opened (j4_data.load)
    CF.G.update(store=JD.open_store(src, None), part={})
    binf = CF._tercile(np.asarray(EDGES), 2)
    pick, short = check1_pick(recs, binf)
    import jax
    jax.config.update("jax_enable_x64", True)
    fns = {nm: map_fn(st["offs"]) for nm, st in sts.items()}
    tj = jax.jit(tercile_j)
    rows, mx, ok = [], {nm: [0.0, 0.0] for nm in sts}, not short
    for s, b, r in pick:
        F, _e, _x, rms, _hp = CF._fields(r)
        bc = int(tj(float(r["c4"][2])))
        row = dict(rid=r["rid"], case=r["case"], N=r["N"], set=s, tercile=b, tercile_child=bc, c42=float(r["c4"][2]),
                   tercile_ok=bool(bc == b == tercile(float(r["c4"][2]))))
        ok = ok and row["tercile_ok"]
        for nm, st in sts.items():
            dv, l2 = check1_one(st, fns[nm], r, F, rms, bc if st["nb"] > 1 else 0)
            row["max_dev_%s" % nm], row["l2_dev_%s" % nm] = dv, l2
            mx[nm] = [max(mx[nm][0], dv), max(mx[nm][1], l2)]
            ok = ok and dv <= CHECK1_TOL and l2 <= CHECK1_TOL
        rows.append(row)
    ok = bool(ok and len(rows) == 6 * CHECK1_N)
    J.wjson(os.path.join(H, "done", "sc5_check1.json"), dict(
        ok=ok, tol=CHECK1_TOL, n_records=len(rows), short=short, records=rows,
        max_per_stencil={nm: dict(max_dev=v[0], l2_dev=v[1]) for nm, v in mx.items()},
        stencils={nm: dict(file=st["path"], sha256=st["sha256"]) for nm, st in sts.items()},
        sources=info["sources"], data=info.get("data"), device=str(jax.devices()[0]),
        rule="per record: max|c - direct| / max|direct| and |c - direct|_2 / |direct|_2, both <= 1e-12; c = the child's "
             "map (d = x[:5] sd, d_prev = x[5:10] sd, nd, w of the record; C-5: the weight set of the child's own tercile "
             "function of c4[2], required equal to I-G4's bin), direct = j4_cf.apply_direct with the same file; records: "
             "3 per tercile from the fit set and from the H set, sorted by rid, the first 3"))
    say("check 1: %s (%d records; max deviations %s)" % ("OK" if ok else "NOT HELD: STOP", len(rows), mx))
    return 0 if ok else 5


def check1_step(a, H):
    p = os.path.join(H, "done", "sc5_check1.json")
    if (J.rjson(p, {}) or {}).get("ok"):
        return True
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
    with open(os.path.join(H, "log", "sc5_check1.log"), "a") as lg:
        subprocess.call([J.PY, "-B", os.path.join(CODE, "j4_sc5.py"), "check1", "--night", a.night, "--sub", a.sub,
                         "--cf2", cf2_dir(a)], cwd=J.SI, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return bool((J.rjson(p, {}) or {}).get("ok"))


# ================================================================================================ the stored records
def prep_dirs(a):
    """the prep folders of CF2's sources (read in place): <source>/prep"""
    info, p = cf2_info(a)
    if info is None:
        return None, p
    return [os.path.join(s.rpartition("=")[0], "prep") for s in info["sources"]], p


_PREP = {}


def _prep_rows(d, case):
    k = (d, case)
    if k not in _PREP:
        p = os.path.join(d, "%s.csv" % case)
        _PREP[k] = None
        if os.path.exists(p):
            with open(p, newline="") as fh:
                _PREP[k] = list(csv.DictReader(fh))
    return _PREP[k]


def rung_records(dirs, case, N):
    """every stored record of (case, N) in the prep csvs (fit, held, both iterations): n per tercile of c42, the one
    tercile when they all share it (else None), the record w (w0..w4)"""
    if SX.JC.is_sealed(case):
        raise SystemExit("j4_sc5: %s is a sealed case: its records are never read" % case)
    rows, files = [], []
    for d in dirs or []:
        rr = _prep_rows(d, case)
        if rr is not None:
            files.append(os.path.join(d, "%s.csv" % case))
            rows += [r for r in rr if int(float(r["N"])) == int(N)]
    n = [0, 0, 0]
    for r in rows:
        n[tercile(float(r["c42"]))] += 1
    one = [b for b in range(3) if n[b]]
    out = dict(case=case, N=int(N), n_records=len(rows), n_per_tercile=n, tercile=(one[0] if len(one) == 1 else None),
               files=files, w=None, w_max_rel_spread=None, c42_min=None, c42_max=None)
    if rows:
        ws = np.array([[float(r["w%d" % i]) for i in range(5)] for r in rows])
        cs = [float(r["c42"]) for r in rows]
        out.update(w=ws[0].tolist(), w_max_rel_spread=float(np.max(np.abs(ws / ws[0] - 1.0))), c42_min=min(cs), c42_max=max(cs))
    return out


def c42_range(rec):
    """the stored c42 range of a rung widened by C42_WIDEN on each side (None: no stored record)"""
    if rec.get("c42_min") is None:
        return None
    return [rec["c42_min"] - C42_WIDEN, rec["c42_max"] + C42_WIDEN]


def smoke_plan_check(dirs):
    """the stored records of every smoke rung (n per tercile, c42 range, w).  A smoke rung with NO stored record is
    refused (check 2 needs its c42 range and its w); records in two terciles are accepted (TO_LANE_045).
    -> (ok, {run key: rung_records})"""
    recs, ok = {}, True
    for key, kw, (case, N) in SMOKE_RUNS5[1]:
        r = rung_records(dirs, case, N)
        r["c42_range_widened"] = c42_range(r)
        recs[key] = r
        if not r["n_records"]:
            ok = False
            say("REFUSED: %s N %d has no stored record (no c42 range, no w to check against)" % (case, N))
    return ok, recs


# ================================================================================================ gating check 2
def check2_run(tercile_arm, fires, rec):
    """one smoke run: its fire log (rows of sc5_fires.csv) against the stored records of its rung"""
    rg = c42_range(rec)
    out = dict(fires=(len(fires) if fires is not None else None), fires_per_tercile=None, ok=True, problems=[],
               records_tercile=rec.get("tercile"), records_n=rec.get("n_records"), records_per_tercile=rec.get("n_per_tercile"),
               records_c42_range=[rec.get("c42_min"), rec.get("c42_max")], c42_range_widened=rg, c42_widen=C42_WIDEN,
               fires_c42_range=None)
    if fires is None:
        out.update(ok=False, verdict="no sc5_fires.csv", problems=["no sc5_fires.csv"])
        return out
    out["fires_per_tercile"] = [sum(1 for f in fires if int(f["tercile"]) == b) for b in range(3)]
    for f in fires:
        i = f.get("fire")
        try:
            dv = float(f["nd_rel_dev"])
        except (KeyError, TypeError, ValueError):
            dv = math.nan
        if not dv <= ND_TOL:
            out["problems"].append("fire %s: |nd - nd_check| / nd = %s (limit %g)" % (i, f.get("nd_rel_dev"), ND_TOL))
        try:
            w = np.array([float(f["w%d" % k]) for k in range(5)])
            wd = float(np.max(np.abs(w / np.asarray(rec["w"], np.float64) - 1.0)))
        except (KeyError, TypeError, ValueError):
            wd = math.nan
        if not wd <= W_TOL:
            out["problems"].append("fire %s: w used differs from the record's w by %s relative (limit %g)" % (i, wd, W_TOL))
        if tercile_arm:
            try:
                c42 = float(f["c42"])
            except (KeyError, TypeError, ValueError):
                c42 = math.nan
            if not math.isfinite(c42):
                out["problems"].append("fire %s: no c42 written" % i)
                continue
            if int(f["tercile"]) != tercile(c42):        # (a) j4_cf._tercile(EDGES, 2)'s rule on the logged c42
                out["problems"].append("fire %s: tercile %s used, the tercile of its c42 %r is %d" % (
                    i, f["tercile"], c42, tercile(c42)))
            if rg is None or not rg[0] <= c42 <= rg[1]:  # (b) inside the stored range of the rung, widened
                out["problems"].append("fire %s: c42 %r outside the stored range of the rung widened by %g (%s)" % (
                    i, c42, C42_WIDEN, rg))
    if tercile_arm and fires:
        cs = [float(f["c42"]) for f in fires if f.get("c42") not in (None, "")]
        out["fires_c42_range"] = [min(cs), max(cs)] if cs else None
    out["ok"] = not out["problems"]
    if not tercile_arm:
        out["verdict"] = "no tercile choice (C-3); nd and w checks %s" % ("held" if out["ok"] else "NOT held")
    elif not fires:
        out["verdict"] = "check 2 not exercised on this rung (0 fires)"
    else:
        out["verdict"] = "pass" if out["ok"] else "FAIL"
    return out


def check2(sm, recs):
    """every K1 / K2 smoke run; stops (ok False) on any problem and when no K1 smoke run fired"""
    rows, ok, k1_fired = [], True, 0
    for r in sm.get("runs", []):
        sv = r.get("sc") or {}
        if r["run"] not in recs or sv.get("stencil") not in STENCILS5:
            continue
        ta = sv.get("stencil") == "C-5"
        x = check2_run(ta, read_fires(os.path.join(r["dir"], "sc5_fires.csv")), recs[r["run"]])
        if ta and x["fires"]:
            k1_fired += 1
        cnt = (r.get("lin_cnt") or {}).get("fires")
        if x["fires"] is not None and cnt is not None and int(cnt) != x["fires"]:
            x["ok"] = False
            x["problems"].append("fire log holds %d rows, hn_inloop's counter says %s" % (x["fires"], cnt))
        rows.append(dict(run=r["run"], case=r["case"], N=r["N"], stencil=sv.get("stencil"), mode=sv.get("mode"),
                         gate=sv.get("gate"), exit=sv.get("exit"), rule="exit rule ON", **x))
        ok = ok and x["ok"]
    if k1_fired == 0:
        ok = False
    return dict(ok=bool(ok), k1_smoke_runs_that_fired=k1_fired, runs=rows, nd_tol=ND_TOL, w_tol=W_TOL, c42_widen=C42_WIDEN,
                rule="every K1 smoke fire: (a) the tercile used == j4_cf._tercile(EDGES, 2) of the c42 written for that fire; "
                     "(b) that c42 inside [min, max] of the stored records' c42 of the rung, widened by %g on each side; "
                     "every K1 / K2 smoke fire: |nd - nd_check| / nd <= %g, w used == the record's w to %g" % (
                         C42_WIDEN, ND_TOL, W_TOL),
                note=("no K1 smoke run fired: the tercile choice was not exercised: STOP" if k1_fired == 0 else None))


def smoke5(a, H, recs):
    """S-cheap's smoke with this job's run list (its pass rules; its identity pairs), then gating check 2"""
    with sc5():
        sm = SC.smoke(a, H)
    c2 = check2(sm, recs) if sm.get("ok") else dict(ok=False, runs=[], note="S-cheap's smoke rules not passed")
    J.wjson(os.path.join(H, "done", "sc5_check2.json"), c2)
    by = {x["run"]: x for x in c2["runs"]}
    line = []                                            # per smoke run: mode, gate, fires (TO_LANE_043 point a's form)
    for r in sm.get("runs", []):
        sv, k = r.get("sc") or {}, r["run"].split("_")
        x = by.get(r["run"], {})
        line.append(dict(run=r["run"], case=r["case"], N=r["N"], rule="exit rule ON", ok=r.get("ok"),
                         stencil=sv.get("stencil") or ("hn_inloop's own LIN" if k[0] == "hn" else None),
                         mode=sv.get("mode") or (k[1] if len(k) > 1 else None),
                         gate=(sv.get("gate") if sv.get("gate") is not None else (k[2][1:] if len(k) > 2 else None)),
                         fires=(r.get("lin_cnt") or {}).get("fires"), gate_open=(r.get("lin_cnt") or {}).get("gate_open"),
                         fires_per_tercile=x.get("fires_per_tercile"), check2=x.get("verdict")))
    out = dict(sm, sc5_ok=bool(sm.get("ok") and c2["ok"]), check2=c2, sc5_runs=line,
               identity_fires_per_pair={k: (v.get("fires_hn_inloop"), v.get("fires_new_path"))
                                        for k, v in (sm.get("identity") or {}).items()})
    J.wjson(os.path.join(H, "smoke", "results", "SMOKE_SUMMARY.json"), out)
    if not out["sc5_ok"]:
        J.wjson(os.path.join(H, "done", "smoke_FAILED.json"), out)
    say("smoke: %s; check 2: %s" % ("OK" if sm.get("ok") else "STOP", [(x["run"], x["fires"], x["fires_per_tercile"],
                                                                         x["verdict"]) for x in c2["runs"]]))
    return out


# ================================================================================================ the price of a fire
def valid_state(rng, n, gamma):
    """a physically valid conserved state (rho > 0, p > 0) on an n^3 grid"""
    rho = 1.0 + 0.2 * rng.uniform(size=n)
    v = 0.3 * rng.normal(size=(3,) + tuple(n))
    p = 1.0 + 0.2 * rng.uniform(size=n)
    return np.concatenate([rho[None], rho[None] * v, (p / (gamma - 1.0) + 0.5 * rho * np.sum(v * v, axis=0))[None]], axis=0)


def timing(a):
    """the K1 call (CFL + tercile choice + S-scaled map) and the K2 call (S-scaled map) AS THE SOLVER CALLS THEM
    (float64, one 64^3 state), A-L1 by S-cheap's roll form (reference) and N2 (j4_sc.timing's network call), alone on
    the card, j4_taskp.med (5 warm-ups, median of 30 blocked calls).  done/sc5_timing.json"""
    H = os.path.join(a.night, a.sub)
    sts = {nm: load_stencil5(nm, cf2_dir(a)) for nm in STENCILS5}
    al1 = SC.load_stencil(SC.AL1, SC.cf_dir(a))
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from ml3d.g7 import models as Mo
    rng = np.random.default_rng(0)                       # hn_inloop.time_lin's inputs
    sig = jnp.asarray(rng.uniform(size=5))
    d, dp = (jnp.asarray(rng.normal(size=(5, 64, 64, 64))) for _ in range(2))
    gamma, dx, h = 1.4, (2.0 * math.pi / 64,) * 3, 1.0e-2
    w = jnp.asarray(rng.uniform(0.5, 2.0, size=5))
    u = jnp.asarray(valid_state(rng, (64, 64, 64), gamma))
    nd = float(jnp.sqrt(jnp.sum((w * w)[:, None, None, None] * d * d)))
    T, info = {}, {}
    W5, W3 = jnp.asarray(sts["C-5"]["Weff"]), jnp.asarray(sts["C-3"]["Weff"])
    f5, f3 = composed_fn(sts["C-5"]["offs"], dx, gamma), plain_fn(sts["C-3"]["offs"])
    T["C-5"] = TP.med(lambda: f5(W5, w, d, dp, nd, u, h)[0])
    T["C-3"] = TP.med(lambda: f3(W3, w, d, dp, nd))
    c42 = float(f5(W5, w, d, dp, nd, u, h)[1])
    Wa = jnp.asarray(al1["W"], jnp.float64)
    fa = TP.roll_fn(al1["offs"])
    T[SC.AL1] = TP.med(lambda: fa(Wa, sig, d, dp))
    spec = Mo.layer_spec("dil2t_w8", 26, 5)
    P = [(jnp.asarray(W_, jnp.float32), jnp.asarray(b_, jnp.float32)) for W_, b_ in Mo.init_params(spec, 3, 0, "sep")]
    x = jnp.asarray(rng.normal(size=(1, 26, 64, 64, 64)), jnp.float32)
    fn = jax.jit(lambda P_, x_: Mo.forward(P_, x_, spec, 3, "sep"))
    T["N2"] = TP.med(lambda: fn(P, x))
    for nm, st in sts.items():
        info[nm] = dict(n_off=len(st["offs"]), nb=st["nb"], sha256=st["sha256"], dtype=str(W5.dtype),
                        charge_per_fire=charge5(len(st["offs"]), st["nb"] > 1))
    info[SC.AL1] = dict(n_off=len(al1["offs"]), sha256=al1["sha256"], charge_per_fire=SC.charge_of(len(al1["offs"])),
                        note="reference: S-cheap's roll form (j4_taskp.roll_fn), not run in this job")
    out = dict(seconds=T, ratio_to_N2={k: v / T["N2"] for k, v in T.items()}, stencils=info, form=FORM5,
               t_K1_s=T["C-5"], t_K2_s=T["C-3"], t_K1_minus_K2_s=T["C-5"] - T["C-3"],
               cfl_share=(T["C-5"] - T["C-3"]) / T["C-5"],
               cfl_share_note="(t_K1 - t_K2) / t_K1: the part of K1's fire call that is the CFL scalar and the choice of "
                              "the weight set (K2 = the same map without them); c42 is formed once per fire",
               device=str(jax.devices()[0]), state=dict(grid=64, gamma=gamma, dx=list(dx), h=h, c42=c42,
                                                        tercile=tercile(c42), valid="rho > 0, p > 0"),
               rule="median of 30 blocked calls after 5 warm-ups, alone on the card (j4_taskp.med); C-5 = ONE jitted call: "
                    "CFL + tercile choice + S-scaled map; C-3 = the S-scaled map; N2 = hn_inloop.time_lin's network call "
                    "(the lines of j4_sc.timing)")
    J.wjson(os.path.join(H, "done", "sc5_timing.json"), out)
    say("timing: %s" % {k: "%.3f ms" % (1e3 * v) for k, v in T.items()})
    return 0


def sc5_timing(a, H):
    p = os.path.join(H, "done", "sc5_timing.json")
    if not os.path.exists(p):
        with open(os.path.join(H, "log", "sc5_timing.log"), "a") as lg:
            subprocess.call([J.PY, "-B", os.path.join(CODE, "j4_sc5.py"), "time", "--night", a.night, "--sub", a.sub,
                             "--cf2", cf2_dir(a), "--cf", SC.cf_dir(a)], cwd=J.SI, stdout=lg, stderr=subprocess.STDOUT)
    tm = J.rjson(p, {}) or {}
    return all((tm.get("ratio_to_N2") or {}).get(nm) is not None for nm in STENCILS5 + (SC.AL1, "N2"))


def fire_price5(row, H, case, N, d, stencil):
    """the fire of THIS job's stencil: its own arithmetic (the run's sc5_variant.json, the CFL keys included) and its
    own timed ratio (done/sc5_timing.json); j4_sc.apply_fire_price's formula, the same pricer"""
    fires = row.get("fires")
    if not fires or row.get("C_ops") is None:
        return SC.apply_fire_price(row, fires, None, None, None, None)
    try:
        ch = (J.rjson(os.path.join(d, "sc5_variant.json"), {}) or {}).get("charge_per_fire") or {}
        tm = J.rjson(os.path.join(H, "done", "sc5_timing.json"), {}) or {}
        P_ = J8.price8(None, case, N, None)
        from integrators.tools import ledger3d as LG
        ops = float(P_(ledger_counts(ch, LG.vkey)))
        ax = float(P_({("run", LG.vkey("axpy", HI.NVEC)): 1}))
        SC.apply_fire_price(row, fires, ops, float(getattr(P_, "net_price", float("nan"))), ax,
                            (tm.get("ratio_to_N2") or {}).get(stencil))
        row.update(t_map_ms=1e3 * (tm.get("seconds") or {}).get(stencil, float("nan")),
                   ratio_map_over_N2=(tm.get("ratio_to_N2") or {}).get(stencil))
    except Exception as ex:                              # noqa: BLE001  named in the row
        row["C"] = None
        row["nof"] = "%s; stencil price raised %s: %s" % (row.get("nof"), type(ex).__name__, str(ex)[:160])
    return row


def price_check5(a, H, sm):
    with sc5():                                          # S-cheap's price_check: K1 and K2 must both price
        return SC.price_check(a, H, sm)


def runs5(a, H, sm):
    say("S-c5: %d runs through S-cheap's runs() (its packing, caps, resume; its log label reads 'S-cheap')" % (
        sum(len(x[5]) for x in ARMS5)))
    with sc5():
        return SC.runs(a, H, sm)


# ================================================================================================ guards
def out_guard(a, H):
    """the output folder may not be a folder this job reads: STOP, exit 2"""
    reads = [cf2_dir(a), SC.cf_dir(a), os.path.join(a.night, "af"), os.path.join(a.night, "j4a"), os.path.join(a.night, "lin"),
             os.path.join(a.night, a.sc), os.path.join(a.night, a.sg), os.path.join(a.night, a.j2), a.night]
    h = os.path.realpath(H)
    for r in reads:
        if h == os.path.realpath(r):
            say("STOP: the output folder %s is a folder this job reads" % H)
            raise SystemExit(2)


def stencils5(a, H):
    """the files this job reads, with their sha256 (done/sc5_stencils.json).  STOP, exit 2: a C-5 / C-3 file that is not
    the order's, other edges in fit_info.json, an A-L1 that is not J4a's; a file changed between two segments"""
    rec = {}
    for nm in STENCILS5:
        st = load_stencil5(nm, cf2_dir(a))
        rec[nm] = dict(file=st["path"], sha256=st["sha256"], n_off=len(st["offs"]), nb=st["nb"], edges=st["edges"],
                       charge_per_fire=charge5(len(st["offs"]), st["nb"] > 1),
                       fit="CF2 closed form (job AF + CF2), read, never refitted")
    fi = os.path.join(cf2_dir(a), "fit_info.json")
    rec["fit_info"] = dict(file=os.path.abspath(fi), sha256=SC.sha256(fi))
    rec[SC.AL1] = dict(file=os.path.join(SC.cf_dir(a), "W", "%s.npz" % SC.AL1), sha256=SC.al1_guard(a),
                       fit="J4a's A-L1: timed as the reference, not run")
    lin = os.path.join(a.night, "lin", "lin_W.npz")
    rec["ladder_lin_W"] = dict(file=os.path.abspath(lin), sha256=(SC.sha256(lin) if os.path.exists(lin) else None),
                               fit="fit a (the smoke identity pairs; the base object hn_inloop builds, replaced before use)")
    p = os.path.join(H, "done", "sc5_stencils.json")
    old = J.rjson(p)
    if old and {k: v["sha256"] for k, v in old.items()} != {k: v["sha256"] for k, v in rec.items()}:
        say("STOP: a file changed since this job's first segment (%s)" % p)
        raise SystemExit(2)
    J.wjson(p, rec)
    say("stencils: %s" % {k: (v.get("sha256") or "")[:12] for k, v in rec.items()})
    return rec


# ================================================================================================ tables
def sg_rows(a):
    """S-gate's own table (report/sg_table_A.csv, read only) when S-gate is done: {(arm id, case, N): its row} for G1
    and G2.  -> (rows or None, file, why absent or None)"""
    p = os.path.join(a.night, a.sg, "report", "sg_table_A.csv")
    dn = os.path.join(a.night, a.sg, "done", "DONE")
    if not os.path.exists(dn):
        return None, p, "S-gate is not done at table time (%s is missing): G1, G2 absent" % dn
    if not os.path.exists(p):
        return None, p, "S-gate's table is missing (%s): G1, G2 absent" % p
    out = {}
    for r in HI._rcsv(p):
        if r.get("arm_id") in G_READ and r.get("label") == "S-gate":
            out[(r["arm_id"], r["case"], int(float(r["N"])))] = {k: SC._num(v) for k, v in r.items()}
    return out, p, None


def sg_row(tab, src, aid, case, N):
    """call inside sc5() (the arm lookup)"""
    _, st, mode, gate, ex, _ = SC.ARM[aid]
    base = dict(label="S-gate", case=case, N=N, arm=SC.label_of(aid), arm_id=aid, stencil=st, mode=mode, gate=gate, exit=ex)
    r = tab.get((aid, case, N))
    if r is None:
        return dict(base, ok=False, status="no row of %s in %s" % (aid, src))
    r = dict(r, label="S-gate", N=N, gate=gate)
    r["note"] = ("READ from S-gate's table (%s), not rerun: priced there at S-gate's own card timing, ratios to the "
                 "ladder's HERM as S-gate formed them" % src)
    return r


TC_COLS = ("case", "N", "arm_id", "rule", "fires_total", "fires_t0", "fires_t1", "fires_t2", "records_n", "records_t0",
           "records_t1", "records_t2", "records_tercile", "fires_in_a_tercile_without_records", "status", "source")


def tercile_row(a, H, case, N, dirs):
    """one K1 run: fires per tercile (its sc5_fires.csv) beside the terciles of the rung's stored records.  Call
    inside sc5()"""
    row = dict.fromkeys(TC_COLS)
    row.update(case=case, N=N, arm_id="K1", rule="exit rule ON")
    d = SC.sg_run_dir(a, H, "K1", case, N)
    p = os.path.join(d, "sc5_fires.csv") if d else None
    row["source"] = p or os.path.join(SX.base_of(H, SC.tag_of("K1")), "(no run folder)")
    fires = read_fires(p)
    st = []
    if fires is None:
        st.append("no sc5_fires.csv")
    else:
        n = [sum(1 for f in fires if int(f["tercile"]) == b) for b in range(3)]
        row.update(fires_total=len(fires), fires_t0=n[0], fires_t1=n[1], fires_t2=n[2])
    if dirs is None:
        st.append("no record of CF2's sources (cf2_info.json): the stored records were not read")
    else:
        r = rung_records(dirs, case, N)
        m = r["n_per_tercile"]
        row.update(records_n=r["n_records"], records_t0=m[0], records_t1=m[1], records_t2=m[2], records_tercile=r["tercile"])
        if fires is not None:
            row["fires_in_a_tercile_without_records"] = sum(n[b] for b in range(3) if not m[b])
    row["status"] = "; ".join(st) or None
    return row


def tables5(a, H):
    """S-gate's table A per rung: the ladder's HERM and AA1 (ladder_row), C2 READ from S-cheap's table, G1 / G2 READ
    from S-gate's table when S-gate is done, K1 / K2 by own_row with this job's pricing; the fire counts; the fires per
    tercile.  Returns the failed runs of this job"""
    rep = os.path.join(H, "report")
    os.makedirs(rep, exist_ok=True)
    dirs, info_p = prep_dirs(a)
    with sc5():
        sc, sc_src = SC.sc_rows(a)
        sg, sg_src, sg_absent = sg_rows(a)
        arms = (C2,) + (G_READ if sg is not None else ()) + tuple(ARM_K)
        rows, bad, miss, trows = [], [], [], {}
        for c, N in RUNGS28:
            herm, aa1 = (SC.ladder_row(a, H, arm, "on", c, N) for arm in ("HERM", "AA1"))
            SX.ratios(aa1, herm)
            rows += [herm, aa1]
            for aid in arms:
                if aid == C2:
                    r = SC.sc_row(sc, sc_src, aid, c, N)
                elif aid in G_READ:
                    r = sg_row(sg, sg_src, aid, c, N)
                else:
                    r = SC.own_row(a, H, aid, c, N, herm, None)
                    r.update(label="S-c5", note="this job's run, the fire priced at this job's card timing "
                                                "(done/sc5_timing.json) with its own charge (the CFL included for K1)")
                    if not r.get("ok"):
                        bad.append("%s %s N %s" % (aid, c, N))
                if aid not in ARM_K and r.get("status") and not r.get("ok"):
                    miss.append("%s %s N %s: %s" % (aid, c, N, r["status"]))
                trows[(aid, c, N)] = SC.vs_aa1(r, aa1)
                rows.append(r)
        for r in rows:
            r.update(exit="on", rule="exit rule ON")
        n_own = len([r for r in rows if r.get("label") == "S-c5"])
        rows = [dict([(k, r.get(k)) for k in SC.FIRST_COLS] + [(k, v) for k, v in r.items() if k not in SC.FIRST_COLS])
                for r in rows]
        HI._wcsv(os.path.join(rep, "sc5_table_A.csv"), rows)
        fc = [dict(SC.fire_count_row(a, H, aid, c, N, trows.get((aid, c, N))), rule="exit rule ON")
              for c, N in RUNGS28 for aid in arms]
        HI._wcsv(os.path.join(rep, "sc5_fire_counts.csv"), fc)
        tc = [tercile_row(a, H, c, N, dirs) for c, N in RUNGS28]
        HI._wcsv(os.path.join(rep, "sc5_tercile_counts.csv"), tc)
        labels = {x: SC.label_of(x) for x in arms}
        gates = {x: SC.ARM[x][3] for x in arms}
    tot = []
    for aid in arms:                                     # footnote aggregate only
        mine = [r for r in fc if r["arm_id"] == aid]
        got = [r for r in mine if r["attempts_total"] is not None]
        t = dict(arm_id=aid, gate=gates[aid], rule="exit rule ON", rungs=len(mine), rungs_counted=len(got),
                 rungs_fc_ok=sum(1 for r in mine if r["fc_ok"]))
        t.update({k: sum(r[k] for r in got) for k in SC.FC_COUNTS})
        if aid == "K1":
            gt = [r for r in tc if r["fires_total"] is not None]
            t.update(rungs_with_fire_log=len(gt), **{k: sum(r[k] for r in gt) for k in ("fires_t0", "fires_t1", "fires_t2")})
        t["note"] = ("footnote aggregate: totals over the rungs counted (of the 28); the per-rung rows of "
                     "sc5_fire_counts.csv and sc5_tercile_counts.csv are the tables")
        tot.append(t)
    HI._wcsv(os.path.join(rep, "sc5_fire_counts_by_arm.csv"), tot)
    fc_bad = ["%s %s N %s: %s" % (r["arm_id"], r["case"], r["N"], r["fc_status"]) for r in fc if not r["fc_ok"]]
    shas = lambda p, ok: dict(file=p, sha256=(SC.sha256(p) if ok and os.path.exists(p) else None))      # noqa: E731
    J.wjson(os.path.join(rep, "sc5_status.json"), dict(
        failed=bad, runs=n_own, rule="exit rule ON on every row", arms=labels, read_rows_missing=miss,
        tercile2_note=TERCILE2_NOTE,
        s_gate_absent=sg_absent, fire_count_checks_failed=fc_bad,
        tercile_rows_without_fire_log=[("%s N %s" % (r["case"], r["N"])) for r in tc if r["fires_total"] is None],
        columns=dict(SC.COLUMNS, r_C_vs_AA1="C / C of the ladder's Anderson depth 1 (exit rule on) on the same rung; "
                     "r_C_without_fire_vs_AA1 likewise (rows C2, G1, G2, K1, K2)",
                     note="where the row comes from and at which timing its fire is priced"),
        fire_count_columns=SC.FC_LEGEND,
        tercile_columns=dict(fires_t0="fires of the K1 run whose weight set was tercile 0 (sc5_fires.csv); t1, t2 likewise",
                             records_t0="stored records of the rung (prep csvs of CF2's sources, fit and held, both "
                                        "iterations) in tercile 0; t1, t2 likewise",
                             records_tercile="the one tercile of the rung's stored records, empty when they are in two",
                             fires_in_a_tercile_without_records="fires whose tercile holds no stored record of the rung"),
        s_cheap_table=dict(shas(sc_src, sc is not None), rows_found=(len(sc) if sc is not None else 0),
                           runs=os.path.join(a.night, a.sc, "runs")),
        s_gate_table=dict(shas(sg_src, sg is not None), rows_found=(len(sg) if sg is not None else 0),
                          runs=os.path.join(a.night, a.sg, "runs")),
        cf2_info=dict(shas(info_p, dirs is not None), prep_folders=dirs),
        stencils=J.rjson(os.path.join(H, "done", "sc5_stencils.json")),
        timing=J.rjson(os.path.join(H, "done", "sc5_timing.json")), form=FORM5, charge_rule=CFL_RULE,
        reference="label 'ladder': the ladder's own priced records (%s, read only); label 'S-cheap' (C2): the row of %s, "
                  "read only, priced at S-cheap's card timing; label 'S-gate' (G1, G2): the rows of %s, read only, priced "
                  "at S-gate's card timing; label 'S-c5' (K1, K2): this job's runs" % (
                      os.path.join(a.night, a.j2), sc_src, sg_src)))
    say("S-c5 table: %d rows (%d of this job); failed %s; read rows missing %d; %s; fire-count checks not held %d" % (
        len(rows), n_own, bad, len(miss), sg_absent or "G1, G2 read from S-gate's table", len(fc_bad)))
    return bad


# ================================================================================================ driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "all", "tables", "time", "check1"))
    ap.add_argument("--night")
    ap.add_argument("--sub", default="sc5")
    ap.add_argument("--j2", default="j2r2")
    ap.add_argument("--sc", default="sc")                 # S-cheap's folder under NIGHT (read only)
    ap.add_argument("--sg", default="sg")                 # S-gate's folder under NIGHT (read only)
    ap.add_argument("--cf")                               # J4a's closed forms (A-L1: the timing reference; the smoke's LADDER child)
    ap.add_argument("--cf2")                              # CF2's folder (W/C-5.npz, W/C-3.npz, fit_info.json, report/cf2_info.json)
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--stencil", choices=STENCILS5)
    ap.add_argument("--case")
    ap.add_argument("--N", type=int)
    ap.add_argument("--arm")
    ap.add_argument("--exit", default="on", choices=("on",))
    ap.add_argument("--out-root")
    ap.add_argument("--lin")
    ap.add_argument("--lin-key", default="a")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--check-fires", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run_child(a)
    os.environ["HN_SUB"] = a.sub
    a.only, a.sq = None, "sq"
    H = os.path.join(a.night, a.sub)
    out_guard(a, H)
    for s in ("log", "done", "report", "smoke", "smoke/results"):
        os.makedirs(os.path.join(H, s), exist_ok=True)
    if a.cmd == "check1":
        return check1(a)
    if a.cmd == "time":
        return timing(a)
    if a.cmd == "tables":
        return 5 if tables5(a, H) else 0
    if not os.path.exists(os.path.join(a.night, "lin", "DONE")):
        say("REFUSED: LIN (lin/DONE) missing")
        return 2
    stencils5(a, H)
    dirs, info_p = prep_dirs(a)
    if dirs is None:
        say("STOP: CF2's record (%s) is missing or names no source: the stored records cannot be read" % info_p)
        return 2
    ok, recs = smoke_plan_check(dirs)
    J.wjson(os.path.join(H, "done", "sc5_smoke_rungs.json"), dict(ok=ok, rungs=recs, prep_folders=dirs))
    if not ok:
        J.wjson(os.path.join(H, "done", "smoke_FAILED.json"), dict(ok=False, why="a smoke rung with no stored record",
                                                                   rungs=recs))
        return 5
    if not check1_step(a, H):
        say("STOP: gating check 1 not held (done/sc5_check1.json, log/sc5_check1.log): no run")
        return 5
    sm = smoke5(a, H, recs)
    if not sm.get("sc5_ok"):
        say("SMOKE FAILED: STOP (%s)" % os.path.join(H, "done", "smoke_FAILED.json"))
        return 5
    if not sc5_timing(a, H):
        say("STOP: the timing (done/sc5_timing.json) is missing: no price of the fire (log/sc5_timing.log)")
        return 5
    if not price_check5(a, H, sm):
        say("STOP: the price of a fire could not be formed on the smoke runs (done/sc_price_check.json)")
        return 5
    if a.smoke_only:
        say("SMOKE ONLY: done; results in %s" % os.path.join(H, "smoke", "results"))
        return 0
    rc = runs5(a, H, sm)
    bad = tables5(a, H)
    if rc == 0 and not bad:
        open(os.path.join(H, "done", "DONE"), "w").write(time.strftime("%c") + "\n")
    return rc if rc else (5 if bad else 0)


if __name__ == "__main__":
    sys.exit(main())
