"""j4_snet_entry.py -- S-net's child entry (Sanaa's direct order, 2 Dec 2026 ~08:10: "can we do the same in-loop
experiment we did for the linear map").  New file; no existing file is edited.  The pattern of j4_sf_entry.py (S-fit):
S-cheap's child (j4_sc.run_child) and S-stop's child (j4_ss.run_child, its T3 wrappers around S-cheap's child) run
UNCHANGED as code; only names are bound IN MEMORY, in this process, before their own main() is called:
  j4_sc.STENCILS     += NET-LS, NET-R1, R-1P        (the --stencil names of this job)
  j4_sc.load_stencil  -> load_st below for those three names (anything else: j4_sc's own loader, unchanged)
  j4_sc.StencilCorr   -> NetCorr below (a subclass; from_lin returns j4_sc's own StencilCorr for a stencil that is not a
                         network, so R-1P runs through S-cheap's stencil object exactly as S-fit's R-1 would)
  j4_ss.parser        -> the same parser with NET-LS added to --stencil's choices (restored after the call)
THE CORRECTOR (NET-LS): LS seed 2 of NN-OOL (job 31318733, nn_ool_4/train/LS_s2/params_final.pkl, sha256 PARAMS_SHA):
R-1 frozen + the pointwise network g (70 -> 32 -> 32 -> 5, silu, float32, trained with L_log delta 0.02).  The fire, on
the solver's d_k, d_(k-1) (5 x 64^3, float64), as A-L1's (hn_inloop.lin_c_fn / j4_taskp.roll_fn) and NN-OOL's
(j4_nn.r_of_record) inputs and output:
  sd_f = max(max|d_k,f|, 1e-300);  F10 = [d_k / sd, d_(k-1) / sd];  X = j4_nn.feats_full(F10) (the 70 columns of A-L1,
  offsets 0, +-1, periodic rolls);  y = j4_nn.lin_y(W_R1)(X) [float64] + g(X as float32) [j4_nn.make_fns(False ..) =
  the network's own forward];  c_f = sd_f y_f.   D = d_k + c (eq_passes' 'corr' loop).
  Only difference from j4_nn's y_of of the LS arm: the R-1 term reads the float64 features (the solver's d is float64;
  NN-OOL read float32-stored records); the network term reads float32 features, as trained.  --check compares every fire
  with j4_nn.make_fns(True, W_R1, 'log')'s y_of on the float32 features (CHECK_TOL).
NET-R1 (smoke identity): the same object, the same features / scaling / output path, the network term removed ("the
network replaced by R-1 alone"); --check compares every fire with j4_taskp.roll_fn (S-cheap's map) on W_R1 (<= 1e-12).
R-1P (smoke reference): S-cheap's StencilCorr with W = W_R1, sigma = 1, A-L1's 7 offsets (S-fit's R-1 path; S-fit never
ran, so its R-1.npz does not exist: W_R1 is the one stored in the pinned params file, = nn_ool_4/W/R-1_nn.npz).
Charges (the ledger's arithmetic, every name): j4_sc.charge_of(7) (350 axpy taps + 10 scale + 1 norm + 1 axpy), the
charge S-cheap's run records in sc_variant.json; j4_sc.fire_price subtracts exactly that per fire (C_without_fire) and
adds the MEASURED price of the fire (t_fire / t_N2 x the case's N2 price + 1 axpy), so the network's work is priced by its
timed fire only, never by an arithmetic count (C_ops alone omits it).  The weights file is guarded by its sha256 (exit 2).  Nothing else is loaded (no cache).
    python j4_snet_entry.py sc run --stencil NET-LS|NET-R1|R-1P --cf DIR [--check] <hn_inloop's run arguments>
    python j4_snet_entry.py ss run --stencil NET-LS --cf DIR --child sc --variant T3 [--check] <hn_inloop's run args>"""
import argparse
import hashlib
import os
import pickle
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_sc as SC  # noqa: E402  (no jax at import)
import j4_nn as NN  # noqa: E402  (no jax at import: j4_sf, j4_cf, j4_data)

HI, J = SC.HI, SC.J
NET, NET_R1, R1P = "NET-LS", "NET-R1", "R-1P"
NAMES = (NET, NET_R1, R1P)
SS_NAMES = (NET,)
SS_VARIANTS = ("T3",)
# ---- the corrector: NN-OOL job 31318733 (commit 376760e2), LS seed 2 = the median seed by held-out rho (FROM_LANE_091)
PARAMS_NAME = "LS_s2_params_final.pkl"                    # the copy under <cf>/W/ (j4_snet.slurm copies it there)
PARAMS_SRC = "nn_ool_4/train/LS_s2/params_final.pkl"      # under NIGHT (read only)
PARAMS_SHA = "2b0038c8e8af8f6f7983e0f50b987a1a3caa3571dab1328bff3e52f37a16fbdc"
PARAMS_SHA_SOURCE = ("sha256sum $NIGHT/nn_ool_4/train/LS_s2/params_final.pkl on ORCD, 2 Dec 2026 (= DONE.json file_sha256 "
                     "of LS_s2, laptop copy solver_job_results_20261130/NNool_31318733/train/LS_s2/DONE.json)")
R1NN_SHA = "c5d82c477f86aa2fb4d36e0d90419cce4e93a08badf0052eb309b6a3e578b58f"   # nn_ool_4/W/R-1_nn.npz (W1 == W_R1 here)
OFF7 = [(None if ax is None else int(ax), int(o)) for ax, o in NN.OFF7]
assert len(OFF7) == 7 and OFF7[0] == (None, 0)
NET_MACS = 70 * 32 + 32 * 32 + 32 * 5                     # 3,424 multiply-adds per point (record only; not charged)
CHECK_TOL = 1e-4                                          # NET-LS vs j4_nn's y_of on float32 features (max rel)
CHECK_TOL_R1 = 1e-12                                      # NET-R1 vs j4_taskp.roll_fn (S-cheap's map), max rel
CHECK = {"on": False}
CHECK_FILE = "snet_check.json"


def say(m):
    print("[j4_snet_entry] %s" % m, flush=True)


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def params_path(cf):
    return os.path.join(cf, "W", PARAMS_NAME)


def load_params(cf):
    """the pinned LS weights -> (P list of (W, b) float32, W_R1 (5, 70) float64, path, sha256); exit 2 on another file"""
    p = params_path(cf)
    sha = sha256(p) if os.path.exists(p) else None
    if sha != PARAMS_SHA:
        say("STOP: %s has sha256 %s; S-net requires %s (%s)" % (p, sha, PARAMS_SHA, PARAMS_SRC))
        raise SystemExit(2)
    z = pickle.load(open(p, "rb"))
    P = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in z["P"]]
    W_R1 = np.asarray(z["W_R1"], np.float64)
    shapes = [(W.shape, b.shape) for W, b in P]
    if (not z.get("skip") or list(z.get("widths") or []) != list(NN.WIDTHS) or W_R1.shape != (5, NN.NFEAT)
            or shapes != [((70, 32), (32,)), ((32, 32), (32,)), ((32, 5), (5,))]
            or not all(np.all(np.isfinite(W)) and np.all(np.isfinite(b)) for W, b in P) or not np.all(np.isfinite(W_R1))):
        say("STOP: %s is not an LS network of NN-OOL (skip %s, widths %s, shapes %s, W_R1 %s)" % (
            p, z.get("skip"), z.get("widths"), shapes, W_R1.shape))
        raise SystemExit(2)
    return P, W_R1, os.path.abspath(p), sha


def charge_net(mode):
    """the ledger's charge of one fire, every mode: = j4_sc.charge_of(7), the charge j4_sc.run_child writes into
    sc_variant.json and j4_sc.fire_price removes before adding the measured price (a different charge here would leave
    the difference in C)"""
    return SC.charge_of(len(OFF7))


_LOAD0 = SC.load_stencil


def load_st(name, cf, lin=None, lin_key="a"):
    """this job's names: the st dict S-cheap's child reads (W, sigma, offs, name, path, sha256) + the network; anything
    else: j4_sc's own loader"""
    if name not in NAMES:
        return _LOAD0(name, cf, lin, lin_key)
    P, W_R1, path, sha = load_params(cf)
    st = dict(name=name, W=W_R1, sigma=np.ones(5), offs=list(OFF7), path=path, sha256=sha)
    if name != R1P:
        st.update(net=name, P=P)
    return st


# ================================================================================================ the fire (jax, lazy)
def fire_fn(W_R1, mode):
    """jitted f(P, d, dp) -> c (5, 64^3 field shape), float64.  mode NET-LS: R-1 (float64 features) + the network
    (float32 features); NET-R1: R-1 alone through the same path.  j4_nn's own feats_full / lin_y / make_fns"""
    jax, jnp = NN.jx()
    lin = NN.lin_y(W_R1)
    g_of, _ = NN.make_fns(False, None, "log")             # skip False: y = g(P, x).astype(float64), the network alone

    @jax.jit
    def f(P, d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        X = NN.feats_full(jnp.concatenate([d / b, dp / b], axis=0))      # (n, 70), A-L1's columns, float64
        y = lin(None, X)
        if mode == NET:
            y = y + g_of(P, X.astype(jnp.float32))
        return (sd[:, None] * y.T).reshape(d.shape)
    return f


def ref_fn(W_R1, mode):
    """--check's reference: NET-LS -> j4_nn's y_of of the LS arm (make_fns(True, W_R1)) on the float32 features (NN-OOL's
    evaluation path); NET-R1 -> j4_taskp.roll_fn(OFF7) with W_R1, sigma 1 (S-cheap's map, S-fit's R-1 path)"""
    jax, jnp = NN.jx()
    if mode == NET_R1:
        r = SC.TP.roll_fn(OFF7)
        Wj, s1 = jnp.asarray(W_R1, jnp.float64), jnp.ones(5, jnp.float64)
        return lambda P, d, dp: r(Wj, s1, d, dp)
    y_of, _ = NN.make_fns(True, W_R1, "log")

    @jax.jit
    def f(P, d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        X = NN.feats_full(jnp.concatenate([d / b, dp / b], axis=0).astype(jnp.float32))
        return (sd[:, None] * y_of(P, X).T).reshape(d.shape)
    return f


def device_params(P):
    _, jnp = NN.jx()
    return [(jnp.asarray(W, jnp.float32), jnp.asarray(b, jnp.float32)) for W, b in P]


_STENCIL0 = SC.StencilCorr                                # S-cheap's own class (SC.StencilCorr is rebound by extend())


class NetCorr(_STENCIL0):
    """S-cheap's correction object (hn_inloop.LazyLinCorr's gate_open, correct, fire rule, recorder, counters: inherited,
    unchanged) whose map is the network fire.  No jax before the first correct() call (LazyLinCorr's rule)."""

    def __init__(self, st, mode, g, rec, cnt=None):
        _STENCIL0.__init__(self, st, mode, g, rec, cnt)
        self.net, self.P_np, self.W_R1 = st["net"], st["P"], np.asarray(st["W"], np.float64)
        self.name = "net:%s" % st["net"]
        self.charge_n = charge_net(st["net"])
        self.chk = dict(on=bool(CHECK["on"]), fires_checked=0, max_rel=0.0, max_rel_all=[], finite=True, failed=0,
                        tol=(CHECK_TOL if st["net"] == NET else CHECK_TOL_R1),
                        reference=("j4_nn.make_fns(True, W_R1, 'log') y_of on float32 features" if st["net"] == NET
                                   else "j4_taskp.roll_fn(A-L1's 7 offsets) with W_R1, sigma 1"))
        self._ref = None

    @classmethod
    def from_lin(cls, lin, st):
        if not st.get("net"):
            return _STENCIL0.from_lin(lin, st)               # R-1P: S-cheap's own stencil object
        return cls(st, lin.mode, lin.g, lin.rec, cnt=lin.cnt)

    def _ensure(self):
        if not self._ready:
            _, jnp = NN.jx()
            self.Pj = device_params(self.P_np)
            f = fire_fn(self.W_R1, self.net)
            self.fn = lambda W, sigma, d, dp: f(self.Pj, d, dp)     # hn_inloop.LinCorr.correct's call fn(W, sigma, d, dp)
            self.W, self.sigma = jnp.asarray(self.W_R1, jnp.float64), jnp.ones(5, jnp.float64)
            if self.chk["on"]:
                self._ref = ref_fn(self.W_R1, self.net)
            self._ready = True

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        c, info = HI.LazyLinCorr.correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu)
        if c is not None and self.chk["on"]:
            cn = np.asarray(c)
            cr = np.asarray(self._ref(self.Pj, d, nv["d_prev"]))
            fin = bool(np.all(np.isfinite(cn)))
            rel = float(np.max(np.abs(cn - cr)) / max(float(np.max(np.abs(cr))), 1e-300))
            self.chk["fires_checked"] += 1
            self.chk["finite"] = self.chk["finite"] and fin
            self.chk["max_rel"] = max(self.chk["max_rel"], rel)
            self.chk["max_rel_all"].append(rel)
            if not fin or not rel <= self.chk["tol"]:
                self.chk["failed"] += 1
                raise AssertionError("j4_snet: the %s fire at k %s: finite %s, max rel %.3e vs %s (tol %g)" % (
                    self.net, it, fin, rel, self.chk["reference"], self.chk["tol"]))
        return c, info


# ================================================================================================ binding (in memory)
def extend():
    """j4_sc's names bound to this job's (idempotent): the stencil list, the loader, the correction class"""
    for n in NAMES:
        if n not in SC.STENCILS:
            SC.STENCILS = SC.STENCILS + (n,)
    SC.load_stencil = load_st
    SC.StencilCorr = NetCorr


def pop_check(rest):
    """--check: on for this process; removed from S-cheap's arguments (its parser has none), kept for S-stop's"""
    return "--check" in rest, [x for x in rest if x != "--check"]


def ss_parser(SS):
    orig = SS.parser

    def parser():
        ap = orig()
        for act in ap._actions:
            if act.dest == "stencil" and act.choices is not None:
                act.choices = tuple(act.choices) + tuple(x for x in SS_NAMES if x not in act.choices)
        return ap
    return orig, parser


def write_check(a, corr):
    """the run folder's snet_check.json (every run of this entry: the fire checks with --check, the counters)"""
    import hl_driver as D
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    if not os.path.isdir(d):
        return
    c = corr if isinstance(corr, NetCorr) else None
    out = dict(stencil=a.stencil, check=bool(CHECK["on"]), params_sha256=PARAMS_SHA, net=(c.net if c else None),
               fires=(c.cnt.get("fires") if c else (corr.cnt.get("fires") if corr is not None else None)),
               charge_per_fire=(c.charge_n if c else SC.charge_of(len(OFF7))), corr_class=type(corr).__name__)
    if c:
        ch = dict(c.chk)
        allr = ch.pop("max_rel_all")
        ch["max_rel_median"] = float(np.median(allr)) if allr else None
        out["check_record"] = ch
        out["check_ok"] = bool(ch["on"] and ch["failed"] == 0 and ch["finite"] and ch["fires_checked"] == out["fires"]
                               and ch["fires_checked"] >= 1)
    J.wjson(os.path.join(d, CHECK_FILE), out)


def run_with_box(call, a):
    """call S-cheap's / S-stop's child (its own main, unchanged); the correction object S-cheap's wrapper builds is caught
    by the innermost wrapper of eq_passes.install_corr (installed here first, so every later wrapper calls it)"""
    import hl_driver as D
    D.code_paths()
    import eq_passes as EP
    box = {}
    ic0 = EP.install_corr

    def install_corr(s, corr):
        box["corr"] = corr
        return ic0(s, corr)
    EP.install_corr = install_corr
    try:
        rc = call()
    finally:
        try:
            write_check(a, box.get("corr"))
        except Exception as ex:                          # noqa: BLE001  recorded in the log; the smoke gate reads the file
            say("snet_check.json not written: %s: %s" % (type(ex).__name__, ex))
    return rc


def run_args(rest):
    """the run folder's arguments (hn_inloop's): out_root, case, N, max_steps"""
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--out-root")
    p.add_argument("--case")
    p.add_argument("--N", type=int)
    p.add_argument("--max-steps", type=int)
    return p.parse_known_args(rest)[0]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("sc", "ss"):
        raise SystemExit("j4_snet_entry: the first argument is the child: sc | ss")
    kind, rest = argv[0], argv[1:]
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for o in ("--stencil", "--cf", "--variant", "--child"):
        p.add_argument(o)
    k, _ = p.parse_known_args(rest)
    CHECK["on"], rest_sc = pop_check(rest)
    ra = run_args(rest)
    ra.stencil = k.stencil
    if kind == "sc":
        if k.stencil not in NAMES:
            raise SystemExit("j4_snet_entry: S-cheap's child runs %s here, not %r" % (list(NAMES), k.stencil))
        load_params(k.cf or "")                           # the guard before the child starts (exit 2)
        extend()
        return run_with_box(lambda: SC.main(rest_sc), ra)
    import j4_ss as SS
    if k.stencil not in SS_NAMES:
        raise SystemExit("j4_snet_entry: S-stop's child runs %s only here, not %r" % (list(SS_NAMES), k.stencil))
    if k.variant not in SS_VARIANTS:
        raise SystemExit("j4_snet_entry: S-stop's child runs variant %s only here, not %r" % (list(SS_VARIANTS), k.variant))
    if k.child != "sc":
        raise SystemExit("j4_snet_entry: S-stop's child needs --child sc")
    load_params(k.cf or "")
    extend()
    orig, SS.parser = ss_parser(SS)
    try:
        return run_with_box(lambda: SS.main(rest), ra)
    finally:
        SS.parser = orig


if __name__ == "__main__":
    sys.exit(main())
