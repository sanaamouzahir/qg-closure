"""j4_ilsv_entry.py -- the child entry of IL-SV, the solver retest of in-loop training round 1 (job 31433287, FROM_LANE_103;
spec FROM_LANE_097 section (d); Sanaa approved the two recommended maps, 3 Dec 2026).  New file; no existing file is
edited.  S-net's path (j4_snet_entry.py) reused: S-cheap's child (j4_sc.run_child) and S-stop's child (j4_ss.run_child,
its T3 wrappers) run UNCHANGED as code; only names are bound IN MEMORY, in this process, before their own main() runs:
  j4_sc.STENCILS     += NPO-LS, NPO-X, FX-P, F-PO       (the --stencil names of this job)
  j4_sc.load_stencil  -> load_st below for those names (anything else: j4_sc's own loader, unchanged)
  j4_sc.StencilCorr   -> Dispatch below: from_lin returns S-net's NetCorr (j4_snet_entry, imported, unchanged) for the
                         network names, FpoCorr (a subclass of S-cheap's StencilCorr) for F-PO, S-cheap's own StencilCorr
                         for FX-P
  j4_ss.parser        -> the same parser with NPO-LS and F-PO added to --stencil's choices (restored after the call)
j4_snet_entry's module names are NOT rebound: the network's fire / reference (fire_fn, ref_fn, NetCorr) take the weights
from the st dict this file builds, and NetCorr's mode key st["net"] keeps S-net's meaning (j4_snet_entry.NET = linear
part + network, j4_snet_entry.NET_R1 = the linear part alone through the same path).

THE MAPS (FROM_LANE_103 recommendation, Sanaa's go):
 NPO-LS  "the network trained on HERM + in-loop data", N-PO seed 0 (the median seed by pooled held-out rho, S-net's
         rule): the closed form F-X (R-1's 3,132 + cap_net_2) frozen + NN-OOL's MLP 70 -> 32 -> 32 -> 5 (silu, float32),
         L_log.  File NIGHT/il_r1_b/train/LS_s0/params_final.pkl (j4_nn.train_one's format: P, skip True, widths,
         W_R1 = the frozen linear part F-X), sha256 NPO_SHA (= DONE.json file_sha256 of LS_s0).  The fire = S-net's:
         c_f = sd_f (F-X x(f) + g(x as float32)), x = A-L1's 70 max-scaled columns (j4_nn.feats_full).
 F-PO    "the linear map refit on HERM + in-loop data": the closed form on R-1's 3,132 + cap_t3, A-L1's form (W (5, 70),
         sigma 1, A-L1's 7 offsets), file NIGHT/il_r1_b/W/F-PO.npz (W1, offs), sha256 FPO_SHA.  The fire = S-cheap's
         roll map (j4_taskp.roll_fn) through S-cheap's StencilCorr (FpoCorr adds only --check).
 Smoke identity only:  NPO-X = the NPO-LS object with the network removed (F-X through S-net's feature path);  FX-P =
         S-cheap's own StencilCorr with W = the file's F-X (sigma 1, 7 offsets).  NPO-X == FX-P is the smoke identity.
--check (smoke runs): NPO-LS fire vs j4_nn.make_fns(True, F-X, 'log')'s y_of on float32 features (<= 1e-4, S-net's
  CHECK_TOL); NPO-X vs j4_taskp.roll_fn on F-X (<= 1e-12); F-PO vs j4_nn's offline linear path (feats_full + lin_y, the
  path j4_iltr scored F-PO with, float64 features) (<= 1e-12).
Charges: every fire in the ledger = j4_sc.charge_of(7) (what sc_variant.json records); j4_sc.fire_price removes that and
adds the MEASURED price of the fire of the map (done/sc_timing.json, key = the stencil name).
    python j4_ilsv_entry.py sc run --stencil NPO-LS|NPO-X|FX-P|F-PO --cf DIR [--check] <hn_inloop's run arguments>
    python j4_ilsv_entry.py ss run --stencil NPO-LS|F-PO --cf DIR --child sc --variant T3 [--check] <run arguments>"""
import argparse
import hashlib
import os
import pickle
import sys

import numpy as np

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
import j4_snet_entry as E  # noqa: E402  (S-net's entry: no jax at import)

SC, NN, HI, J = E.SC, E.NN, E.HI, E.J
NPO, NPO_X, FX_P, FPO = "NPO-LS", "NPO-X", "FX-P", "F-PO"
NAMES = (NPO, NPO_X, FX_P, FPO)
NET_NAMES = {NPO: E.NET, NPO_X: E.NET_R1}                 # this job's name -> S-net's NetCorr mode
SS_NAMES = (NPO, FPO)
SS_VARIANTS = ("T3",)
ROUND1 = "il_r1_b"                                        # job 31433287's output under NIGHT (read only)
# ---- the network: N-PO seed 0 of in-loop training round 1 (job 31433287, commit 2e7cfc4d)
NPO_NAME = "NPO_s0_params_final.pkl"                      # the copy under <cf>/W/ (j4_ilsv.slurm copies it there)
NPO_SRC = "il_r1_b/train/LS_s0/params_final.pkl"          # under NIGHT (read only)
NPO_SHA = "48ceba225734bd6d5cfe9b99bdf2f9480d75c4b5e30eb13e73eb2dde31d6c3d4"
NPO_SHA_SOURCE = ("file_sha256 of DONE.json of LS_s0, job 31433287 (laptop copy solver_job_results_20261130/"
                  "InloopR1_31433287/train/LS_s0/DONE.json, sha256-equal to ORCD's)")
# ---- the linear map: F-PO of round 1.  Its file was not copied to the laptop (FROM_LANE_103: weights not copied), so its
# sha256 is filled from ORCD before the deploy (sha256sum $NIGHT/il_r1_b/W/F-PO.npz).  While open (None) every guard
# refuses (exit 2): the python loader, the slurm, the driver.
FPO_NAME = "F-PO.npz"                                     # the copy under <cf>/W/
FPO_SRC = "il_r1_b/W/F-PO.npz"                            # under NIGHT (read only)
FPO_SHA = None                                            # ORCD_TO_FILL
FPO_SHA_SOURCE = "ORCD_TO_FILL: sha256sum $NIGHT/il_r1_b/W/F-PO.npz"
OFF7 = list(E.OFF7)
CHECK_TOL_NPO = E.CHECK_TOL                               # 1e-4: NPO-LS vs j4_nn's LS y_of on float32 features
CHECK_TOL_X = E.CHECK_TOL_R1                              # 1e-12: NPO-X vs j4_taskp.roll_fn
CHECK_TOL_FPO = 1e-12                                     # F-PO's roll map vs j4_nn's offline linear path (float64)
CHECK_FILE = "ilsv_check.json"
CHECK = E.CHECK                                           # one flag: NetCorr reads it, FpoCorr reads it


def say(m):
    print("[j4_ilsv_entry] %s" % m, flush=True)


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def npo_path(cf):
    return os.path.join(cf, "W", NPO_NAME)


def fpo_path(cf):
    return os.path.join(cf, "W", FPO_NAME)


def open_constants():
    """the pinned constants still open (ORCD_TO_FILL); every guard refuses while this is not empty"""
    return [k for k, v in (("FPO_SHA", FPO_SHA), ("NPO_SHA", NPO_SHA)) if not v]


def _guard_sha(p, want, what):
    sha = sha256(p) if os.path.exists(p) else None
    if not want:
        say("STOP: %s's sha256 is not pinned yet (%s); %s refused" % (what, open_constants(), p))
        raise SystemExit(2)
    if sha != want:
        say("STOP: %s has sha256 %s; IL-SV requires %s (%s)" % (p, sha, want, what))
        raise SystemExit(2)
    return sha


def load_npo(cf):
    """the pinned N-PO s0 weights -> (P list of (W, b) float32, W_X (5, 70) float64 = F-X, path, sha256); exit 2 on
    another file (S-net's load_params, this job's file)"""
    p = npo_path(cf)
    sha = _guard_sha(p, NPO_SHA, "N-PO s0 (%s)" % NPO_SRC)
    z = pickle.load(open(p, "rb"))
    P = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in z["P"]]
    W_X = np.asarray(z["W_R1"], np.float64)
    shapes = [(W.shape, b.shape) for W, b in P]
    if (not z.get("skip") or list(z.get("widths") or []) != list(NN.WIDTHS) or W_X.shape != (5, NN.NFEAT)
            or shapes != [((70, 32), (32,)), ((32, 32), (32,)), ((32, 5), (5,))]
            or not all(np.all(np.isfinite(W)) and np.all(np.isfinite(b)) for W, b in P) or not np.all(np.isfinite(W_X))):
        say("STOP: %s is not a skip network of j4_nn.train_one (skip %s, widths %s, shapes %s, W_R1 %s)" % (
            p, z.get("skip"), z.get("widths"), shapes, W_X.shape))
        raise SystemExit(2)
    return P, W_X, os.path.abspath(p), sha


def load_fpo(cf):
    """the pinned F-PO -> (W (5, 70) float64, path, sha256); its offsets must be A-L1's 7 (j4_iltr's np.savez layout:
    W1, offs with -1 for the plain term); exit 2 otherwise"""
    p = fpo_path(cf)
    sha = _guard_sha(p, FPO_SHA, "F-PO (%s)" % FPO_SRC)
    z = np.load(p, allow_pickle=False)
    W = np.asarray(z["W1"], np.float64)
    offs = [(None if int(ax) < 0 else int(ax), int(o)) for ax, o in np.asarray(z["offs"])]
    if W.shape != (5, NN.NFEAT) or offs != OFF7 or not np.all(np.isfinite(W)):
        say("STOP: %s is not A-L1's form (W %s, offs %s)" % (p, W.shape, offs))
        raise SystemExit(2)
    return W, os.path.abspath(p), sha


_LOAD0 = SC.load_stencil


def load_st(name, cf, lin=None, lin_key="a"):
    """this job's names: the st dict S-cheap's child reads (W, sigma, offs, name, path, sha256) + the map's keys;
    anything else: j4_sc's own loader"""
    if name not in NAMES:
        return _LOAD0(name, cf, lin, lin_key)
    if name == FPO:
        W, path, sha = load_fpo(cf)
        return dict(name=name, W=W, sigma=np.ones(5), offs=list(OFF7), path=path, sha256=sha, fpo=True)
    P, W_X, path, sha = load_npo(cf)
    st = dict(name=name, W=W_X, sigma=np.ones(5), offs=list(OFF7), path=path, sha256=sha)
    if name in NET_NAMES:
        st.update(net=NET_NAMES[name], P=P)
    return st


# ================================================================================================ the correction objects
_STENCIL0 = E._STENCIL0                                   # S-cheap's own StencilCorr (captured by S-net at import)


def fpo_ref_fn(W):
    """--check's reference of F-PO: j4_nn's offline linear path (feats_full + lin_y on float64 features), the path
    j4_iltr's table scored F-PO with (there on float32 features)"""
    jax, jnp = NN.jx()
    lin = NN.lin_y(W)

    @jax.jit
    def f(d, dp):
        sd = jnp.maximum(jnp.max(jnp.abs(d), axis=(1, 2, 3)), 1e-300)
        b = sd[:, None, None, None]
        X = NN.feats_full(jnp.concatenate([d / b, dp / b], axis=0))
        return (sd[:, None] * lin(None, X).T).reshape(d.shape)
    return f


class FpoCorr(_STENCIL0):
    """S-cheap's StencilCorr unchanged (W = F-PO, sigma 1, A-L1's 7 offsets, the roll map, charge_of(7)); --check only
    compares every fire with fpo_ref_fn (CHECK_TOL_FPO)"""

    def __init__(self, st, mode, g, rec, cnt=None):
        _STENCIL0.__init__(self, st, mode, g, rec, cnt)
        self.W_np = np.asarray(st["W"], np.float64)
        self.chk = dict(on=bool(CHECK["on"]), fires_checked=0, max_rel=0.0, max_rel_all=[], finite=True, failed=0,
                        tol=CHECK_TOL_FPO, reference="j4_nn.feats_full + j4_nn.lin_y(F-PO) on float64 features")
        self._ref = None

    def correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu):
        c, info = HI.LazyLinCorr.correct(self, sch, it, u, d, nd, nv, qg, un, h, floor_nu)
        if c is not None and self.chk["on"]:
            if self._ref is None:
                self._ref = fpo_ref_fn(self.W_np)
            cn = np.asarray(c)
            cr = np.asarray(self._ref(d, nv["d_prev"]))
            fin = bool(np.all(np.isfinite(cn)))
            rel = float(np.max(np.abs(cn - cr)) / max(float(np.max(np.abs(cr))), 1e-300))
            self.chk["fires_checked"] += 1
            self.chk["finite"] = self.chk["finite"] and fin
            self.chk["max_rel"] = max(self.chk["max_rel"], rel)
            self.chk["max_rel_all"].append(rel)
            if not fin or not rel <= self.chk["tol"]:
                self.chk["failed"] += 1
                raise AssertionError("j4_ilsv: the F-PO fire at k %s: finite %s, max rel %.3e vs %s (tol %g)" % (
                    it, fin, rel, self.chk["reference"], self.chk["tol"]))
        return c, info


class NpoCorr(E.NetCorr):
    """S-net's NetCorr unchanged; only its name carries this job's map (the fire, the check, the charge: NetCorr's)"""

    def __init__(self, st, mode, g, rec, cnt=None):
        E.NetCorr.__init__(self, st, mode, g, rec, cnt)
        self.name = "net:%s" % st["name"]


class Dispatch(object):
    """bound as j4_sc.StencilCorr: S-cheap's run_child calls StencilCorr.from_lin(lin, st) and nothing else"""

    @staticmethod
    def from_lin(lin, st):
        if st.get("net"):
            return NpoCorr(st, lin.mode, lin.g, lin.rec, cnt=lin.cnt)
        if st.get("fpo"):
            return FpoCorr(st, lin.mode, lin.g, lin.rec, cnt=lin.cnt)
        return _STENCIL0.from_lin(lin, st)                 # FX-P: S-cheap's own stencil object


# ================================================================================================ binding (in memory)
def extend():
    """j4_sc's names bound to this job's (idempotent): the stencil list, the loader, the correction class"""
    for n in NAMES:
        if n not in SC.STENCILS:
            SC.STENCILS = SC.STENCILS + (n,)
    SC.load_stencil = load_st
    SC.StencilCorr = Dispatch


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
    """the run folder's ilsv_check.json (every run of this entry): the map, its file's sha256, the fire checks"""
    import hl_driver as D
    d = D.run_folder(a.out_root, HI.ARM, a.case, a.N) + ("_smoke" if a.max_steps else "")
    if not os.path.isdir(d):
        return
    kind = "npo" if isinstance(corr, NpoCorr) else ("fpo" if isinstance(corr, FpoCorr) else None)
    out = dict(stencil=a.stencil, check=bool(CHECK["on"]), map=kind, corr_class=type(corr).__name__,
               net=(corr.net if kind == "npo" else None),
               map_sha256=(NPO_SHA if a.stencil in (NPO, NPO_X, FX_P) else (FPO_SHA if a.stencil == FPO else None)),
               fires=(corr.cnt.get("fires") if corr is not None else None), charge_per_fire=SC.charge_of(len(OFF7)))
    if kind:
        ch = dict(corr.chk)
        allr = ch.pop("max_rel_all")
        ch["max_rel_median"] = float(np.median(allr)) if allr else None
        out["check_record"] = ch
        out["check_ok"] = bool(ch["on"] and ch["failed"] == 0 and ch["finite"] and ch["fires_checked"] == out["fires"]
                               and ch["fires_checked"] >= 1)
    J.wjson(os.path.join(d, CHECK_FILE), out)


def run_with_box(call, a):
    """S-net's run_with_box with this job's check file: the correction object the child builds is caught by the
    innermost wrapper of eq_passes.install_corr"""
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
            say("%s not written: %s: %s" % (CHECK_FILE, type(ex).__name__, ex))
    return rc


def guard_maps(stencil, cf):
    """the map files a run reads, before the child starts (exit 2): NPO-LS / NPO-X / FX-P read N-PO's file, F-PO its own"""
    if open_constants():
        say("STOP: constants still open: %s" % open_constants())
        raise SystemExit(2)
    if stencil == FPO:
        load_fpo(cf or "")
    else:
        load_npo(cf or "")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("sc", "ss"):
        raise SystemExit("j4_ilsv_entry: the first argument is the child: sc | ss")
    kind, rest = argv[0], argv[1:]
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for o in ("--stencil", "--cf", "--variant", "--child"):
        p.add_argument(o)
    k, _ = p.parse_known_args(rest)
    CHECK["on"], rest_sc = E.pop_check(rest)
    ra = E.run_args(rest)
    ra.stencil = k.stencil
    if kind == "sc":
        if k.stencil not in NAMES:
            raise SystemExit("j4_ilsv_entry: S-cheap's child runs %s here, not %r" % (list(NAMES), k.stencil))
        guard_maps(k.stencil, k.cf)
        extend()
        return run_with_box(lambda: SC.main(rest_sc), ra)
    import j4_ss as SS
    if k.stencil not in SS_NAMES:
        raise SystemExit("j4_ilsv_entry: S-stop's child runs %s only here, not %r" % (list(SS_NAMES), k.stencil))
    if k.variant not in SS_VARIANTS:
        raise SystemExit("j4_ilsv_entry: S-stop's child runs variant %s only here, not %r" % (list(SS_VARIANTS), k.variant))
    if k.child != "sc":
        raise SystemExit("j4_ilsv_entry: S-stop's child needs --child sc")
    guard_maps(k.stencil, k.cf)
    extend()
    orig, SS.parser = ss_parser(SS)
    try:
        return run_with_box(lambda: SS.main(rest), ra)
    finally:
        SS.parser = orig


if __name__ == "__main__":
    sys.exit(main())
