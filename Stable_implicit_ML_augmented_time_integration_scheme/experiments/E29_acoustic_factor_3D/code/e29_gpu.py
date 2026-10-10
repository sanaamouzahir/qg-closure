"""E29 cluster driver (ORCD Slurm GPU jobs only; NOT run before E27 GATE_STATUS = PASS or a main-thread instruction).

Base = the gate configuration of E27 lane O1 (code/o1_gate.py, imported read-only): E26's own cell code (e26_gpu.run_new
-> e15_gpu.march15 -> e10_reuse.StepR), the gate weight set (results/GATE/config.json, currently pe_run) installed by
o1_gpu.install_set, the E25 guard WITH the floor band (o1_gate's byte copy), the deterministic-reduction flag, and the
6c heat block in TEMPERATURE form (o1_gate.install_heat_wrapper(tform=True); provisional gate base 2026-10-10).
E29 adds ONE object: the acoustic part of the preconditioner (e29_ops / e29_step.AcPrec), installed as the outermost
wrapper of the heat preconditioner class F.R.MHeat:
    M^-1 r = k GMRES iterations on A_lin from zero, right-preconditioned by mu(B_P)^-1 [M_heat^-1 r]
    (M_heat = the installed temperature-form 6c instance itself; AcPrec heat='prod' so the T-form is not applied twice;
    mu^-1 by ONE complex solve, pi-elimination + COCG/FFT to tau_ac; A_lin with the face-based frozen L_conv).
Arms: 'base' = the gate scheme (heat-only, T-form); 'ac' = + the acoustic factor (k = 2, tau_ac 1e-6, face L_lin);
      'ack1' = product only (k = 1).
Cases: E29 variants of E26's cases with an ACOUSTIC-CFL ladder on a FIXED window (incident 2026-10-10): every M divides
K, the error is read at the common end time K h_RK3 against the case's own RK3 h_RK3/4 reference (E26 run_ref at the
checkpoints of the variant).  CFL(h_RK3) values: Taylor-Green from the developed small-grid states (vmax ~ 1.28; the
PREP entry measures the 128^3 / 64^3 values and the ladders are re-derived from it before any NEW cell runs).
Entries (pure python listing):  python e29_gpu.py --entries | --next | --remaining | --entry ID
  PREP|<case>              acoustic CFL of h_RK3 and heat |x|max at the stored state (no step), written to PREP json
  REF|<case>               RK3 at h_RK3/4 to the window end (E26 run_ref, checkpoints of the variant)
  E29|<case>|x<M>|<arm>    the ladder cell
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
EXP = os.path.dirname(E29)
O1_CODE = os.path.join(EXP, "E27_order4_recovery", "code")
for _p in (O1_CODE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import o1_gate as G  # noqa: E402  (pure python at import; sets E26 paths to GATE -> re-bound below)

Z, F = G.Z, G.F
RES = os.environ.get("E29_RES") or os.path.join(E29, "results", "GPU")
ENT = os.path.join(RES, "entries")
POOL = "/orcd/pool/005/sanaamz/E29"
for _k, _v in (("RES", RES), ("ENT", ENT), ("STEPS", os.path.join(RES, "steps")), ("SLICES", os.path.join(RES, "slices")),
               ("POOL", POOL), ("REFDIR", os.path.join(POOL, "ref")), ("CKPT", os.path.join(POOL, "ckpt"))):
    setattr(Z, _k, _v)

# acoustic-CFL ladders on fixed windows (M in units of h_RK3; every M divides K)
VARIANTS = {
    # coordinator 2026-10-10: Taylor-Green 128^3 at 10/20/40/80/120/200 h_RK3 on a fixed window K = 1200 h_RK3
    # (lcm of the ladder): N = 120 / 60 / 30 / 15 / 10 / 6; acoustic CFL ~ 0.17 .. 3.3 (PREP measures it)
    "E29_TGV128": {"base": "TGVL_128", "K": 1200, "ladder": [10, 20, 40, 80, 120, 200], "cfl_h_est": 0.01673},
    # long window for steps beyond 200x (acoustic CFL 3.6 .. 10.7): K = 2400 h_RK3, N = 12 / 8 / 6 / 4
    "E29_TGV128L": {"base": "TGVL_128", "K": 2400, "ladder": [200, 300, 400, 600], "cfl_h_est": 0.01780},
    "E29_TGV64": {"base": "TGVL_64", "K": 2880, "ladder": [30, 60, 90, 120, 180, 240, 360, 480, 720, 960],
                  "cfl_h_est": 0.0334},
}
# E29 cluster base (coordinator 2026-10-10): the gate's recommended set pe_pfloor + temperature-form 6c, read BY SHA
E29_SET = os.environ.get("E29_SET", "pe_pfloor")
SET_SHA = {"pe_pfloor": "79139cbf3d17aca4ea921e8a357cde9a0d40eeadff5529dcf01e35d900f75d44",
           "pe_run": "f43a34854d366ababfadc2f259d1311c31893893480e5969e4ed1dd08b3c2169"}


def set_path():
    p = os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", E29_SET + ".json")
    import hashlib
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert h == SET_SHA[E29_SET], ("weight-set sha mismatch", E29_SET, h)
    return p


ARMS = {"base": None, "ac": {"k": 2, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"},
        "ack1": {"k": 1, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"},
        # one-change arms against 'ac' (2026-10-10, after the 80x profile: the in-situ heat block is ~0.16 s = 2.6 f per
        # apply, 2 per k=2 M^-1, 63 % of M^-1 wall; mu^-1 7 %, A_lin 27 %)
        "ac_tcg1": {"k": 2, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off", "tau_cg": 1e-1},
        "ac_tau1": {"k": 2, "tau_ac": 1e-1, "llin": "face", "heat": "prod", "visc": "off"},
        "ac_k3": {"k": 3, "tau_ac": 1e-6, "llin": "face", "heat": "prod", "visc": "off"}}
LEVER_MS = {"E29_TGV128": [120, 200]}            # where the heat-only solve stalls (52-100 inner per pass)
# visc off: production Ops has no viscous-only residual; mu = 1e-6 on every scope case (viscous share of (J - L)v
# measured 1e-5 on the developed TGV state, results/P3/llin_check.json) - declared
AC_LOG = []
AC_LAST = []     # only the most recent instance is kept alive (one per step); its counters are logged when replaced


def _log_ac(inst):
    c = inst._ac.counters()
    c.pop("S_its_per_solve", None)
    c["L_in_Alin_exact"] = inst._acL.n
    c["walls"] = dict(inst._ac.tim)
    AC_LOG.append(c)


def register_variants():
    for name, v in VARIANTS.items():
        cs = dict(Z.CASES[v["base"]])
        cs.update({"K": v["K"], "ladder": list(v["ladder"]), "lock": [], "cbase": [v["K"] // 24], "ref": "own",
                   "name": cs["name"] + " (E29 acoustic ladder)"})
        cs.pop("diag", None)
        Z.CASES[name] = cs
    Z.bind()


register_variants()


ORDER = ["E29_TGV128", "E29_TGV128L"]          # TGV64 later (coordinator priorities 2026-10-10)
DEFAULT_CASES = ["E29_TGV128"]                   # a chain without E29_CASES runs only these (no overlap between chains)
AC_MIN_CFL = 0.7     # acoustic arms only from acoustic CFL ~0.7 (10x ac measured 32 s/step vs 2.8 s base at CFL 0.18)
SPLIT_MS = {"E29_TGV128": [10, 20, 40]}          # corrected split (E26 run_split) on the same window, acoustic CFL <= 0.9


def entries():
    E = []
    sel = [c for c in os.environ.get("E29_CASES", "").replace(",", ":").split(":") if c]   # one chain per subset
    for name in [c for c in ORDER if (c in sel if sel else c in DEFAULT_CASES)]:
        v = VARIANTS[name]
        E += ["PREP|%s" % name, "COST|%s" % name, "REF|%s" % name, "RK3|%s" % name]
        for M in v["ladder"]:
            arms = ("base", "ac", "ack1") if M * v["cfl_h_est"] >= AC_MIN_CFL else ("base",)
            for arm in arms:
                E.append("E29|%s|x%d|%s" % (name, M, arm))
        E += ["SPLIT|%s|x%d" % (name, M) for M in SPLIT_MS.get(name, [])]
        E += ["E29|%s|x%d|%s" % (name, M, a) for M in LEVER_MS.get(name, []) for a in ("ac_tcg1", "ac_tau1", "ac_k3")]
    return E


def epath(eid):
    return os.path.join(ENT, eid.replace("|", "__") + ".json")


def done(eid):
    return os.path.exists(epath(eid))


def write(eid, row):
    os.makedirs(ENT, exist_ok=True)
    Z.atomic_json(epath(eid), {"entry_id": eid, "row": row, "job_id": os.environ.get("SLURM_JOB_ID"),
                               "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURMD_NODENAME")})


def gate_ok():
    try:
        return "PASS" in open(os.path.join(EXP, "E27_order4_recovery", "GATE_STATUS.md")).read().split("\n")[2] \
            or os.environ.get("E29_PROCEED") == "1"
    except OSError:
        return os.environ.get("E29_PROCEED") == "1"


def install_ac(popts):
    """Outermost wrapper of F.R.MHeat (after install_set + the T-form wrapper): apply = AcPrec.apply.
    The march re-installs the heat class at every cell (X.make_step_classes -> e10_prec.install), so - like
    o1_gate.install_heat_wrapper - the wrapper is applied INSIDE e10_prec.install (and once now, for run_cost).
    Incident 2026-10-10: the first version only set F.R.MHeat once and was overwritten (ac == base, 0 instances)."""
    import e10_prec
    inner = e10_prec.install

    def inst(prec):
        out = inner(prec)
        _wrap_ac(popts)
        return out
    e10_prec.install = inst
    _wrap_ac(popts)


def _wrap_ac(popts):
    import e29_step as ST
    from e28_weights import WeightSet
    Base = F.R.MHeat
    if getattr(Base, "_e29_ac", False):
        return
    ws = WeightSet.from_json(set_path())

    class _St:                                            # the attributes AcPrec reads from a step
        pass

    class MHeatAC(Base):
        def __init__(self, ops, un, dt, tau):
            Base.__init__(self, ops, un, dt, tau)
            st = _St()
            st.ws, st.dt, st.un, st.ops = ws, float(dt), un, ops
            st.cx = _St()
            st.cx.gas = (ops.sc.g, ops.sc.R)
            st.L = F.R.Lop(ops, un, "exact")              # separate counter: A_lin's x applications
            st.norm = Z.S6.Norm(un)
            st.c = {"tau_cg": tau}
            heat_inst = self

            class _H:                                     # the installed (T-form) 6c instance as AcPrec's heat block
                log = property(lambda s_: heat_inst.log)

                def apply(s_, v):
                    return Base.apply(heat_inst, v)
            self._ac = ST.AcPrec(st, _H(), "AC", **popts)
            self._acL = st.L
            if AC_LAST:
                _log_ac(AC_LAST.pop())
            AC_LAST.append(self)

        def apply(self, v, tau=None):
            return self._ac.apply(v)

    MHeatAC.arm = getattr(Base, "arm", None)
    MHeatAC._e29_ac = True
    F.R.MHeat = MHeatAC


def run_prep(cx, case):
    import jax.numpy as jnp
    u = cx.S.u
    g, R = cx.gas
    rho = u[0]
    vel = u[1:4] / rho
    p = (g - 1) * (u[4] - 0.5 * jnp.sum(u[1:4] * vel, axis=0))
    vmax = float(jnp.max(jnp.sqrt(g * p / rho) + jnp.sqrt(jnp.sum(vel ** 2, axis=0))))
    N = u.shape[1]
    return {"vmax": vmax, "cfl_of_h": vmax * cx.S.h_rk3 * N, "h_rk3": cx.S.h_rk3, "N": N,
            "cfl_h_est_used": VARIANTS[case]["cfl_h_est"]}


def _med(fn, reps):
    import time
    import jax
    jax.block_until_ready(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def run_cost(cx, case, M=40, reps=10):
    """Coordinator priority (1): GPU wall of one f, one exact L (heat JVP), one L_lin (face-based frozen L_conv), one
    A_lin product, one mu^-1 (ONE COCG/FFT shifted solve to tau_ac 1e-6), one heat-block apply (temperature-form 6c,
    CG 1e-3), one full acoustic-factor M^-1 (k = 2), all at u_n = the stored state, dt = M h_RK3; median of reps."""
    import jax.numpy as jnp
    import numpy as np
    set_path()
    G.O.install_set(E29_SET)
    G.install_heat_wrapper(tform=True, check=False)
    install_ac(ARMS["ac"])
    ops, un = cx.ops, cx.S.u
    dt = M * cx.S.h_rk3
    ops.un = un
    mh = F.R.MHeat(ops, un, dt, 1e-3)
    ac = mh._ac
    v = jnp.asarray(np.random.default_rng(5).standard_normal(un.shape)) * jnp.max(jnp.abs(un.reshape(5, -1)),
                                                                                       axis=1).reshape(5, 1, 1, 1)
    L = F.R.Lop(ops, un, "exact")
    t = {"f": _med(lambda: ops._f(un), reps), "L_exact": _med(lambda: L(v), reps),
         "L_lin_conv_face": _med(lambda: ac.conv.apply_real(v), reps),
         "A_lin": _med(lambda: ac.alin(v), max(3, reps // 2)),
         "mu_inv_one_solve": _med(lambda: ac.mu(v), max(3, reps // 2)),
         "heat_block_Tform": _med(lambda: ac.heat(v), max(3, reps // 2)),
         "Minv_ac_k2": _med(lambda: ac.apply(v), 3)}
    out = {"seconds": t, "over_f": {k: x / t["f"] for k, x in t.items()}, "M": M, "dt": dt,
           "S_its_last_solves": [int(x[0]) for x in ac.mu.its[-3:]], "heat_cg_its_last": mh.log[-1] if mh.log else None,
           "N": int(un.shape[1]), "XLA_FLAGS": os.environ.get("XLA_FLAGS")}
    return out


def run_cell(cx, case, M, arm):
    set_path()
    G.O.install_set(E29_SET)
    G.install_heat_wrapper(tform=True, check=False)
    if ARMS[arm] is not None:
        install_ac(ARMS[arm])
    del AC_LOG[:]
    del AC_LAST[:]
    row = Z.run_new(cx, case, M, "gt" if "TGV" in case else "g", "E29|%s|x%d|%s" % (case, M, arm))
    if row is None:
        return None
    row["e29_arm"], row["e29_popts"], row["e29_set"] = arm, ARMS[arm], E29_SET
    if AC_LAST:
        _log_ac(AC_LAST.pop())
    row["ac_counts_per_step"] = list(AC_LOG)
    if ARMS[arm] is not None and not AC_LOG:          # machine check: an acoustic arm must have used the factor
        row["status"] = "error:acoustic_factor_not_applied"
    row["M"], row["dt"] = M, M * cx.S.h_rk3
    return row


def run_entry(eid):
    if done(eid):
        return
    assert gate_ok(), "E29 cluster runs need E27 GATE_STATUS PASS (or E29_PROCEED=1 from the main thread)"
    p = eid.split("|")
    kind, case = p[0], p[1]
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + G.DETFLAG).strip()
    cs = Z.CASES[case]
    Z._imports(bool(cs.get("hot")))
    G.GB.install(F, cs["fam"], band=True)
    cx = Z.make_ctx(case)
    G.O._capture()
    import traceback
    try:
        if kind == "PREP":
            row = run_prep(cx, case)
        elif kind == "COST":
            row = run_cost(cx, case)
        elif kind == "REF":
            row = Z.guarded(Z.run_ref, cx, case)
        elif kind == "RK3":
            row = Z.guarded(Z.run_rk3, cx, case)
        elif kind == "SPLIT":
            row = Z.guarded(Z.run_split, cx, case, int(p[2][1:]))
        elif kind == "E29":
            row = Z.guarded(run_cell, cx, case, int(p[2][1:]), p[3])
        else:
            raise ValueError(eid)
    except Exception as ex:               # a code error is RECORDED (status error:...), so the chain moves on visibly
        row = {"status": "error:%s" % type(ex).__name__, "error": str(ex)[:1500], "traceback": traceback.format_exc()[-4000:]}
    if row is not None:
        write(eid, row)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        # stop the chain ('') as soon as any recorded entry is a code error (O1 rule: a driver bug cannot burn the ladder)
        bad = False
        for e in entries():
            if done(e):
                try:
                    bad = bad or str(json.load(open(epath(e)))["row"].get("status", "")).startswith("error")
                except Exception:
                    bad = True
        print("" if bad else next((e for e in entries() if not done(e)), "").replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not done(e)))
    elif "--entry" in a:
        run_entry(a[a.index("--entry") + 1].replace("__", "|"))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
