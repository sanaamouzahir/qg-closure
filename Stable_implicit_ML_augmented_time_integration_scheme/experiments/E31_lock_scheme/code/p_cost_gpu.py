"""E31 lane P item 3 (spec 6.3), GPU: wall per M^-1 application and iterations per factor solve of the 6c heat block in
temperature form, pe_pfloor with its complex factor solves done (a) in complex arithmetic (production COCG,
e6_core.Kernels.cg via o1_gpu.make_mheat_r2), (b) in real arithmetic by the symmetric-indefinite form with MINRES,
(c) by the nonsymmetric form with GMRES(50) (p_realforms.py; same tau_CG = 1e-3, same Jacobi information, same single
exact-L Richardson correction, same partial-fraction combination), and pe_run's five real factor solves.

ONE change per form: only the inner Krylov solve of a COMPLEX factor is swapped (MHeatR2._solve); the real factor, the
Richardson correction (exact L on Re and Im = two real JVPs, unchanged), the partial-fraction recombination 2 Re[A y] and
the temperature-form wrapper (byte-for-byte logic of o1_gate.install_heat_wrapper(tform=True).apply_T, copied here so
that several sets can live in one process) are the production code.
State: the case's stored developed state u0 at t0 (E26 CASES via e26_gpu.make_ctx: the same states every ladder of
these cases starts from); dt = M h_RK3.  Vectors: v_N = f(u0) - L u0 (as o1_gpu SMOKE|PREC) and v_W = white noise
scaled per field by max|u0| (as o1_gate PRECCHK).  Timing: deterministic XLA flag set before jax import, float64, one
warm-up apply per (instance, vector) excluded (compilation), then REPS timed applies, each device-synced
(block_until_ready); median, min, max.  Checks: (i) the Jacobi diagonal rebuilt inside p_realforms equals the production
dS; (ii) per complex pole, the real-form solution vs the production COCG solution at tau 1e-10 (agreement to round-off
level) and at tau 1e-3; (iii) M^-1 v of each real form vs the complex one (relative, energy row).
Entries: H1_128|x450, Q1a_128|x300, TGVL_128|x40, TGVL_128|x120 (one process per case; skip-if-done).
Usage (Slurm GPU job only, NEVER the login node):  python p_cost_gpu.py --remaining | --next | --entry CASE
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
OUT = os.path.join(E31, "results", "P", "cost")
CASES = {"H1_128": [450], "Q1a_128": [300], "TGVL_128": [40, 120]}
ORDER = ["TGVL_128", "Q1a_128", "H1_128"]
REPS = 5
TAU = 1e-3
GM_RESTART = 50
DETFLAG = "--xla_gpu_deterministic_ops=true"


def epath(case):
    return os.path.join(OUT, "COST__%s.json" % case)


def remaining():
    return [c for c in ORDER if not os.path.exists(epath(c))]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg), flush=True)


def run(case):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + DETFLAG).strip()
    sys.path.insert(0, os.path.join(EXP, "E27_order4_recovery", "code"))
    sys.path.insert(0, HERE)
    import o1_gpu as O                                     # pure python at import (e27_gpu -> e26_gpu)
    Z, F, A4 = O.Z, O.F, O.A4
    scratch = os.path.join(OUT, "_z")
    for k in ("RES", "ENT", "STEPS", "SLICES", "CKPT"):
        setattr(Z, k, os.path.join(scratch, k.lower()))
    Z.log = A4.log = O.log = log
    Z._imports(False)
    import jax
    import jax.numpy as jnp
    import numpy as np
    import e10_prec
    import p_realforms as RF
    assert jax.config.read("jax_enable_x64") and jnp.zeros(1).dtype == jnp.float64
    assert DETFLAG in os.environ["XLA_FLAGS"]
    dev = jax.devices()[0]
    assert dev.platform == "gpu", dev
    cx = Z.make_ctx(case)
    e10_prec.install("l6c")
    Base = F.R.MHeat
    sets = {}
    for s in ("pe_pfloor", "pe_run"):
        d = json.load(open(os.path.join(EXP, "E27_order4_recovery", "results", "O1", "sets", s + ".json")))
        sets[s] = [complex(a, b) for a, b in d["poles"]]
    be = RF.jax_backend()
    JIT = {}

    def real_solver(form, c1, dt, tau):
        key = (form, complex(c1), float(dt), float(tau))
        if key not in JIT:
            def fn(Pm, dKd, rhs):
                Kf = lambda y: CUR["er"]._K(Pm, y)
                sv = RF.make_factor_solvers(be, Kf, Pm[1], dKd, dt, complex(c1), tau, 3000, GM_RESTART)
                return sv[form](rhs)
            JIT[key] = jax.jit(fn)
        return JIT[key]
    CUR = {"er": None}

    def make_cls(poles, cform):
        R2 = O.make_mheat_r2(Base, poles)

        class MH(R2):
            form = "pf"
            rich = True

            def __init__(self, ops, un, dt, tau):
                R2.__init__(self, ops, un, dt, tau)
                sc = ops.sc
                self._uvel = un[1:4] / un[0]
                self._cvT = sc.cv * sc.temperature(un)
                self.cform = cform
                CUR["er"] = self.er

            def _solve(self, z, c, dS, rec):
                if (not jnp.iscomplexobj(c)) or self.cform == "cocg":
                    return R2._solve(self, z, c, dS, rec)
                c1 = complex(np.asarray(c)[1])
                rhs = z[4].astype(jnp.complex128)
                y, its, rel = real_solver(self.cform, c1, self.dt, self.tau)(self.er.params, self.er.dK, rhs)
                its = int(its)
                rec.append([its, float(rel)])
                self.n_cplx += 1
                self.cplx_its += its
                return z.astype(jnp.complex128).at[4].set(self.er.D * y)

            def _eT(self, v):                              # o1_gate.install_heat_wrapper(tform=True) logic, verbatim
                return (jnp.sum(self._uvel * v[1:4], axis=0) - 0.5 * jnp.sum(self._uvel ** 2, axis=0) * v[0]
                        + self._cvT * v[0])

            def apply(self, v, tau=None):
                eT = self._eT(v)
                w = jnp.zeros_like(v).at[4].set(v[4] - eT)
                return v.at[4].set(R2.apply(self, w, tau)[4] + eT)
        return MH
    u0 = cx.S.u
    h = cx.S.h_rk3
    L = F.R.Lop(cx.ops, u0, "exact")
    vN = cx.ops._f(u0) - L(u0)
    sc_ = jnp.max(jnp.abs(u0.reshape(5, -1)), axis=1).reshape((5, 1, 1, 1))
    vW = jax.random.normal(jax.random.PRNGKey(31), u0.shape, dtype=u0.dtype) * sc_
    arms = [("pe_pfloor", "cocg"), ("pe_pfloor", "minres"), ("pe_pfloor", "gmres"), ("pe_run", "real")]
    rec = {"case": case, "t0": float(cx.S.t), "h_rk3": h, "device": dev.device_kind, "xla_flags": os.environ["XLA_FLAGS"],
           "job_id": os.environ.get("SLURM_JOB_ID"), "node": os.environ.get("SLURMD_NODENAME"), "reps": REPS,
           "tau_cg": TAU, "gmres_restart": GM_RESTART, "t_f_ms": cx.t_f, "unit": cx.unit, "cells": {}}
    for M in CASES[case]:
        dt = M * h
        cell = {"M": M, "dt": dt, "arms": {}, "checks": {}}
        outs = {}
        for s, cf in arms:
            MHc = make_cls(sets[s], "cocg" if cf == "real" else cf)
            mh = MHc(cx.ops, u0, dt, TAU)
            ar = {}
            for vn, v in (("vN", vN), ("vW", vW)):
                z = mh.apply(v)
                z.block_until_ready()                      # warm-up (compile) excluded
                walls = []
                for _ in range(REPS):
                    nlog = len(mh.log)
                    t0 = time.perf_counter()
                    z = mh.apply(v)
                    z.block_until_ready()
                    walls.append(time.perf_counter() - t0)
                its = [r[0] for r in mh.log[-1]]
                rels = [r[1] for r in mh.log[-1]]
                assert len(mh.log) == nlog + 1
                ar[vn] = {"wall_s": walls, "wall_median_s": float(np.median(walls)), "wall_min_s": float(min(walls)),
                          "wall_max_s": float(max(walls)), "its_per_solve": its, "relres_per_solve": rels,
                          "finite": bool(jnp.all(jnp.isfinite(z)))}
                outs[(s, cf, vn)] = z
                log("%s x%d %s %s %s: wall median %.4f s [%.4f, %.4f] its %s" % (
                    case, M, s, cf, vn, ar[vn]["wall_median_s"], min(walls), max(walls), its))
            ar["solve_order"] = ("real factor(s) first (main, Richardson) per factor, then each complex pair "
                                 "(main, Richardson)")
            ar["n_Lx_total"] = mh.n_Lx
            cell["arms"]["%s|%s" % (s, cf)] = ar
            del mh
        for vn in ("vN", "vW"):
            zc = outs[("pe_pfloor", "cocg", vn)][4]
            for cf in ("minres", "gmres"):
                cell["checks"]["Minv_%s_vs_cocg_rel_%s" % (cf, vn)] = float(
                    jnp.linalg.norm(outs[("pe_pfloor", cf, vn)][4] - zc) / jnp.linalg.norm(zc))
            cell["checks"]["Minv_pe_run_vs_pe_pfloor_rel_%s" % vn] = float(
                jnp.linalg.norm(outs[("pe_run", "real", vn)][4] - zc) / jnp.linalg.norm(zc))
        # per complex pole: real forms vs the production COCG at tight and production tau (factor solve alone)
        mh = make_cls(sets["pe_pfloor"], "cocg")(cx.ops, u0, dt, TAU)
        er = mh.er
        b = vN[4].astype(jnp.complex128)
        pc = []
        for (c, dS, s_, A, cc, dSc, sc2) in mh.fp:
            c1 = complex(np.asarray(c)[1])
            d_rf = er.D + c1 * dt * er.dK
            row = {"pole": [float((1 / s_).real), float((1 / s_).imag)],
                   "jacobi_diag_rebuilt_vs_production_rel": float(jnp.linalg.norm(d_rf - dS) / jnp.linalg.norm(dS))}
            for tau in (1e-10, TAU):
                y0, k0, r0 = mh.kern.cg(er.params, c, mh.dt, b, jnp.zeros_like(b), jnp.asarray(tau),
                                        jnp.asarray(3000), dS, jnp.asarray(True))
                row["cocg_tau%g" % tau] = {"its": int(k0), "relres": float(r0)}
                for cf in ("minres", "gmres"):
                    y1, k1, r1 = real_solver(cf, c1, dt, tau)(er.params, er.dK, b)
                    row["%s_tau%g" % (cf, tau)] = {"its": int(k1), "relres": float(r1),
                                                   "rel_diff_to_cocg": float(jnp.linalg.norm(y1 - y0)
                                                                             / jnp.linalg.norm(y0))}
            pc.append(row)
            log("%s x%d pole %s: %s" % (case, M, row["pole"], {k: v for k, v in row.items() if k != "pole"}))
        cell["checks"]["per_pole"] = pc
        del mh
        rec["cells"][str(M)] = cell
    os.makedirs(OUT, exist_ok=True)
    tmp = epath(case) + ".tmp"
    json.dump(rec, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, epath(case))
    log("recorded %s" % epath(case))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--remaining"]:
        print(len(remaining()))
    elif a[:1] == ["--next"]:
        r = remaining()
        print(r[0] if r else "")
    elif a[:1] == ["--entry"]:
        run(a[1])
    else:
        print(__doc__)
