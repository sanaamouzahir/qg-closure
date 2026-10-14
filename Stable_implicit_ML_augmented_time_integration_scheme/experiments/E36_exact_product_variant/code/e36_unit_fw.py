"""E36 batch 1b unit checks (laptop CPU, seconds; no JAX-Fluids state): e31_run.install_fw and the 1b instruments on a
FAKE context whose residual f = a 1D flux difference through a WENO5-Z-formula stencil (the live instance's formula,
stable-tangent-style custom JVP as 'prev') and an HLLC-like flux whose wave speeds pass through riemann_solver.signal_speed
/ s_star (instance attributes, as in JAX-Fluids' HLLC).  Checks:
  1. install_fw leaves f and the exact tangent bitwise unchanged (its own assert + recomputed here);
  2. +fw tangent == jax.jvp of sum_k stop_gradient(omega_k) p_k (independent autodiff of the explicit formula), and
     differs from the exact tangent;
  3. +fwh additionally zeroes the derivative through S_L, S_R, S* (== autodiff with those speeds stop_gradient-ed);
  4. wrappers installed, flags off: f / exact tangent bitwise equal to a context without wrappers;
  5. fw_base_id / fw_gate (pure python).
    python e36_unit_fw.py      (u1venv python; prints a JSON summary; exit 1 on any failure)
"""
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
E31C = os.path.join(os.path.dirname(os.path.dirname(HERE)), "E31_lock_scheme", "code")
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("E31_LANE", "R")
sys.path.insert(0, E31C)
import e31_run as R  # noqa: E402  (pure python at import)
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

DR = (0.1, 0.6, 0.3)
CR = ((1 / 3, -7 / 6, 11 / 6), (-1 / 6, 5 / 6, 1 / 3), (1 / 3, 5 / 6, -1 / 6))
EPS = 1e-30
N = 64


class WENO5Z:                                            # name matters: install_fw asserts the class name
    def __init__(self):
        self._dr, self._cr, self.eps = DR, CR, EPS
        # s_[j][axis]: five shifted slices of a periodic buffer padded by 3 (faces i+1/2, i = 0..N)
        self.s_ = [[tuple(slice(k, k + N + 1) for k in range(5))]]

    def reconstruct_xi(self, buffer, axis, j, dx=None, **kw):
        u = [buffer[s] for s in self.s_[j][axis]]
        om, _ = R.weno_weights(*u, dr=self._dr, eps=self.eps)
        p = [CR[0][0] * u[0] + CR[0][1] * u[1] + CR[0][2] * u[2], CR[1][0] * u[1] + CR[1][1] * u[2] + CR[1][2] * u[3],
             CR[2][0] * u[2] + CR[2][1] * u[3] + CR[2][2] * u[4]]
        return om[0] * p[0] + om[1] * p[1] + om[2] * p[2]


def sig(uL, uR, aL, aR, **k):
    return jnp.minimum(uL - aL, uR - aR), jnp.maximum(uL + aL, uR + aR)


def sstar(u_L, u_R, p_L, p_R, rho_L, rho_R, S_L, S_R):
    uL, uR, pL, pR, rL, rR, SL, SR = u_L, u_R, p_L, p_R, rho_L, rho_R, S_L, S_R
    return (pR - pL + rL * uL * (SL - uL) - rR * uR * (SR - uR)) / (rL * (SL - uL) - rR * (SR - uR))


class HLLC:
    def __init__(self):
        self.signal_speed, self.s_star = sig, sstar

    def flux(self, uL, uR):
        a = 1.0 + 0.1 * jnp.tanh(uL) ** 2
        b = 1.0 + 0.1 * jnp.tanh(uR) ** 2
        SL, SR = self.signal_speed(uL, uR, a, b)
        Ss = self.s_star(uL, uR, uL ** 2, uR ** 2, a, b, SL, SR)
        fL, fR = 0.5 * uL ** 2, 0.5 * uR ** 2
        sL = fL + jnp.minimum(SL, 0.0) * (Ss - uL)
        sR = fR + jnp.maximum(SR, 0.0) * (Ss - uR)
        return 0.5 * (1 + jnp.sign(Ss)) * sL + 0.5 * (1 - jnp.sign(Ss)) * sR


def make_cx():
    rs, rsol = WENO5Z(), HLLC()
    # 'prev' = a stable-tangent-style custom_jvp around the stock method (as e2_weno_tangent does)
    orig = rs.reconstruct_xi

    @jax.custom_jvp
    def rec(b):
        return orig(b, 0, 0)

    @rec.defjvp
    def rec_jvp(pr, tg):
        return jax.jvp(lambda b: orig(b, 0, 0), pr, tg)

    def stable(buffer, axis, j, dx=None, **kw):
        return rec(buffer)
    stable._e2_stable_tangent = True
    rs.reconstruct_xi = stable

    def f(u):
        b = jnp.concatenate([u[-3:], u, u[:3]])
        uLf = rs.reconstruct_xi(b, 0, 0)                       # left states at faces
        uRf = rs.reconstruct_xi(b[::-1], 0, 0)[::-1]           # right states (mirror)
        F = rsol.flux(uLf[:-1], uRf[1:])
        return -(F - jnp.roll(F, 1)) * N
    cfs = types.SimpleNamespace(reconstruction_stencil=rs, riemann_solver=rsol)
    RC = types.SimpleNamespace(f=f, ss=types.SimpleNamespace(convective_flux_solver=cfs))
    x = np.linspace(0, 1, N, endpoint=False)
    u0 = jnp.asarray(np.where(x < 0.5, 1.0, 0.1) + 0.05 * np.sin(2 * np.pi * x))
    ops = types.SimpleNamespace(RC=RC, _f=jax.jit(f), _jC=jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1]))
    return types.SimpleNamespace(ops=ops, S=types.SimpleNamespace(u=u0)), rs, rsol, orig


def main():
    R.Z = types.SimpleNamespace(jax=jax, jnp=jnp, np=np, S6=types.SimpleNamespace(sync=lambda a: a),
                                F=types.SimpleNamespace(finite=lambda a: bool(jnp.all(jnp.isfinite(a)))))
    out, ok = {}, True
    rng = np.random.RandomState(7)
    v = jnp.asarray(rng.randn(N))
    # reference context, no wrappers
    cx0, _, _, _ = make_cx()
    f_ref = np.asarray(cx0.ops._f(cx0.S.u))
    j_ref = np.asarray(cx0.ops._jC(cx0.S.u, v))
    for arm in ("fw", "fwh"):
        cx, rs, rsol, orig = make_cx()
        R.FW.update(on=True, hllc=(arm == "fwh"), active=False, hllc_active=False, jC=None)
        info = R.install_fw(cx)
        u0 = cx.S.u
        f1 = np.asarray(cx.ops._f(u0))
        j1 = np.asarray(cx.ops._jC(u0, v))
        jfw = np.asarray(R.FW["jC"](u0, v))

        # independent autodiff of the frozen formula
        def f_frozen(u, freeze_hllc):
            sg = jax.lax.stop_gradient
            b = jnp.concatenate([u[-3:], u, u[:3]])

            def recf(bb):
                us = [bb[s] for s in rs.s_[0][0]]
                om, _ = R.weno_weights(*us, dr=DR, eps=EPS)
                p = [CR[0][0] * us[0] + CR[0][1] * us[1] + CR[0][2] * us[2],
                     CR[1][0] * us[1] + CR[1][1] * us[2] + CR[1][2] * us[3],
                     CR[2][0] * us[2] + CR[2][1] * us[3] + CR[2][2] * us[4]]
                return sum(sg(om[k]) * p[k] for k in range(3))
            uL, uR = recf(b)[:-1], recf(b[::-1])[::-1][1:]
            a = 1.0 + 0.1 * jnp.tanh(uL) ** 2
            bq = 1.0 + 0.1 * jnp.tanh(uR) ** 2
            SL, SR = sig(uL, uR, a, bq)
            Ss = sstar(uL, uR, uL ** 2, uR ** 2, a, bq, SL, SR)
            if freeze_hllc:
                SL, SR = sg(SL), sg(SR)
                Ss = sg(sstar(uL, uR, uL ** 2, uR ** 2, a, bq, SL, SR))
            fL, fR = 0.5 * uL ** 2, 0.5 * uR ** 2
            sL = fL + jnp.minimum(SL, 0.0) * (Ss - uL)
            sR = fR + jnp.maximum(SR, 0.0) * (Ss - uR)
            F = 0.5 * (1 + jnp.sign(Ss)) * sL + 0.5 * (1 - jnp.sign(Ss)) * sR
            return -(F - jnp.roll(F, 1)) * N
        jind = np.asarray(jax.jvp(lambda u: f_frozen(u, arm == "fwh"), (u0,), (v,))[1])
        r = {"install_info": {k: info[k] for k in ("f_u0_bitwise_unchanged", "exact_tangent_u0_bitwise_unchanged",
                                                    "rel_diff_frozen_vs_exact_tangent_along_f0")},
             "f_bitwise_vs_no_wrapper_ctx": bool(np.array_equal(f1, f_ref)),
             "exact_tangent_bitwise_vs_no_wrapper_ctx": bool(np.array_equal(j1, j_ref)),
             "frozen_vs_independent_autodiff_rel": float(np.linalg.norm(jfw - jind) / np.linalg.norm(jind)),
             "frozen_vs_exact_rel": float(np.linalg.norm(jfw - j_ref) / np.linalg.norm(j_ref))}
        r["pass"] = (r["f_bitwise_vs_no_wrapper_ctx"] and r["exact_tangent_bitwise_vs_no_wrapper_ctx"]
                     and r["frozen_vs_independent_autodiff_rel"] < 1e-12 and r["frozen_vs_exact_rel"] > 1e-6)
        ok &= r["pass"]
        out[arm] = r
        if arm == "fw":
            jfw_fw = jfw
        else:
            out["fwh_differs_from_fw_rel"] = float(np.linalg.norm(jfw - jfw_fw) / np.linalg.norm(jfw_fw))
            ok &= out["fwh_differs_from_fw_rel"] > 1e-8
    R.FW.update(on=False, hllc=False, jC=None)
    # 5. pure python gate
    assert R.fw_base_id("OURS|BLOBcm_64|x2|base+weno5z+e36+fwh") == "OURS|BLOBcm_64|x2|base+weno5z+e36"
    assert R.fw_base_id("OURS|Q1a_128|x400|ext+weno5z+e36+fw") == "OURS|Q1a_128|x400|ext+weno5z+e36"
    out["fw_base_id"] = "ok"
    out["PASS"] = bool(ok)
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(os.path.dirname(HERE), "results", "checks"), exist_ok=True)
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "checks", "unit_fw.json"), "w", newline="\n"),
              indent=1)
    return 0 if ok else 1


if __name__ == "__main__" and os.environ.get("E36_UNIT_HLLC") != "1":
    sys.exit(main())


def hllc_capture_unit():
    """_install_hllc_capture on the fake HLLC: (a) stock s_star, (b) s_star behind a *a/**k freeze wrapper with
    functools.wraps, (c) behind a wrapper WITHOUT wraps (falls back to the last two positionals), (d) an object with
    no s_star (-> 'instrument unavailable', no raise).  Branch codes must agree in (a)-(c)."""
    import functools
    R.Z = types.SimpleNamespace(jax=jax, jnp=jnp, np=np)
    codes = {}
    for case in ("stock", "wraps", "nowraps", "missing"):
        cx, rs, rsol, orig = make_cx()
        s0 = rsol.s_star
        if case == "wraps":
            rsol.s_star = functools.wraps(s0)(lambda *a, **k: s0(*a, **k))
        elif case == "nowraps":
            rsol.s_star = lambda *a, **k: s0(*a, **k)
        elif case == "missing":
            del rsol.s_star
        info = R._install_hllc_capture(cx)
        if case == "missing":
            codes[case] = info.get("hllc_unavailable")
            continue
        R.CAPW.update(on=True, hc=[], hc_err=None)
        try:
            cx.ops.RC.f(cx.S.u)
        finally:
            R.CAPW["on"] = False
        codes[case] = [np.asarray(c).tolist() for c in R.CAPW["hc"]]
    ok = (codes["stock"] == codes["wraps"] == codes["nowraps"] and len(codes["stock"]) == 1
          and str(codes["missing"]).startswith("instrument unavailable"))
    return {"pass": bool(ok), "missing": codes["missing"], "n_faces": len(codes["stock"][0]) if codes["stock"] else 0,
            "hist": [codes["stock"][0].count(c) for c in range(5)] if codes["stock"] else None}


if __name__ == "__main__" and os.environ.get("E36_UNIT_HLLC") == "1":
    print(json.dumps(hllc_capture_unit()))
