"""L1 machine checks of the continuous limiter (spec section 4 'identity far from threshold'; task: checks before replays).
  python l1_checks.py pure                    random tests of blend(): positivity, theta == 1 for m >= delta (bitwise
                                              q_h), theta == 0 for m <= 0 (bitwise first order), S end conditions
  python l1_checks.py state <replay> [arm]    on the replay's u_n and on the saved iterates of rep_<replay>_<arm>
                                              (default base): per face side, for every (S, delta) arm:
                                              (i) m >= delta -> face state == the hard limiter's face state (bitwise);
                                              (ii) m < 0 -> face state == the hard limiter's (first order on rho, p);
                                              (iii) theta == 0 set == the hard limiter's limited set;
                                              (iv) f_cont == f_hard (max abs diff) on every cell farther than one cell
                                              from a face with theta < 1, and the diff inside that band.
"""
import json
import os
import sys

import numpy as np

import l1_common as C

ARMS_C = [("C2", 0.05), ("C2", 0.1), ("C2", 0.2), ("C1", 0.1)]


def pure():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    rs = np.random.RandomState(20261012)
    n = 400000
    ir, ip = 0, 4
    lim = jnp.array([ir, ip])
    eps_r, eps_p, pb = 1e-12, 1e-10, 0.0
    out = {"n_samples_per_arm": n, "arms": {}}
    ok_all = True
    for S, d in ARMS_C:
        p1 = np.abs(rs.lognormal(0.0, 1.0, size=(5, n)))                       # positive first-order states
        p1[1:4] = rs.randn(3, n)
        ph = p1 * (1.0 + rs.uniform(-1.5, 0.6, size=(5, n)))                    # high-order: some negative rho / p
        ph[1:4] = rs.randn(3, n)
        # force a population right at and near the threshold
        k = n // 10
        ph[0, :k] = p1[0, :k] * rs.uniform(-1e-3, 2 * d, size=k)
        ph[4, k:2 * k] = p1[4, k:2 * k] * rs.uniform(-1e-3, 2 * d, size=k)
        ph[0, 2 * k] = eps_r
        ph[4, 2 * k + 1] = eps_p
        PH, P1 = jnp.asarray(ph), jnp.asarray(p1)
        new, th, m = C.blend(jnp, PH, P1, lim, ir, ip, eps_r, eps_p, pb, S, d)
        new, th, m = np.asarray(new), np.asarray(th), np.asarray(m)
        pos = th > 0
        hard_mask = (ph[ir] < eps_r) | (ph[ip] + pb < eps_p)
        r = {"positivity_rho_all": bool((new[ir] > 0).all()), "positivity_p_all": bool((new[ip] > 0).all()),
             "positivity_rho_where_theta_gt0": bool((new[ir][pos] > eps_r * 0.999).all()),
             "theta1_bitwise_qh_where_m_ge_delta": bool((new[:, m >= d] == ph[:, m >= d]).all()),
             "theta1_exact": bool((th[m >= d] == 1.0).all()),
             "theta0_exact_where_m_le_0": bool((th[m <= 0] == 0.0).all()),
             "first_order_bitwise_where_m_le_0": bool((new[[ir, ip]][:, m <= 0] == p1[[ir, ip]][:, m <= 0]).all()),
             "velocity_untouched": bool((new[1:4] == ph[1:4]).all()),
             "theta0_set_equals_hard_mask_except_ties": int(np.sum((th == 0) != hard_mask)),
             "n_m_le_0": int(np.sum(m <= 0)), "n_blend": int(np.sum((m > 0) & (m < d))),
             "theta_monotone_in_m": bool(np.all(np.diff(th[np.argsort(m)]) >= 0))}
        xs = np.array([0.0, 1.0])
        h = 1e-6
        Sf = lambda x: np.asarray(C.smoothstep(jnp.asarray(x), S))
        r["S_end_values"] = [float(v) for v in Sf(xs)]
        r["S_prime_ends"] = [float((Sf(h) - Sf(0)) / h), float((Sf(1.0) - Sf(1 - h)) / h)]
        r["S_second_ends"] = [float((Sf(2 * h) - 2 * Sf(h) + Sf(0)) / h ** 2),
                              float((Sf(1.0) - 2 * Sf(1 - h) + Sf(1 - 2 * h)) / h ** 2)]
        ok = (r["positivity_rho_all"] and r["positivity_p_all"] and r["theta1_bitwise_qh_where_m_ge_delta"]
              and r["theta0_exact_where_m_le_0"] and r["first_order_bitwise_where_m_le_0"] and r["velocity_untouched"]
              and r["theta0_set_equals_hard_mask_except_ties"] <= 2 and r["S_end_values"] == [0.0, 1.0])
        r["PASS"] = bool(ok)
        ok_all &= ok
        out["arms"]["%s_d%g" % (S, d)] = r
    out["PASS"] = bool(ok_all)
    C.atomic_json(os.path.join(C.RESULTS, "checks", "pure.json"), out)
    print(json.dumps(out, indent=1))


def state(rp, arm="base"):
    import l1_rep as RP
    import jax
    import jax.numpy as jnp
    r = RP.REPLAYS[rp]
    tag = "checks_%s" % rp
    Z, F, S2, OG, O, GB, cx, info = RP.setup(rp, "base", tag)
    hist, mem, meta = RP.load_hist(rp)
    states = [("u_n", hist["un"])]
    p = os.path.join(C.DATA, "scratch", "iters_%s_%s.npz" % (rp, arm))
    if os.path.exists(p):
        z = np.load(p)
        for k in sorted([k for k in z.files if k.startswith("it")], key=lambda s: int(s[2:])):
            states.append((k, jnp.asarray(z[k])))
    fc = Z.L.make_counted(cx.ops.RC)
    f_hard = RP.make_mode_f(cx, Z, "hard")
    res = {"replay": rp, "states": {}}
    ok_all = True
    for S, d in ARMS_C:
        def chk(u, S=S, d=d):
            C.CAP.clear()
            C.MODE.update(kind="cont", S=S, delta=d, check=True)
            try:
                out, _ = fc(u)
                caps = {k: dict(v) for k, v in C.CAP.items()}
            finally:
                C.MODE.update(kind="hard", check=False)
            red = {}
            band = None
            for (ax, j), c in caps.items():
                ir, ip = c["ids"]
                m, th, ph, p1, new, hard = c["m"], c["theta"], c["ph"], c["p1"], c["new"], c["hard"]
                far = m >= d
                neg = m < 0.0
                hmask = jnp.any(hard[jnp.array([ir, ip])] != ph[jnp.array([ir, ip])], axis=0)
                red["%d_%d" % (ax, j)] = jnp.stack([
                    jnp.sum(jnp.where(far[None], new != hard, False)).astype(jnp.float64),     # (i) mismatches
                    jnp.sum(jnp.where(neg[None], new != hard, False)).astype(jnp.float64),     # (ii) mismatches
                    jnp.sum(th <= 0.0).astype(jnp.float64), jnp.sum(hmask).astype(jnp.float64),
                    jnp.sum((th <= 0.0) != hmask).astype(jnp.float64),                         # (iii)
                    jnp.sum(th < 1.0).astype(jnp.float64), jnp.sum(1.0 - th)])
                # cells within one cell of a face with theta < 1 (face index i -> cells i-1, i, i+1 along ax)
                fm = (th < 1.0)
                shp = fm.shape
                N = out.shape[1 + ax]
                fm = fm[tuple(slice(0, N) if a == ax else slice(None) for a in range(3))] if shp[ax] > N else fm
                cm = fm | jnp.roll(fm, 1, axis=ax) | jnp.roll(fm, -1, axis=ax)
                pad = [(0, out.shape[1 + a] - cm.shape[a]) for a in range(3)]
                cm = jnp.pad(cm, pad) if any(p_[1] for p_ in pad) else cm
                band = cm if band is None else (band | cm)
            return out, red, band
        cj = jax.jit(chk)
        for name, u in states:
            out, red, band = cj(u)
            fh = f_hard(u)
            diff = jnp.max(jnp.abs(out - fh), axis=0)
            scale = float(jnp.max(jnp.abs(fh)))
            outside = float(jnp.max(jnp.where(band, 0.0, diff)))
            inside = float(jnp.max(jnp.where(band, diff, 0.0)))
            rr = {k: [float(x) for x in np.asarray(v)] for k, v in red.items()}
            tot = np.sum(np.array(list(rr.values())), axis=0)
            rec = {"per_axis_side": rr, "cols": ["mism_far", "mism_neg", "n_theta0", "n_hard", "theta0_vs_hard_xor",
                                                "n_theta_lt1", "sum_1mtheta"],
                   "mism_far": tot[0], "mism_neg": tot[1], "n_theta0": tot[2], "n_hard": tot[3], "xor": tot[4],
                   "n_theta_lt1": tot[5], "sum_1mtheta": tot[6], "n_cells_band": int(jnp.sum(band)),
                   "f_maxabs_diff_outside_band": outside, "f_maxabs_diff_inside_band": inside, "f_maxabs": scale}
            rec["PASS"] = bool(tot[0] == 0 and tot[1] == 0 and tot[4] == 0 and outside == 0.0)
            ok_all &= rec["PASS"]
            res["states"].setdefault(name, {})["%s_d%g" % (S, d)] = rec
            C.log("check %s %s %s_d%g: %s" % (rp, name, S, d, {k: rec[k] for k in ("mism_far", "mism_neg", "n_theta0",
                                                                                    "n_hard", "xor", "n_theta_lt1",
                                                                                    "f_maxabs_diff_outside_band",
                                                                                    "PASS")}))
    res["PASS"] = bool(ok_all)
    C.atomic_json(os.path.join(C.RESULTS, "checks", "state_%s.json" % rp), res)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "pure":
        pure()
    else:
        state(a[1], a[2] if len(a) > 2 else "base")
