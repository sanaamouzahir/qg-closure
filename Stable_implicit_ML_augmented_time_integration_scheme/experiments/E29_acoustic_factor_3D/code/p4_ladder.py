"""E29 laptop ladder (program item 4): small-grid acoustic-CFL ladder on a developed state.

Cell = (case, N, kappa_scale, form, k, tau_ac, acoustic CFL): 1 RK3 start interval (ceil(M) substeps, production
convention) + n scheme steps (laptop default n = 5; spec draft: 20 on the cluster) with e29_step.Step29 (production f /
L / predictor / 6c / GCRO(10) / E1 + guard 1e-3 + floor band; full chord).  Error at the end time vs RK3 at h_RK3/4 on
the same linear-weight f from the same start state (one reference per case, checkpointed at every cell end time,
substeps <= h_RK3/4 that land exactly on each end time), production norm with the reference's field scales.
Costs: raw f per step (counted), L, L_lin, S matvecs, heat CG its, wall s per step (measured).
Usage: python p4_ladder.py CASE N KS "FORMSPEC;FORMSPEC" "cfl,cfl,..." [nsteps] [tag]
  FORMSPEC: H | AC:k=2,tau_ac=1e-6 | ACrev:k=1 | AC:k=2,w_mode=ad | ...
Output: results/P4/<tag>/<CASE>_<N>_ks<KS>.jsonl (one line per cell, resumable) + ref npz in results/P4/ref/."""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E29 = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e29_step as ST  # noqa: E402
import e29_jxf as JX  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def free_ram_gb():
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out) / 1048576.0
    except Exception:
        return None


def wait_ram(min_gb=None, poll=60):
    """Coordinator rule 2026-10-10 (revised): start a cell only with >= 0.8 GB free RAM (1 E29 process; a second
    process needs >= 1.5 GB, env E29_RAM_MIN=1.5 for it); wait otherwise."""
    if min_gb is None:
        min_gb = float(os.environ.get("E29_RAM_MIN", "0.8"))
    waited = 0
    while True:
        f = free_ram_gb()
        if f is None or f >= min_gb:
            return waited
        time.sleep(poll)
        waited += poll


def parse_form(fs):
    parts = fs.split(":")
    popts = {}
    if len(parts) > 1:
        for kv in parts[1].split(","):
            a, b = kv.split("=")
            popts[a] = int(b) if a in ("k", "ac_maxit") else (float(b) if a in ("tau_ac", "tau_cg") else b)
    return parts[0], popts


def reference(S, ops, ends, tag):
    """RK3 at <= h_RK3/4 from S.u, states at the sorted end times (cached)."""
    rdir = os.path.join(E29, "results", "P4", "ref")
    os.makedirs(rdir, exist_ok=True)
    out = {}
    need = []
    for te in sorted(set(ends)):
        fn = os.path.join(rdir, "%s_%.10f.npz" % (tag, te))
        if os.path.exists(fn):
            out[te] = jnp.asarray(np.load(fn)["u"])
        else:
            need.append(te)
    if not need:
        return out
    hb = S.h_rk3 / 4.0
    u = S.u
    t = S.t
    nf = 0
    t0 = time.perf_counter()
    for te in sorted(set(ends)):
        if te in out and te not in need:
            continue
        n = int(math.ceil((te - t) / hb - 1e-9))
        if n > 0:
            u = ST.rk3(ops, u, (te - t) / n, n)
            nf += 3 * n
        t = te
        np.savez(os.path.join(rdir, "%s_%.10f.npz" % (tag, te)), u=np.asarray(u), t=te, nf=nf,
                 wall_s=time.perf_counter() - t0)
        out[te] = u
    return out


def main():
    case, N, ks = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    forms = sys.argv[4].split(";")
    cfls = [float(x) for x in sys.argv[5].split(",")]
    nspec = sys.argv[6] if len(sys.argv) > 6 else "5"
    # FIXED-WINDOW mode (coordinator 2026-10-10, incident: fixed step counts gave errors at different end times):
    #   "W<n>@<cflref>": window T = n * dt(cflref) from t0 for EVERY cell; cell steps N = T/dt (asserted integer) =
    #   1 RK3 start interval + (N - 1) scheme steps; one RK3 h_RK3/4 reference at the common end time.
    win = None
    if nspec.startswith("W"):
        a_, b_ = nspec[1:].split("@")
        win = (int(a_), float(b_))
        nsteps = None
    else:
        nsteps = int(nspec)
    tag = sys.argv[7] if len(sys.argv) > 7 else "ladder"
    S = JX.developed_state(case, N, ks)
    ops = JX.make_ops(S)
    cx = ST.Cx(S, ops)
    ws = ST.WeightSet.from_env()
    cfl_h, vmax = ST.acoustic_cfl(cx.gas, S.u, S.h_rk3)
    key = "TGV" if case == "TGV" else "Q1a"
    odir = os.path.join(E29, "results", "P4", tag)
    os.makedirs(odir, exist_ok=True)
    ofn = os.path.join(odir, "%s_%d_ks%g.jsonl" % (case, N, ks))
    done = set()
    if os.path.exists(ofn):
        for l in open(ofn):
            d = json.loads(l)
            done.add((d["formspec"], d["cfl"]))
    reftag = "%s_%d_ks%g_t%g" % (case, N, ks, S.t)

    def nsteps_of(c):
        if win is None:
            return nsteps
        q = win[0] * win[1] / c
        assert abs(q - round(q)) < 1e-9 and round(q) >= 2, ("window not a multiple of the step", c, q)
        return int(round(q)) - 1
    ends = [S.t + (nsteps_of(c) + 1) * (c / cfl_h) * S.h_rk3 for c in cfls]
    if win is not None:
        assert max(ends) - min(ends) < 1e-12 * max(ends), ends
    refs = reference(S, ops, ends, reftag)
    fails = {fs: 0 for fs in forms}                 # stop a form after 2 consecutive failed CFLs (declared)
    if os.path.exists(ofn):
        for l in open(ofn):
            d = json.loads(l)
            if d["formspec"] in fails:
                fails[d["formspec"]] = 0 if d["steps_ok"] == d["nsteps"] else fails[d["formspec"]] + 1
    for cfl in cfls:
        M = cfl / cfl_h
        nsteps = nsteps_of(cfl)
        te = S.t + (nsteps + 1) * M * S.h_rk3
        for fs in forms:
            if (fs, cfl) in done or fails[fs] >= 2:
                continue
            form, popts = parse_form(fs)
            wram = wait_ram()
            t0 = time.perf_counter()
            cfg = json.loads(os.environ.get("E29_CFG", "{}")) or None      # one-change solver overrides (declared)
            out = ST.march(cx, ws, key, M, nsteps, form, popts, cfg=cfg)
            steps = out["steps"]
            nok = sum(1 for s in steps if s["status"] == "ok")
            err = None
            err_fields = None
            if nok == nsteps:
                uref = refs[min(refs, key=lambda x: abs(x - te))]
                err = S6norm(uref)(out["u_end"] - uref)
                nr = S6norm(uref)
                d_ = (out["u_end"] - uref) * nr.w
                err_fields = [float(jnp.sqrt(jnp.sum(d_[i] ** 2) * 5.0)) for i in range(5)]   # per-field RMS shares
                np.savez(os.path.join(odir, "uend_%s_cfl%g.npz" % (fs.replace(":", "_").replace(",", "_").replace("=", ""), cfl)),
                         u=np.asarray(out["u_end"]), uref=np.asarray(uref), t=te)
            rec = {"case": case, "N": N, "kappa_scale": ks, "t0": S.t, "h_rk3": S.h_rk3, "cfl_of_h": cfl_h,
                   "vmax": vmax, "formspec": fs, "form": form, "popts": popts, "cfl": cfl, "M": M, "dt": M * S.h_rk3,
                   "nsteps": nsteps, "steps_ok": nok, "cfg_override": os.environ.get("E29_CFG"), "window": nspec, "ram_wait_s": wram, "t_end": te, "err_vs_rk3_h4": err, "err_fields": err_fields,
                   "start": out["start"], "weights": ws.name, "wall_cell_s": time.perf_counter() - t0,
                   "steps": [{k: s.get(k) for k in ("j", "status", "stop", "passes", "inner_its", "inner_total", "n_f",
                                                    "n_L", "wall_s", "Minv_s", "A_s", "heat_cg_its", "pred_its",
                                                    "e_est_accept", "prec", "guard", "phases_s", "inner_cap_hit", "true_res", "outer", "heat_x")}
                             for s in steps]}
            with open(ofn, "a", newline="\n") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            st = rec["steps"]
            xm = (st[0].get("heat_x") or {}) if st else {}
            print("x_max(stencil/power) %s / %s" % (xm.get("xmax_stencil"), xm.get("xmax_power")), flush=True)
            print("%s N%d ks%g CFL %5.2f M %7.1f %-26s ok %d/%d f/step %s passes %s inner %s wall/step %s err %s" % (
                case, N, ks, cfl, M, fs, nok, nsteps, [s["n_f"] for s in st], [s["passes"] for s in st],
                [s["inner_total"] for s in st], ["%.0f" % s["wall_s"] for s in st],
                "%.2e" % err if err is not None else None), flush=True)


def S6norm(u):
    return ST.S6.Norm(u)


if __name__ == "__main__":
    main()
