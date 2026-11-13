"""diag_nonfinite.py -- DIAGNOSTIC ONLY (12 Nov 2026, TGC_N128_dtx1 LinAlgError): truth_run.py run, unchanged, with
finiteness probes monkeypatched onto the ARK3 / GMRES path IN THIS PROCESS (no file is edited; arithmetic identical:
the instrumented GMRES is a line-for-line copy of jaxfluids_heat._gmres_right with checks added, nothing reordered).
Probes, each step / stage / Arnoldi iteration:
  state u_n (step entry), f(u) output, stage right side (solve input), GMRES rhs b, preconditioner output z, operator
  output A z, Hessenberg column (h_ik, h_{k+1,k}), Arnoldi vector V_{k+1}, lstsq inputs, solve output, step output.
The first non-finite site is printed as one 'FIRST_NONFINITE {json}' line with the step, stage, GMRES restart/iteration,
h_{k+1,k}, the residual history of that solve and the last solves' summaries; then the process exits 7.
Use on a COPY of a run directory (it resumes from that copy's checkpoint and writes there).
    <py> -B diag_nonfinite.py run --case TGC --N 128 --out COPY --dt-factor 1.0 --frac 1.0 --integrator ark3 --max-steps K
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sfc  # noqa: F401,E402  FIRST, as truth_run.main (XLA flags, S5_SOLVE_TOL; asserts jax not yet imported)
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from integrators.rhs import jaxfluids_heat as JH  # noqa: E402
from integrators.baseline import ark3 as A3  # noqa: E402

CTX = dict(step_call=0, t=None, stage=0, solve=0, k0=None)
LAST = []           # summaries of the last solves
CUR = {}            # the current solve's trace


def _fin(x):
    x = jnp.asarray(x)
    if jnp.iscomplexobj(x):
        return bool(jnp.all(jnp.isfinite(jnp.real(x))) & jnp.all(jnp.isfinite(jnp.imag(x))))
    return bool(jnp.all(jnp.isfinite(x)))


def _stats(x):
    x = jnp.abs(jnp.asarray(x))
    f = jnp.isfinite(x)
    return dict(n_nonfinite=int(x.size - jnp.sum(f)), max_finite=float(jnp.max(jnp.where(f, x, 0.0))))


def fail(site, **kw):
    rec = dict(site=site, ctx=dict(CTX), solve_trace=CUR, last_solves=LAST[-4:], **kw)
    print("FIRST_NONFINITE " + json.dumps(rec, default=lambda o: repr(o)), flush=True)
    sys.stdout.flush()
    os._exit(7)


def gmres_right_probed(jnp_, A, M, b, tol, maxit):
    """jaxfluids_heat._gmres_right verbatim + probes"""
    CTX["solve"] += 1
    CUR.clear()
    CUR.update(solve=CTX["solve"], step_call=CTX["step_call"], stage=CTX["stage"], restarts=[], iters=[])
    if not _fin(b):
        fail("gmres_rhs_b", b=_stats(b))
    bn = float(jnp_.sqrt(jnp_.real(jnp_.vdot(b, b))))
    CUR["bn"] = bn
    if bn == 0.0:
        return jnp_.zeros_like(b), 0, 0.0, 0
    x = jnp_.zeros_like(b)
    its, nA = 0, 0
    rel = 1.0
    while its < maxit:
        r = b - A(x) if its else b
        nA += 1 if its else 0
        rn = float(jnp_.sqrt(jnp_.real(jnp_.vdot(r, r))))
        rel = rn / bn
        CUR["restarts"].append(dict(its=its, rn=rn, rel=rel))
        if not np.isfinite(rn):
            fail("gmres_restart_residual", rn=rn, r=_stats(r), x=_stats(x))
        if rel <= tol:
            break
        V, Z = [r / rn], []
        m = maxit - its
        H = np.zeros((m + 1, m), dtype=complex)
        g = np.zeros(m + 1, dtype=complex)
        g[0] = rn
        y = None
        for k in range(m):
            z = M(V[k])
            if not _fin(z):
                fail("precond_out_z", k=k, its=its, z=_stats(z), Vk=_stats(V[k]))
            Z.append(z)
            wv = A(z)
            if not _fin(wv):
                fail("operator_out_Az", k=k, its=its, Az=_stats(wv), z=_stats(z))
            nA += 1
            for _ in range(2):
                for i in range(k + 1):
                    hik = complex(jnp_.vdot(V[i], wv))
                    H[i, k] += hik
                    wv = wv - hik * V[i]
            H[k + 1, k] = float(jnp_.sqrt(jnp_.real(jnp_.vdot(wv, wv))))
            its += 1
            hk1 = float(np.real(H[k + 1, k]))
            Hs, gs = H[:k + 2, :k + 1], g[:k + 2]
            if not (np.all(np.isfinite(Hs)) and np.all(np.isfinite(gs))):
                bad = np.argwhere(~np.isfinite(Hs)).tolist()
                fail("lstsq_input_H", k=k, its=its, h_k1k=hk1, bad_entries=bad[:10], H_col=[repr(v) for v in H[:k + 2, k]],
                     H_diag_prev=[repr(H[j + 1, j]) for j in range(k)])
            y = np.linalg.lstsq(Hs, gs, rcond=None)[0]
            est = float(np.linalg.norm(gs - Hs @ y)) / bn
            CUR["iters"].append(dict(its=its, k=k, h_k1k=hk1, est=est))
            if est <= 0.5 * tol or H[k + 1, k] == 0.0:
                break
            V.append(wv / H[k + 1, k])
            if not _fin(V[-1]):
                fail("arnoldi_vector_division", k=k, its=its, h_k1k=hk1, est=est, wv=_stats(wv))
        dx = Z[0] * complex(y[0])
        for yi, zi in zip(y[1:], Z[1:]):
            dx = dx + complex(yi) * zi
        x = x + (dx if jnp_.iscomplexobj(b) else jnp_.real(dx))
    r = b - A(x)
    nA += 1
    rel = float(jnp_.sqrt(jnp_.real(jnp_.vdot(r, r)))) / bn
    if not _fin(x):
        fail("gmres_solution_x", x=_stats(x), rel=rel)
    LAST.append(dict(solve=CUR["solve"], step_call=CUR["step_call"], stage=CUR["stage"], its=its, rel=rel, bn=bn,
                     min_h=min([d["h_k1k"] for d in CUR["iters"]] or [None]), last_est=(CUR["iters"][-1]["est"]
                                                                                     if CUR["iters"] else None)))
    del LAST[:-8]
    return x, its, rel, nA


JH._gmres_right = gmres_right_probed

_orig_f, _orig_solve, _orig_step = A3.ARK3._f, A3.ARK3._solve, A3.ARK3.step


def _f(self, u, t):
    r = _orig_f(self, u, t)
    if not _fin(r):
        fail("f_eval_out", u_in_finite=_fin(u), fu=_stats(r), u=_stats(u), t=t)
    return r


def _solve(self, L, v, h):
    CTX["stage"] += 1
    if not _fin(v):
        fail("stage_rhs_in", v=_stats(v))
    w = _orig_solve(self, L, v, h)
    if not _fin(w):
        fail("stage_solution_out", w=_stats(w))
    return w


def _step(self, un, t, h):
    CTX["step_call"] += 1
    CTX["t"], CTX["stage"] = float(t), 0
    if not _fin(un):
        fail("state_in", u=_stats(un))
    u1 = _orig_step(self, un, t, h)
    if not _fin(u1):
        fail("state_out", u=_stats(u1))
    if CTX["step_call"] % 10 == 0:
        print("[diag %s] step_call %d t %.5f ok; last solve %s" % (time.strftime("%H:%M:%S"), CTX["step_call"], float(t),
                                                                  json.dumps(LAST[-1] if LAST else None)), flush=True)
    return u1


A3.ARK3._f, A3.ARK3._solve, A3.ARK3.step = _f, _solve, _step

if __name__ == "__main__":
    import truth_run
    print("[diag] probes installed: JH._gmres_right=%s ARK3 _f/_solve/step wrapped; S5_SOLVE_TOL=%s" % (
        JH._gmres_right.__name__, JH.SOLVE_TOL), flush=True)
    rc = truth_run.main(sys.argv[1:])
    print("[diag] truth_run rc %s; no non-finite value seen in %d step calls, %d solves" % (rc, CTX["step_call"],
                                                                                          CTX["solve"]), flush=True)
    sys.exit(rc)
