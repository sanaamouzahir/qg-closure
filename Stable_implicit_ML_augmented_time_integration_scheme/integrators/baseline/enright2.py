"""integrators.baseline.enright2 -- Enright's k = 2 second-derivative multistep formula (the L = 0 limit of our scheme,
RHEM2 deploy spec rev 21:10 section 2), dense Newton with the assembled Jacobian; a small-system (1-D laptop) check:

    u_{n+1} - h 29/48 f_{n+1} + h^2/8 f'_{n+1} = u_n + h (5/12 f_n - 1/48 f_{n-1}),   f' = J f + f_t
    Newton matrix I - h 29/48 J + h^2/8 (J J + H[.] f)  (f_t,u = 0), stop |d| <= 1e-15 (1 + |y|), at most 30 its

Source (arithmetic copied): experiments/X4_hem_novelty/scheme/code/x4_rbench1d.py enright2_independent.
Problem interface: f(u, t), Jmat(u) (sparse with .toarray(), or dense), hvp(u, v, w, t), ft(u, t), M (size).
"""
import numpy as np


def _dense(A):
    return A.toarray() if hasattr(A, "toarray") else np.asarray(A)


def march(prob, u0, u1, h, N, t0=0.0):
    """From the history (u0 at t0, u1 at t0 + h) take N - 1 steps; returns u at t0 + N h."""
    um, u = u0, u1
    t = t0 + h
    M = prob.M
    for _ in range(N - 1):
        rhs = u + h * (5.0 / 12.0 * prob.f(u, t) - 1.0 / 48.0 * prob.f(um, t - h))
        t1 = t + h
        y = u.copy()
        for it in range(30):
            fy = prob.f(y, t1)
            Jm = _dense(prob.Jmat(y))
            fp = Jm @ fy + prob.ft(y, t1)
            G = y - h * 29.0 / 48.0 * fy + h * h / 8.0 * fp - rhs
            Hm = np.column_stack([prob.hvp(y, np.eye(M)[j], fy) for j in range(M)])
            A = np.eye(M) - h * 29.0 / 48.0 * Jm + h * h / 8.0 * (Jm @ Jm + Hm)
            d = np.linalg.solve(A, -G)
            y = y + d
            if np.linalg.norm(d) <= 1e-15 * (1 + np.linalg.norm(y)):
                break
        um, u, t = u, y, t1
    return u
