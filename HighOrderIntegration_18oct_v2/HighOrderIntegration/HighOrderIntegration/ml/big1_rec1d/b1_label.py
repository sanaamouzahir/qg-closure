"""b1_label.py -- the step maps and the u* labels of the 1-D records (section 7 label rule, v2_stageb.ustar's route).

MAPS (production primitives on a PRIVATE scheme, never the live run's ledger):
  full step   G_hat(u) = Phi_{L(u)}(u): ml/nn2/stepmap.StepMap with production's own history values (u_n, u_(n-1), u_(n-2),
              f_n, f_(n-1), f_(n-2), J f + f_t at u_n, the step's weights), L re-formed at the evaluation point (hermLOCKED: L at u_P
              before pass 0, re-formed after every pass).  d_tight(u_k) = G_hat(u_k) - u_k equals production's d_k (checked: c7_rel).
  piece       the one-step member from (t_0, u_0) over the piece's h (rhem2 _one_step_map, the code the solve runs), L frozen at
              the state of the piece's LAST L formation (the map its final passes iterate; earlier passes iterated an older L:
              their d_dep is production's, d_tight is on the label's map).
LABEL u* (one per step / per piece; shared by its records), order and tolerances of v2_stageb.ustar / n2d3_names:
  continuation  n2d3_core.psi_continue on the map (|d| / nu <= 1e-12, cap 120; stall / cap accepted at best <= 1e-11)
  Newton        Newton-Krylov on F(u) = u - G(u) with the FULL Jacobian of G (dL/du included): GMRES (rtol 1e-10) on forward
                differences of G; tol |F| / nu <= 1e-11, maxit 20; if it does not reach 1e-11, again with 4th-order Richardson
                differences (method recorded); then the continuation as the polish: its root when it converges to 1e-12, else the
                Newton root itself
  order         rejected first attempts (L, E) and failed pieces: Newton first; others: continuation first
  start         accepted: the accepted state; rejected: the attempt's iterate of smallest |d_k| (the last useful iterate)
Recorded per label: method, rule, res_over_nu = |G(u*) - u*| / nu, newton_res, jvp, wall.  Never filtered here."""
import math
import time

import numpy as np

NEWTON_TOL, NEWTON_MAXIT, GMRES_RTOL, GMRES_MAXIT = 1e-11, 20, 1e-10, 200
CONT_TOL, CONT_CAP = 1e-12, 120


def _nrm(v):
    return float(np.linalg.norm(v))


# ------------------------------------------------------------------------------------------------ maps
class FullMap:
    def __init__(self, s, cap):
        from HighOrderIntegration.ml.nn2.stepmap import StepMap, WEIGHT_KEYS
        W = {k: cap['W'][k] for k in WEIGHT_KEYS} if cap.get('W') else None
        tm = None if not math.isfinite(cap['tm']) else cap['tm']
        tq = None if not math.isfinite(cap['tq']) else cap['tq']
        self.m = StepMap(s, cap['un'], cap['um'], cap['uq'], cap['t'], cap['h'], tm=tm, tq=tq, fn=cap['fn'], fm=cap['fm'],
                         fq=cap['fq'], Jfn=cap['Jfn'], weights=W, private=True)
        self.p = s.p

    def d(self, u):
        return self.m.d(np.asarray(u, float))

    def G(self, u):
        u = np.asarray(u, float)
        return u + self.d(u)


class PieceMap:
    def __init__(self, s, piece, iL=None):
        from HighOrderIntegration.integrators.sanaa.rhem3 import RHEM3
        from HighOrderIntegration.benchmark import ledger as LG
        self.LG = LG
        self.ps = RHEM3(s.p, backend=type(s.lin))
        self.p = s.p
        with LG.activate(self.ps.c.led):
            self.mp = self.ps._one_step_map(piece['u0'], piece['t0'], piece['h'])
        self.set_L(piece['uL'][-1 if iL is None else iL])

    def set_L(self, uL):
        with self.LG.activate(self.ps.c.led):
            self.mp['S'][0] = self.mp['setup'](self.ps._L(np.asarray(uL, float)))

    def d(self, u):
        with self.LG.activate(self.ps.c.led):
            return -self.mp['G_'](np.asarray(u, float))

    def G(self, u):
        u = np.asarray(u, float)
        return u + self.d(u)


# ------------------------------------------------------------------------------------------------ Newton-Krylov
def _gmres(matvec, b, rtol, maxit):
    """GMRES from x0 = 0 (modified Gram-Schmidt, Givens), deterministic; -> (x, iterations, estimated relative residual)"""
    nb = _nrm(b); n = b.size
    if nb == 0:
        return np.zeros_like(b), 0, 0.0
    m = int(min(maxit, n)); V = np.zeros((m + 1, n)); H = np.zeros((m + 1, m)); cs = np.zeros(m); sn = np.zeros(m)
    g = np.zeros(m + 1); g[0] = nb; V[0] = b / nb; k = 0; est = 1.0
    for k in range(m):
        w = np.asarray(matvec(V[k]), float)
        if not np.all(np.isfinite(w)):
            k -= 1
            break
        for i in range(k + 1):
            H[i, k] = float(np.dot(V[i], w)); w = w - H[i, k] * V[i]
        H[k + 1, k] = _nrm(w)
        if H[k + 1, k] > 0:
            V[k + 1] = w / H[k + 1, k]
        for i in range(k):
            t = cs[i] * H[i, k] + sn[i] * H[i + 1, k]; H[i + 1, k] = -sn[i] * H[i, k] + cs[i] * H[i + 1, k]; H[i, k] = t
        den = math.hypot(H[k, k], H[k + 1, k])
        cs[k], sn[k] = (1.0, 0.0) if den == 0 else (H[k, k] / den, H[k + 1, k] / den)
        H[k, k] = cs[k] * H[k, k] + sn[k] * H[k + 1, k]; H[k + 1, k] = 0.0
        g[k + 1] = -sn[k] * g[k]; g[k] = cs[k] * g[k]; est = abs(g[k + 1]) / nb
        if est <= rtol or H[k, k] == 0:
            break
    kk = k + 1
    if kk <= 0:
        return np.zeros_like(b), 0, 1.0
    Hk = np.triu(H[:kk, :kk])
    y = np.linalg.solve(Hk, g[:kk]) if np.all(np.diag(Hk) != 0) else np.linalg.lstsq(Hk, g[:kk], rcond=None)[0]
    return V[:kk].T @ y, kk, float(est)


def _jv(G, u, Gu, v, order):
    nv = _nrm(v)
    if nv == 0:
        return np.zeros_like(v)
    su = 1.0 + _nrm(u); eps = np.finfo(float).eps
    if order == 1:
        e = math.sqrt(eps) * su / nv
        return (G(u + e * v) - Gu) / e
    e = 3e-4 * su / nv
    D1 = (G(u + e * v) - G(u - e * v)) / (2.0 * e); D2 = (G(u + 2 * e * v) - G(u - 2 * e * v)) / (4.0 * e)
    return (4.0 * D1 - D2) / 3.0


def newton(mp, u0, nu, order=1, tol=NEWTON_TOL, maxit=NEWTON_MAXIT, rtol=GMRES_RTOL):
    """Newton-Krylov on F(u) = u - G(u) (full Jacobian of G by differences), backtracking on |F| -> (u or None, info)"""
    adm = getattr(mp.p, 'admissible', None)
    u = np.array(u0, float)
    try:
        Gu = mp.G(u)
    except Exception as e:                           # noqa: BLE001
        return None, dict(status='raised %s' % type(e).__name__, res=None, its=0)
    F = u - Gu; nF = _nrm(F); its = 0; kry = 0
    for its in range(maxit + 1):
        if not math.isfinite(nF):
            return None, dict(status='nonfinite', res=None, its=its, krylov=kry)
        if nF <= tol * nu:
            return u, dict(status='converged', res=nF / nu, its=its, krylov=kry)
        if its == maxit:
            break
        uu, GG = u, Gu
        dx, kk, _ = _gmres(lambda v: v - _jv(mp.G, uu, GG, v, order), -F, rtol, GMRES_MAXIT)
        kry += kk
        lam, ok = 1.0, False
        for _ in range(12):
            ut = u + lam * dx
            good = bool(np.all(np.isfinite(ut)))
            if good and adm is not None:
                try:
                    good = bool(adm(ut))
                except Exception:                    # noqa: BLE001
                    good = False
            if good:
                try:
                    Gt = mp.G(ut); Ft = ut - Gt; nFt = _nrm(Ft)
                except Exception:                    # noqa: BLE001
                    nFt = float('inf')
                if math.isfinite(nFt) and nFt < nF:
                    u, Gu, F, nF, ok = ut, Gt, Ft, nFt, True
                    break
            lam *= 0.5
        if not ok:
            return None, dict(status='no_descent', res=nF / nu, its=its, krylov=kry)
    return None, dict(status='maxit', res=nF / nu, its=maxit, krylov=kry)


# ------------------------------------------------------------------------------------------------ the label
def label(mp, u_start, nu, rejected, NK):
    """(u* or None, info) by the route of the module docstring; NK = n2d3_core of the S5 tree (psi_continue)"""
    t0 = time.time()

    def cont(u):
        return NK.psi_continue(mp.d, u, nu, _nrm, tol=CONT_TOL, cap=CONT_CAP)

    def newt(u):
        u1, i1 = newton(mp, u, nu, order=1)
        if u1 is not None:
            i1['jvp'] = 'forward'
            return u1, i1
        u4, i4 = newton(mp, u, nu, order=4)
        i4['jvp'] = 'richardson4'
        i4['forward'] = {k: v for k, v in i1.items()}
        return u4, i4

    def safe(fn, u):
        try:
            return fn(u)
        except Exception as ex:                      # noqa: BLE001
            return None, dict(status='raised %s: %s' % (type(ex).__name__, str(ex)[:200]))
    log = {}
    for m in (('newton', 'picard') if rejected else ('picard', 'newton')):
        u, i = safe(cont if m == 'picard' else newt, u_start)
        log[m] = {k: v for k, v in (i or {}).items() if k not in ('series', '_best_u')}
        if u is None:
            continue
        rule, nres, jvp = 'picard_' + str(i.get('status')), None, ''
        if m == 'newton':
            nres, jvp = i.get('res'), i.get('jvp', '')
            up, ip = safe(cont, u)
            log['polish'] = {k: v for k, v in (ip or {}).items() if k not in ('series', '_best_u')}
            if up is not None and str(ip.get('status')) == 'converged':
                u, rule = up, 'newton_1e-11+polish_1e-12'
            else:
                rule = 'newton_1e-11_root'
        try:
            dres = mp.d(u)
            res = _nrm(dres)
        except Exception as ex:                      # noqa: BLE001
            log['final'] = 'raised %s' % type(ex).__name__
            continue
        if not math.isfinite(res):
            continue
        return u, dict(method=m, rule=rule, label_ok=True, res=res, res_over_nu=res / nu, newton_res=nres, jvp=jvp, log=log,
                       wall_s=time.time() - t0)
    return None, dict(method=None, rule=None, label_ok=False, res=None, res_over_nu=None, newton_res=None, jvp='', log=log,
                      wall_s=time.time() - t0)
