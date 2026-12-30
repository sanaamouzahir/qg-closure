"""test_s8rp.py -- laptop tests of the 1-D members (SPEC_8 section 2 item 2).  One process, one run at a time.

  python -B -s test_s8rp.py OUT weights      exact-arithmetic weight checks (s8_cheap_coef.t2_all: T2 of SPEC.md 2.1-2.3 + SPEC_4 3,
                                             incl. HERM(6,2)); the Part I predictor of rule set RL for r = 3, 4, 6, 7 (exact on
                                             degree <= r; HERM(3,1): the locked numbers); the generic path's floats for HERM(3,1) =
                                             the lock's floats; generated s8rp_core.py up to date; RECORD ONLY: partial fractions of
                                             every E on scalar samples (a property of the existing back-end)
  python -B -s test_s8rp.py OUT identity     HERM(3,1) through the generic path (member HERM31, rules RL) against the locked HERM(3,1)
                                             (s8_herm31new piece exit ON = the package scheme, and hermlocked 'on'); and the switch
                                             OFF (member None) against the same; F1_n1 N 80 (no fallback), F3_sindecay_n0 N 160
                                             (fallbacks), M 256.  Bit-identical = equal final state bytes, Counters, ledger, step log
  python -B -s test_s8rp.py OUT residual     the step-equation residual (as d = 2 T3): 10 accepted full steps per member (R1) at
                                             Courant 0.1 on viscous Burgers F3 M 256; R = E(X) u - [P u_n + h sum EW N + h^2 sum EWd Nd]
                                             with L = L(u_{n+1}), J f exact; |E^-1 R| / (1 + |u|) <= 3e-10
  python -B -s test_s8rp.py OUT start        start levels of the new members vs the reference (non-autonomous heated rod): exact
                                             times t0 + j dt, level 0 = u0, error order >= 4.5 (the machine check of the 29 Dec defect)
  (every member x rule set on the four cases: ../section8_1d_v3_20261229/st3_calibrate.py, the v3 timing basis)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)
import s8_hermrp as RP  # noqa: E402
import s8_cheap_coef as CF  # noqa: E402

M = 256


def wj(p, o):
    with open(p, 'w') as fh: json.dump(o, fh, indent=1, default=str)


# ------------------------------------------------------------------------------------------------ weights
def pred_exact(r):
    q = CF.pred_part1(r); ok = True
    for k in range(r + 1):
        g, dg = CF.mono(k)
        vN = sum(c * g(j) for j, c in q['N']['N'].items()) + q['N']['D'][0] * dg(0)
        vD = sum(c * g(j) for j, c in q['D']['N'].items()) + q['D']['D'][0] * dg(0)
        ok = ok and vN == g(1) and vD == dg(1)
    return dict(r=r, exact_degree_le_r=ok, sum_values_NP=str(sum(q['N']['N'].values())), sum_values_dNP=str(sum(q['D']['N'].values())),
                NP={str(j): str(c) for j, c in sorted(q['N']['N'].items())}, NP_D0=str(q['N']['D'][0]),
                dNP={str(j): str(c) for j, c in sorted(q['D']['N'].items())}, dNP_D0=str(q['D']['D'][0]))


def pf_scalar():
    """RECORD ONLY (a property of the existing 1-D back-end, not of the members): the back-end's E^-1 is the float64 partial
    fraction sum_k A_k (X - rho_k)^-1 of 1/E (solvers._poles_residues: np.roots zeros, A_k = 1/E'(rho_k)), applied to the
    numerator vector (as hermlocked does: Einv.apply(r + Horner(...))).  Scalar samples X = -0.1, -1, -10, -100: relative error
    of [PF of 1/E](x) num(x) and of the num/den partial fractions (B_k = num(rho_k)/E'(rho_k), the form SPEC_3_rev2 2.5 checks),
    against the direct quotient num(x)/E(x)."""
    from HighOrderIntegration.integrators.linear.solvers import _poles_residues
    rows = []
    for name in RP.MEMBERS:
        mb = RP.member_table(name, 'RL')
        nums = dict(P=mb['P'], **{f'EW{j}': c for j, c in mb['EW'].items()}, **{f'EWd{j}': c for j, c in mb['EWd'].items()}, chi=mb['chi'])
        rho, A = _poles_residues(mb['E'])
        per_x = {}
        for x in (-0.1, -1.0, -10.0, -100.0):
            Ex = np.polyval(np.asarray(mb['E'])[::-1], x)
            inv_pf = float(np.real(np.sum(A / (x - rho))))
            e1 = e2 = 0.0
            for k, c in nums.items():
                nx = np.polyval(np.asarray(c)[::-1], x); direct = nx / Ex
                e1 = max(e1, abs(inv_pf * nx - direct) / max(abs(direct), 1e-300))
                if len(c) < len(mb['E']):
                    r2, B = _poles_residues(mb['E'], c); v2 = float(np.real(np.sum(B / (x - r2))))
                    e2 = max(e2, abs(v2 - direct) / max(abs(direct), 1e-300))
            per_x[str(x)] = dict(inv_E_times_num=e1, num_over_E_pf=e2)
        rows.append(dict(member=name, zeros=[str(complex(z)) for z in rho], per_x=per_x,
                         max_inv_E_times_num=max(v['inv_E_times_num'] for v in per_x.values()),
                         max_num_over_E_pf=max(v['num_over_E_pf'] for v in per_x.values())))
    return dict(record_only=True, rows=rows)


def gen_up_to_date():
    import make_s8rp_core as G, tempfile, hashlib
    tmp = os.path.join(tempfile.mkdtemp(prefix='s8rp_'), 's8rp_core.py')
    h = G.build(G.default_src(), tmp)
    cur = open(os.path.join(HERE, 's8rp_core.py'), 'rb').read()
    same = hashlib.sha256(cur).hexdigest() == h
    os.remove(tmp)
    return dict(ok=same, sha256=h)


def t_weights(out):
    t2 = CF.t2_all()
    res = dict(t2_ok=t2['ok'], t2={k: dict(ok=v['ok'], levels_needed=v['levels_needed'],
                                           checks={kk: vv.get('ok') for kk, vv in v['checks'].items()}) for k, v in t2['members'].items()},
               herm31_construction=t2['herm31_construction'], predictor_2_3=dict(ok=t2['predictor']['ok']),
               pred_part1={r: pred_exact(r) for r in (3, 4, 6, 7)}, pred_part1_herm31_lock=CF.check_pred_part1()['herm31'],
               float_identity_herm31=RP.weight_float_check(), partial_fractions=pf_scalar(), generator=gen_up_to_date(),
               levels=RP.levels_table())
    res['ok'] = bool(res['t2_ok'] and res['herm31_construction']['ok'] and res['predictor_2_3']['ok']
                     and all(v['exact_degree_le_r'] for v in res['pred_part1'].values()) and CF.check_pred_part1()['ok']
                     and res['float_identity_herm31']['ok'] and res['generator']['ok'])
    wj(os.path.join(out, 'weights.json'), res)
    print(json.dumps(dict(ok=res['ok'], t2=res['t2_ok'], float_identity=res['float_identity_herm31']['ok'],
                          generator=res['generator']['ok'], levels=res['levels']), default=str))
    return res['ok']


# ------------------------------------------------------------------------------------------------ identity
def _eq(key, T, m=M):
    import s8_identity as I
    I.M = m
    return I.make_eq(key, T)


def _run(builder, eq, N):
    import s8_identity as I
    from HighOrderIntegration.benchmark import protocols as PR
    s, fl = builder(eq)
    log = []; I._wrap(s, log); t0 = time.perf_counter(); fail = ''
    try: u = s.advance(eq.u0(), eq.T / N, eq.T, start=PR.START)
    except Exception as e: u = None; fail = f'{type(e).__name__}: {str(e)[:160]}'
    return dict(s=s, u=u, log=log, wall=time.perf_counter() - t0, fail=fail, flags=fl)


def t_identity(out):
    import s8_identity as I
    import s8_herm31new as S
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__import__('HighOrderIntegration').__file__)), 'ml', 'hermlocked_1d'))
    import hl_driver as D
    rows = []
    for key, T, N in (('F1_n1', 1.5, 80), ('F3_sindecay_n0', 5.0, 160)):
        eq = _eq(key, T)
        ref = _run(lambda e: S.build_scheme(e, piece_tol=False, budget=19, piece_exit=True), eq, N)     # the package's HERM(3,1)
        lk = _run(lambda e: D.build_scheme(e, 'on', piece_tol=False, budget=19), eq, N)                 # hermLOCKED 'on'
        gen = _run(lambda e: RP.build_scheme(e, member='HERM31', rules='RL'), eq, N)                   # generic path
        off = _run(lambda e: RP.build_scheme(e, member=None), eq, N)                                    # switch off
        r = dict(case=key, M=M, T=T, N=N, fallbacks_locked=int(lk['s'].c.nsubfb), piece_exit_rejects=int(ref['s'].n_piece_exit_rejects),
                 fail=[ref['fail'], lk['fail'], gen['fail'], off['fail']])
        same_g, first_g = I.compare(ref, gen); same_gl, first_gl = I.compare(lk, gen)
        same_o, first_o = I.compare(ref, off); same_rl, first_rl = I.compare(lk, ref)
        r.update(generic_vs_herm31new=same_g, generic_vs_herm31new_first_diff=first_g, generic_vs_hermlocked=same_gl,
                 off_vs_herm31new=same_o, herm31new_vs_hermlocked=same_rl, steps=len(ref['log']),
                 final_state_rel_diff=(float(np.linalg.norm(gen['u'] - ref['u']) / np.linalg.norm(ref['u']))
                                       if gen['u'] is not None and ref['u'] is not None else None),
                 walls_s=dict(herm31new=ref['wall'], generic=gen['wall']))
        if not same_g:
            ca, cb = I._cnt(ref['s']), I._cnt(gen['s'])
            r['counter_diffs'] = {k: (ca[k], cb[k]) for k in ca if ca[k] != cb[k]}
            la, lb = ref['s'].c.led.counts, gen['s'].c.led.counts
            r['ledger_diffs'] = {str(k): (la.get(k), lb.get(k)) for k in set(la) | set(lb) if la.get(k) != lb.get(k)}
        rows.append(r); print(json.dumps(r, default=str), flush=True)
    ok = all(r['generic_vs_herm31new'] and r['off_vs_herm31new'] for r in rows)
    wj(os.path.join(out, 'identity.json'), dict(ok=ok, rows=rows))
    return ok


# ------------------------------------------------------------------------------------------------ residual (T3)
def _residual_rows(s, hist, u, h, t):
    """R = E(X) u - [P u_n + h sum_j EW_j N_j + h^2 sum_j EWd_j Nd_j], X = h L(u), L dense, J f exact, f_t exact"""
    from HighOrderIntegration.equations.banded_operator import as_dense
    p = s.p; mb = s.s8m
    L = as_dense(p.L(u)); X = h * L
    def poly(cs, v):
        out = cs[-1] * v
        for c in reversed(cs[:-1]): out = X @ out + c * v
        return out
    def jf(x, tt):
        fx = p.f(x, tt); j = p.jvp(x, fx, tt)
        if not getattr(p, 'autonomous', True): j = j + p.ft(x, tt)
        return fx, j
    lev = {1: (t + h, u)}
    for j in list(mb['EW']) + list(mb['EWd']):
        if j <= 0: lev[j] = hist[-1 + j]
    Nv, Dv = {}, {}
    for j, (tj, x) in lev.items():
        fx, jx = jf(x, tj); Nv[j] = fx - L @ x; Dv[j] = jx - L @ fx
    rhs = poly(mb['P'], hist[-1][1])
    for j, c in mb['EW'].items(): rhs = rhs + h * poly(c, Nv[j])
    for j, c in mb['EWd'].items(): rhs = rhs + h * h * poly(c, Dv[j])
    Eu = poly(mb['E'], u); R = Eu - rhs
    EX = sum(c * np.linalg.matrix_power(X, k) for k, c in enumerate(mb['E']))
    G = np.linalg.solve(EX, R)
    return dict(t=float(t + h), G_over_1pu=float(np.linalg.norm(G) / (1.0 + np.linalg.norm(u))),
                rel_R=float(np.linalg.norm(R) / np.linalg.norm(Eu)))


def t_residual(out, members=RP.MEMBERS, rules='R1', nacc=10, courant=0.1):
    from HighOrderIntegration.benchmark import protocols as PR
    key, Tf = 'F3_sindecay_n0', 5.0
    eq = _eq(key, Tf)
    u0 = eq.u0(); amax = float(np.max(np.abs(u0))); dx = float(eq.dx) if hasattr(eq, 'dx') else float(eq.x[1] - eq.x[0])
    h = courant * dx / amax
    res = []
    for mem in members:
        s, _ = RP.build_scheme(eq, member=mem, rules=rules)
        rows = []; orig = s.step
        def step(t, hh, s=s, orig=orig, rows=rows):
            hist = [(tt, np.array(x, copy=True)) for tt, x in s.hist]; fb0 = s.c.nsubfb
            u = orig(t, hh)
            if u is not None and s.c.nsubfb == fb0 and len(rows) < nacc:
                rows.append(_residual_rows(s, hist, u, hh, t))
            return u
        s.step = step
        lev = s.s8m['levels']; T = (lev - 1 + nacc + 2) * h
        t0 = time.perf_counter(); fail = ''
        try: s.advance(u0, h, T, start=PR.START)
        except Exception as e: fail = f'{type(e).__name__}: {e}'
        mx = max((r['G_over_1pu'] for r in rows), default=None)
        r = dict(member=mem, rules=rules, case=key, M=M, courant=courant, dt=h, dx=dx, max_u0=amax, n_accepted=len(rows),
                 max_G_over_1pu=mx, ok=bool(len(rows) >= nacc and mx is not None and mx <= 3e-10), fail=fail,
                 fallbacks=int(s.c.nsubfb), wall_s=time.perf_counter() - t0, start=(s.s8_start or {}).get('sub_steps'), rows=rows)
        res.append(r); print(json.dumps({k: v for k, v in r.items() if k != 'rows'}, default=str), flush=True)
    ok = all(r['ok'] for r in res)
    wj(os.path.join(out, f'residual_{rules}.json'), dict(ok=ok, rows=res))
    return ok


# ------------------------------------------------------------------------------------------------ start levels (machine check, 29 Dec)
def t_start(out, key='F1_n1', Tf=1.5, Ns=(160, 320)):
    """the start levels of every new member (dt/8 march of the new HERM(3,1)) against the reference, on the NON-autonomous heated
    rod: (a) the kept times are exactly t0 + j dt, j = 0 .. levels - 1; (b) the largest relative error of a kept level falls with
    order >= 4.5 between N and 2N (HERM(3,1) at dt/8 is order 5); (c) the level-0 state is u0 bit for bit.  Added after the 29 Dec
    defect (levels labelled one sub-step early -> O(dt^2) start error, every new member 5e-5 at N 160 on this case)."""
    eq = _eq(key, Tf); rows = []
    def err(u, t):
        r = np.asarray(eq.ref_at(t)); return float(np.linalg.norm(u - r) / np.linalg.norm(r))
    for mem in RP.NEW_MEMBERS:
        e = {}
        for N in Ns:
            dt = Tf / N; s, _ = RP.build_scheme(eq, member=mem, rules='R1')
            kept = s.practical_start(0.0, eq.u0(), dt)
            times_ok = [abs(t - j * dt) <= 1e-12 for j, (t, _u) in enumerate(kept)] and len(kept) == s.s8m['levels']
            e[N] = dict(max_err=max(err(u, t) for t, u in kept[1:]), times_ok=bool(all(times_ok)),
                        u0_exact=kept[0][1].tobytes() == np.asarray(eq.u0()).tobytes(), sub_steps=s.s8_start['sub_steps'])
        order = math.log(e[Ns[0]]['max_err'] / e[Ns[1]]['max_err']) / math.log(Ns[1] / Ns[0])
        r = dict(member=mem, case=key, M=M, per_N=e, order=order,
                 ok=bool(order >= 4.5 and all(v['times_ok'] and v['u0_exact'] for v in e.values())))
        rows.append(r); print(json.dumps(r, default=str), flush=True)
    ok = all(r['ok'] for r in rows)
    wj(os.path.join(out, 'start_levels.json'), dict(ok=ok, rows=rows))
    return ok


def main(argv):
    out = os.path.abspath(argv[1]); os.makedirs(out, exist_ok=True); what = argv[2]
    import s8_verify as V
    V._pkgpaths()
    fn = dict(weights=t_weights, identity=t_identity, residual=t_residual, start=t_start)[what]
    ok = fn(out)
    print(f'{what}: {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
