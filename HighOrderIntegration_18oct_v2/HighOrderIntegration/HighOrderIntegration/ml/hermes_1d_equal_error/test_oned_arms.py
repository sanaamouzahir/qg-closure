"""test_oned_arms.py -- tests of the 1-D arm code on the REAL modules (pinned package + HOI_MODELS holding job 1904010's n2_v3_loop1).
Toy cases of hl_job.TOY_CASES at M 64 (seconds). Run from this folder:  python -B test_oned_arms.py"""
import os, sys, math, copy, json, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as EV            # noqa: E402  (paths, hl_driver, hl_job, arms)
import arms as A                 # noqa: E402
import hl_job as J               # noqa: E402
import hermes_cases as HC        # noqa: E402
from HighOrderIntegration.benchmark import protocols as PR   # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else f'  [{detail}]'), flush=True)
    if not ok: FAILS.append(name)


def toy(k='F3', M=64):
    fam, kw = J.TOY_CASES[k]
    case = dict(case_id=f'toy_{k}__M{M}', key='toy', family=fam, M=M, kw=dict(kw, M=M), ladder=(10,), job='toy')
    return case, HC.make_eq(case)


def run(s, eq, N):
    with np.errstate(all='ignore'): u = s.advance(eq.u0(), float(eq.T) / N, float(eq.T), start=PR.START)
    return u, dict(s.c.led.counts), int(s.c.nnewton), int(s.c.nNN), int(s.c.nsubfb)


def t_gate_equivalence():
    """GateBand(lo 0.2, hi inf, kmin 0, strict) reproduces the production float gate 0.2 bit for bit; 'k1' never fires on pass 0"""
    case, eq = toy('F3')
    s0 = A.make_arm(eq); u0, l0, n0, k0, f0 = run(s0, eq, 10)
    s1 = A.make_arm(eq); s1._gate = A.GateBand(s1, 0.2, math.inf, 0, True); u1, l1, n1, k1, f1 = run(s1, eq, 10)
    check('GateBand(0.2, inf, k>=0) == production gate: state', bool(np.array_equal(u0, u1)), float(np.max(np.abs(u0 - u1))))
    check('GateBand(0.2, inf, k>=0) == production gate: ledger, passes, net calls', l0 == l1 and n0 == n1 and k0 == k1, (n0, n1, k0, k1))
    check('production arm called the net (the toy exercises the gate)', k0 > 0, k0)
    s2 = A.make_arm(eq, gate='k1'); calls0 = []
    orig = s2._nn_infer
    def spy(net, ch):
        calls0.append(int((s2._att_last or {}).get('it', -1))); return orig(net, ch)
    s2._nn_infer = spy; run(s2, eq, 10)
    check("gate 'k1': no net call on pass 0", calls0 and min(calls0) >= 1, sorted(set(calls0))[:5])
    s3 = A.make_arm(eq, gate='E'); run(s3, eq, 10)
    check("gate 'E': decisions counted, band 0.4-0.8 from k 1", isinstance(s3._gate, A.GateBand) and s3._gate.n_open + s3._gate.n_closed > 0, repr(s3._gate))


def t_net_swap():
    """an arm with the production net NAME loaded through the swap path equals the production arm"""
    case, eq = toy('F3')
    s0 = A.make_arm(eq); u0 = run(s0, eq, 10)[0]
    s1 = A.make_arm(eq); s1._ml_pass = A.R3._v3_load(A.PROD_NET); u1 = run(s1, eq, 10)[0]
    check('net swap path with the same weights == production', bool(np.array_equal(u0, u1)))


def t_replay_isolation():
    """the paired replay leaves HERM's run unchanged (state, ledger, passes) and gives one paired row per counted step"""
    case, eq = toy('F3')
    h, _ = EV.ORIG_BUILD(eq, 'on', piece_tol=True, budget=19, net=False); uh, lh, nh, _k, fbh = run(h, eq, 10)
    h2, _ = EV.ORIG_BUILD(eq, 'on', piece_tol=True, budget=19, net=False); h0, _ = EV.ORIG_BUILD(eq, 'on', piece_tol=True, budget=19, net=False)
    e0 = A.make_arm(eq); keys = EV.config_keys(h0, e0)
    check('config keys include the net and the stop rule', '_ml_pass' in keys and 'opts' in keys, keys)
    carry = EV._Carry(); h2.opts['nn2_recorder'] = carry; orig = h2._step_body; rows = []
    from HighOrderIntegration.benchmark import ledger as LG
    def body(t, hh):
        if hasattr(h2.c, 'start_counts'):
            e = EV.fork_arm(h2, e0, keys); e.opts.pop('nn2_recorder', None)
            if carry.q is not None: e._q_meas = carry.q
            n0 = e.c.nnewton; k0 = e.c.nNN
            try:
                with LG.activate(e.c.led), np.errstate(all='ignore'): e._step_core(t, hh); ok = True
            except Exception: ok = False
            rows.append((ok, e.c.nnewton - n0, e.c.nNN - k0))
        return orig(t, hh)
    h2._step_body = body; u2, l2, n2, _k2, fb2 = run(h2, eq, 10)
    check('replay: HERM state unchanged', bool(np.array_equal(uh, u2)), float(np.max(np.abs(uh - u2))))
    check('replay: HERM ledger and passes unchanged', lh == l2 and nh == n2 and fbh == fb2, (nh, n2))
    check('replay: one paired row per counted step', len(rows) == 10 - 3, len(rows))
    check('replay: the arm copy called the net', sum(r[2] for r in rows) > 0, rows)


def t_gen_one():
    """gen_lock_data.one on a toy setting writes records whose u* satisfies the map check and whose q is the capped pass rate"""
    import gen_lock_data as G
    d = tempfile.mkdtemp(prefix='oned_gen_')
    fam, kw = J.TOY_CASES['F3']
    p = dict(split='train', family=fam, kw=dict(kw, M=64), Nt=24, label='toyF3_M64_N24', M=64)
    r = G.one((p, d, 50, 8, 0))
    check('gen one: ran', r.get('ok'), r)
    z = np.load(os.path.join(G.run_dir(d, p), 'records.npz')); m = json.load(open(os.path.join(G.run_dir(d, p), 'meta.json')))
    check('gen one: records saved, map mismatches 0', z['u'].shape[0] > 0 and m['counts']['passes_map_mismatch'] == 0, m['counts'])
    k = z['pass_index']; q = z['q_fed']
    ok = all(abs(q[i] - min(np.linalg.norm(z['d'][i]) / np.linalg.norm(z['d_prev'][i]), 1.0)) < 1e-12 for i in range(len(k)) if k[i] >= 1)
    check('gen one: q_fed = min(1, |d_k| / |d_(k-1)|) for k >= 1', ok)
    recs, eqs = G.load(d, 'train', 8)
    check('gen load: train_n2 dicts', len(recs) > 0 and all(r['label'] in eqs for r in recs), len(recs))


if __name__ == '__main__':
    for t in (t_gate_equivalence, t_net_swap, t_replay_isolation, t_gen_one):
        try: t()
        except Exception as e:
            import traceback; traceback.print_exc(); check(t.__name__ + ' raised', False, e)
    print(f'{len(FAILS)} failure(s)'); sys.exit(1 if FAILS else 0)
