"""ml/hermes_1d_equal_error/gen_lock_data.py -- N_2 training records on LOCK trajectories (spec 22 Nov, T4: "retrain on lock
trajectories; the current 1-D nets saw pre-lock data").

The trajectory: the locked HERM of the twin series (hl_driver.build_scheme(eq, 'on', piece_tol=True, budget=19), no net), the
production protocol (benchmark.protocols START / BACKEND), on the v3 data settings (Step1_NoML_Step2_NNcorrection_Step3_NNest.data.
settings_for: the train / val splits of ml/training/splits.py at M 512, 1024, 2048; families F1 F2 F3 F4 F6 only -- F5, F7-F11 never).
The recorder: ml/nn2/inloop.InLoopRecorder (record only, its own private scheme and ledger for u* = solve_exact; map check against
the live d_k), with q_min = 0 (every pass kept, as the v3 data lane) plus the q the v3 net is fed at run time (hermlocked._v3_qin):
  k >= 1: the pass rate |d_k| / |D_{k-1}| (HERM: D = d);  k = 0: the last secant of the previous accepted step (the carried _q_meas);
  none yet (first step): NaN -> dropped by the trainer (the v3 lane drops the q >= 0.999 placeholder the same way).
Per run: records.npz (at most --per-run records with k <= --kmax, a seeded subset) + meta.json.

  python gen_lock_data.py plan  --out DIR [--frac-train 0.25 --frac-val 1.0 --seed 0]     (writes DIR/plan.json; no run)
  python gen_lock_data.py run   --out DIR --workers W [--per-run 12 --kmax 8]              (every plan entry not done; fresh process each)"""
import os, sys, json, time, math, argparse, traceback, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HL = os.path.join(HERE, '..', 'hermlocked_1d')
if HL not in sys.path: sys.path.insert(0, HL)
import hl_driver as D                     # noqa: E402  (sets the package paths)

TRAIN_FAMILIES = ('F1', 'F2', 'F3', 'F4', 'F6')
MS = (512, 1024, 2048)
KEYS = ('u', 'd', 'd_prev', 'cstar', 'un', 'kappa')
SCAL = ('h', 'dx', 't', 'q_fed', 'pass_index', 'step', 'has_history', 'q_loc', 'e_norm')


def make_recorder(scheme):
    from HighOrderIntegration.ml.nn2.inloop import InLoopRecorder

    class LockRecorder(InLoopRecorder):
        def __init__(self, s):
            super().__init__(s, q_min=0.0, keep_plain=True); self._carry = float('nan')
        def _end_step(self, u_accepted, e_sharp):
            passes = list(self._passes); n0 = len(self.records)
            super()._end_step(u_accepted, e_sharp)
            for r in self.records[n0:]:
                k = int(r['pass_index'])
                if k == 0: r['q_fed'] = self._carry
                else:
                    nD = float(np.linalg.norm(r['D_prev'])); r['q_fed'] = min(float(np.linalg.norm(r['d']) / nD), 1.0) if nD > 0 else float('nan')   # runtime secant is capped at 1
            if len(passes) >= 2:          # the step's last secant |d_K| / |D_{K-1}| -> pass 0 of the next step
                dK = passes[-1][1]; DK1 = passes[-1][2]
                if DK1 is not None and np.linalg.norm(DK1) > 0: self._carry = min(float(np.linalg.norm(dK) / np.linalg.norm(DK1)), 1.0)
    return LockRecorder(scheme)


def plan(out, frac_train=0.25, frac_val=1.0, seed=0):
    from HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest import data as V3D
    from HighOrderIntegration.io.naming import run_label
    from HighOrderIntegration.ml.training import splits
    rng = np.random.default_rng(seed); P = []
    for split, frac in (('train', frac_train), ('val', frac_val)):
        S = [s for s in V3D.settings_for(split, list(MS)) if s[0] in TRAIN_FAMILIES]
        idx = sorted(rng.choice(len(S), size=max(1, int(round(frac * len(S)))), replace=False).tolist()) if frac < 1 else list(range(len(S)))
        for i in idx:
            fam, kw, lad = S[i]; eq = splits.make_equation(fam, kw)
            for Nt in lad:
                P.append(dict(split=split, family=fam, kw=kw, Nt=int(Nt), label=run_label(eq, Nt=Nt), M=int(kw['M'])))
    os.makedirs(out, exist_ok=True)
    json.dump(dict(frac_train=frac_train, frac_val=frac_val, seed=seed, n=len(P), runs=P), open(os.path.join(out, 'plan.json'), 'w'), indent=1)
    by = {}
    for p in P: by[(p['split'], p['family'], p['M'])] = by.get((p['split'], p['family'], p['M']), 0) + 1
    for k in sorted(by): print('plan', *k, by[k])
    print('plan total', len(P)); return P


def run_dir(out, p): return os.path.join(out, p['split'], p['family'], p['label'])


def one(args):
    """one lock trajectory -> records.npz + meta.json; never raises"""
    p, out, per_run, kmax, seed = args; d = run_dir(out, p); t0 = time.time()
    if os.path.isfile(os.path.join(d, 'meta.json')): return dict(label=p['label'], skipped=True)
    try:
        from HighOrderIntegration.ml.training import splits
        from HighOrderIntegration.benchmark import protocols as PR
        eq = splits.make_equation(p['family'], p['kw'])
        s, flags = D.build_scheme(eq, 'on', piece_tol=True, budget=19, net=False)
        rec = make_recorder(s); s.opts['nn2_recorder'] = rec
        err = ''
        try:
            u = s.advance(eq.u0(), eq.T / p['Nt'], eq.T, start=PR.START); ok = u is not None and bool(np.all(np.isfinite(u)))
        except Exception as e: ok = False; err = f'{type(e).__name__}: {e}'[:300]
        R = [r for r in rec.records if int(r['pass_index']) <= kmax]
        rng = np.random.default_rng([seed, zlib.crc32(p["label"].encode())])
        if len(R) > per_run: R = [R[i] for i in sorted(rng.choice(len(R), per_run, replace=False))]
        os.makedirs(d, exist_ok=True)
        if R:
            arr = {k: np.stack([np.asarray(r[k], float) for r in R]) for k in KEYS}
            arr.update({k: np.array([float(r[k]) for r in R]) for k in SCAL})
            np.savez_compressed(os.path.join(d, 'records.npz'), **arr)
        meta = dict(p, finished=bool(ok), error=err, n_saved=len(R), n_all=len(rec.records), counts=rec.counts(), flags=flags,
                    nsubfb=int(s.c.nsubfb), wall=time.time() - t0, scheme='hermLOCKED twin ptol3e-10_B19 (HERM, no net)')
        json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1, default=str)
        return dict(label=p['label'], ok=ok, n=len(R), wall=time.time() - t0, err=err)
    except Exception as e:
        return dict(label=p['label'], ok=False, err=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])


def run(out, workers, per_run=12, kmax=8, seed=0, limit=None):
    import multiprocessing as mp
    P = json.load(open(os.path.join(out, 'plan.json')))['runs']
    P.sort(key=lambda p: -p['M'] * p['Nt'] * (3 if p['family'] == 'F4' else 1))
    if limit: P = P[:limit]
    todo = [(p, out, per_run, kmax, seed) for p in P if not os.path.isfile(os.path.join(run_dir(out, p), 'meta.json'))]
    print(f'gen_lock_data: {len(P)} planned, {len(todo)} to run, {workers} workers', flush=True)
    nok = nbad = 0; t0 = time.time()
    with mp.get_context('fork').Pool(workers, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(one, todo), 1):
            if r.get('ok'): nok += 1
            else: nbad += 1; print('  FAIL', r.get('label'), r.get('err'), r.get('tb', '')[-400:], flush=True)
            if i % 50 == 0 or i == len(todo): print(f'  [{i}/{len(todo)}] ok {nok} fail {nbad} ({time.time() - t0:.0f} s)', flush=True)
    return nok, nbad


def load(out, split, kmax=None):
    """records of a split as v3 train_n2 pass dicts (keys of Step1...data.PASS_KEYS used by train.build_n2) + {label: equation}"""
    from HighOrderIntegration.ml.training import splits
    recs, eqs = [], {}
    base = os.path.join(out, split)
    for fam in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        for lab in sorted(os.listdir(os.path.join(base, fam))):
            d = os.path.join(base, fam, lab); f = os.path.join(d, 'records.npz')
            if not os.path.isfile(f): continue
            m = json.load(open(os.path.join(d, 'meta.json')))
            if not m.get('finished'): continue
            z = np.load(f); eqs[lab] = splits.make_equation(m['family'], m['kw'])
            for i in range(z['u'].shape[0]):
                k = int(z['pass_index'][i])
                if kmax is not None and k > kmax: continue
                q = float(z['q_fed'][i])
                if not (math.isfinite(q) and q > 0): continue
                u = z['u'][i]; dd = z['d'][i]
                recs.append(dict(k=k, rate=q, label=lab, family=fam, M=m['M'], h=float(z['h'][i]), dx=float(z['dx'][i]), t_step=float(z['t'][i]),
                                 u=u, dup=dd, dup_prev=(None if k == 0 else z['d_prev'][i]), un=z['un'][i], kappa=z['kappa'][i],
                                 ustar=u + dd + z['cstar'][i]))
    return recs, eqs


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('plan', 'run')); ap.add_argument('--out', required=True)
    ap.add_argument('--frac-train', type=float, default=0.25); ap.add_argument('--frac-val', type=float, default=1.0); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4); ap.add_argument('--per-run', type=int, default=12); ap.add_argument('--kmax', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'plan': plan(a.out, a.frac_train, a.frac_val, a.seed)
    else:
        nok, nbad = run(a.out, a.workers, a.per_run, a.kmax, a.seed, a.limit or None); sys.exit(0 if nbad == 0 else 1)
