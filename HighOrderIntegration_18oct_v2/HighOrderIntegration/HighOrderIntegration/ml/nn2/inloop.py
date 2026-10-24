"""ml/nn2/inloop.py — NN2 records from the scheme running WITH a net inside, under the global rule set (training variant 1).

The iterates the net meets in production are produced by itself, so a net trained on base-scheme iterates sees a shifted
distribution at run time. Variant 1 closes that gap the direct way: run the production arm (current net, the global rules, its
stop rule), record every pass, over-solve each accepted step to u* once, and train the next net on those passes. Records have
the SAME schema as sample.py (plus pass_index, net_called, dropped, eps_run, d_map_relerr), so train.py / evaluate.py mix them.

Pass-hook contract (integrators/sanaa/rhem3.py calls it when opts['nn2_recorder'] is set; a no-op when absent):

    rec.begin_step(un, um, uq, t, h, tm, tq, fn, fm, fq, Jfn, weights)   top of every attempt (corrections()): the history at its
                                                     ACTUAL times, the f values and the step weights production uses (HEM3 or varstep)
    rec.on_pass(u_k, d_k, D_prev, d_prev, net_called, c_k, dropped)      every Picard pass, after the stop rule and before any return;
                                                     d_k = production's dup; D_prev / d_prev captured at the TOP of the pass (None on
                                                     pass 0); c_k the net's correction (None: Phi-first / floor / gate pass);
                                                     dropped=True: the rule accepted Phi(u_k) and c_k was NOT applied (drop_corr)
    rec.end_step(u_accepted, e_sharp)               RHEM3.step, when the step was accepted without a sub-step fallback
    rec.abort_step()                                RHEM3.step, on a sub-step fallback or an exception

u* = solve_exact(u_accepted) runs on a PRIVATE rHEM3 (stepmap.private_scheme) inside its own ledger: the live run's counters,
timers and ledger are never touched (its wall time does include the recorder: in-loop generation runs are data runs, not timing
runs). Guards, all counted: map check (verify_map: the package's d(u_k) must equal production's live dup_k to map_tol, else
the pass is dropped: n_map_mismatch), basin guard |u* - u_accepted| <= max(e_sharp, floor) (n_basin), solve failure (n_fail),
q_min gate. Refused at construction: Lvar 'lagged', the ndot arm, L_at != 'iterate' (stepmap.check_map_ok).

  python -m HighOrderIntegration.ml.nn2.inloop generate <split> --arm <registry name> [--pass-net <nn2 model>] [--limit K]
                                                [--workers W] [--velocity-convention transport_speed|prescribed_only] [--out-root DIR]
Output: <out-root>/<arm>/<split>/<family>/<run_label>/records.npz + meta.json, out-root default data/nn2_inloop. Pure numpy, CPU."""
import os, sys, time, json, numpy as np
from ... import paths
from ...io.records import write_records, read_records
from ...io.naming import run_label
from ..training import splits
from .stepmap import StepMap, private_scheme, check_map_ok, basin_ok
from .features import velocity, check_convention, VELOCITY_DEFAULT
from ...benchmark import ledger as LG

MAP_TOL = 1e-10      # relative |d_pkg(u_k) - dup_k| / |dup_k| accepted by the map check (measured: round-off, ~1e-16)

class InLoopRecorder:
    def __init__(self, scheme, q_min=0.02, keep_plain=True, velocity_convention=VELOCITY_DEFAULT, verify_map=True, map_tol=MAP_TOL):
        """keep_plain: also record passes where the net was not called (valid points: c* is known there too)"""
        check_map_ok(scheme); check_convention(velocity_convention)
        self.live = scheme; self.s = private_scheme(scheme); self.q_min = q_min; self.keep_plain = keep_plain; self.vconv = velocity_convention
        self.verify_map = verify_map; self.map_tol = float(map_tol)
        self.records = []; self._passes = []; self._hist = None
        self.nsteps = 0; self.nfail = 0; self.n_basin = 0; self.n_map_mismatch = 0; self.n_aborted = 0; self.n_dropped = 0; self.max_map_relerr = 0.0
    def begin_step(self, un, um, uq, t, h, tm=None, tq=None, fn=None, fm=None, fq=None, Jfn=None, weights=None):
        cp = lambda v: None if v is None else np.array(v, float)
        self._hist = dict(un=cp(un), um=cp(um), uq=cp(uq), t=float(t), h=float(h), tm=None if tm is None else float(tm), tq=None if tq is None else float(tq),
                          fn=cp(fn), fm=cp(fm), fq=cp(fq), Jfn=cp(Jfn), weights=None if weights is None else {k: list(v) for k, v in weights.items()})
        self._passes = []
    def on_pass(self, u, d, D_prev=None, d_prev=None, net_called=False, c=None, dropped=False):
        cp = lambda v: None if v is None else np.array(v, float)
        self._passes.append((cp(u), cp(d), cp(D_prev), cp(d_prev), bool(net_called), cp(c), bool(dropped)))
    def abort_step(self):
        if self._hist is not None: self.n_aborted += 1
        self._passes = []; self._hist = None
    def counts(self):
        return dict(nrecords=len(self.records), steps=self.nsteps, steps_failed=self.nfail, steps_basin=self.n_basin, steps_aborted=self.n_aborted,
                    passes_map_mismatch=self.n_map_mismatch, passes_dropped_corr=self.n_dropped, max_map_relerr=self.max_map_relerr)
    def end_step(self, u_accepted, e_sharp=None):
        """pair the recorded passes with u* (everything inside the private scheme's ledger: no charge reaches the live run)"""
        if self._hist is None: return
        with LG.activate(self.s.c.led): self._end_step(u_accepted, e_sharp)
    def _end_step(self, u_accepted, e_sharp):
        H = self._hist; eq = self.s.p; self.nsteps += 1
        sm = StepMap(self.s, H['un'], H['um'], H['uq'], H['t'], H['h'], tm=H['tm'], tq=H['tq'], fn=H['fn'], fm=H['fm'], fq=H['fq'], Jfn=H['Jfn'], weights=H['weights'])
        ua = np.array(u_accepted, float); ustar, npass, ok = sm.solve_exact(ua)
        if not ok: self.nfail += 1; self._passes = []; self._hist = None; return
        bok, _ = basin_ok(ustar, ua, e_sharp)
        if not bok: self.n_basin += 1; self._passes = []; self._hist = None; return
        h, t = H['h'], H['t']; dx = float(getattr(eq, 'dx', 1.0)); t1 = t + h; un = H['un']
        uniform = -1 if sm.uniform is None else int(sm.uniform)
        for k, (u, d, D_prev, d_prev, net_called, c, dropped) in enumerate(self._passes):
            if not net_called and not self.keep_plain: continue
            nd = np.linalg.norm(d)
            if self.verify_map:      # L008: the package's map against production's live dup_k (two independent code paths)
                rel = float(np.linalg.norm(sm.d(u) - d) / max(nd, 1e-300)); self.max_map_relerr = max(self.max_map_relerr, rel)
                if not rel <= self.map_tol: self.n_map_mismatch += 1; continue
            g = u + d; cstar = ustar - g; ne = np.linalg.norm(ustar - u)
            if nd == 0 or ne == 0 or np.linalg.norm(cstar) / nd < self.q_min: continue
            eps = float(np.linalg.norm(c - cstar) / (np.linalg.norm(cstar) + 1e-300)) if c is not None else float('nan')   # no net: no epsilon
            self.n_dropped += int(dropped)
            self.records.append(dict(u=u, d=d, cstar=cstar, un=un, kappa=np.asarray(eq.diffusivity(u) if hasattr(eq, 'diffusivity') else getattr(eq, 'k0', 1.0) * u ** 3, float),
                                     a=velocity(eq, u, t1, self.vconv), h=h, dx=dx, t=t, tm=np.nan if H['tm'] is None else H['tm'], tq=np.nan if H['tq'] is None else H['tq'],
                                     uniform=uniform, q_loc=float(np.linalg.norm(cstar) / ne), e_norm=float(ne),
                                     mode=-1, lam=1.0, has_history=int(D_prev is not None), D_prev=np.zeros_like(u) if D_prev is None else D_prev,
                                     d_prev=np.zeros_like(u) if d_prev is None else d_prev, rho=-1.0, step=int(self.nsteps - 1),
                                     pass_index=int(k), net_called=int(net_called), dropped=int(dropped), eps_run=eps))
        self._passes = []; self._hist = None

def default_root(): return os.path.join(paths.DATA, 'nn2_inloop')

def out_dir(arm, split, family=None, root=None):
    base = os.path.join(root or default_root(), arm, split); return os.path.join(base, family) if family else base

def generate_setting(family, kw, ladder, split, arm, backend=None, verbose=True, velocity_convention=VELOCITY_DEFAULT, pass_net=None, root=None):
    from ...integrators.registry import REGISTRY
    from ...integrators.linear.solvers import KrylovRational
    check_convention(velocity_convention)
    eq = splits.make_equation(family, kw); out = []
    if ladder and ladder[0] == 'tol': return out
    for Nt in ladder:
        label = run_label(eq, Nt=Nt); d = os.path.join(out_dir(arm, split, family, root), label)
        if os.path.exists(os.path.join(d, 'meta.json')): out.append(d); continue
        s = REGISTRY[arm](eq, backend=backend or KrylovRational, **({'pass_net': pass_net} if pass_net else {}))
        base = dict(label=label, split=split, family=family, equation=eq.name, params=eq.params, kwargs=kw, M=eq.n, n=eq.n, Nt=Nt, T=eq.T, arm=arm,
                    pass_net=pass_net, velocity_convention=velocity_convention)
        try: rec = InLoopRecorder(s, velocity_convention=velocity_convention)
        except ValueError as e: write_records(d, [], dict(base, finished=False, nrecords=0, skip_reason=str(e))); out.append(d); continue
        s.opts['nn2_recorder'] = rec; dt = eq.T / Nt; t0 = time.time(); err = ''
        try: u = s.advance(eq.u0(), dt, eq.T, start='ramp'); ok = u is not None and np.all(np.isfinite(u))
        except Exception as e: ok = False; err = f'{type(e).__name__}: {e}'[:200]
        meta = dict(base, dt=dt, finished=bool(ok), error=err, **rec.counts(), counters=s.c.as_dict(), wall=time.time() - t0,
                    record_fields=dict(kind=family, N=Nt, label=label, velocity_convention=velocity_convention))
        write_records(d, rec.records if ok else [], meta); out.append(d)
        if verbose: print(f"  {label}: {len(rec.records)} in-loop records{'' if ok else ' (FAILED ' + err + ')'} {rec.counts()} ({time.time() - t0:.0f}s)", flush=True)
    return out

def generate(split, arm, limit=None, workers=1, velocity_convention=VELOCITY_DEFAULT, pass_net=None, root=None):
    check_convention(velocity_convention)
    S = splits.settings(split)
    if limit: S = S[:limit]
    print(f"nn2 inloop: {len(S)} settings of {split}, arm {arm} (pass_net {pass_net}) -> {out_dir(arm, split, root=root)}", flush=True)
    args = [(f, kw, l, split, arm, None, True, velocity_convention, pass_net, root) for f, kw, l in S]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool: pool.starmap(generate_setting, args)
    else:
        for a in args: generate_setting(*a)
    return out_dir(arm, split, root=root)

def load(arm, split, families=None, root=None):
    recs = []; base = out_dir(arm, split, root=root)
    if not os.path.isdir(base): return recs
    for fam in sorted(os.listdir(base)):
        if families and fam not in families: continue
        for lab in sorted(os.listdir(os.path.join(base, fam))):
            dd = os.path.join(base, fam, lab)
            if os.path.exists(os.path.join(dd, 'records.npz')): r, _ = read_records(dd); recs += r
    return recs

if __name__ == '__main__':
    cmd, split = sys.argv[1], sys.argv[2]; args = sys.argv[3:]
    def opt(name, default, cast=str): return cast(args[args.index(name) + 1]) if name in args else default
    arm = opt('--arm', None); root = opt('--out-root', None)
    if arm is None: raise SystemExit('--arm <registry name> is required (no default arm)')
    if cmd == 'generate': generate(split, arm, opt('--limit', None, int), opt('--workers', 1, int), opt('--velocity-convention', VELOCITY_DEFAULT), opt('--pass-net', None), root)
    elif cmd == 'count': print(split, len(load(arm, split, root=root)))
    else: raise SystemExit(f'unknown command {cmd!r} (generate | count)')
