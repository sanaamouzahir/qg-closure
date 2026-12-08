"""ht_branch.py -- BRANCH steps of the HERM self-reference legs (coordinator ruling, 7 Dec): every error of a K test rung
at t = 2, 4, 6 is taken against the reference AT THE RUNG'S ACTUAL SAVED TIME (the step nearest to t).  The href legs
(h, h/2) produce a state at EVERY distinct actual save time t_s of the 19 rungs: when the main march passes t_s
(t_n < t_s < t_(n+1)), one extra step of size t_s - t_n is taken from the main state u_n as a SIDE branch and saved;
the main march continues unchanged.

How (stated, as the ruling asks): the locked HERM step is a three-step formula on a uniform history, so a step of a
different size cannot reuse the main history.  The branch RESTARTS from the last full state u_n with the locked HERM's own
one-step member (rhem3._onestep_1d: the fallback-piece solve, stop rule v3, halving on failure) on a SEPARATE scheme
instance (lk_valid.herm_scheme(cx): lock6, the same options), so the main scheme's history, predictor, carried rates,
records and ledger are never touched.  The shared operator state (L bound by setL) is re-formed by the main scheme at the
start of every main step (setup(u_P)), so the main march is bit-identical with and without branches (test_ht_fam).
A requested time equal to a main grid time (|t_s - t_(n+1)| <= 1e-12 t) is NOT branched: the main state is saved.
Files: <run>/branch/state_tau<repr>.npy + branch_index.jsonl (tau, t_abs, h_b, passes, pieces, ok, sha-free)."""
import json
import os
import time

STATE = dict(installed=False, taus=[], done=set(), n=0, fails=0, bsch=None)


def _key(tau):
    return repr(float(tau))


def install(R, get_cx, d_run, taus, t0_abs=0.0):
    """wrap march3.march (module attribute, this process only) so that its on_step also takes the branch steps"""
    from integrators.scheme import march3
    if STATE["installed"]:
        return
    m0 = march3.march
    STATE.update(installed=True, taus=sorted(float(x) for x in taus), d=os.path.join(d_run, "branch"), t0_abs=float(t0_abs))
    os.makedirs(STATE["d"], exist_ok=True)
    idx = os.path.join(STATE["d"], "branch_index.jsonl")
    if os.path.isfile(idx):                               # resume: branches already written are not redone
        for line in open(idx):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ok"):
                STATE["done"].add(r["tau_key"])

    def branch_scheme():
        if STATE["bsch"] is None:
            import lk_valid as LV
            sch, _prob = LV.herm_scheme(get_cx())
            STATE["bsch"] = sch
        return STATE["bsch"]

    def take(u_prev, t_prev, dt, t_new):
        import numpy as np
        for tau in STATE["taus"]:
            k = _key(tau)
            on_grid = abs(tau - t_new) <= 1e-12 * max(1.0, abs(tau))
            if k in STATE["done"] or not (t_prev < tau < t_new or on_grid):
                continue
            if on_grid and not os.environ.get("HT_BRANCH_FORCE_GRID"):
                continue                                  # on the main grid: the main state is the reference state
            if on_grid and os.environ.get("SLURM_JOB_ID"):
                raise SystemExit("ht_branch: HT_BRANCH_FORCE_GRID is a laptop-test switch; refused inside Slurm")
            hb = tau - t_prev
            bs = branch_scheme()
            c0 = int(bs.cnt.d.get("n_corr", 0))
            p0 = len(bs.piece_log or []) if isinstance(getattr(bs, "piece_log", None), list) else None
            w0 = time.time()
            rec = dict(tau=tau, tau_key=k, t_abs=STATE["t0_abs"] + tau, t_from=t_prev, h_main=dt, h_branch=hb,
                       method="one-step member from u_n (rhem3._onestep_1d, fallback-piece rules), separate scheme")
            bs._subnet_live = True
            try:
                ub = bs._onestep_1d(u_prev, t_prev, hb)
                ok = bool(np.all(np.isfinite(np.asarray(ub))))
            except Exception as ex:  # noqa: BLE001  recorded; the main march continues
                ub, ok = None, False
                rec["err"] = "%s: %s" % (type(ex).__name__, str(ex)[:200])
            finally:
                bs._subnet_live = False
            rec.update(ok=ok, passes=int(bs.cnt.d.get("n_corr", 0)) - c0, wall_s=time.time() - w0,
                       pieces=(len(bs.piece_log) - p0) if p0 is not None else None)
            if ok:
                p = os.path.join(STATE["d"], "state_tau%s.npy" % k.replace(".", "p").replace("-", "m"))
                tmp = p + ".tmp.%d.npy" % os.getpid()
                np.save(tmp, np.asarray(ub))
                os.replace(tmp, p)
                rec["file"] = os.path.basename(p)
                STATE["done"].add(k)
                STATE["n"] += 1
            else:
                STATE["fails"] += 1
            with open(idx, "a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")

    def march(sch, u0, t0, dt, t_end, *a, on_step=None, **kw):
        def on_step2(S, rec, u_prev):
            t_new = float(S["t"])
            take(u_prev, t_new - float(dt), float(dt), t_new)     # BEFORE the caller's own callback (no state shared)
            if on_step is not None:
                on_step(S, rec, u_prev)
        return m0(sch, u0, t0, dt, t_end, *a, on_step=on_step2, **kw)
    march3.march = march


def index(d_run):
    """{tau_key: record} of a run's branch states"""
    out = {}
    p = os.path.join(d_run, "branch", "branch_index.jsonl")
    for line in (open(p) if os.path.isfile(p) else []):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("ok"):
            out[r["tau_key"]] = r
    return out
