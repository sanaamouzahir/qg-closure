"""hl_diag10.py -- DIAGNOSTIC / OBSERVE ONLY (lane decision 20 Nov, option (a)).  In the sweep under the lock (job
29741306) 78 runs logged LAPACK "ZLASCL parameter number 4 had an illegal value", exactly once per shifted solve that
the ledger charged (solve_<g>) but that has no record in solves_k.csv (0 iterations charged).  Hypothesis to test:
a GMRES call raised (numpy lstsq on a non-finite Hessenberg matrix -> LinAlgError, a ValueError) after the ledger had
charged the solve, the scheme caught it as a rejected attempt, and the solve's record and iterations were lost.
This file reruns two of those runs under the lock's exact code (hl_job10.run_cs, same env) with a hook that changes no
value:
  * armed only by HL_DIAG_SOLVE=1;
  * wraps integrators/rhs/jaxfluids_heat._gmres_right and _gmres_right_x0 and integrators/rhs/pair_solve.gmres_pair
    (module attributes; their callers look them up at call time) and writes ONE json line per call to <out>/solve_calls.jsonl: call index; context (counted step,
    current attempt, open one-step frames = piece depth, from the hermlocked recorder; the ledger's solve count before
    the call = the ledger counter); |b|, b finite; x0 present, |x0|, x0 finite; outcome: returned (its, rel, nA, x
    finite) or the exception (type, message); the C-level stderr written DURING the call (fd 2 captured per call and
    re-emitted unchanged), so the call that prints ZLASCL is named; on an exception only, three side probes on the
    device (pure functions, results discarded): A(b), M(b), A(M(b/|b|)) finite?
  * the exception is re-raised unchanged; returned values are passed through unchanged.
  * identity: after each run, its error at T (both norms) and its ledger solve counts (solve_r, solve_c, gmres_it_r,
    gmres_it_c) are compared with the STORED sweep run's row.json (HL10/runs10/...) -- equal or the job fails (rc 4).
    python -B hl_diag10.py all --hl HL11 --stored HL10 [--run1 RUN1]           (both runs in parallel, then identity)
    HL_DIAG_SOLVE=1 python -B hl_diag10.py one --case C --N n --arm A --out-root O"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile

CODE = os.path.dirname(os.path.abspath(__file__))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

RUNS = (("TGVk0p2_64", "herm_lock6", 14), ("TGVk0p252_64", "hermes_lock6", 20))
LEDGER_KEYS = ("solve_r", "solve_c", "gmres_it_r", "gmres_it_c")
_ST = {"sch": None, "n": itertools.count(), "fh": None}


def _ctx():
    sch = _ST["sch"]
    if sch is None:
        return {}
    rec = getattr(sch, "hl_rec", None)
    cs = getattr(rec, "cur_step", None) if rec is not None else None
    ca = getattr(rec, "cur_att", None) if rec is not None else None
    led = getattr(getattr(sch, "led", None), "counts", None) or {}
    n_solve = sum(int(v) for k, v in led.items() if str(k[1] if isinstance(k, tuple) else k).startswith("solve_")
                  and not str(k[1] if isinstance(k, tuple) else k).startswith("solve_setup"))
    return dict(step=(cs.get("step") if isinstance(cs, dict) else cs),
                attempt=(len(cs.get("atts") or []) if isinstance(cs, dict) else None),
                att_open=ca is not None, piece_depth=len(getattr(rec, "_one", []) or []),
                ledger_solves_before=n_solve)


def _fin(jnp, a):
    try:
        return bool(jnp.all(jnp.isfinite(a)))
    except Exception:                                        # noqa: BLE001
        return None


def _nrm(jnp, a):
    try:
        return float(jnp.sqrt(jnp.real(jnp.vdot(a, a))))
    except Exception:                                        # noqa: BLE001
        return None


def wrap(orig, has_x0, sink=None):
    """the observing wrapper of one GMRES routine; sink(dict) receives each call's record (default: the jsonl file)"""
    def g(jnp, A, M, b, tol, maxit, *rest):
        i = next(_ST["n"])
        rec = dict(call=i, routine=orig.__name__, **_ctx())
        rec.update(b_norm=_nrm(jnp, b), b_finite=_fin(jnp, b), tol=float(tol))
        if has_x0:
            x0 = rest[0] if rest else None
            rec.update(x0=x0 is not None, x0_norm=(_nrm(jnp, x0) if x0 is not None else None),
                       x0_finite=(_fin(jnp, x0) if x0 is not None else None))
        exc, out = None, None
        try:
            sys.stderr.flush()
        except Exception:                                    # noqa: BLE001
            pass
        fd = os.dup(2)
        tmp = tempfile.TemporaryFile()
        os.dup2(tmp.fileno(), 2)
        try:
            out = orig(jnp, A, M, b, tol, maxit, *rest)
        except BaseException as ex:                          # noqa: BLE001  re-raised below, unchanged
            exc = ex
        finally:
            try:
                sys.stderr.flush()
            except Exception:                                # noqa: BLE001
                pass
            os.dup2(fd, 2)
            os.close(fd)
            tmp.seek(0)
            err = tmp.read().decode("utf-8", "replace")
            tmp.close()
            if err:
                os.write(2, err.encode("utf-8", "replace"))
        rec["stderr"] = err or None
        if exc is not None:
            rec.update(outcome="raised", exc_type=type(exc).__name__, exc_msg=str(exc)[:300])
            try:
                rec["probe_A_b_finite"] = _fin(jnp, A(b))
                rec["probe_M_b_finite"] = _fin(jnp, M(b))
                bn = rec["b_norm"]
                rec["probe_A_M_bhat_finite"] = _fin(jnp, A(M(b / bn))) if bn else None
            except Exception as ex2:                         # noqa: BLE001
                rec["probe_error"] = "%s: %s" % (type(ex2).__name__, str(ex2)[:200])
        elif len(out) == 4:                                  # _gmres_right / _gmres_right_x0: x, its, rel, nA
            x, its, rel, nA = out
            rec.update(outcome="returned", its=int(its), rel=(float(rel) if rel is not None else None), nA=int(nA),
                       x_finite=_fin(jnp, x))
        else:                                                # pair_solve.gmres_pair: W, its, its_each, rel, nB, info
            rec.update(outcome="returned", its=out[1], its_each=str(out[2]), rel=str(out[3]), nA=out[4],
                       x_finite=_fin(jnp, out[0]))
        (sink or _write)(rec)
        if exc is not None:
            raise exc
        return out
    g.__name__ = orig.__name__
    g._hl_diag = True
    return g


def _write(rec):
    fh = _ST["fh"]
    if fh is not None:
        fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()


def install(out_dir):
    """arm the hook (HL_DIAG_SOLVE=1 only): the two GMRES routines of the heat adapter"""
    if os.environ.get("HL_DIAG_SOLVE") != "1":
        return False
    from integrators.rhs import jaxfluids_heat as JH
    if getattr(JH._gmres_right, "_hl_diag", False):
        return True
    os.makedirs(out_dir, exist_ok=True)
    _ST["fh"] = open(os.path.join(out_dir, "solve_calls.jsonl"), "a", encoding="utf-8")
    JH._gmres_right = wrap(JH._gmres_right, False)
    JH._gmres_right_x0 = wrap(JH._gmres_right_x0, True)
    from integrators.rhs import pair_solve as PS             # the lockstep pair path (solve_pair), when a scheme uses it
    PS.gmres_pair = wrap(PS.gmres_pair, True)
    return True


def one(a):
    if os.environ.get("HL_DIAG_SOLVE") != "1":
        raise SystemExit("hl_diag10: HL_DIAG_SOLVE=1 is required (the hook is off by default)")
    import hl_job10 as J10
    import hl_driver as D0  # noqa: F401  (puts the scheme root first on sys.path)
    from integrators.scheme import hermlocked_rec as HR
    d = D0.run_folder(a.out_root, a.arm, a.case, a.N)
    install(os.path.join(d, "diag"))
    inst0 = HR.install

    def keep(sch, *aa, **kw):
        r = inst0(sch, *aa, **kw)
        _ST["sch"] = sch
        return r
    HR.install = keep
    return J10.run_cs(a)


def compare(new_dir, stored_dir):
    """the rerun against the STORED sweep run: errors at T and the ledger's solve counts, exactly"""
    def rj(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    n, s = rj(os.path.join(new_dir, "row.json")), rj(os.path.join(stored_dir, "row.json"))
    items = {}
    for k in ("err_T_rel_l2", "err_T_scheme_norm"):
        items[k] = dict(new=n.get(k), stored=s.get(k), equal=(n.get(k) == s.get(k)))
    for k in LEDGER_KEYS:
        a_, b_ = (n.get("ledger") or {}).get(k), (s.get("ledger") or {}).get(k)
        items["ledger " + k] = dict(new=a_, stored=b_, equal=(a_ == b_))
    return dict(ok=all(v["equal"] for v in items.values()), items=items, new=new_dir, stored=stored_dir)


def summarize(jsonl):
    rows = [json.loads(ln) for ln in open(jsonl, encoding="utf-8") if ln.strip()]
    raised = [r for r in rows if r.get("outcome") == "raised"]
    zl = [r for r in rows if r.get("stderr") and "ZLASCL" in r["stderr"]]
    return dict(n_calls=len(rows), n_raised=len(raised), n_with_zlascl_stderr=len(zl),
                zlascl_calls_raised=sum(1 for r in zl if r.get("outcome") == "raised"),
                returned_nonfinite_x=sum(1 for r in rows if r.get("outcome") == "returned" and r.get("x_finite") is False),
                raised_b_finite=[r.get("b_finite") for r in raised][:50],
                raised_probes=[{k: r.get(k) for k in ("probe_A_b_finite", "probe_M_b_finite", "probe_A_M_bhat_finite")}
                               for r in raised][:50],
                raised_context=[{k: r.get(k) for k in ("call", "step", "attempt", "piece_depth", "ledger_solves_before",
                                                        "exc_type", "exc_msg", "b_norm", "x0_norm")} for r in raised][:50])


def all_runs(a):
    import hl_job as J
    import hl_job10 as J10
    import hl_driver as D0
    root = os.path.join(a.hl, "runs")
    procs = []
    for case, arm, N in RUNS:
        cmd = [J.PY, "-B", os.path.join(CODE, "hl_diag10.py"), "one", "--case", case, "--N", str(N), "--arm", arm,
               "--out-root", root]
        _c, e = J10.child10(a.hl, a.run1, case, arm, N, root)
        e.update(HL_DIAG_SOLVE="1", XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.3")
        lf = open(os.path.join(a.hl, "log", "diag_%s_%s_N%04d.log" % (case, arm, N)), "a")
        procs.append(((case, arm, N), subprocess.Popen(cmd, env=e, cwd=J.SI, stdout=lf, stderr=subprocess.STDOUT), lf))
    res = dict(tree_commit=J.tree(), runs=[])
    ok = True
    for (case, arm, N), p, lf in procs:
        rc = p.wait()
        lf.close()
        d = D0.run_folder(root, arm, case, N)
        st = D0.run_folder(os.path.join(a.stored, "runs10"), arm, case, N)
        try:
            cmp_ = compare(d, st)
        except Exception as ex:                              # noqa: BLE001
            cmp_ = dict(ok=False, error="%s: %s" % (type(ex).__name__, ex))
        jl = os.path.join(d, "diag", "solve_calls.jsonl")
        sm = summarize(jl) if os.path.exists(jl) else None
        ok = ok and cmp_.get("ok")
        res["runs"].append(dict(case=case, arm=arm, N=N, rc=rc, identity=cmp_, solves=sm))
    res["ok"] = bool(ok)
    J.wjson(os.path.join(a.hl, "done", "diag10.json"), res)
    J.say("diag10 identity %s: %s" % ("OK" if ok else "MISMATCH", [(r["case"], r["arm"], r["N"], r["rc"],
                                                                   (r["solves"] or {}).get("n_raised"),
                                                                   (r["solves"] or {}).get("n_with_zlascl_stderr"))
                                                                  for r in res["runs"]]))
    return 0 if ok else 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("all")
    p.add_argument("--hl", required=True)
    p.add_argument("--stored", required=True)
    p.add_argument("--run1", default="/orcd/scratch/orcd/010/sanaamz/inloop1/cs16/run_1")
    o = sp.add_parser("one")
    o.add_argument("--case", required=True)
    o.add_argument("--N", type=int, required=True)
    o.add_argument("--arm", required=True)
    o.add_argument("--out-root", required=True)
    o.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "one":
        return one(a)
    os.makedirs(os.path.join(a.hl, "done"), exist_ok=True)
    os.makedirs(os.path.join(a.hl, "log"), exist_ok=True)
    return all_runs(a)


if __name__ == "__main__":
    sys.exit(main())
