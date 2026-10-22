"""integrators.tools.prices3d -- the per-key price table of the 3-D lane: one measured price (seconds) for every key the
ledger (tools/ledger3d.py) counts, per (case, resolution N, GPU model), so that Cmeas = sum_k n_k pi_k / pi_f.

Protocol (the rhs.jaxfluids_heat._unit_costs protocol, extended to every key): one warm call (compiles), then 11 timed
calls per round, 3 interleaved rounds (a drift hits every key alike), price = median over rounds of the per-round median;
every timer stops after jax.block_until_ready on the output (ledger3d.block).  The state is a fixed realistic one (the
caller passes it; the plan: the reference at mid-window) and the vector v = f(u0).
Shifted solves are priced per CONVERGED solve at that state (keys solve_r / solve_c; the V-cycle and GMRES-iteration
counts of the priced solve are written beside the price; the run's own V-cycle counts are informational, ledger3d.INFO_KEYS).
Nets and feature builders are priced through `extra`: {key: zero-argument callable} (ml3d's price hook supplies the
nn[<name>] and feat[<builder>] entries), each timed by the same protocol.
CSV (the 1-D price-table columns key, median_s, plus provenance): <out_root>/csv/prices3d_<case>_N<N>_<gpu>.csv.
ORCD GPU only (jax); pure python at import.
"""
import csv
import os
import platform
import time

from integrators.tools import ledger3d as LG

N_UNIT = 11
ROUNDS = 3


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def _time_once(fn, n=N_UNIT):
    ts = []
    for _ in range(n):
        t1 = time.perf_counter()
        LG.block(fn())
        ts.append(time.perf_counter() - t1)
    return _median(ts)


def gpu_model():
    try:
        import jax
        d = jax.devices()[0]
        return "%s:%s" % (d.platform, getattr(d, "device_kind", "?"))
    except Exception:                                    # noqa: BLE001
        return "cpu:%s" % platform.processor()


def price_keys(prob, u0, dt, fields=None, extra=None, G1=None, G2=None):
    """{key: callable} for every primitive key at the state u0 (callables return device arrays)."""
    from integrators.scheme import rhem3 as R3
    g1 = R3.G1 if G1 is None else G1
    g2 = R3.G2 if G2 is None else G2
    xp = prob.xp
    f0 = prob.f(u0, 0.0)
    LG.block(f0)
    L = prob.Lmake(u0)
    n = int(u0.size)
    N = int(round((u0.size // u0.shape[0]) ** (1.0 / 3.0))) if getattr(u0, "ndim", 1) == 4 else None
    a = 0.3
    keys = {
        "f": lambda: prob.f(u0, 0.0),
        "jv": lambda: prob.jvp(u0, f0),
        "hv": lambda: prob.hvp(u0, f0, f0),
        "L_apply": lambda: L.apply(f0),
        "L_form[3d]": lambda: prob.Lmake(u0).uP,
        "admissible": lambda: prob.admissible(u0),
        LG.vkey("axpy", n): lambda: u0 + a * f0,
        LG.vkey("scale", n): lambda: a * f0,
        LG.vkey("vop", n): lambda: xp.isfinite(f0),
        LG.vkey("norm", n): lambda: prob.norm(f0),
        LG.vkey("dot", n): lambda: prob.dot(f0, u0),
    }
    if fields is not None:
        keys["kappa"] = lambda: fields.kappa(u0)
        keys["speed"] = lambda: fields.speed(u0)
    if N is not None:
        keys[LG.fft_key(N)] = lambda: xp.fft.rfftn(u0[4])
    solve_info = {}

    def solver(g, kind):
        def run():
            w, its = L.solve(g, f0, dt)
            solve_info[kind] = its
            return w
        return run
    keys["solve_r"] = solver(g1, "r")
    keys["solve_c"] = solver(g2, "c")
    for k, fn in (extra or {}).items():
        keys[k] = fn
    return keys, solve_info


def measure(keys):
    """{key: (median_s, per-round medians)}: warm call each, then ROUNDS interleaved rounds of N_UNIT timings"""
    for fn in keys.values():
        LG.block(fn())
    rounds = {k: [] for k in keys}
    for _ in range(ROUNDS):
        for k, fn in keys.items():
            rounds[k].append(_time_once(fn))
    return {k: (_median(v), v) for k, v in rounds.items()}


def build_price_table(prob, u0, dt, case, N, out_root, fields=None, extra=None, note=""):
    """measure every key and write the CSV; returns (path, {key: median_s})"""
    keys, solve_info = price_keys(prob, u0, dt, fields=fields, extra=extra)
    t0 = time.perf_counter()
    res = measure(keys)
    gpu = gpu_model()
    path = LG.price_table_path(out_root, case, N, gpu)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "median_s", "round_medians_s", "n_timings", "gpu", "case", "N", "dt", "solve_its", "note"])
        for k in sorted(res):
            med, rr = res[k]
            its = solve_info.get(k[-1]) if k in ("solve_r", "solve_c") else ""
            w.writerow([k, repr(med), ";".join(repr(x) for x in rr), N_UNIT * ROUNDS, gpu, case, int(N), repr(float(dt)),
                        its, note])
    out = {k: v[0] for k, v in res.items()}
    out["_measure_wall_s"] = time.perf_counter() - t0
    return path, out
