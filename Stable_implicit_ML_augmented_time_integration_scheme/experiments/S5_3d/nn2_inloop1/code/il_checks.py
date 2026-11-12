"""il_checks.py -- in-loop round 1, the START-UP CHECKS of the generator (SPEC inloop1 section 10 + the change of plan).
    python -B il_checks.py bitident --new <IL0 arm dir> --ref <Lock 2 net arm passes.csv> [--steps 2]
    python -B il_checks.py gate --run <IL1 arm dir> [--full-max 2.5 --piece-max 1.1 --lo 0.2]
    python -B il_checks.py projection --run <IL1 arm dir> [--tol 1e-12]
    python -B il_checks.py records --root <stage-2 records dir>
    python -B il_checks.py alpha --run <IL1 arm dir> [--rtol 1e-6]       (reads il_rec's alpha_check.json)
Each writes <out>/CHECK_<name>.json and exits 0 (pass) / 5 (fail) / 2 (input missing).  No jax: csv / json / npz only,
except alpha_hand (called in-process by il_rec on the live problem; see its docstring).
(a) bitident: the IL0 arm (every new switch off) over its first `steps` steps == the Lock 2 check run 28768402 (net arm,
    tree be578786), row by row, on every column the Lock 2 passes.csv has except wall clocks (wall_pass_s, net_fwd_s) and
    the arm label; values compared as written (the recorder writes repr floats: equal strings = equal bits).
(b) gate: every IL1 pass row with net_on = 1 has k >= 2, no pre-test, lo < q_phi <= the member's limit (kind full ->
    full_max, piece -> piece_max); every row with g1_net_skipped = 1 has q_phi > its limit and net_on 0; every clean row
    (k >= 2, cross_l 0) with an open lower gate, no pre-test and q_phi above its limit is flagged skipped.
(c) projection: il_gen's per-net-call record (zm_net_calls.csv): per field |mean(c after projection)| / rms(c) <= tol.
(d) records: every stage-2 record carries its cell labels (case, v2kind, h, dt, k, third + 'cell') and its net checksum.
(e) alpha: on the first full-step attempt, the recorded estimate (3/10) h |alpha(u_k)| at every pass == alpha_hand on the
    saved fields, an independent path (below), within rtol 1e-8 (summation-order rounding; toy measured 1.5e-11), with the estimate's own J.f rule (FD under g10p);
    the exact-J.f hand value is recorded beside it."""
import argparse
import csv
import glob
import json
import math
import os
import sys

SKIP_COLS = ("wall_pass_s", "net_fwd_s", "arm")
FIELDS = ("rho", "mx", "my", "mz", "E")
PRE = ("phi_pre_floor", "phi_pre_theta")


def wjson(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, default=str)
    os.replace(p + ".tmp", p)


def rows(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# ------------------------------------------------------------------------------------------------ (a)
def bitident(new_csv, ref_csv, steps=2):
    a = [r for r in rows(new_csv) if int(r["step"]) < steps]
    b = [r for r in rows(ref_csv) if int(r["step"]) < steps]
    cols = [c for c in rows(ref_csv)[0].keys() if c not in SKIP_COLS] if b else []
    miss = [c for c in cols if a and c not in a[0]]
    diffs = []
    if len(a) != len(b):
        diffs.append(dict(what="row count", new=len(a), ref=len(b)))
    for i, (x, y) in enumerate(zip(a, b)):
        for c in cols:
            if c in miss:
                continue
            if x.get(c) != y.get(c):
                diffs.append(dict(row=i, step=x.get("step"), solve=x.get("solve"), k=x.get("k"), col=c, new=x.get(c),
                                  ref=y.get(c)))
                if len(diffs) > 50:
                    break
    ok = bool(b) and not diffs and not miss
    return ok, dict(rows_new=len(a), rows_ref=len(b), steps=steps, columns=cols, missing_columns=miss,
                    first_diffs=diffs[:50], rule="IL0 (switches off) == Lock 2 check run, first %d steps" % steps)


# ------------------------------------------------------------------------------------------------ (b)
def gate(passes_csv, full_max=2.5, piece_max=1.1, lo=0.2):
    bad, n_on, n_hi = [], {"full": 0, "piece": 0}, {"full": 0, "piece": 0}
    for i, r in enumerate(rows(passes_csv)):
        kind = r["kind"]
        lim = full_max if kind == "full" else piece_max
        k, q = int(r["k"]), fnum(r.get("q_phi"))
        pre = r.get("phi_pre") or ""
        on = r.get("net_on") == "1"
        hi = r.get("g1_net_skipped") == "1"
        if on:
            n_on[kind] += 1
            if not (k >= 2 and pre not in PRE and q is not None and lo < q <= lim):
                bad.append(dict(row=i, why="net call outside the member range / pre-test", kind=kind, k=k, q=q, pre=pre))
        if hi:
            n_hi[kind] += 1
            if on or q is None or not q > lim:
                bad.append(dict(row=i, why="skip flag without q above the limit", kind=kind, k=k, q=q))
        clean = k >= 2 and r.get("cross_l") in ("0", "")
        if clean and pre not in PRE and q is not None and min(1.0, q) > lo and q > lim and not hi:
            bad.append(dict(row=i, why="above the limit, not flagged", kind=kind, k=k, q=q))
    return not bad, dict(n_net_calls=n_on, n_upper_skips=n_hi, limits=dict(full=full_max, piece=piece_max, lo=lo),
                         violations=bad[:50], n_violations=len(bad))


# ------------------------------------------------------------------------------------------------ (c)
def projection(zm_csv, tol=1e-12):
    worst, n, bad = {}, 0, []
    for r in rows(zm_csv):
        n += 1
        for f in FIELDS:
            m, s = fnum(r.get("mean_%s" % f)), fnum(r.get("rms_%s" % f))
            if m is None or s is None:
                continue
            v = abs(m) / s if s > 0 else (0.0 if m == 0 else math.inf)
            worst[f] = max(worst.get(f, 0.0), v)
            if v > tol:
                bad.append(dict(call=r.get("call"), field=f, mean_over_rms=v))
    return n > 0 and not bad, dict(n_calls=n, max_mean_over_rms=worst, tol=tol, violations=bad[:50])


# ------------------------------------------------------------------------------------------------ (d)
NEED = ("case", "v2kind", "h", "dt", "k", "third", "cell", "phase")


def records(root):
    import numpy as np
    bad, n = [], 0
    for p in sorted(glob.glob(os.path.join(root, "**", "r_*.npz"), recursive=True)):
        n += 1
        with np.load(p, allow_pickle=False) as z:
            sc = json.loads(str(z["_scalars"]))
        miss = [k for k in NEED if sc.get(k) is None]
        sha = sc.get("net_weights_sha256")
        if miss or not (isinstance(sha, str) and len(sha) == 64):
            bad.append(dict(file=p, missing=miss, net_sha=sha))
    return n > 0 and not bad, dict(n_records=n, violations=bad[:50], n_violations=len(bad), need=list(NEED))


# ------------------------------------------------------------------------------------------------ (e)
ALPHA_DOC = (-1.0 / 36.0, 0.25, 0.25, 0.5, -17.0 / 36.0, 1.0 / 6.0)
EW_OM0 = 0.3


FD_EPS_HAND = 2.220446049250313e-16 ** 0.5                     # sqrt(float64 machine epsilon)


def jf_hand(prob, u, v, t, rule):
    """J(u) v: 'exact' = prob.jvp; 'fd' = the forward difference [f(u + e v) - f(u)] / e, e = sqrt(eps_mach) (1 + |u|)/|v|
    (the definition of the scheme's jf 'fd' rule, restated; the scheme's own code is not called)"""
    if rule == "exact":
        return prob.jvp(u, v, t)
    nv = float(prob.norm(v))
    if nv == 0.0:
        return 0.0 * v
    e = FD_EPS_HAND * (1.0 + float(prob.norm(u))) / nv
    return (prob.f(u + e * v, t) - prob.f(u, t)) * (1.0 / e)


def alpha_hand(prob, S, u, h, t1, xp=None, jf="exact"):
    """(3/10) h |alpha(u)| by an INDEPENDENT path: the module docstring formula of rhem3 (not its ALPHA3 table, not its
    jitted alpha_parts kernel, not est_bound), with the problem's own operators (prob = the RAW problem, no ledger):
        alpha = -1/36 N_(n-2) + 1/4 N_(n-1) + 1/4 N_n + 1/2 h Ndot_n - 17/36 N_(n+1) + 1/6 h Ndot_(n+1),
        N = f - L u,  Ndot = J.f - L f  (f_t = 0 for these cases),  L = prob.Lmake(u) (L formed at u_k),
    J.f by the rule the estimate uses (jf: 'exact' = prob.jvp, 'fd' = jf_hand's restated forward difference), norm
    prob.norm.  History S: u, um, uq (u_n, u_(n-1), u_(n-2)); f, fm, fq; Jf (J.f at u_n)."""
    L = prob.Lmake(u)
    A = L.apply
    fu = prob.f(u, t1)
    Jfu = jf_hand(prob, u, fu, t1, jf)
    N_q = S["fq"] - A(S["uq"])
    N_m = S["fm"] - A(S["um"])
    N_n = S["f"] - A(S["u"])
    Nd_n = S["Jf"] - A(S["f"])
    N_1 = fu - A(u)
    Nd_1 = Jfu - A(fu)
    c = ALPHA_DOC
    alpha = c[0] * N_q + c[1] * N_m + c[2] * N_n + c[3] * h * Nd_n + c[4] * N_1 + c[5] * h * Nd_1
    return float(EW_OM0 * h * prob.norm(alpha))


def alpha(check_json, rtol=1e-8):
    """il_rec writes alpha_check.json: [{step, attempt, k, est_recorded, est_hand}] for the first full attempt"""
    ent = json.load(open(check_json, encoding="utf-8"))
    bad, worst = [], 0.0
    for e in ent:
        a, b = fnum(e.get("est_recorded")), fnum(e.get("est_hand"))
        r = abs(a - b) / max(abs(b), 1e-300) if (a is not None and b is not None) else math.inf
        worst = max(worst, r)
        if r > rtol:
            bad.append(dict(e, rel_diff=r))
    return bool(ent) and not bad, dict(n_passes=len(ent), max_rel_diff=worst, rtol=rtol, violations=bad,
                                       note="hand path: docstring formula, raw problem, the estimate's J.f rule restated "
                                            "(est_hand_exactjf = the same with exact J.f, record only); recorded: est_bound "
                                            "(alpha_parts + ALPHA3 + EWom[0], the shadow scheme)")


# ------------------------------------------------------------------------------------------------ cli
def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("bitident")
    a.add_argument("--new", required=True)
    a.add_argument("--ref", required=True)
    a.add_argument("--steps", type=int, default=2)
    g = sp.add_parser("gate")
    g.add_argument("--run", required=True)
    g.add_argument("--full-max", type=float, default=2.5)
    g.add_argument("--piece-max", type=float, default=1.1)
    g.add_argument("--lo", type=float, default=0.2)
    p = sp.add_parser("projection")
    p.add_argument("--run", required=True)
    p.add_argument("--tol", type=float, default=1e-12)
    r = sp.add_parser("records")
    r.add_argument("--root", required=True)
    e = sp.add_parser("alpha")
    e.add_argument("--run", required=True)
    e.add_argument("--rtol", type=float, default=1e-8)
    x = ap.parse_args(argv)
    try:
        if x.cmd == "bitident":
            ok, info = bitident(os.path.join(x.new, "passes.csv"), x.ref, x.steps)
            out = x.new
        elif x.cmd == "gate":
            ok, info = gate(os.path.join(x.run, "passes.csv"), x.full_max, x.piece_max, x.lo)
            out = x.run
        elif x.cmd == "projection":
            ok, info = projection(os.path.join(x.run, "zm", "zm_net_calls.csv"), x.tol)
            out = x.run
        elif x.cmd == "records":
            ok, info = records(x.root)
            out = x.root
        else:
            ok, info = alpha(os.path.join(x.run, "il", "alpha_check.json"), x.rtol)
            out = x.run
    except (OSError, KeyError, ValueError, IndexError) as ex:
        print("[il_checks] %s: input missing / unreadable: %s: %s" % (x.cmd, type(ex).__name__, ex), flush=True)
        return 2
    info.update(check=x.cmd, ok=bool(ok))
    wjson(os.path.join(out, "CHECK_%s.json" % x.cmd), info)
    print("[il_checks] %s %s" % (x.cmd, "PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 5


if __name__ == "__main__":
    sys.exit(main())
