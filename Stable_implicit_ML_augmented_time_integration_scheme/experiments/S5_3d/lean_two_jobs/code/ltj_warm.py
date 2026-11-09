"""ltj_warm.py -- WARM-STARTED equal-error search for the IMEX comparators ARK3 and ARK4 ONLY (Sanaa, 9 Nov, option A).
RK3 / RK4 keep hfa.search's cold start exactly as it is (they sit on a jagged stability cliff, where the start point can
change the reported pair).  Pure python (no jax); installed in-process by ltj.py for the commands
`ltj.py ark3 ... --search-start warm` and `ltj.py cmp --scheme ark4 ... --search-start warm`.  hfa.py / foc.py are NOT
changed (their sha gates stay as stamped): hfa.search is swapped in the module for search_x below, so hfa.ark3 and
foc.cmp call it in place of the cold search.

NOT the --ark3-variant / --variant 'warm' of hfa / foc (warm-started STAGE SOLVES inside one ARK step): this is only where
the integer search over the step count N starts.  Every run is the same cold-variant run as before.

The answer is the same exact integer pair as the cold search: N* meets (err(N*) <= e) and N* - 1 misses (err > e, or
breaks), both MEASURED runs (never interpolated), plus the same local check run at N* - 2.  Only the probe path differs:
  known    every per-N run JSON already on disk for this case / scheme / norm / window (the cache; loaded through the
           caller's own E, the same code path as a cold probe) -- this is also the restart path: finished rungs keep
           their match JSON (the caller skips them) and in-progress probes are reused
  start    the nearest finished rung (same case, scheme, norm, window; smallest |log(e_prev / e)|) with an exact,
           monotone, non-breaking pair: N_guess = N*_prev (e_prev / e)^(1/p), p = 3 (ARK3) / 4 (ARK4), rounded and
           clamped to [1, nmax].  The guess is probed only when it lies strictly inside the bracket the cache already
           gives and that bracket is wider than NEAR (hi / lo); else the cached bracket is refined directly.
           No finished rung -> today's cold search, unchanged (hfa.search from the arm's N).
  bracket  nothing meets yet: up (the secant below, else the order-p estimate from the largest measured N), overshoot
           growing geometrically (x (1 + 0.002 * 2^k)), capped at nmax; nothing misses yet: down, symmetric, floor 1
  refine   inside (lo, hi): the log-log secant through the two measured completed runs closest to e in error (the
           bracket ends or a nearer pair; hfa's own secant formula), rounded and clamped to [lo + 1, hi - 1]; the
           midpoint when there is no such pair or when the last two refining probes fell on the same side; until
           hi - lo == 1.  (The bracketing steps use the same secant when it exists, else the order-p estimate.)
  guard    RECORD ONLY, never a stop: the warm pair is accepted only if it closed (hi - lo == 1), N* - 1 completed, and
           EVERY measured run (cache + probes) is consistent with it (no run above N* that misses / breaks, no run below
           N* - 1 that meets).  Otherwise the rung falls back to the cold search (hfa.search from the arm's N; the warm
           probes stay cached and are reused) and the record says why (warm_fallback)."""
import glob
import math
import os
import re

ORDER = {"ark3": 3, "ark4": 4}           # the formal orders (the guess exponent); RK3 / RK4: never warm (cold, unchanged)
NEAR = 1.1                               # a cached bracket with hi / lo <= NEAR is refined directly (guess not probed)
GROW = 0.002                             # bracketing overshoot x (1 + GROW 2^k)
RUN_RE = re.compile(r"^N(\d+)\.json$")


def meets(v, e):
    return bool(v[1]) and v[0] is not None and v[0] <= e


def guess_N(prev, e, p, nmax):
    """N*_prev (e_prev / e)^(1/p), rounded, clamped to [1, nmax]"""
    g = int(round(float(prev["N_star"]) * (float(prev["e_target"]) / float(e)) ** (1.0 / p)))
    return max(1, min(int(nmax), g))


def pick_prev(matches, e, window=None):
    """the nearest finished rung (|log e_prev / e| smallest; ties: the larger N_arm) whose pair is exact, monotone and
    not a break; None if there is none"""
    ok = []
    for m in matches:
        try:
            if window is not None and m.get("window_h_rk3") is not None and int(m["window_h_rk3"]) != int(window):
                continue
            if m.get("N_star") is None or m.get("N_star_minus_1") is None or m.get("non_monotone"):
                continue
            if m.get("broke_N_star_minus_1") or not str(m.get("verdict", "")).startswith("exact"):
                continue
            ep = float(m["e_target"])
            if not (ep > 0 and math.isfinite(ep)):
                continue
            ok.append((abs(math.log(ep / float(e))), -int(m.get("N_arm") or 0), m))
        except (KeyError, TypeError, ValueError):
            continue
    if not ok:
        return None
    ok.sort(key=lambda t: (t[0], t[1]))
    return ok[0][2]


def search_warm(E, e, N_guess, nmax, p, known, N_eq_dt, max_probes=30):
    """the warm search.  E(N) -> (err or None, completed) (cached, as hfa.search's E); known {N: (err, completed)} the
    runs already on disk.  Returns (record in hfa.search's schema, accepted, reason)."""
    e = float(e)
    pts = {int(n): (v[0], bool(v[1])) for n, v in known.items()}
    probes, sides, log = [], [], []
    state = {"new": 0}

    def ev(N):
        N = int(N)
        v = E(N)
        v = (v[0], bool(v[1]))
        if N not in pts:
            state["new"] += 1
        pts[N] = v
        if N not in [x[0] for x in probes]:
            probes.append((N, v[0], v[1]))
        return v

    def bracket():
        met = [n for n, v in pts.items() if meets(v, e)]
        hi = min(met) if met else None
        mis = [n for n, v in pts.items() if not meets(v, e) and (hi is None or n < hi)]
        return (max(mis) if mis else None), hi

    def fin_pos(v):
        return v[1] and v[0] is not None and v[0] > 0 and math.isfinite(v[0])

    def est():
        """the crossing N (real) from the log-log secant through the two measured completed runs closest to e in
        error; None if there are not two with a falling error"""
        c = sorted((abs(math.log(v[0] / e)), n, v[0]) for n, v in pts.items() if fin_pos(v))[:2]
        if len(c) < 2 or c[0][2] == c[1][2] or c[0][1] == c[1][1]:
            return None
        (_, n1, x1), (_, n2, x2) = c
        s_ = math.log(x2 / x1) / math.log(float(n2) / n1)
        return n1 * (e / x1) ** (1.0 / s_) if s_ < 0 else None

    lo0, hi0 = bracket()
    guess_used = False
    inside = (lo0 is None or N_guess > lo0) and (hi0 is None or N_guess < hi0)
    narrow = lo0 is not None and hi0 is not None and hi0 <= NEAR * lo0
    if inside and not narrow and N_guess not in pts:
        ev(N_guess)
        guess_used = True
        log.append("guess N %d probed" % N_guess)
    else:
        log.append("guess N %d not probed (%s)" % (N_guess, "cached bracket (%s, %s) narrower than %.2f" % (lo0, hi0, NEAR)
                                                   if narrow else "outside the cached bracket (%s, %s) / cached" % (lo0, hi0)))
    k_up = k_dn = 0
    closed = False
    for _ in range(max_probes):
        lo, hi = bracket()
        if lo is not None and hi is not None and hi - lo == 1:
            closed = True
            break
        if hi is None:                                   # nothing meets: up
            if lo is not None and lo >= nmax:
                break
            ref = [(n, v[0]) for n, v in pts.items() if fin_pos(v) and (lo is None or n <= lo)]
            n1, x1 = max(ref) if ref else (lo or N_guess, None)
            g = est() or (n1 * (x1 / e) ** (1.0 / p) if x1 else 2.0 * n1)
            N = max((lo or 0) + 1, int(math.ceil(g * (1.0 + GROW * 2 ** k_up))))
            k_up += 1
            N = min(N, int(nmax))
            if N in pts:
                break
        elif lo is None:                                 # nothing misses: down
            if hi <= 1:
                break
            x1 = pts[hi][0]
            g = est() or (hi * (x1 / e) ** (1.0 / p) if (x1 and x1 > 0) else hi / 2.0)
            N = min(hi - 1, int(math.floor(g * (1.0 - GROW * 2 ** k_dn))))
            k_dn += 1
            N = max(1, N)
            if N in pts:
                break
        else:                                            # refine inside (lo, hi)
            bis = len(sides) >= 2 and sides[-1] == sides[-2]
            x = None if bis else est()
            g = int(round(x)) if x is not None else (lo + hi) // 2
            N = min(hi - 1, max(lo + 1, g))
            if N in pts:                                 # cannot happen for a consistent bracket; be safe
                break
        v = ev(N)
        if lo is not None and hi is not None:
            sides.append(meets(v, e))
    lo, hi = bracket()
    if not closed and lo is not None and hi is not None and hi - lo == 1:
        closed = True
    if closed and lo >= 2 and pts[lo][1]:                # hfa.search's local check run at N* - 2 (same record)
        ev(lo - 1)
    for n in (hi, lo):                                   # the pair itself in the record (cached: no run)
        if n is not None:
            ev(n)
    out = dict(e_target=e, N_eq_dt=int(N_eq_dt), probes=[dict(N=n, err=x, completed=ok) for n, x, ok in sorted(probes)],
               n_probes=len(probes))
    nm = [dict(N=n, err=v[0], completed=v[1]) for n, v in sorted(pts.items()) if hi is not None and lo is not None and (
        (n > hi and not meets(v, e)) or (n < lo and meets(v, e)))]
    reason = None
    if hi is None:
        reason = "no measured run meets e = %.4g up to N = %d" % (e, nmax)
    elif lo is None:
        reason = "no measured run misses e = %.4g down to N = 1" % e
    elif not closed:
        reason = "did not close (probe cap %d): bracket (%d, %d)" % (max_probes, lo, hi)
    elif not pts[lo][1]:
        reason = "N* - 1 = %d breaks (left to the cold search)" % lo
    elif nm:
        reason = "measured runs NOT monotone around the pair (%d, %d): %s" % (hi, lo, nm)
    if hi is not None:
        out.update(N_star=hi, err_N_star=pts[hi][0])
    if lo is not None and hi is not None:
        out.update(N_star_minus_1=lo, err_N_star_minus_1=pts[lo][0], broke_N_star_minus_1=not pts[lo][1])
    out["non_monotone"] = bool(nm)
    out["non_monotone_runs"] = nm
    if reason is None:
        out["verdict"] = "exact: N* = %d meets (err %.4g <= %.4g), N* - 1 = %d misses (err %.4g)" % (
            hi, pts[hi][0], e, lo, pts[lo][0])
    else:
        out["verdict"] = "warm search not accepted: " + reason
    out["warm"] = dict(N_guess=int(N_guess), order_p=p, guess_probed=guess_used, cached_bracket=[lo0, hi0],
                       n_known_at_start=len(known), new_runs=state["new"], steps=log)
    return out, reason is None, reason


class Ctx(object):
    """where one process's runs and finished rungs live (the caller's own path functions)"""

    def __init__(self, scheme, case, norm, run_dir, match_glob, window, say, dry=False):
        if scheme not in ORDER:
            raise ValueError("warm search is for %s only, not %s" % (sorted(ORDER), scheme))
        self.scheme, self.case, self.norm, self.p = scheme, case, norm, ORDER[scheme]
        self.run_dir, self.match_glob, self.window, self.say, self.dry = run_dir, match_glob, window, say, dry

    def on_disk(self):
        if not os.path.isdir(self.run_dir):
            return []
        return sorted(int(m.group(1)) for m in (RUN_RE.match(f) for f in os.listdir(self.run_dir)) if m)

    def matches(self, load):
        out = []
        for p in sorted(glob.glob(self.match_glob)):
            if p.endswith((".error.json", ".attempts.json")):
                continue
            try:
                out.append(load(p))
            except Exception:                            # noqa: BLE001  an unreadable record is not a previous answer
                continue
        return out


def make_search_x(cold_search, ctx, load, max_probes_default=30):
    """the replacement of hfa.search for one process (ARK3 / ARK4 rungs only)"""

    def search_x(E, e, N0, nmax, max_probes=max_probes_default):
        disk0 = set(ctx.on_disk())

        def E2(N):
            if ctx.dry and int(N) not in disk0 and int(N) not in set(ctx.on_disk()):
                raise DryStop("DRY (LTJ_SEARCH_DRY=1): %s %s %s e %.4g: the search would now RUN N %d (not on disk)" % (
                    ctx.case, ctx.scheme, ctx.norm, e, int(N)))
            return E(N)
        prev = ctx.matches(load)
        pv = pick_prev(prev, e, ctx.window)
        tag = "%s %s %s rung N_arm %d (e %.4g)" % (ctx.case, ctx.scheme.upper(), ctx.norm, int(N0), e)
        if pv is None:
            ctx.say("[warm] %s: no finished rung of this case / scheme / norm yet -> COLD search (unchanged), start N %d"
                    % (tag, int(N0)))
            r = cold_search(E2, e, N0, nmax, max_probes)
            r.update(search_start="cold", search_start_reason="first rung: no previous answer",
                     new_runs=len([x for x in r.get("probes", []) if x["N"] not in disk0]))
            return r
        known = {}
        for n in sorted(disk0):
            try:
                known[n] = E2(n)
            except DryStop:
                raise
            except Exception as ex:                      # noqa: BLE001  unreadable: not known (a probe would rerun it)
                ctx.say("[warm] %s: cached N %d not readable (%s): ignored" % (tag, n, type(ex).__name__))
        g = guess_N(pv, e, ctx.p, nmax)
        ctx.say("[warm] %s: from rung N_arm %s (N* %s, e %.4g), p %d -> guess N %d; %d runs on disk" % (
            tag, pv.get("N_arm"), pv["N_star"], float(pv["e_target"]), ctx.p, g, len(known)))
        r, ok, why = search_warm(E2, e, g, nmax, ctx.p, known, N0, max_probes)
        r["warm"]["from"] = dict(N_arm=pv.get("N_arm"), arm_id=pv.get("arm_id"), N_star=pv["N_star"],
                                 e_target=pv["e_target"])
        if ok:
            r.update(search_start="warm", new_runs=r["warm"]["new_runs"])
            ctx.say("[warm] %s: N* %d (N*-1 %d) with %d new run(s): %s" % (tag, r["N_star"], r["N_star_minus_1"],
                                                                          r["new_runs"], " | ".join(r["warm"]["steps"])))
            return r
        ctx.say("[warm] %s: FALLBACK to the cold search (record only): %s" % (tag, why))
        c = cold_search(E2, e, N0, nmax, max_probes)
        warm_ns = set(x["N"] for x in r["probes"])
        c.update(search_start="cold", search_start_reason="warm fallback", warm_fallback=why,
                 warm_attempt=dict(probes=r["probes"], warm=r["warm"], verdict=r["verdict"]),
                 new_runs=len([x for x in c.get("probes", []) if x["N"] not in disk0 and x["N"] not in warm_ns])
                 + r["warm"]["new_runs"])
        return c
    return search_x


class DryStop(Exception):
    """dry run only (LTJ_SEARCH_DRY=1): the search reached a step count with no run on disk"""
