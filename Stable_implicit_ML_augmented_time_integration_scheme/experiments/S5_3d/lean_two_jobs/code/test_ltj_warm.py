"""test_ltj_warm.py -- laptop tests of the ARK3 / ARK4 warm-started search (ltj_warm.py; Sanaa 9 Nov, option A).
Pure python: hfa.search is the REAL function, read from this tree's hfa.py (ast; hfa's module imports need jax).
  1. synthetic monotone curves: target above and below the previous answer -> warm N* == cold N*, fewer new runs
  2. first rung (no finished rung on disk) -> the cold search, identical record
  3. cache hit: the runs on disk already bracket the target -> the guess is skipped, only the closing runs are new
  4. non-monotone measured runs -> cold fallback, recorded (warm_fallback), never an exception
  5. restart: a rung's match JSON on disk is a previous answer; probes on disk are reused (no rerun)
  6. job-1 task graph: --search-start warm on ARK3 / ARK4 only; job 2 unchanged; RK3 / RK4 refuse the flag
  7. REPLAY of the measured TGC_64 ARK3 / ARK4 probes of job 28252585 (cmp_logs, 8-9 Nov): the cold replay must
     reproduce the logged probe sequence; warm N* must equal cold N* on every finished rung, with fewer new runs
    python -B test_ltj_warm.py [--table]"""
import ast
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
S5 = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import ltj_warm as WS  # noqa: E402

OK = []


def check(name, cond):
    OK.append((name, bool(cond)))
    print("%s %s" % ("OK  " if cond else "FAIL", name))


def real_search():
    src = open(os.path.join(S5, "halves_fullT_vs_ark3", "code", "hfa.py"), encoding="utf-8").read()
    fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "search"][0]
    ns = {"math": math, "MAX_PROBES": 30}
    exec(compile(ast.Module([fn], []), "hfa.search", "exec"), ns)
    return ns["search"]


SEARCH = real_search()


class Disk(object):
    """hfa / foc's per-N run cache in a folder: E(N) runs (= evaluates curve) only when N%05d.json is absent"""

    def __init__(self, root, curve):
        self.run_dir = os.path.join(root, "runs")
        self.match_dir = os.path.join(root, "match")
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.match_dir, exist_ok=True)
        self.curve, self.ran, self.cache = curve, [], {}

    def E(self, N):
        N = int(N)
        if N in self.cache:
            return self.cache[N]
        p = os.path.join(self.run_dir, "N%05d.json" % N)
        if not os.path.exists(p):
            err, ok = self.curve(N)
            self.ran.append(N)
            json.dump(dict(N=N, completed=ok, err_T_rel_l2=err), open(p, "w"))
        r = json.load(open(p))
        self.cache[N] = (r["err_T_rel_l2"] if r["completed"] else None, bool(r["completed"]))
        return self.cache[N]

    def put_match(self, aid, N_arm, rec):
        d = os.path.join(self.match_dir, aid)
        os.makedirs(d, exist_ok=True)
        json.dump(rec, open(os.path.join(d, "C_N%04d.json" % N_arm), "w"))

    def ctx(self, scheme, logs):
        return WS.Ctx(scheme, "C", "rel_l2", self.run_dir, os.path.join(self.match_dir, "*", "C_N*.json"), 2000,
                      logs.append)


def power(C, p, nb=0, wiggle=0.0):
    return lambda N: ((C * N ** -p * (1.0 + wiggle * math.sin(N))), True) if N > nb else (None, False)


def jload(p):
    return json.load(open(p))


def rung(disk, sx, e, N_arm, nmax=8000, aid="arm"):
    m = sx(disk.E, e, N_arm, nmax)
    m.update(N_arm=N_arm, arm_id=aid, window_h_rk3=2000)
    disk.put_match(aid, N_arm, m)
    return m


def pair(m):
    return (m.get("N_star"), m.get("N_star_minus_1"))


# ---- 1. synthetic monotone curves, warm vs cold
# the local slope of the measured low-q curves is NOT the formal order (TGC_64: ARK3 -2.71, ARK4 -3.42 near N*)
for scheme, p in (("ark3", 2.71), ("ark4", 3.42)):
    curve = power(1.0, p, nb=20)
    targets = [curve(4000)[0] * 1.0007, curve(3300)[0] * 0.9991, curve(5200)[0] * 1.0003]   # 2nd above, 3rd below 1st
    with tempfile.TemporaryDirectory() as tc, tempfile.TemporaryDirectory() as tw:
        dc, dw = Disk(tc, curve), Disk(tw, curve)
        logs = []
        sw = WS.make_search_x(SEARCH, dw.ctx(scheme, logs), jload)
        for i, e in enumerate(targets):
            n0c, n0w = len(dc.ran), len(dw.ran)
            mc = rung(dc, SEARCH, e, 400 + i)
            mw = rung(dw, sw, e, 400 + i)
            newc, neww = len(dc.ran) - n0c, len(dw.ran) - n0w
            what = "first rung (cold)" if i == 0 else ("target above the previous answer" if i == 1 else
                                                       "target below the previous answer")
            check("%s synthetic %s: warm pair %s == cold pair %s" % (scheme, what, pair(mw), pair(mc)), pair(mw) == pair(mc))
            check("%s synthetic %s: exact verdict, N*-2 check run measured" % (scheme, what),
                  mw["verdict"].startswith("exact") and (mw["N_star_minus_1"] - 1) in [x["N"] for x in mw["probes"]])
            if i == 0:
                check("%s first rung: search_start cold, record = hfa.search's record" % scheme,
                      mw["search_start"] == "cold" and mw["probes"] == mc["probes"] and newc == neww)
            else:
                check("%s synthetic %s: search_start warm, no more new runs (%d <= %d)" % (scheme, what, neww, newc),
                      mw["search_start"] == "warm" and neww <= newc)

# ---- 2/3/5. cache hit + restart: the probes of an interrupted rung are on disk; its match JSON is not
curve = power(1.0, 3.0, nb=20)
with tempfile.TemporaryDirectory() as t:
    d = Disk(t, curve)
    logs = []
    sw = WS.make_search_x(SEARCH, d.ctx("ark3", logs), jload)
    e1 = curve(4000)[0] * 1.0007
    m1 = rung(d, sw, e1, 400)
    e2 = curve(3300)[0] * 0.9991
    for n in (3290, 3320):                               # an interrupted rung: two probes on disk around the answer
        d.E(n)
    ran0 = len(d.ran)
    m2 = rung(d, sw, e2, 401)
    new = d.ran[ran0:]
    check("cache hit: on-disk bracket (3290, 3320) is narrow -> guess not probed", m2["warm"]["guess_probed"] is False
          and m2["warm"]["cached_bracket"] == [3290, 3320])
    check("cache hit: warm pair == the cold pair on a fresh disk", pair(m2) == pair(SEARCH(Disk(tempfile.mkdtemp(), curve).E,
                                                                                         e2, 401, 8000)))
    check("cache hit: no on-disk run rerun (%s new)" % new, not (set(new) & {3290, 3320, 4000, 3999, 3998}))
    check("restart: the finished rung's match JSON is the previous answer", m2["warm"]["from"]["N_arm"] == 400)
    ran0 = len(d.ran)
    m2b = sw(d.E, e2, 401, 8000)                         # rerun of the same rung (a requeue after the probes): no run
    check("restart: the same rung again runs nothing (all cached), same pair", len(d.ran) == ran0 and pair(m2b) == pair(m2))

# ---- 4. non-monotone measured runs -> cold fallback (record only, never raises)
def bumpy(N):
    if N == 3600:                                        # a measured miss far ABOVE the answer
        return (1.0, True)
    return power(1.0, 3.0, nb=20)(N)


with tempfile.TemporaryDirectory() as t:
    d = Disk(t, bumpy)
    logs = []
    sw = WS.make_search_x(SEARCH, d.ctx("ark3", logs), jload)
    rung(d, sw, power(1.0, 3.0)(4000)[0] * 1.0007, 400)
    d.E(3600)                                            # on disk (e.g. from another rung)
    e2 = power(1.0, 3.0)(3300)[0] * 0.9991
    m = rung(d, sw, e2, 401)
    mc = SEARCH(Disk(tempfile.mkdtemp(), bumpy).E, e2, 401, 8000)
    check("non-monotone: falls back to cold (search_start cold, warm_fallback recorded)",
          m["search_start"] == "cold" and "NOT monotone" in m.get("warm_fallback", ""))
    check("non-monotone: the record is the cold search's answer (%s == %s)" % (pair(m), pair(mc)), pair(m) == pair(mc))
    check("non-monotone: logged as FALLBACK", any("FALLBACK" in x for x in logs))

# ---- warm search that cannot close -> cold fallback
with tempfile.TemporaryDirectory() as t:
    d = Disk(t, power(1.0, 3.0, nb=20))
    sw = WS.make_search_x(SEARCH, d.ctx("ark4", []), jload)
    rung(d, sw, power(1.0, 3.0)(4000)[0] * 1.0007, 400)
    m = sw(d.E, power(1.0, 3.0)(3300)[0], 401, 8000, max_probes=1)
    check("probe cap hit in the warm search -> cold fallback recorded, no exception",
          m["search_start"] == "cold" and "did not close" in m.get("warm_fallback", ""))


def refuses(scheme):
    try:
        WS.Ctx(scheme, "C", "rel_l2", "/x", "/x/*", 1, print)
    except ValueError:
        return True
    return False


check("RK3 / RK4 never warm: ltj_warm.Ctx refuses them", refuses("rk3") and refuses("rk4") and not refuses("ark4"))
check("guess formula: N*_prev (e_prev / e)^(1/p), clamped", WS.guess_N(dict(N_star=1000, e_target=8e-9), 1e-9, 3, 5000) ==
      2000 and WS.guess_N(dict(N_star=1000, e_target=8e-9), 1e-12, 3, 5000) == 5000 and
      WS.guess_N(dict(N_star=1000, e_target=1e-9), 1e3, 4, 5000) == 1)
check("pick_prev: nearest finished exact rung, skips non-monotone / breaks / other windows",
      WS.pick_prev([dict(N_star=5, N_star_minus_1=4, e_target=1e-9, verdict="exact", N_arm=1, window_h_rk3=2000),
                    dict(N_star=6, N_star_minus_1=5, e_target=2e-9, verdict="exact", N_arm=2, non_monotone=True),
                    dict(N_star=7, N_star_minus_1=6, e_target=2e-9, verdict="exact", N_arm=3, window_h_rk3=400),
                    dict(N_star=8, N_star_minus_1=7, e_target=2e-9, verdict="ARK3 breaks", N_arm=4,
                         broke_N_star_minus_1=True)], 2e-9, 2000)["N_arm"] == 1)

# ---- 7. REPLAY on the measured TGC_64 probes (job 28252585, rel l2 at T; cmp_logs 8-9 Nov)
ARK3 = {1821: 8.385173103223199e-08, 1300: 2.3007290726562602e-07, 929: 6.109831385543445e-07,
        663: 1.576443285246413e-06, 474: 3.9401450897949186e-06, 339: 9.739721417621634e-06,
        242: 2.4762845578152156e-05, 173: 6.753674404185055e-05, 157: 9.227773758341273e-05, 123: None, 112: None, 80: None,
        57: None, 9461: 6.773159438333351e-10, 9863: 6.050577954558562e-10, 9902: 5.986244637599608e-10,
        9906: 5.979699450592169e-10, 9905: 5.981334724141075e-10, 9904: 5.982970648877377e-10,
        9219: 7.266683610878055e-10, 9592: 6.525176069025703e-10, 9629: 6.457360254378488e-10,
        9632: 6.451909912289594e-10, 9633: 6.450093980875061e-10, 9631: 6.453726312300127e-10,
        8350: 9.515053297599338e-10, 8699: 8.509660195659687e-10}
ARK3_LOGGED = {1821: [1821, 9461, 9863, 9902, 9906, 9905, 9904], 1300: [1300, 9219, 9592, 9629, 9632, 9633, 9631]}
ARK3_EQDT = [1821, 1300, 929, 663, 474, 339, 242, 173, 157, 123, 112, 80, 57]   # hfa.ark3 runs every arm N first
ARK4 = {1821: 2.3889567113883787e-08, 6226: 4.146219576407866e-10, 5572: 6.098008061555311e-10,
        5603: 5.982044798622933e-10, 5604: 5.978350679624876e-10, 5602: 5.985741943449227e-10,
        1300: 6.605994717339894e-08, 6082: 4.498903800771877e-10, 5440: 6.624617296112145e-10,
        5482: 6.450966167003099e-10, 5481: 6.45503325438821e-10, 5480: 6.459103625501079e-10,
        929: 1.7370779567455807e-07, 5491: 6.414505657849044e-10, 5038: 8.627561394942712e-10,
        5075: 8.413679929870478e-10, 5074: 8.41937152300145e-10, 5073: 8.425068216247573e-10,
        663: 4.3611279851627467e-07, 3233: 3.830275919685757e-09}
ARK4_LOGGED = {1821: [1821, 6226, 5572, 5603, 5604, 5602], 1300: [1300, 6082, 5440, 5482, 5481, 5480],
               929: [929, 5491, 5038, 5075, 5074, 5073]}
# the arm's g10_plain errors at T (rel l2): only rounded in the log; the replay uses the interval in which the REAL
# hfa.search reproduces the logged probe sequence of BOTH comparators (and the printed 4-digit verdict), at both ends
E_ARM = {1821: (5.9797e-10, 5.9800e-10), 1300: (6.4515e-10, 6.4518e-10), 929: (8.4155e-10, 8.4168e-10)}
WALL_RATE = {"ark3": 8119.13 / 9906, "ark4": 7509.85 / 5604}          # s per step (measured, N* runs)


def table_E(tab, interp):
    Ns = sorted(n for n, v in tab.items() if v is not None)
    nb = max([n for n, v in tab.items() if v is None] or [0])

    def E(N):
        if N in tab:
            return (tab[N], tab[N] is not None)
        if N <= nb:
            return (None, False)
        lo = max([n for n in Ns if n < N] or [None]) if any(n < N for n in Ns) else None
        hi = min(n for n in Ns if n > N) if any(n > N for n in Ns) else None
        interp.add(N)
        if lo is None or hi is None:
            n1 = lo if hi is None else hi
            return (tab[n1] * (float(n1) / N) ** 3, True)
        t = math.log(float(N) / lo) / math.log(float(hi) / lo)
        return (math.exp(math.log(tab[lo]) + t * (math.log(tab[hi]) - math.log(tab[lo]))), True)
    return E


rows = []
for scheme, tab, logged, eqdt in (("ark3", ARK3, ARK3_LOGGED, ARK3_EQDT), ("ark4", ARK4, ARK4_LOGGED, [])):
    for side in (0, 1):
        interp = set()
        Et = table_E(tab, interp)
        with tempfile.TemporaryDirectory() as tc, tempfile.TemporaryDirectory() as tw:
            dc, dw = Disk(tc, Et), Disk(tw, Et)
            for n in eqdt:
                dc.E(n)
                dw.E(n)
            sw = WS.make_search_x(SEARCH, dw.ctx(scheme, []), jload)
            for N_arm in sorted(logged, reverse=True):
                e = E_ARM[N_arm][side]
                i0c, i0w = len(dc.ran), len(dw.ran)
                interp.clear()
                mc = rung(dc, SEARCH, e, N_arm, nmax=4 * 29130)
                ic = set(interp)
                interp.clear()
                mw = rung(dw, sw, e, N_arm, nmax=4 * 29130)
                iw = set(interp)
                newc, neww = dc.ran[i0c:], dw.ran[i0w:]
                order = [x for x in [p_["N"] for p_ in mc["probes"]]]
                check("replay %s rung N %d (e %.6g): cold replay = the logged probes, no interpolated value" % (
                    scheme.upper(), N_arm, e), sorted(order) == sorted(logged[N_arm]) and not ic)
                check("replay %s rung N %d (e %.6g): warm N* %s == cold N* %s (pair %s)" % (
                    scheme.upper(), N_arm, e, mw.get("N_star"), mc.get("N_star"), pair(mw)), pair(mw) == pair(mc))
                if mw["search_start"] == "warm":
                    check("replay %s rung N %d: the warm pair and N*-2 are MEASURED runs (not interpolated)" % (
                        scheme.upper(), N_arm), not ({mw["N_star"], mw["N_star_minus_1"], mw["N_star_minus_1"] - 1} & iw))
                    check("replay %s rung N %d: fewer new runs warm %d < cold %d" % (
                        scheme.upper(), N_arm, len(neww), len(newc)), len(neww) < len(newc))
                h = lambda ns: sum(WALL_RATE[scheme] * n for n in ns) / 3600.0          # noqa: E731
                if side == 0:
                    rows.append((scheme.upper(), N_arm, mc["N_star"], mw["N_star"], len(newc), len(neww), h(newc), h(neww),
                                 mw["search_start"], newc, neww, sorted(iw)))

print("\nREPLAY TGC_64 rel l2 (job 28252585 measured runs; e = lower end of the allowed interval; both ends checked)")
print("%-5s %6s %7s %7s %6s %6s %7s %7s  %-5s  cold new runs | warm new runs [interpolated]" % (
    "comp", "rung N", "cold N*", "warm N*", "cold#", "warm#", "cold h", "warm h", "start"))
for r in rows:
    print("%-5s %6d %7d %7d %6d %6d %7.1f %7.1f  %-5s  %s | %s %s" % r)
bad = [n for n, c in OK if not c]
print("\n%s (%d checks)" % ("ALL OK" if not bad else "FAILED: %s" % bad, len(OK)))
sys.exit(1 if bad else 0)
