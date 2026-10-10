"""E27 lane O1: E25 BAND_VALIDATION_TODO (experiments/E25_e1_guard/spec/BAND_VALIDATION_TODO.md) with the NEW weights.

E25's own driver code (experiments/E25_e1_guard/code/e25_gpu.py + e25_guard.py, laptop version with the band, deployed
sha-stamped) runs every cell (E15 configuration on WENO-Z f: heaters arm g = items 1+3+5 + E1 guard 1e-3; blasts arm
gb, c = 1e-2; hot bump arm ii5g = u0 = u_n), with ONE change: the weight set.  The adopted set pe_run keeps E and P (so
the production 6c preconditioner is untouched); only EW_{n+1}, EW_n, EW_{n-1}, EW_d are swapped in memory after the jax
imports (wrapper around e25_guard.install, which E25's dispatch calls right after F._imports / G._imports).
Band arm from env O1_BAND = on (default) | off  -> results in results/BAND_on | results/BAND_off (separate dirs, so the
band-off twins never share a record id, checkpoint or steps folder with the band-on cells).
Entries (BAND_VALIDATION_TODO numbering):
  on : SMOKE|Q1a_128|x300|g (one step, wiring + weight swap checks), #1 NEW|H1_128|x1000|g, #2-4 REP|H1_128|x1000|g|r2..r4,
       #5 NEW|B2_64|x2|gb, #6 NEW|Q1a_128|x300|g, #7 NEW|H1_128|x450|g, #8 NEW|B2_128|x2|gb,
       #9 NEW|HOT_64|x200|ii5g, x1000, x3000
  off: SMOKE|Q1a_128|x300|g, #10 NEW|Q1a_128|x300|g, NEW|H1_128|x450|g, NEW|B2_128|x2|gb
References: E25/E15 REFCHK records are read from E25's results (read-only); hot bump: E25 own refs (50/100) and E16's.
Imports jax only inside --entry.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
ARM = os.environ.get("O1_BAND", "on")
assert ARM in ("on", "off"), ARM
RES = os.path.join(E27, "results", "BAND_" + ARM)
os.environ["E25_RES"] = RES
E25_CODE = os.path.join(EXP, "E25_e1_guard", "code")
E25_RES_REAL = os.path.join(EXP, "E25_e1_guard", "results")
sys.path.insert(0, E25_CODE)
import e25_gpu as B  # noqa: E402  (pure python at import; RES = results/BAND_<arm>)

assert B.RES == RES, (B.RES, RES)
GD, F, G, X = B.GD, B.F, B.G, B.X
SET_NAME = os.environ.get("O1_BAND_SET", "pe_run")
SET = json.load(open(os.path.join(E27, "results", "O1", "sets", SET_NAME + ".json")))
ENTRIES = {"on": ["SMOKE|Q1a_128|x300|g", "NEW|H1_128|x1000|g", "REP|H1_128|x1000|g|r2", "REP|H1_128|x1000|g|r3",
                  "REP|H1_128|x1000|g|r4", "NEW|B2_64|x2|gb", "NEW|Q1a_128|x300|g", "NEW|H1_128|x450|g",
                  "NEW|B2_128|x2|gb", "NEW|HOT_64|x200|ii5g", "NEW|HOT_64|x1000|ii5g", "NEW|HOT_64|x3000|ii5g"],
           "off": ["SMOKE|Q1a_128|x300|g", "NEW|Q1a_128|x300|g", "NEW|H1_128|x450|g", "NEW|B2_128|x2|gb"]}
SWAP = {}


def swap_weights():
    """pe_run: same E and P as production (asserted against the live module), new numerators."""
    import e8_formulas as FMm
    W8 = F.R.W8
    assert FMm.W is W8
    if SWAP.get("done"):
        return SWAP
    for k, nm in (("E", "ECO"), ("P", "PCO")):
        live = list(getattr(W8, nm))
        assert len(live) == len(SET[k]) and max(abs(a - b) for a, b in zip(live, SET[k])) <= 1e-15, (k, live, SET[k])
    SWAP["old"] = {nm: list(getattr(W8, nm)) for nm in ("WNP1", "WN", "WNM1", "WD")}
    W8.WNP1 = tuple(float(x) for x in SET["Wnp1"])
    W8.WN = tuple(float(x) for x in SET["Wn"])
    W8.WNM1 = tuple(float(x) for x in SET["Wnm1"])
    W8.WD = tuple(float(x) for x in SET["Wd"])
    SWAP.update(done=True, set=SET_NAME, new={nm: list(getattr(W8, nm)) for nm in ("WNP1", "WN", "WNM1", "WD")})
    return SWAP


_orig_install = GD.install


def install(Fm, state, c=None, band=None):
    out = _orig_install(Fm, state, c, band=(ARM == "on"))
    swap_weights()
    assert GD.BAND["on"] == (ARM == "on")
    return out


GD.install = install


def entries():
    return list(ENTRIES[ARM])


def next_entry():
    for e in entries():
        if B.done(e):
            st = str((B.load_row(e) or {}).get("status"))
            if e.startswith("SMOKE") and (B.load_row(e) or {}).get("verdict") != "pass":
                return ""
            if st.startswith("error") or st == "OOM":
                return ""
            continue
        return e
    return ""


def refchk_ok(case):
    try:
        return json.load(open(os.path.join(E25_RES_REAL, "entries", "REFCHK__%s.json" % case)))["row"]["status"] == "matched"
    except Exception:
        return False


def run_smoke_swap(cx, eid):
    row = F.march15(cx, "Q1a_128", 300, eid, 2, probe=True, arm="g")
    s = (row.get("steps") or [{}])[0]
    ok = bool(s.get("finite") is True and s.get("items") == [1, 3, 5] and s.get("e1_guard") is not None
              and s.get("guard_c") == 1e-3 and SWAP.get("done") and F.R.W8.WNP1 == tuple(SET["Wnp1"]))
    row.update({"smoke": True, "verdict": "pass" if ok else "fail", "swap": dict(SWAP),
                "step": {k: s.get(k) for k in ("stop_fired", "passes", "G0", "G_final_over_G0", "failed", "items",
                                              "guard_c", "finite", "band")},
                "criterion": "one step finite, items (1,3,5), guard fields present, c = 1e-3, weights swapped"})
    return row


def run_entry(eid):
    if B.done(eid):
        return
    kind, case = eid.split("|")[0], eid.split("|")[1]
    if kind != "SMOKE" and (B.load_row("SMOKE|Q1a_128|x300|g") or {}).get("verdict") != "pass":
        print("== %s refused: no smoke pass" % eid, flush=True)
        return
    if kind in ("NEW", "REP") and case != "HOT_64" and not refchk_ok(case):
        B.write(eid, {"status": "not_run:reference_unavailable"})
        return
    n = B.attempts_bump(eid, +1)
    if n > B.MAX_ATTEMPTS:
        B.write(eid, {"status": "not_run:attempts_exhausted", "attempts": n - 1})
        return
    if case == "HOT_64":
        G._imports()
        GD.install(F, "HOTCOND")
    else:
        F._imports()
        GD.install(F, F.PLAN[case]["state"])
        B.ensure_plan(case)
    assert F.jax.config.read("jax_enable_x64"), "float64 mandatory"
    F.log("start %s (job %s) band %s set %s" % (eid, os.environ.get("SLURM_JOB_ID"), ARM, SET_NAME))
    cx = G.make_ctx(case) if case == "HOT_64" else F.WK.Ctx(F.PLAN[case]["state"], F.PLAN[case]["grid"])
    X.CX = cx
    if kind == "SMOKE":
        row = F.guarded(run_smoke_swap, cx, eid)
    elif kind == "NEW" and case == "HOT_64":
        row = F.guarded(B.run_hot, cx, int(eid.split("|")[2][1:]), eid.split("|")[3], eid)
    elif kind == "REP":
        M, arm = int(eid.split("|")[2][1:]), eid.split("|")[3]
        p = B.ensure_plan(case)
        row = F.guarded(F.march15, cx, case, M, eid, p["K"] // M, set(p["err_intervals"][str(M)]), False, arm)
    elif kind == "NEW":
        row = F.guarded(F.run_new, cx, case, int(eid.split("|")[2][1:]), eid.split("|")[3])
    else:
        raise ValueError(eid)
    if row is None:
        B.attempts_bump(eid, -1)
        return
    row["guard_c"] = GD.GUARD["c"]
    row["band_on"] = GD.BAND["on"]
    row["band_rescue_solves"] = GD.BAND["rescue_solves"]
    row["weights_swap"] = dict(SWAP)
    B.write(eid, row, F.WK._py)


def main():
    a = sys.argv[1:]
    if "--entries" in a:
        print("\n".join(e.replace("|", "__") for e in entries()))
    elif "--next" in a:
        print(next_entry().replace("|", "__"))
    elif "--remaining" in a:
        print(sum(1 for e in entries() if not B.done(e)))
    elif "--entry" in a:
        eid = a[a.index("--entry") + 1].replace("__", "|")
        assert eid in entries(), eid
        run_entry(eid)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
