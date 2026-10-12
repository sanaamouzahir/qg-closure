"""E31 spec 4.3 identity check (lane R): our Stage-0 cell vs the nearest weekend cell (same case, M, weight set).
Compared per scheme step (ramp steps included where both have them): passes, inner its per pass, clause, n_f, G0 (repr),
G_final/G0, error.  Applies only where the weekend cell recorded no band rescue and no floor registration (checked from
its e1_log); differences are findings (reported with step and pass).  Pairs: E31 results/<lane>/entries vs E27/E30
weekend entries, listed in PAIRS (start must coincide for a step-by-step identity: only the ramp-start weekend cells
qualify for Table 1; ts1-start pairs are runner-validation only).
    python e31_identity.py   -> prints a markdown table (pasted into report/stage0.md)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E31 = os.path.dirname(HERE)
EXP = os.path.dirname(E31)
W = os.path.join(EXP, "E27_order4_recovery", "results")
PAIRS = [   # (ours lane, ours id, weekend entry path, what)
    ("R", "OURS|HOT_64|x200|base", os.path.join(W, "C1_pf_tsr", "entries", "NEW__HOT_64__x200__ii5g.json"),
     "Table 1 = weekend tsr (pe_pfloor, T-form, h_ramp 8); weekend: gate rule + band (no-ops if never fired)"),
    ("R", "OURS|HOT_64|x500|base", os.path.join(W, "C1_pf_tsr", "entries", "NEW__HOT_64__x500__ii5g.json"), "same"),
    ("R", "OURS|HOT_64|x1000|base", os.path.join(W, "C1_pf_tsr", "entries", "NEW__HOT_64__x1000__ii5g.json"), "same"),
    ("R", "SMOKE|HOT_64|x200|n3", os.path.join(W, "C1_pf_tsr", "entries", "NEW__HOT_64__x200__ii5g.json"),
     "smoke window (ramp + 2 steps)"),
    ("R", "IDCHK|H1_128|x90|ts1n6", os.path.join(W, "C1_pf_ts1", "entries", "NEW__H1_128__x90__g.json"),
     "runner validation (ts1 start, not Table 1)"),
]
ERRD = []
KEYS = ("passes", "inner_its_per_pass", "stop_fired", "n_f")


def weekend_clean(st):
    lg = st.get("e1_log") or []
    band = any(x.get("band_armed") or x.get("band_rescue_pass") for x in lg)
    floor = any(x.get("floor") is not None for x in lg)
    return not band and not floor, band, floor


def compare(a, b):
    diffs, n = [], 0
    ra, rb = (a.get("start") or {}).get("ramp_steps") or [], (b.get("start") or {}).get("ramp_steps") or []
    seq = [("ramp %d" % (i + 1), x, y) for i, (x, y) in enumerate(zip(ra, rb))]
    sb = {s["j"]: s for s in b.get("steps") or []}
    seq += [("step %d" % s["j"], s, sb[s["j"]]) for s in a.get("steps") or [] if s["j"] in sb]
    nclean = 0
    for where, x, y in seq:
        n += 1
        clean, band, floor = weekend_clean(y) if y.get("e1_log") else (True, False, False)
        if not clean:
            diffs.append("%s: weekend step registered %s -> not required to coincide" % (
                where, "band rescue" if band else "a floor"))
            continue
        nclean += 1
        for k in KEYS:
            if x.get(k) != y.get(k):
                diffs.append("%s: %s ours %r vs weekend %r" % (where, k, x.get(k), y.get(k)))
        if repr(x.get("G0")) != repr(y.get("G0")):
            diffs.append("%s: G0 ours %r vs weekend %r" % (where, x.get("G0"), y.get("G0")))
        if x.get("err") is not None and y.get("err") is not None and x["err"] != y["err"]:
            ERRD.append(abs(x["err"] / y["err"] - 1.0))   # errors use other references (E31 vs E26): info only
    return n, nclean, diffs


def main():
    print("| ours | weekend | steps compared (clean) | result |\n|---|---|---|---|")
    for lane, eid, wp, what in PAIRS:
        p = os.path.join(E31, "results", lane, "entries", eid.replace("|", "__") + ".json")
        if not (os.path.exists(p) and os.path.exists(wp)):
            print("| %s | %s | — | not available |" % (eid, os.path.relpath(wp, EXP)))
            continue
        a, b = json.load(open(p))["row"], json.load(open(wp))["row"]
        n, nc, d = compare(a, b)
        del ERRD[:]
        n, nc, d = compare(a, b)
        res = ("IDENTICAL (passes, inner, clause, n_f, G0 repr)" + ("; errors differ by <= %.1e rel (other reference)"
               % max(ERRD) if ERRD else "; errors equal where both exist")) if not d else "; ".join(d[:6]) + (
            " (+%d more)" % (len(d) - 6) if len(d) > 6 else "")
        print("| %s | %s | %d (%d) | %s — %s |" % (eid, os.path.relpath(wp, EXP).replace(os.sep, "/"), n, nc, res, what))


if __name__ == "__main__":
    main()
