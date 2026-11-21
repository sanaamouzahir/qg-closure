"""r4_solver.py -- ONE run of the rules4 job (Sanaa 18 Nov) = cs_solver.py (unchanged: wp_solver -> nof / il_gen) with the
arm's rule changes installed in-process.  No existing file is edited.
    <jax py> -B r4_solver.py A1|A2|A3|A4 run --case C --N n --arm IL2|plain --out O --no-save --no-eps [--max-steps k]
Arms (env R4_* switches; defaults = the arm's production settings):
  A1  HERMES (round-5 champion), rules fixed, pieces stop on the floor:
        R4_FIX_CAPS=on   (i)  the capped IL2 arm (il_gen's GATE: q_phi <= 2.5 full steps, <= 1.1 pieces), NOT il_gen_nocap
        R4_FIX_FLOOR=D   (ii) piece_floor_reads 'D' (rhem4: pieces = rhem3._piece_v3; the floor on a net pass reads |D_k|)
        R4_FIX_RATE=on   (iii) r4_rules.install_rate_fix: a plain pass after a net pass rejects on q_d
  A2  A1 + R4_EREF=on (cs_eref.install: the cs11 / E11 Eref piece stop, the ruled e_ref source)
  A3  HERM + R4_EXIT=on, R4_BUDGET=<int>: r4_rules.install_exit_rule (full steps only), pieces on the floor
  A4  A3 + R4_EREF=on
Gate variants (r4.py gate): A1 with R4_FIX_CAPS=off R4_FIX_FLOOR=d R4_FIX_RATE=off (rate hook installed INERT) must
reproduce the sweep's HERMES records; A3 with R4_EXIT=off (exit hook installed INERT at R4_BUDGET) the sweep's HERM.
Writes into the run folder (record only): r4_run.json (arm, switches, LIVE caps / floor reads / hooks, counters),
r4_events.csv (rate-fix decision changes; exit-rule rejects or would-be rejects), eref_pieces.csv (R4_EREF=on)."""
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, CODE)
import cs_solver  # noqa: E402  (its sys.path set-up)

ARMS = {"A1": dict(who="HERMES", caps="on", floor="D", rate="on", eref="off", exit="off"),
        "A2": dict(who="HERMES", caps="on", floor="D", rate="on", eref="on", exit="off"),
        "A3": dict(who="HERM", caps=None, floor=None, rate=None, eref="off", exit="on"),
        "A4": dict(who="HERM", caps=None, floor=None, rate=None, eref="on", exit="on")}
GATE_CAPS = (2.5, 1.1)
BUILT = []


def settings(arm, env):
    """pure: the arm's switches with the R4_* env overrides; refuses inconsistent ones"""
    s = dict(ARMS[arm])
    for k, ek in (("caps", "R4_FIX_CAPS"), ("floor", "R4_FIX_FLOOR"), ("rate", "R4_FIX_RATE"), ("eref", "R4_EREF"),
                  ("exit", "R4_EXIT")):
        v = env.get(ek)
        if v not in (None, ""):
            s[k] = v
    if s["who"] == "HERMES":
        assert s["caps"] in ("on", "off") and s["floor"] in ("D", "d") and s["rate"] in ("on", "off"), s
        assert s["exit"] == "off", "the exit rule is a HERM arm (A3 / A4)"
    else:
        assert s["exit"] in ("on", "off"), s
        b = env.get("R4_BUDGET")
        assert b not in (None, "") and int(b) >= 2, "R4_BUDGET (int >= 2) is required for HERM arms (live or inert)"
        s["budget"] = int(b)
    assert s["eref"] in ("on", "off"), s
    return s


def arm_table(s):
    """HERMES: il_gen's IL2 arm table edited in-process (as il_gen_nocap does) BEFORE nof is imported"""
    import il_gen_nocap  # noqa: F401  (what wp_solver imports for HERMES; its edit is the baseline 'off' state)
    import il_gen as G
    A = G.K.DIAG_ARMS["IL2"]
    words = []
    if s["caps"] == "on":
        A["opts"] = dict(A["opts"], il_gate_full_max=GATE_CAPS[0], il_gate_piece_max=GATE_CAPS[1])
        A["il"] = dict(A["il"], il_gate_full_max=GATE_CAPS[0], il_gate_piece_max=GATE_CAPS[1])
        G._arm_checks = il_gen_nocap._orig_checks          # il_gen's own arm checks (caps as the arm table says)
        words.append("(i) gate caps ON (q_phi <= %g full, <= %g pieces; il_gen GATE, not il_gen_nocap)" % GATE_CAPS)
    if s["floor"] == "D":
        A["opts"] = dict(A["opts"], piece_floor_reads="D")
        A["expect"] = dict(A["expect"], **{"f3.piece_floor_reads": "D"})
        A["floor"] = "D"
        words.append("(ii) piece floor reads D")
    if s["rate"] == "on":
        words.append("(iii) plain pass after a net pass: reject reads q_d")
    if words:
        A["words"] = A["words"] + " | rules4 (Sanaa 18 Nov): " + "; ".join(words)
    return A


def install_all(sch, s):
    import r4_rules as RR
    live = dict(cls=type(sch).__name__)
    if s["who"] == "HERMES":
        il = getattr(sch, "il", {}) or {}
        live.update(il_gate=il.get("il_gate"), il_gate_full_max=il.get("il_gate_full_max"),
                    il_gate_piece_max=il.get("il_gate_piece_max"),
                    piece_floor_reads=(getattr(sch, "f3", {}) or {}).get("piece_floor_reads"))
        want_caps = GATE_CAPS if s["caps"] == "on" else (1e300, 1e300)
        if (live["il_gate_full_max"], live["il_gate_piece_max"]) != want_caps or live["piece_floor_reads"] != s["floor"]:
            raise RuntimeError("r4_solver: live settings %s differ from the arm's %s" % (live, s))
        RR.install_rate_fix(sch, mode=s["rate"])
        live["rate_fix"] = s["rate"]
    else:
        RR.install_exit_rule(sch, s["budget"], act=(s["exit"] == "on"))
        live["exit_rule"] = dict(act=s["exit"] == "on", budget=s["budget"], members="full steps only")
    if s["eref"] == "on":
        import cs_eref
        cs_eref.install(sch)
        live["eref_rule"] = sch.cs_eref_rule
    sch.r4_live = live
    BUILT.append(sch)
    print("[r4_solver] installed on %s: %s" % (type(sch).__name__, live), flush=True)
    return sch


def _opt(argv, k):
    return argv[argv.index(k) + 1] if k in argv else None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    arm, rest = argv[0], argv[1:]
    if arm not in ARMS:
        print("[r4_solver] first argument A1 | A2 | A3 | A4 (got %r)" % arm, flush=True)
        return 2
    s = settings(arm, os.environ)
    print("[r4_solver] arm %s settings %s" % (arm, s), flush=True)
    if s["who"] == "HERMES":
        arm_table(s)
    import nof_core as K
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3, *a, **kw):
        return install_all(b0(orig, cls, R3, *a, **kw), s)
    K.build_scheme_class = build_scheme_class
    rc = cs_solver.main([s["who"]] + rest)
    d = os.path.join(_opt(rest, "--out"), _opt(rest, "--case"), "N%04d" % int(_opt(rest, "--N")),
                     _opt(rest, "--arm") + ("_smoke" if _opt(rest, "--max-steps") else ""))
    if BUILT and os.path.isdir(d):
        import csv
        import r4_rules as RR
        n = RR.write_events(os.path.join(d, "r4_events.csv"), BUILT)
        if s["eref"] == "on":
            with open(os.path.join(d, "eref_pieces.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, ("t0", "h", "src", "e_piece", "stop"))
                w.writeheader()
                for x in BUILT:
                    w.writerows(getattr(x, "cs_eref_log", []))
        rec = dict(arm=arm, settings=s, rc=rc, n_schemes=len(BUILT), live=[x.r4_live for x in BUILT],
                   counters=[{k: v for k, v in x.v3cnt.items() if k.startswith(("r4_", "cs_"))} for x in BUILT],
                   n_events=n, env={k: os.environ.get(k) for k in sorted(os.environ) if k.startswith("R4_")},
                   net=os.environ.get("N2D3_NET"), net_sha256=os.environ.get("N2D3_NET_SHA256"))
        with open(os.path.join(d, "r4_run.json"), "w") as fh:
            json.dump(rec, fh, indent=1, default=str)
        print("[r4_solver] r4_run.json + r4_events.csv (%d events) -> %s" % (n, d), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
