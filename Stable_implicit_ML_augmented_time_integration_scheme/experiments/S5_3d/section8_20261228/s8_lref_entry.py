"""s8_lref_entry.py -- the Section 8 Stage 3 / Stage 4 entry points with the L_ref switch (s8_lref.py, spec 'third linear
part', 2.3).  ADDITIVE: s8_stage3.py / s8_stage4.py are imported and run unchanged.
    S8_LREF=''|off|a|b  python -B s8_lref_entry.py stage3|stage4 <phase> --out OUT [--task T] [--coef PATH]
S8_LREF unset / '' / 'off' (DEFAULT): nothing is installed; the run is s8_stage3.main / s8_stage4.main exactly (A3 intent:
  bit-identical to the locked entry point -- checked by the laptop smoke, REPORT_build.md (iv)).
S8_LREF = 'a' | 'b': s8_lref.install(variant) -- every linear part this process builds is L_ref of that variant (the
  S8_PART label of the plan is kept for the row names and recorded as the label only).  ONLY for laptop smokes until the
  spec's Phase A / B / C definitions arrive (the paste ended at section 2.4): refused inside Slurm, refused without the
  laptop test switch S8_TEST_NSCALE, refused for the 'pool' phase (its children are new processes without the hook).
  At exit the L_ref records of the process (reference state, kappa, symbol form wall, set-ups per (shift, dt)) are written
  to OUT/lref/lref_<pid>.json."""
import atexit
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _records(out):
    import s8_lref as LR
    recs = []
    for p in LR.STATE.get("probs", []):
        L = getattr(p, "_Lref", None)
        if L is not None:
            recs.append(dict(rec=L.rec, setup=L.setup_cost(), setup_log=L.setup_log, n_apply=L.n_apply,
                             n_solve=L.n_solve, part_label=getattr(p, "s8_part_label", None)))
    d = os.path.join(out, "lref")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "lref_%d.json" % os.getpid()), "w") as fh:
        json.dump(dict(variant=LR.STATE.get("installed"), argv=sys.argv, lrefs=recs), fh, indent=1, default=str)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("stage3", "stage4"):
        raise SystemExit("usage: s8_lref_entry.py stage3|stage4 <phase> --out OUT [...]")
    which, rest = argv[0], argv[1:]
    import s8_lref as LR
    v = LR.from_env()
    if v is not None:
        why = []
        if os.environ.get("SLURM_JOB_ID"):
            why.append("inside Slurm (Phase A / B / C not defined yet: spec paste truncated at 2.4)")
        if not os.environ.get("S8_TEST_NSCALE"):
            why.append("no laptop test switch S8_TEST_NSCALE")
        if rest and rest[0] == "pool":
            why.append("'pool' starts children as new processes without the hook")
        if why:
            raise SystemExit("s8_lref_entry: S8_LREF=%s refused: %s" % (v, "; ".join(why)))
        LR.install(v)
        import s8_linear as SL
        mk = SL.make_prob
        LR.STATE["probs"] = []

        def _reg(cx, part="lambda0"):
            p = mk(cx, part)
            LR.STATE["probs"].append(p)
            return p
        SL.make_prob = _reg
        if "--out" in rest:
            atexit.register(_records, rest[rest.index("--out") + 1])
    if which == "stage3":
        import s8_stage3 as M
    else:
        import s8_stage4 as M
    return M.main(rest)


if __name__ == "__main__":
    sys.exit(main())
