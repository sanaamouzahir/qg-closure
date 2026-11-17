"""cs_solver_eref.py -- cs_solver.py (unchanged) with the Eref piece stop (cs_eref.install) on every scheme this process
builds, when CS_PIECE_EREF=on; CS_PIECE_EREF=off (or unset) = cs_solver.py exactly (no hook installed).
    <jax py> -B cs_solver_eref.py HERM|HERMES run --case C --N n --arm plain|IL2 --out O --no-save --no-eps [--max-steps k]"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, CODE)
import cs_solver  # noqa: E402  (its sys.path set-up)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = (os.environ.get("CS_PIECE_EREF") or "off").strip()
    if mode not in ("on", "off"):
        print("[cs_solver_eref] CS_PIECE_EREF must be on|off (got %r)" % mode, flush=True)
        return 2
    if mode == "on":
        if argv and argv[0] == "HERMES":
            import il_gen_nocap  # noqa: F401  (il_gen's arm table before nof; as wp_solver does)
        import nof_core as K
        import cs_eref
        b0 = K.build_scheme_class

        def build_scheme_class(orig, cls, R3, *a, **kw):
            sch = b0(orig, cls, R3, *a, **kw)
            cs_eref.install(sch)
            print("[cs_solver_eref] Eref piece stop installed: %s" % sch.cs_eref_rule, flush=True)
            return sch
        K.build_scheme_class = build_scheme_class
    print("[cs_solver_eref] CS_PIECE_EREF=%s" % mode, flush=True)
    return cs_solver.main(argv)


if __name__ == "__main__":
    sys.exit(main())
