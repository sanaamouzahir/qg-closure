"""cs_solver.py -- one HERM or HERMES run on a conduction-sweep case = wp16's wp_solver.py UNCHANGED (nof.py arm plain |
il_gen_nocap.py arm IL2, --no-save --no-eps, IL_REC_OFF=1, + the per-solve GMRES record), with three in-memory
extensions for the new labels (no existing file edited):
  1. the case wiring: cs_wire.wire() (ltj job 'cs' -> ljc's setup records) before g10p.wire;
  2. nof's window = the case's own W (setup record; nof.WINDOW is read at run time) and nof's --case choices extended
     (nof.main replaced in-process by a twin whose 'run' parser accepts the sweep labels; every other command refused);
  3. HERMES: arm IL2's case list (nof_core.DIAG_ARMS['IL2']['cases']) extended by the sweep labels.
The scheme, start, stop rules, net path, records and checks are wp_solver's / nof's / il_gen's own.
    <jax py> -B cs_solver.py HERM   run --case C --N n --arm plain --out O --no-save --no-eps [--max-steps k]
    <jax py> -B cs_solver.py HERMES run --case C --N n --arm IL2   --out O --no-save --no-eps [--max-steps k]
Env: as wp_solver (HERMES: N2D3_NET, N2D3_NET_SHA256, N2D3_V3_NET_STOP_READS=D, IL_REC_OFF=1, IL_DATA_ROOT) + LTJ_CASE_ROOT,
G10P_SRC_OUT / G10P_SRC_WORK = this sweep's reference OUT / WORK, G10P_PRICE_ROOT = this sweep's locked price tables."""
import argparse
import os
import sys
import traceback

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
for _d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(INL, "code"), os.path.join(INL, "wp16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)
import cs_wire  # noqa: E402
import cs_case as CC  # noqa: E402


def _opt(argv, k):
    for i, x in enumerate(argv):
        if x == k and i + 1 < len(argv):
            return argv[i + 1]
    return None


def nof_main_twin(nof):
    def main(argv=None):
        ap = argparse.ArgumentParser()
        sp = ap.add_subparsers(dest="cmd", required=True)
        r = sp.add_parser("run")
        r.add_argument("--case", required=True, choices=tuple(CC.CASES))
        r.add_argument("--N", type=int, required=True)
        r.add_argument("--arm", required=True, choices=tuple(nof.ARMS))
        r.add_argument("--out", default=None)
        r.add_argument("--max-steps", type=int, default=None)
        r.add_argument("--toy16", action="store_true")
        r.add_argument("--force", action="store_true")
        r.add_argument("--save-states", action="store_true")
        r.add_argument("--no-save", action="store_true")
        r.add_argument("--no-eps", action="store_true")
        a = ap.parse_args(argv)
        try:
            return nof.run(a)
        except nof.Refused as ex:
            nof.say("REFUSED: %s" % ex)
            return 2
        except Exception as ex:                                # noqa: BLE001
            nof.say("FAILED %s: %s\n%s" % (type(ex).__name__, ex, traceback.format_exc()))
            return 1
    return main


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    who, rest = argv[0], argv[1:]
    case = _opt(rest, "--case")
    if case not in CC.CASES:
        print("[cs_solver] --case %r is not a sweep case" % case, flush=True)
        return 2
    if who == "HERMES":
        import il_gen_nocap  # noqa: F401  (il_gen's arms registered BEFORE nof is imported)
    import nof_core as K
    if "IL2" in K.DIAG_ARMS:
        K.DIAG_ARMS["IL2"]["cases"] = tuple(K.DIAG_ARMS["IL2"]["cases"]) + tuple(CC.CASES)
    cs_wire.wire()
    W, rec = cs_wire.window_of(case)
    import nof
    nof.WINDOW = W
    nof.main = nof_main_twin(nof)
    print("[cs_solver] %s on %s: window %d h_RK3 (h %r), kappa0 %r (OUTSIDE the net's training range)" % (
        who, case, W, rec["h_rk3"], rec["kappa0"]), flush=True)
    import wp_solver
    return wp_solver.main(argv)


if __name__ == "__main__":
    sys.exit(main())
