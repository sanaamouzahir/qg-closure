"""wp_solver.py -- one HERM or HERMES run of the work-precision job = the in-loop eval command UNCHANGED (il5.slurm
one_run: nof.py run --arm plain | il_gen_nocap.py run --arm IL2, --no-save --no-eps, IL_REC_OFF=1), plus the per-solve
GMRES record (wp_solvek, record only): nof_core.build_scheme_class is wrapped in-process so the case's problem gets the
take() capture when the scheme is built; after the run solves_k.csv (+ _check.json against the row's ledger) is written
into the run's own folder.  No existing file is edited.
    <jax py> -B wp_solver.py HERM   run --case C --N n --arm plain --out O --no-save --no-eps [--max-steps k]
    <jax py> -B wp_solver.py HERMES run --case C --N n --arm IL2   --out O --no-save --no-eps [--max-steps k]
Env as il5.slurm one_run (HERMES: N2D3_NET = the stamped zero-mean net, N2D3_NET_SHA256, N2D3_V3_NET_STOP_READS=D,
IL_REC_OFF=1, IL_DATA_ROOT)."""
import json
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
SI = os.path.dirname(os.path.dirname(S5))
for _d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(INL, "code"), CODE):
    if _d not in sys.path:
        sys.path.insert(0, _d)
while SI in sys.path:
    sys.path.remove(SI)
sys.path.insert(0, SI)
import wp_solvek as SK  # noqa: E402

BOX = {"case": None}


def _opt(argv, k, default=None):
    for i, x in enumerate(argv):
        if x == k and i + 1 < len(argv):
            return argv[i + 1]
    return default


def hook(K):
    b0 = K.build_scheme_class

    def build_scheme_class(orig, cls, R3, *a, **kw):
        case = a[0] if a else kw.get("case")
        if case is not None and getattr(case, "prob", None) is not None:
            SK.install(case.prob)
            BOX["case"] = case
        return b0(orig, cls, R3, *a, **kw)
    K.build_scheme_class = build_scheme_class


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    who, rest = argv[0], argv[1:]
    if who not in ("HERM", "HERMES"):
        print("wp_solver: first argument HERM | HERMES", flush=True)
        return 2
    print("[wp_solver] START %s %s pid %d %s" % (who, " ".join(rest), os.getpid(), time.strftime("%F %T")), flush=True)
    if who == "HERMES":
        import il_gen_nocap  # noqa: F401  (edits il_gen's arm table before nof is imported)
        import il_gen as G
        K = G.K
    else:
        import nof_core as K
    hook(K)
    SK.reset(start_calls=1)
    if who == "HERMES":
        rc = G.main(rest)
    else:
        import nof
        rc = nof.main(rest)
    case = BOX["case"]
    if case is not None:
        SK.flush(case.prob)
    SK.stop()
    rs = SK.rows()
    out, cname, N = _opt(rest, "--out"), _opt(rest, "--case"), int(_opt(rest, "--N"))
    arm = _opt(rest, "--arm") + ("_smoke" if _opt(rest, "--max-steps") else "")
    d = os.path.join(out, cname, "N%04d" % N, arm)
    if case is None:
        print("[wp_solver] no scheme was built in this process (rc %s; skipped as done?): no solves_k written" % rc,
              flush=True)
        return rc
    try:
        row = json.load(open(os.path.join(d, "row.json")))
        led = row.get("ledger") or {}
        st = (row.get("ledger_by_comp") or {}).get("start") or {}
        chk = SK.check(rs, led, st)
    except (OSError, ValueError) as ex:
        chk = dict(ok=False, error="row.json unreadable: %s" % ex)
    chk.update(rc=rc, n_records=len(rs), take_calls=max([r["take_call"] for r in rs], default=-1) + 1)
    p = SK.write(d, rs, chk)
    print("[wp_solver] %s: %d solve records (check ok %s) -> %s; rc %s" % (who, len(rs), chk.get("ok"), p, rc), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
