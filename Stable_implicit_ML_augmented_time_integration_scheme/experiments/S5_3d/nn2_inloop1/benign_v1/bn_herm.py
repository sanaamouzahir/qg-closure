"""bn_herm.py -- ONE plain HERM run of the Stage A census (spec v1 §6) = cs_solver.py HERM (sweep labels) or
wp_solver.py HERM (the parents TGVL_64 / KHr_64), UNCHANGED, plus a record-only pass hook that writes the net's scalar
inputs 19..25 in RAW units for every full-step pass k >= 1 (G6 / C5 need them; the census has no net):
    19 log10 h   20 log10(sum_d 4 h kappa_max / dx_d^2 + 1e-300)   21 log10(h max_cells sum_i a_i / dx_i + 1e-12)
    22 log10 max(q_in, 1e-3), q_in = the plain rate q_k (no net: g7_q_in(k, 1, q, False) = q)
    23 k   24 member flag (0 full)   25 log2(dt / h)
computed with the scheme's OWN feature code (ml3d.g7.features.raw_consts / axis_speeds, il_net.extra_raw) on the
iterate u_k of the pass; kappa from sch.fields.kappa (the field the net's channel 15 uses), no ledger charge (record only).
    <jax py> -B bn_herm.py run --case C --N n --arm plain --out O --no-save --no-eps [--max-steps k]
Writes <O>/<case>/N<NNNN>/plain[_smoke]/bn_scalars.csv (step, solve, k, h, dt, ch19..ch25) and bn_herm.json
(settings record: preset, substep_net, exit rule, hook counts).  Everything else is the solver's own output."""
import csv
import json
import math
import os
import sys
import time

CODE = os.path.dirname(os.path.abspath(__file__))
INL = os.path.dirname(CODE)
S5 = os.path.dirname(INL)
for _d in (os.path.join(S5, "nn2_netonoff", "code"), os.path.join(INL, "code"), os.path.join(INL, "wp16"),
           os.path.join(INL, "cs16"), CODE):
    if _d not in sys.path:
        sys.path.insert(1, _d)

COLS = ("step", "solve", "k", "h", "dt", "ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25")
BOX = dict(rows=[], err=[], n_events=0, sch=None, h=None, dt=None)


def _opt(argv, k):
    for i, x in enumerate(argv):
        if x == k and i + 1 < len(argv):
            return argv[i + 1]
    return None


def make_hook(sch, rec, r0):
    from ml3d.g7 import features as F
    import il_net
    xp = sch.p.xp

    def hook(ev):
        r0(ev)                                           # the solver's own recorder first, unchanged
        try:
            if ev.get("ev") == "begin" and ev.get("kind") == "full":
                BOX["h"] = float(ev["h"])
                return
            if ev.get("ev") != "pass" or ev.get("kind") != "full" or int(ev.get("k", 0)) < 1:
                return
            BOX["n_events"] += 1
            u, h, k = ev["u"], float(BOX["h"]), int(ev["k"])
            q = ev.get("q")
            q = 1.0 if q is None else float(q)
            kap = sch.fields.kappa(u)
            vel = F.axis_speeds(u, sch.fields.g, xp)
            c = F.raw_consts(h, xp.max(kap), vel, sch.fields.dx, max(q, 1e-3), xp)
            dt = float(getattr(sch, "_bn_dt", None) or h)
            e = il_net.extra_raw(k, "full", dt, h)
            row = getattr(rec, "_last_row", None) or {}
            BOX["rows"].append(dict(step=row.get("step"), solve=row.get("solve"), k=k, h=h, dt=dt,
                                    ch19=float(c[0]), ch20=float(c[1]), ch21=float(c[2]), ch22=float(c[3]),
                                    ch23=float(e[0]), ch24=float(e[1]), ch25=float(e[2])))
        except Exception as ex:                          # noqa: BLE001  record only: never breaks the run
            if len(BOX["err"]) < 20:
                BOX["err"].append("%s: %s" % (type(ex).__name__, str(ex)[:300]))
    return hook


def install(K):
    inst0 = K.install

    def install_(sch, rec, *a, **kw):
        out = inst0(sch, rec, *a, **kw)
        s = out if out is not None else sch
        r0 = s.pass_hook
        s.pass_hook = make_hook(s, rec, r0)
        step0 = s.step

        def step(S, dt, tight=False):                    # dt for channel 25 (record only)
            s._bn_dt = float(dt)
            return step0(S, dt, tight=tight)
        s.step = step
        BOX["sch"] = s
        return out
    K.install = install_


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    case, N, out = _opt(argv, "--case"), int(_opt(argv, "--N")), _opt(argv, "--out")
    if _opt(argv, "--arm") != "plain":
        print("bn_herm: --arm plain only (Stage A is plain HERM)", flush=True)
        return 2
    import nof_core as K
    install(K)
    import cs_case as CC
    t0 = time.time()
    if case in CC.CASES:
        import cs_solver
        rc = cs_solver.main(["HERM"] + argv)
    else:
        import wp_solver
        rc = wp_solver.main(["HERM"] + argv)
    d = os.path.join(out, case, "N%04d" % N, "plain" + ("_smoke" if _opt(argv, "--max-steps") else ""))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "bn_scalars.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in BOX["rows"]:
            w.writerow(r)
    import nof
    sch = BOX["sch"]
    rec = dict(case=case, N=N, rc=rc, wall_s=time.time() - t0, n_scalar_rows=len(BOX["rows"]),
               n_pass_events=BOX["n_events"], hook_errors=BOX["err"],
               preset=getattr(nof, "PRESET", None), substep_net=nof.ARMS["plain"]["substep_net"],
               live_pass_net=(None if sch is None else getattr(sch, "pass_net", None) is not None),
               exit_rule="off: no acting exit rule in rhem3 (il_rec's is record only); plain HERM",
               solve_tol=os.environ.get("S5_SOLVE_TOL"))
    with open(os.path.join(d, "bn_herm.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    print("[bn_herm] %s N %d rc %s: %d scalar rows, %d hook errors" % (case, N, rc, len(BOX["rows"]),
                                                                       len(BOX["err"])), flush=True)
    if BOX["err"] and rc == 0:
        return 8                                         # the census needs the scalars: a hook failure is a task failure
    return rc


if __name__ == "__main__":
    sys.exit(main())
