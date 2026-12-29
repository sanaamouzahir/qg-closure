"""s8_lref_collect.py -- one row per s8_lref_phase run folder (end.json) -> runs.csv (all columns, 'not recorded' = empty).
    python -B s8_lref_collect.py OUT_CSV RUNDIR [RUNDIR ...]     (each RUNDIR searched for */end.json, any depth)"""
import csv
import glob
import json
import os
import sys

COLS = ("set", "run", "arm", "D", "mach_target", "V0", "courant", "courant_actual", "N", "dt", "t_f", "rung_status",
        "status", "t_reached", "full_steps_accepted", "steps_halved", "deepest_level", "counted_steps", "Nbar_k",
        "passes_total", "q_median", "q_p90", "q_max", "q_last_before_accept_median", "n_rejected_full",
        "share_rho_mean", "share_mom_mean", "share_E_mean", "eps_T", "eps_T_linf", "floor_l2", "C", "C_check",
        "C_start", "price_device", "n_f", "lref_setups", "lref_setup_wall_s", "lref_n_solve", "lref_n_apply",
        "a4_max_G_over_1pu_fd", "a4_max_G_over_1pu_exact", "a4_n", "wall_s", "err", "path")


def row(p, setname):
    e = json.load(open(p))
    r = e.get("rung", {})
    c = e.get("case", {})
    h = e.get("herm") or {}
    q = e.get("q") or {}
    w = e.get("work") or {}
    lr = e.get("lref") or {}
    a4 = e.get("a4") or []
    st = lr.get("setup") or {}
    out = dict(set=setname, run=os.path.basename(os.path.dirname(p)), arm=e.get("arm"), D=c.get("D"),
               mach_target=c.get("mach_target"), V0=c.get("V0"), courant=r.get("courant"),
               courant_actual=r.get("courant_actual"), N=r.get("N"), dt=r.get("dt"), t_f=r.get("t_f"),
               rung_status=r.get("status"), status=e.get("status"), t_reached=e.get("t_reached"),
               full_steps_accepted=h.get("full_steps_accepted"), steps_halved=h.get("steps_fell_back"),
               deepest_level=h.get("deepest_level"), counted_steps=h.get("counted_steps"), Nbar_k=h.get("Nbar_k"),
               passes_total=h.get("passes_total"), q_median=q.get("q_median"), q_p90=q.get("q_p90"),
               q_max=q.get("q_max"), q_last_before_accept_median=q.get("q_last_before_accept_median"),
               n_rejected_full=e.get("n_rejected_full"), share_rho_mean=e.get("share_rho_mean"),
               share_mom_mean=e.get("share_mom_mean"), share_E_mean=e.get("share_E_mean"), eps_T=e.get("eps_T"),
               eps_T_linf=e.get("eps_T_linf"), floor_l2=e.get("floor_l2"), C=w.get("C"),
               C_check=w.get("C_check_price_run"), C_start=w.get("C_start"),
               price_device=(w.get("device") or {}).get("device"), n_f=(e.get("counters") or {}).get("n_f"),
               lref_setups=(len(lr.get("setup_log") or []) if lr else None),
               lref_setup_wall_s=(sum(x.get("wall_s", 0) for x in lr.get("setup_log") or []) if lr else None),
               lref_n_solve=lr.get("n_solve"), lref_n_apply=lr.get("n_apply"),
               a4_max_G_over_1pu_fd=(max(x["fd_G_over_1pu"] for x in a4) if a4 else None),
               a4_max_G_over_1pu_exact=(max(x["exact_G_over_1pu"] for x in a4) if a4 else None), a4_n=len(a4) or None,
               wall_s=e.get("wall_s"), err=(e.get("err") or "")[:200], path=p)
    _ = st
    return out


def main(argv):
    outp, dirs = argv[0], argv[1:]
    rows = []
    for d in dirs:
        setname = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "**", "end.json"), recursive=True)):
            rows.append(row(p, setname))
    with open(outp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("%d rows -> %s" % (len(rows), outp))


if __name__ == "__main__":
    main(sys.argv[1:])
