"""cs7.py -- the Eref arms (Sanaa 17 Nov): HERM+Eref and HERMES+Eref on the stage-2 ladders, in RUN/eref/ (wp layout:
eref/solver/{HERM,HERMES}/<case>/N..../{plain,IL2}, eref/plan.json, eref/tables -> ../tables: the SAME references, V2
price tables and locked tables as the floor-only arms).  Runs = cs_solver_eref.py with CS_PIECE_EREF=on (everything
else = cs_solver.py), cs.py's packing / caps / markers (ids 'E_<arm>_<case>_N....').
    python -B cs7.py runs --out RUN          (arms CS_ARMS, default "HERM HERMES"; the net from WP_NET_ZM / _SHA256)"""
import json
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402


def eref_root(out):
    return os.path.join(out, "eref")


def tasks(out):
    lad = cs.rjson(os.path.join(out, "ladder.json"))
    E = eref_root(out)
    root = os.path.join(E, "solver")
    keep = tuple((os.environ.get("CS_ARMS") or "HERM HERMES").split())
    T, pt = [], []
    for c, d in lad["cases"].items():
        for N in d["N"]:
            for arm in ("HERM", "HERMES"):
                tid = "E_%s_%s_N%04d" % (arm, c, N)
                pt.append(dict(id="%s_%s_N%04d" % (arm, c, N), kind="solver", arm=arm, case=c, N=int(N)))
                if arm not in keep:
                    continue
                cmd, e = cs.solver_cmd(out, arm, c, N, root)
                cmd[2] = os.path.join(CODE, "cs_solver_eref.py")
                e["CS_PIECE_EREF"] = "on"
                T.append(cs.Task(tid, cmd, e, "solver", (), float(N) * (3 if arm == "HERMES" else 2),
                                 done=lambda c=c, N=N, arm=arm: bool(cs.rjson(os.path.join(cs.solver_dir(
                                     root, arm, c, N), "summary.json"), None))))
    cs.wjson(os.path.join(E, "plan.json"), dict(flows=sorted(lad["cases"]), tasks=pt,
                                                note="Eref arms (cs7.py): wp-layout plan in RUN/eref"))
    os.makedirs(E, exist_ok=True)
    tl = os.path.join(E, "tables")
    if not os.path.lexists(tl):
        os.symlink(os.path.join("..", "tables"), tl)
    for sub in ("inputs",):
        ln = os.path.join(E, sub)
        if not os.path.lexists(ln):
            os.symlink(os.path.join("..", sub), ln)
    return T


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("runs",))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cs.say("Eref arms: %s, net %s" % (os.environ.get("CS_ARMS") or "HERM HERMES", os.environ.get("WP_NET_ZM")))
    return cs.run_dag(a.out, tasks(a.out), int(os.environ.get("CS_NPROC", "10")), "eref runs")


if __name__ == "__main__":
    sys.exit(main())
