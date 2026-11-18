"""cs12.py -- the sweep's HERMES RERUN with another net (Sanaa 17 Nov: the round-6 net b16x64, epoch 20), the HERM runs
reused.  Its own tree RUN/<tag>/ (wp layout): solver/HERMES = the new runs, solver/HERM -> ../../solver/HERM (the
floor-only HERM runs, read only), tables -> ../tables, inputs -> ../inputs, plan.json with both arms (the report pairs
HERMES(new net) with HERM).  The net comes from the job's environment (WP_NET_ZM / WP_NET_ZM_SHA256 = CS_NET_DIR /
CS_NET_SHA256, sha-checked by the slurm script); nothing about the net is hard-coded here.
  probe   the new net's memory: ONE short HERMES run (TGV 0.2, N 20, --max-steps 4) ALONE at cap CS_PROBE_MF (0.3); its
          allocator peak (row.json peak_memory) sets the packing: cap = max(0.085, 1.8 x peak / card), nproc =
          floor(0.9 card / (cap card + 512 MiB)), at most CS_NPROC_MAX (9) -> RUN/<tag>/packing.json (refused when the
          probe failed)
  fixed   (default) the packing given by the coordinator for a net of the SAME architecture as the measured one:
          CS_FIXED_PACKING "cap x nproc" (17 Nov: round-6 b16x64 = round 5's architecture, 2,829 params, 2,808 MAC/pt ->
          0.085 x 9), card-total checked -> packing.json
  runs    every HERMES task of ladder.json (cs.py's packing at the probed cap / nproc; cs9's card-total check and OOM
          retries), markers 'R_<tag>_HERMES_...'
    python -B cs12.py probe|fixed|runs --out RUN --tag TAG"""
import json
import math
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
import cs  # noqa: E402
import cs9  # noqa: E402

PROBE = ("TGVk0p2_64", 20, 4)


def tree(out, tag):
    return os.path.join(out, tag)


def link(src, dst):
    if not os.path.lexists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.symlink(src, dst)


def setup_tree(out, tag):
    T = tree(out, tag)
    link(os.path.join("..", "..", "solver", "HERM"), os.path.join(T, "solver", "HERM"))
    link(os.path.join("..", "tables"), os.path.join(T, "tables"))
    link(os.path.join("..", "inputs"), os.path.join(T, "inputs"))
    return T


def probe(out, tag):
    T = setup_tree(out, tag)
    pk = os.path.join(T, "packing.json")
    if cs.rjson(pk):
        cs.say("packing exists: %s" % cs.rjson(pk))
        return 0
    case, N, steps = PROBE
    root = os.path.join(T, "probe")
    cmd, e = cs.solver_cmd(out, "HERMES", case, N, root, max_steps=steps)
    os.environ["CS_MF_SOLVER"] = os.environ.get("CS_PROBE_MF", "0.3")
    cs.run_dag(out, [cs.Task("R_%s_probe" % tag, cmd, e, "solver", (), 1.0)], 1, "net memory probe (alone)")
    row = cs.rjson(os.path.join(cs.solver_dir(root, "HERMES", case, N, smoke=True), "row.json")) or {}
    peak = (row.get("peak_memory") or {}).get("peak_bytes_in_use")
    if not peak:
        cs.say("REFUSED: the memory probe gave no peak")
        return 2
    card = cs9.card_mib() * 2 ** 20
    cap = max(0.085, math.ceil(1000.0 * 1.8 * peak / card) / 1000.0)
    nproc = int(min(int(os.environ.get("CS_NPROC_MAX", "9")), math.floor(0.9 * card / (cap * card + 512 * 2 ** 20))))
    ok, need, lim = cs9.packing_ok(nproc, cap, card / 2 ** 20)
    rec = dict(peak_bytes=peak, card_bytes=card, cap=cap, nproc=nproc, check_ok=ok, need_mib=need, limit_mib=lim,
               net=os.environ.get("WP_NET_ZM"), net_sha256=os.environ.get("WP_NET_ZM_SHA256"),
               rule="cap = max(0.085, 1.8 peak / card); nproc = floor(0.9 card / (cap card + 512 MiB)), <= CS_NPROC_MAX")
    cs.wjson(pk, rec)
    cs.say("packing: %s" % rec)
    return 0 if ok and nproc >= 1 else 2


def fixed(out, tag):
    T = setup_tree(out, tag)
    pk = os.path.join(T, "packing.json")
    if cs.rjson(pk):
        cs.say("packing exists: %s" % cs.rjson(pk))
        return 0
    cap, nproc = os.environ.get("CS_FIXED_PACKING", "0.085x9").split("x")
    card = cs9.card_mib()
    ok, need, lim = cs9.packing_ok(int(nproc), float(cap), card)
    rec = dict(cap=float(cap), nproc=int(nproc), check_ok=ok, need_mib=need, limit_mib=lim, card_mib=card,
               net=os.environ.get("WP_NET_ZM"), net_sha256=os.environ.get("WP_NET_ZM_SHA256"),
               rule="fixed (coordinator 17 Nov: same architecture as the measured round-5 net, peak 1.51 GB)")
    cs.wjson(pk, rec)
    cs.say("packing: %s" % rec)
    return 0 if ok else 2


def runs(out, tag):
    T = setup_tree(out, tag)
    pk = cs.rjson(os.path.join(T, "packing.json"))
    if not (pk and pk.get("check_ok")):
        cs.say("REFUSED: no valid packing.json (run the probe first)")
        return 2
    os.environ["CS_MF_SOLVER"] = str(pk["cap"])
    lad = cs.rjson(os.path.join(out, "ladder.json"))
    root = os.path.join(T, "solver")
    tasks, pt = [], []
    for c, d in lad["cases"].items():
        for N in d["N"]:
            for arm in ("HERM", "HERMES"):
                pt.append(dict(id="%s_%s_N%04d" % (arm, c, N), kind="solver", arm=arm, case=c, N=int(N)))
            cmd, e = cs.solver_cmd(out, "HERMES", c, N, root)
            tasks.append(cs.Task("R_%s_HERMES_%s_N%04d" % (tag, c, N), cmd, e, "solver", (), 3.0 * N,
                                 done=lambda c=c, N=N: bool(cs.rjson(os.path.join(cs.solver_dir(root, "HERMES", c, N),
                                                                                   "summary.json"), None))))
    cs.wjson(os.path.join(T, "plan.json"), dict(flows=sorted(lad["cases"]), tasks=pt,
                                                note="HERMES rerun (net %s) + the reused HERM runs" % os.environ.get(
                                                    "WP_NET_ZM_SHA256")))
    return cs.run_dag(out, tasks, int(pk["nproc"]), "HERMES rerun %s, %d runs" % (tag, len(tasks)))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("probe", "fixed", "runs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    return {"probe": probe, "fixed": fixed, "runs": runs}[a.cmd](a.out, a.tag)


if __name__ == "__main__":
    sys.exit(main())
