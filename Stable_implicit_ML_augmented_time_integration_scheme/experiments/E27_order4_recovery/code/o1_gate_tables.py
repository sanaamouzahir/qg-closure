"""E27 O1 gate tables: E26's table code (e26_tables.py, read-only import) run on E26's comparator entries (fetched copy,
results/GATE/e26_comparators/entries) + the gate entries (results/GATE/entries), with the scheme UNPAUSED and the hot
bump arm = ii5g (u0 = u_n).  -> report/GATE_tables.md (+ GATE_status_auto.md), and the determinism quartet summary.
Usage: python o1_gate_tables.py"""
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
E27 = os.path.dirname(HERE)
EXP = os.path.dirname(E27)
GATE = os.path.join(E27, "results", "GATE")
sys.path.insert(0, os.path.join(EXP, "E26_linear_weights_fair", "code"))
import e26_tables as T  # noqa: E402

T.E.SCHEME_PAUSED = False
T.E.CASES["HOT_64"]["arm"] = "ii5g"
T.E.ARM_DESC["ii5g"] = ("hot bump: as 'i5g' but u0 = u_n (E16 arm ii, no predictor), items 1+3+5, E1 + guard 1e-3; "
                        "LINEAR weights; weight set from results/GATE/config.json")


def det_summary():
    L = ["\n## Determinism quartet (strong heater 128^3, 1000 h_RK3, 2 steps, fresh process each)\n",
         "| entry | XLA_FLAGS | status | per-step (G0, G/G0, passes, inner its, err) |", "|---|---|---|---|"]
    fp = {}
    for p in sorted(glob.glob(os.path.join(GATE, "entries", "DET__*.json"))):
        d = json.load(open(p))
        r = d["row"]
        fp[r.get("tag")] = r.get("fingerprint")
        L.append("| %s | %s | %s | %s |" % (d["entry_id"], d.get("xla_flags"), r.get("status"), r.get("fingerprint")))
    if "on1" in fp and "on2" in fp:
        L.append("\nflag ON pair bitwise equal: **%s**" % (fp["on1"] == fp["on2"]))
    if "off1" in fp and "off2" in fp:
        L.append("\nflag OFF pair bitwise equal: %s" % (fp["off1"] == fp["off2"]))
    return L


def main():
    if len(sys.argv) > 1:                              # optional: another gate results dir (e.g. GATE_T)
        global GATE
        GATE = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp(prefix="o1gate_")
    os.makedirs(os.path.join(tmp, "entries"))
    for src in (os.path.join(GATE, "e26_comparators", "entries"), os.path.join(GATE, "entries")):
        for p in glob.glob(os.path.join(src, "*.json")):
            if os.path.basename(p).startswith(("NEW__", "LOCK__")) and "e26_comparators" in src:
                continue                                   # E26's paused scheme cells (none expected) never mix in
            shutil.copy(p, os.path.join(tmp, "entries"))
    tag = os.path.basename(GATE.rstrip("/\\"))
    out = os.path.join(E27, "report", "%s_tables.md" % tag)
    sys.argv = ["e26_tables.py", tmp, out, os.path.join(E27, "report", "%s_status_auto.md" % tag)]
    T.main()
    s = open(out, encoding="utf-8").read()
    s = s.replace("# E26 tables", "# E27 O1 GATE tables (E26 table code; set %s; hot bump arm ii5g)" %
                  json.load(open(os.path.join(GATE, "config.json")))["set"], 1)
    s += "\n".join(det_summary()) + "\n"
    open(out, "w", encoding="utf-8", newline="\n").write(s)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
