"""cs_optcheck.py -- HERMES of this sweep vs wp16's HERMES (Sanaa 17 Nov: same options): every HERMES row.json of
RUN/solver/HERMES compared with the staged wp16 HERMES row (RUN/inputs/wp16_hermes_row.json) on the arm's settings:
arm, preset, substep_net, arm_diag.opts (callables by name), floor_knobs, preset_record, scheme_check, the net's
sha256.  Writes report/hermes_option_check.csv / .md (one line per run, the differing keys listed; the net sha may
differ only when the job names another net on purpose).
    python -B cs_optcheck.py --out RUN"""
import csv
import glob
import json
import os
import sys

KEYS = ("arm", "preset", "substep_net", "floor_knobs", "preset_record", "scheme_check")


def flat(row):
    o = {k: row.get(k) for k in KEYS}
    ad = row.get("arm_diag") or {}
    o["arm_diag.opts"] = {k: (v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else repr(v)[:40])
                          for k, v in (ad.get("opts") or {}).items()}
    o["net.sha256"] = (row.get("net") or {}).get("sha256")
    return o


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    out = argv[argv.index("--out") + 1]
    ref = flat(json.load(open(os.path.join(out, "inputs", "wp16_hermes_row.json"))))
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "solver", "HERMES", "*", "N*", "IL2", "row.json"))):
        r = flat(json.load(open(p)))
        diff = [k for k in ref if json.dumps(ref[k], sort_keys=True, default=str) != json.dumps(r[k], sort_keys=True,
                                                                                                   default=str)]
        rows.append(dict(run=os.path.relpath(os.path.dirname(p), out), differs=";".join(diff) or "none",
                         net_sha256=r["net.sha256"]))
    os.makedirs(os.path.join(out, "report"), exist_ok=True)
    with open(os.path.join(out, "report", "hermes_option_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ("run", "differs", "net_sha256"))
        w.writeheader()
        w.writerows(rows)
    n_bad = sum(1 for r in rows if r["differs"] != "none")
    with open(os.path.join(out, "report", "hermes_option_check.md"), "w") as fh:
        fh.write("HERMES options vs the wp16 HERMES row: %d runs, %d with a difference (%s)\n" % (
            len(rows), n_bad, sorted(set(r["differs"] for r in rows if r["differs"] != "none"))))
    print("[cs_optcheck] %d HERMES runs, %d differ" % (len(rows), n_bad), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
