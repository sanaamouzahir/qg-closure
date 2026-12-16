"""mk_r2_sources.py BASE_SOURCES RETRAIN_MANIFEST OUT_JSON RUN [RUN ...] -- the in-loop record sets as LAB sources of the 8 Dec
retrain (r2_src, unchanged): per RUN and d, RUN/r2_index_d<d>.csv in the lab index columns r2_src reads, and OUT_JSON =
BASE_SOURCES (the W_s2 retrain's own sources.json, every source and rule kept) + one lab source per (RUN, d).
  case     the out-of-loop case label of the run (inloop_datagen.ool_label_candidates, the one in the retrain manifest with
           role train / include 1), so in-loop records join their out-of-loop (d, case) group
  rung     "IL<N>_a<attempt>_l<level>": an in-loop pass is never the same pass as an out-of-loop record (net on vs net off)
  keep     include of the in-loop index (1 % label filter x cap x in_training); label_filter_ok = keep_label
  role     train; record_path_version = the in-loop record_path_version (new source: keep / label filter rules apply)
Nothing in RUN is rewritten except the two index files; never run where r2_index_d<d>.csv exists."""
import csv
import json
import os
import sys

from herm_hermes.training import inloop_datagen as G

COLS = ("rid", "case", "role", "rung", "n", "k", "level", "attempt", "q_phi", "dt", "sha256", "label_rule",
        "ustar_method", "ustar_residual_over_nu", "keep", "label_filter_ok", "in_training", "record_path_version",
        "step_file", "rec_file", "split", "inloop_case_key", "inloop_run")


def labels_in(path):
    with open(path, newline="") as fh:
        return {r["case"] for r in csv.DictReader(fh) if r["role"] == "train" and str(r["include"]) == "1"}


def main(base, retrain_manifest, out_json, runs):
    J = json.load(open(base))
    have = labels_in(retrain_manifest)
    names = {s["name"] for s in J["sources"]}
    for run in runs:
        man = json.load(open(os.path.join(run, "manifest.json")))
        lab_of = {}
        for r in man["runs"]:
            c = [x for x in G.ool_label_candidates(r) if x in have]
            if len(c) != 1:
                raise SystemExit("%s: out-of-loop label candidates in the retrain manifest: %s" % (r["run"], c))
            lab_of[r["run"]] = c[0]
        rows = list(csv.DictReader(open(os.path.join(run, "record_index.csv"), newline="")))
        by_d = {}
        for x in rows:
            by_d.setdefault(int(x["d"]), []).append(dict(
                rid="IL/%s/%s" % (os.path.basename(run.rstrip("/")), x["rid"]), case=lab_of[x["run"]], role="train",
                rung="IL%s_a%s_l%s" % (x["N"], x["attempt"], x["attempt_level"]), n=x["n"], k=x["k"], level="full",
                attempt=x["outcome"], q_phi=x["q_gate"], dt=x["dt"], sha256=x["index_sha256"], label_rule=x["label_rule"],
                ustar_method=x["ustar_method"], ustar_residual_over_nu=x["ustar_residual_over_nu"], keep=x["include"],
                label_filter_ok=x["keep_label"], in_training=1, record_path_version="inloop-v1",
                step_file=x["step_file"], rec_file=x["rec_file"], split=x["split"], inloop_case_key=x["case_key"],
                inloop_run=x["run"]))
        for d, lst in sorted(by_d.items()):
            p = os.path.join(run, "r2_index_d%d.csv" % d)
            if os.path.exists(p):
                raise SystemExit("%s exists" % p)
            with open(p, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(COLS), lineterminator="\n")
                w.writeheader()
                w.writerows(lst)
            nm = "IL_%s_d%d" % (os.path.basename(run.rstrip("/")), d)
            if nm in names:
                raise SystemExit("source %s already in %s" % (nm, base))
            J["sources"].append(dict(name=nm, kind="lab", root=os.path.abspath(run), d=d, index=os.path.basename(p),
                                     version="inloop-v1"))
            print("%s: %d rows, %d keep" % (nm, len(lst), sum(int(r["keep"]) for r in lst)))
    J["_note_inloop"] = "in-loop W_s2 records (hermes_inloop_datagen) added as lab sources by mk_r2_sources.py; base sources unchanged"
    json.dump(J, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
