"""s2_tag_v2.py -- spec v2 section 5 (Sanaa 8 Dec 20:16): the piece records that already exist stay in their files and are
left out of training.  This writes a NEW, tagged copy of a record index or manifest csv (stage-1 record_index.csv,
b1_manifest.csv, a stage-2 s2_record_index.csv ...): every column kept as read, plus
    in_training          0 for a piece record (column 'level' == 'piece'), else 1 (an existing in_training 0 stays 0)
    in_training_reason   'v2: pieces excluded' for a piece record (else the existing reason, or '')
Nothing is deleted or overwritten: the output must be a new file, never the input.  Pure python.
    python -B s2_tag_v2.py --in INDEX.csv --out NEW.csv"""
import argparse
import csv
import hashlib
import json
import os
import sys

PIECES_OUT = "v2: pieces excluded"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tag(rows):
    out, n = [], dict(rows=0, pieces=0, in_training=0)
    for r in rows:
        r = dict(r)
        piece = (r.get("level") or r.get("s2_level") or "full") == "piece"
        was = str(r.get("in_training", "1")) not in ("0", "False", "false")
        r["in_training"] = int(was and not piece)
        r["in_training_reason"] = PIECES_OUT if piece else (r.get("in_training_reason") or "")
        n["rows"] += 1
        n["pieces"] += int(piece)
        n["in_training"] += r["in_training"]
        out.append(r)
    return out, n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out) or os.path.abspath(a.out) == os.path.abspath(a.inp):
        print("s2_tag_v2: REFUSED: %s exists or is the input (never overwritten)" % a.out)
        return 2
    with open(a.inp, newline="") as fh:
        rd = csv.DictReader(fh)
        cols = list(rd.fieldnames or [])
        rows = list(rd)
    out, n = tag(rows)
    cols += [c for c in ("in_training", "in_training_reason") if c not in cols]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    side = dict(n, input=os.path.abspath(a.inp), input_sha256=sha(a.inp), output=os.path.abspath(a.out),
                output_sha256=sha(a.out), rule="in_training 0 for level == piece (%s)" % PIECES_OUT)
    with open(a.out + ".json", "w") as fh:
        json.dump(side, fh, indent=1)
    print("s2_tag_v2: %d rows, %d pieces tagged out, %d in training -> %s" % (n["rows"], n["pieces"], n["in_training"], a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
