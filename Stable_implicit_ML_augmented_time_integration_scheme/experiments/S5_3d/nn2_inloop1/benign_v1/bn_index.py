"""bn_index.py -- the record index of spec v1 §12 (one small CSV per set, one row per record, written at generation time)
and the checks that read ONLY the index: C8 (distribution vs §11, size bands, pass numbers), C9 (exclusions), C10
(splits / hashes), C11 (rounds carry the generating net's hash).  Pure python, no jax.
    python -B bn_index.py check --config CFG --index SET/index.csv [--round R] --out DIR     -> c8..c11 tables + rc
Writers append through IndexWriter (atomic rename per flush); every column of §12 is required (None allowed only where
the column says 'if any')."""
import argparse
import csv
import json
import os
import sys

COLS = ("case", "kappa0", "flow", "rung", "dt", "step_n", "level", "pass_k", "source", "round", "split", "twin_class",
        "twin_passes", "twin_reject_pass", "q_phi", "q_D", "q_d", "d_over_floor", "D_over_floor", "Dprev_over_floor",
        "net_prev", "ch19", "ch20", "ch21", "ch22", "ch23", "ch24", "ch25", "solve_tol", "ustar_residual_over_nu",
        "ustar_method", "fallback_last3", "seed", "arrays_sha256", "net_sha256", "nonconverged_attempt")
NULLABLE = {"twin_reject_pass", "q_D", "q_d", "Dprev_over_floor", "net_sha256"}


class IndexWriter:
    def __init__(self, path):
        self.path = path
        self.rows = []
        if os.path.isfile(path):
            with open(path, newline="") as fh:
                self.rows = list(csv.DictReader(fh))

    def add(self, **r):
        miss = [c for c in COLS if c not in r or (r[c] is None and c not in NULLABLE)]
        if miss:
            raise ValueError("index row lacks %s" % miss)
        self.rows.append({c: r[c] for c in COLS})

    def flush(self):
        tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for r in self.rows:
                w.writerow(r)
        os.replace(tmp, self.path)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def band_of(dof, cfg):
    for lo, hi, name in cfg["stage_c"]["bands"]:
        if dof is not None and float(lo) <= dof < float(hi):
            return name
    return "below"


def c8(rows, cfg):
    """distribution by case x class x source x round against §11 (FIT), size bands, pass numbers"""
    tol = float(cfg["checks"]["C8_tol"])
    want = cfg["quotas"]["fit_per_case_per_round"]
    got = {}
    for r in rows:
        if r["split"] != "FIT":
            continue
        k = (r["case"], r["twin_class"], r["source"], r["round"])
        got[k] = got.get(k, 0) + 1
    tab = []
    for (case, cls, src, rnd), n in sorted(got.items()):
        w = int(want.get(cls, 0))
        off = abs(n - w) / float(w) if w else None
        tab.append(dict(case=case, cls=cls, source=src, round=rnd, n=n, want=w, off=off,
                        ok=(off is not None and off <= tol)))
    bands, kk = {}, {}
    for r in rows:
        b = band_of(_f(r["d_over_floor"]), cfg)
        bands[(r["split"], r["source"], b)] = bands.get((r["split"], r["source"], b), 0) + 1
        kb = r["pass_k"] if int(r["pass_k"]) < 6 else ">=6"
        kk[(r["split"], r["source"], kb)] = kk.get((r["split"], r["source"], kb), 0) + 1
    populated = all(any(b == name and v > 0 for (sp, _s, b), v in bands.items() if sp == "FIT")
                    for _lo, _hi, name in cfg["stage_c"]["bands"])
    return tab, bands, kk, populated


def c9(rows, cfg):
    """no record below 2 floors, none from W, none above G4, none from the first steps, none from a piece"""
    lo = float(cfg["stage_c"]["min_d_over_floor"])
    g4 = float(cfg["gate"]["G4_q_upper"])
    drop = int(cfg["stage_b"]["drop_first_steps"])
    bad = []
    for i, r in enumerate(rows):
        why = []
        if (_f(r["d_over_floor"]) or 0.0) < lo:
            why.append("d below %g floors" % lo)
        if r["twin_class"] not in cfg["classes"]["eligible"]:
            why.append("twin class %s" % r["twin_class"])
        if (_f(r["q_phi"]) or 0.0) > g4:
            why.append("q_phi above G4")
        if int(r["step_n"]) < drop:
            why.append("first %d steps" % drop)
        if r["level"] != "full":
            why.append("piece")
        if why:
            bad.append(dict(row=i, why=why))
    return bad


def c10(rows, test_cases):
    step_split, bad, seen = {}, [], {}
    for i, r in enumerate(rows):
        key = (r["case"], r["rung"], r["step_n"], r["round"], r["source"])
        s0 = step_split.setdefault((r["case"], r["rung"], r["step_n"]), r["split"])
        if s0 != r["split"]:
            bad.append(dict(row=i, why="step in two splits (%s, %s)" % (s0, r["split"])))
        if r["case"] in test_cases and r["split"] in ("FIT", "SELECT"):
            bad.append(dict(row=i, why="TEST case in %s" % r["split"]))
        h = r["arrays_sha256"]
        if h in seen:
            bad.append(dict(row=i, why="duplicate hash with row %d" % seen[h]))
        seen[h] = i
        _ = key
    return bad


def c11(rows):
    return [dict(row=i, why="in-loop record without round / net hash") for i, r in enumerate(rows)
            if r["source"] == "in-loop" and (r["round"] in ("", "0", None) or not r.get("net_sha256"))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check",))
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config, encoding="utf-8"))
    rows = list(csv.DictReader(open(a.index, newline="")))
    labels = cfg["case_labels"]
    test_cases = {labels[f][repr(float(k))] for f, ks in cfg["split"]["TEST"].items() for k in ks}
    t8, bands, kk, pop = c8(rows, cfg)
    res = dict(n=len(rows), C8=dict(table=t8, ok=all(r["ok"] for r in t8) and pop, bands_populated=pop,
                                    bands={"|".join(map(str, k)): v for k, v in bands.items()},
                                    passes={"|".join(map(str, k)): v for k, v in kk.items()}),
               C9=c9(rows, cfg), C10=c10(rows, test_cases), C11=c11(rows))
    ok = res["C8"]["ok"] and not res["C9"] and not res["C10"] and not res["C11"]
    res["ok"] = ok
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "index_checks.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("index checks: C8 %s, C9 %d bad, C10 %d bad, C11 %d bad -> %s" % (
        res["C8"]["ok"], len(res["C9"]), len(res["C10"]), len(res["C11"]), "OK" if ok else "FAIL"))
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
