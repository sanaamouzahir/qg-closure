"""hl_bundle.py -- (copy of tgvh_bundle.py for HERMES-long, spec 6; the earlier files are unchanged) builds the delivery folder from the run root (tables and records only; NO
work/ (restart state, parts), no probes).   python -B repro_bundle.py --out ROOT --bundle DIR --log LOG.md
Writes DIR/{TGV_PengYang2018,KH_SanMaulik2018}/<run>/..., DIR/post/, DIR/REPORT.md, DIR/LOG.md, DIR/INDEX.csv,
DIR/SHA256SUMS (sha256 of every other file, relative paths)."""
import argparse
import csv
import hashlib
import os
import shutil
import sys

WHAT = [("_scalars.csv", "scalars every 0.01 (spec 6.1 / 6.5)"), ("_spectra.csv", "shell spectra (spec 6.2 / 6.6)"),
        ("_spectra_transverse.csv", "transverse spectra t=5 (spec 6.6, S&M Fig. 11)"),
        ("_sf.csv", "structure functions t=5 (spec 6.7)"), ("_planes.npz", "TGV planes y* = pi, x* = pi, line along x (spec 4.1)"), ("steps.npz", "truth recorder rec_steps Tier 1/2, every step"), ("truth_spectra.npz", "truth recorder spectra + Tier 3 at the samples"), ("truth_scalars.json", "grid_study scalars at the samples"), ("_truth_compare.csv", "rule 2 overlap with the stored truth (information only)"), ("solves.json", "GMRES iterations per shifted solve"), ("manifest.json", "truth recorder manifest"), ("tier3_static.npz", "Tier 3 static arrays"),
        ("_fields.npz", "KH faces and mid-planes (spec 6.8)"), ("_snap64.npz", "64^3 block-averaged snapshots (spec 4.4)"), ("_decay_fits.csv", "decay exponents (spec 4.5.3)"), ("_peaks.csv", "peaks (spec 4.5.4)"), ("_timestep.csv", "time-step error on the scalars"),
        ("case.json", "JAX-Fluids case file as run"), ("numerical_setup.json", "JAX-Fluids numerical setup as run"),
        ("run_info.json", "provenance: commits, sha256 of the driver, env"), ("DONE.json", "run record (6.9)"),
        ("_apparent_order.csv", "apparent order p(t) (spec 5.1)"), ("_errors.csv", "L2/Linf errors (spec 5.2)"),
        ("_tableI.csv", "Peng Table I check (5.3)"), ("_table1.csv", "S&M Table 1 check (5.4)"),
        ("pressure_reading.csv", "pressure-reading check (spec 3.2, TP8)"), ("REPORT.md", "report (spec 5.5)"),
        ("LOG.md", "run LOG"), ("PROVENANCE.txt", "deploy commit + sha256 of the deployed files")]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--provenance", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.bundle, exist_ok=True)
    for top in ("TGV", "KH", "post"):
        src = os.path.join(a.out, top)
        for dp, dns, fns in os.walk(src):
            dns[:] = [d for d in dns if d not in ("work", "steps")]
            for f in fns:
                if f.endswith((".tmp", ".tmp.npz", ".tmp.npy")) or f == "POST_LOCK":
                    continue
                s = os.path.join(dp, f)
                d = os.path.join(a.bundle, os.path.relpath(s, a.out))
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copy2(s, d)
    shutil.copy2(os.path.join(a.out, "REPORT.md"), os.path.join(a.bundle, "REPORT.md"))
    shutil.copy2(a.log, os.path.join(a.bundle, "LOG.md"))
    if a.provenance:
        shutil.copy2(a.provenance, os.path.join(a.bundle, "PROVENANCE.txt"))
    rows = []
    for dp, _, fns in os.walk(a.bundle):
        for f in sorted(fns):
            if f in ("INDEX.csv", "SHA256SUMS"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, a.bundle).replace(os.sep, "/")
            what = next((w for suf, w in WHAT if f.endswith(suf)), "")
            rows.append((rel, os.path.getsize(p), sha(p), what))
    rows.sort()
    with open(os.path.join(a.bundle, "INDEX.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "size_bytes", "sha256", "what"])
        w.writerows(rows)
    with open(os.path.join(a.bundle, "SHA256SUMS"), "w", newline="\n") as fh:
        for rel, _, h, _ in rows:
            fh.write("%s  %s\n" % (h, rel))
        fh.write("%s  INDEX.csv\n" % sha(os.path.join(a.bundle, "INDEX.csv")))
    tot = sum(r[1] for r in rows)
    print("bundle: %d files, %.3f GB" % (len(rows), tot / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
