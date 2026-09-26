"""LOCAL: prove the refreshed p3_cases.py gives bit-identical results for the 15 already-run tries.

Compared, OLD (deployed bytes, from --old DIR) vs NEW (this folder), for every (family, try) of TGV, SLAB_iso,
SLAB_pres, KH, BLOBS:
  spec(fam, i) dicts (incl. ic_strings); case_name / lane_id / run_name(fam, 32) / kappa_law_string;
  ic_numpy on the 32^3, 64^3 cell centres and on a face grid (bitwise, np.array_equal);
  dt_limits and stiffness_ratio / max_mach at 32^3 (exact equality);
  DIAG constants.
Also: NEW build_case.py --check against each N32 run's setup/ (IDENTICAL expected).
Usage: python equiv_old_new.py --old <dir with the deployed p3_cases.py> --tgv <01_tgv numerical_setup.json>
"""
import argparse, importlib.util, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--tgv", required=True)
    a = ap.parse_args()
    O = load(os.path.join(a.old, "p3_cases.py"), "p3_old")
    Nw = load(os.path.join(HERE, "p3_cases.py"), "p3_new")
    diffs = []
    fams = ["TGV", "SLAB_iso", "SLAB_pres", "KH", "BLOBS"]
    assert list(O.FAMILIES) == fams, list(O.FAMILIES)
    s = np.linspace(0, 1, 33)
    A, B = np.meshgrid(s, s, indexing="ij")
    for fam in fams:
        if O.DIAG[fam] != Nw.DIAG[fam]:
            diffs.append(f"DIAG[{fam}]")
        for i in (1, 2, 3):
            so, sn = O.spec(fam, i), Nw.spec(fam, i)
            for k in set(so) | set(sn):
                if so.get(k) != sn.get(k):
                    diffs.append(f"spec[{fam},{i}].{k}")
            for fn in ("case_name", "lane_id", "kappa_law_string"):
                if getattr(O, fn)(fam, i) != getattr(Nw, fn)(fam, i):
                    diffs.append(f"{fn}({fam},{i})")
            if O.run_name(fam, 32) != Nw.run_name(fam, 32):
                diffs.append(f"run_name({fam},32)")
            for N in (32, 64):
                fo, fn_ = O.ic_on_grid(fam, N), Nw.ic_on_grid(fam, N)
                for k in fo:
                    if not np.array_equal(fo[k], fn_[k]):
                        diffs.append(f"ic_on_grid({fam},{N}).{k}")
                lo = O.dt_limits(fo, N, so["kappa0"]); ln = Nw.dt_limits(fn_, N, sn["kappa0"])
                if lo != ln:
                    diffs.append(f"dt_limits({fam},{i},{N})")
                if O.stiffness_ratio(fo, N, so["kappa0"]) != Nw.stiffness_ratio(fn_, N, sn["kappa0"]):
                    diffs.append(f"stiffness_ratio({fam},{i},{N})")
                if O.max_mach(fo) != Nw.max_mach(fn_):
                    diffs.append(f"max_mach({fam},{N})")
            Z = np.zeros_like(A)
            fo, fn_ = O.ic_numpy(fam, Z, A, B), Nw.ic_numpy(fam, Z, A, B)
            if any(not np.array_equal(fo[k], fn_[k]) for k in fo):
                diffs.append(f"ic_numpy face({fam})")
    for name in ("GAMMA", "R_GAS", "MU", "CV", "CP", "GRIDS", "KAPPA_EXP", "TGV", "SLAB", "SLAB_ISO_P0", "KH", "BLOBS"):
        if getattr(O, name) != getattr(Nw, name):
            diffs.append(f"const {name}")
    print("p3_cases OLD vs NEW differences for the 15 run tries:", diffs if diffs else "NONE (bitwise identical)")
    bad = []
    for fam in fams:
        for i in (1, 2, 3):
            case = Nw.case_name(fam, i)
            setup = os.path.join(P3, "cases", case, "runs", Nw.run_name(fam, 32), "setup")
            r = subprocess.run([sys.executable, os.path.join(HERE, "build_case.py"), "--tgv", a.tgv, "--case", case,
                                "--out", setup, "--check"], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            print(r.stdout.strip())
            if r.returncode != 0:
                bad.append(case)
    print("NEW build_case --check vs deployed N32 setups:", "ALL IDENTICAL" if not bad else f"MISMATCH {bad}")
    sys.exit(1 if diffs or bad else 0)


if __name__ == "__main__":
    main()
