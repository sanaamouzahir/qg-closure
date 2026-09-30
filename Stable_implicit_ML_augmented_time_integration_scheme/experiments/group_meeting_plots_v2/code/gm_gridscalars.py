"""Grid-convergence scalar histories, one PNG per quantity (all-folder rule, Sanaa 2026-09-30).

    python gm_gridscalars.py --key Q1 --out <dir>/convergence

Replaces the mixed-quantity grid_reldiff_<lane> figure: for every scalar that figure used (centre rho and T, max
alpha_v, R_s, max Mach for P2; max T, min rho, max Mach, r_hi, r_lo for P1; the P3 grid-test columns for TGV / KH / SLAB /
BLOBS), q(t) on every grid on the same axes, one PNG per quantity: grid_<q>_<lane>.png.  Every panel is ONE quantity and
only the grid varies.
The numbers come from the SAME code path as grid_reldiff (experiments/convergence_plots/code/grid_plots.py do_p1 / do_p2 /
do_p3, imported read-only, unmodified): its reldiff(q_f, q_c) calls are wrapped so the raw (q_f, q_c) pairs travel with
each series, and its fig_reldiff is replaced by the per-quantity drawing below; fig_ratio and the BLOBc t50 / t_last /
M_cold figures are skipped (not mixed; they stay as they are in the folders).  All source checks of grid_plots (L003
check_equal against the csv tables) run unchanged and fail loud.  Figures are saved with the runplots conventions
(conv_common.save: header, definitions block, undefined symbol = error) into <out>/../_gridscalars/{png,pdf,json}; the
PNGs are then copied (sha-checked) to <out>, the sidecars to <out>/../json.
"""
import argparse
import hashlib
import os
import shutil
import sys

HOME = os.path.expanduser("~/Stable_implicit_ML_augmented_time_integration_scheme")
sys.path.insert(0, os.path.join(HOME, "experiments", "convergence_plots", "code"))
import grid_plots as G  # noqa: E402
from conv_common import C, np, plt, header_text, save  # noqa: E402

KEEP = {}


class Paired(np.ndarray):
    """eps array that carries the raw (q_f, q_c) it was computed from"""


def reldiff_carry(qf, qc):
    e = G.__dict__["_reldiff_orig"](qf, qc).view(Paired)
    e.qf = np.asarray(qf, dtype=float); e.qc = np.asarray(qc, dtype=float)
    return e


def fig_split(runs, series, P, stem, extra, checks, pair_styles=None):
    lane = stem.replace("grid_reldiff_", "")
    qs = list(dict.fromkeys(s["q"] for s in series))
    out = []
    for q in qs:
        ss = [s for s in series if s["q"] == q]
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        seen = set()
        data = dict(kind="grid_scalar", quantity=q, curves=[], checks=checks)
        allv = []
        for s in ss:
            e = s["eps"]
            if not isinstance(e, Paired):
                raise AssertionError("series %s without raw values" % q)
            Nc, Nf = s["pair"]
            t = np.asarray(s["t"], float)
            for N, v in ((Nc, e.qc), (Nf, e.qf)):
                # consistency (L003): q_f, q_c reproduce the eps of the series
                if N in seen:
                    continue
                seen.add(N)
                ax.plot(t, v, marker="o", ms=2.5, lw=1.1, color=C.grid_color(N), ls=C.grid_ls(N), label=r"$N=%d^{3}$" % N)
                allv.append(v[np.isfinite(v)])
                data["curves"].append(dict(N=N, t=t.tolist(), q=[float(x) for x in v], pair=[Nc, Nf], source=s["source"]))
            with np.errstate(divide="ignore", invalid="ignore"):
                chk = np.abs(e.qf - e.qc) / np.abs(e.qf)
            chk[~np.isfinite(chk)] = np.nan
            ok = np.isfinite(chk) == np.isfinite(np.asarray(e, float))
            if not ok.all() or np.nanmax(np.abs(chk - np.asarray(e, float))) > 1e-14:
                raise AssertionError("raw values do not reproduce eps for %s" % q)
        v = np.concatenate(allv) if allv else np.array([])
        if v.size and np.all(v > 0) and v.max() / v.min() > 100:
            ax.set_yscale("log")
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(G.LAB[q])
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
        ax.set_title(header_text(runs), fontsize=7, pad=6)
        ex = [r"$N$: cells per direction of each grid (one curve per grid)"] + list(extra)
        out.append(save(fig, P, "grid_%s_%s" % (q, lane), data, runs, extra_defs=ex))
        print(out[-1], flush=True)
    KEEP.setdefault("written", []).extend(out)
    return out[0] if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="grid_plots CASES key (Q1, K1, C3, S, P1, TGV, KH, SLAB, BLOBc)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = [c for c in G.CASES if c["key"] == a.key]
    if len(cfg) != 1:
        raise SystemExit("unknown key %s" % a.key)
    cfg = cfg[0]
    root = os.path.join(os.path.dirname(os.path.abspath(a.out)), "_gridscalars")
    P = C.plot_paths(root)
    for d in (P.png, P.pdf, P.json):
        os.makedirs(d, exist_ok=True)
    G._reldiff_orig = G.reldiff
    G.reldiff = reldiff_carry
    G.fig_reldiff = fig_split
    G.fig_ratio = lambda *x, **k: None
    G.do_blobc = lambda *x, **k: None
    G.plot_paths = lambda *parts: P
    C.apply_style()
    checks, written = [], []
    if cfg["kind"] == "P2":
        G.do_p2(cfg, G.cc_module(), written, checks)
    elif cfg["kind"] == "P1":
        G.do_p1(cfg, written, checks)
    else:
        G.do_p3(cfg, written, checks)
    bad = [c for c in checks if c.get("status") != "PASS"]
    if bad:
        raise AssertionError(bad)
    os.makedirs(a.out, exist_ok=True)
    jd = os.path.join(os.path.dirname(os.path.abspath(a.out)), "json")
    os.makedirs(jd, exist_ok=True)
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    for png in KEEP.get("written", []):
        dst = os.path.join(a.out, os.path.basename(png))
        shutil.copyfile(png, dst)
        if sha(png) != sha(dst):
            raise SystemExit("sha mismatch %s" % dst)
        js = os.path.join(P.json, os.path.basename(png)[:-4] + ".json")
        shutil.copyfile(js, os.path.join(jd, os.path.basename(js)))
    print("gridscalars %s: %d PNG, %d source checks PASS" % (a.key, len(KEEP.get("written", [])), len(checks)), flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
