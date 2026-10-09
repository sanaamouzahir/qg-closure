"""E6b CPU gate entries W0b (report) and W3b (gate), pure python + numpy (no jax): run by the CPU keeper job.

    python e6b_cpu.py          # record every pending CPU gate entry that is ready (W3b waits for the SPEC entries)

W3b model (E6b spec 3, dt = 1, scalar; z = z_L + z_N):
  predictor  ab2: u^P = u_n + 1.5 z u_n - 0.5 z u_{n-1};  sbdf2: (2u_n - u_{n-1}/2 + 2 z_N u_n - z_N u_{n-1})/(3/2 - z_L);
             exact: u^P = e^z u_n
  N^P = z_N u^P, Ndot = z_N z u^P, N2/N3 Hermite with z_N u_n, z_N u_{n-1}; u2 = z^2 u^P, u3 = z_L u2 + N2,
  u4 = z_L u3 + N3, N4 = z_N u4;  [E - (EW_{n+1}) z_N] u_{n+1} = (EW_d) Ndot + w4 N4 + P u_n + (EW_n) z_N u_n
  + (EW_{n-1}) z_N u_{n-1},  w4 = 7/1440 (new) or (EW_4)(z_L) (old);  rho = max |root of xi^2 - a xi - b|.
Mode model of the spec table: z_L = -1.1 m s^2, z_N = i 1.1 m s / r, s on 200 points in [0.005, 1] (the grid that
reproduces the table's near-1 values: 1 - 0.99973 = 11 x 0.005^2 within 1e-6).
(b) measured spectra: for every case, grid and multiple, the same mode model with the measured endpoints:
  rho_max over s of rho(s^2 z_L, s z_N,j) for every Ritz value z_N,j of J_E (top 10 by |.|) and z_L = the heat
  eigenvalue (E2/E4 M4 entries, or this study's SPEC entries, J4); decoupled modes rho(0, z_N,j) and rho(z_L, 0) are
  reported next to it (the spec lists them under 'what the model leaves out').
"""
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

import e6b_paths as P
import e6_weights as W

pv = W.pv
S_GRID = np.linspace(0.005, 1.0, 200)
TABLE = {("ab2", "poly"): ["79", "1320", "5800", "1570", "520", "31"],
         ("ab2", "const"): ["1.38", "11.2", "25.3", "6.7", "2.3", "0.999"],
         ("sbdf2", "poly"): ["3.2", "24.8", "72.8", "6.8", "1.08", "0.999"],
         ("sbdf2", "const"): ["0.99973", "0.99945", "0.99918", "0.99918", "0.99918", "0.99918"],
         ("exact", "poly"): ["0.99973", "0.99945", "0.99918", "0.99918", "0.99918", "0.99918"]}
COLS = ((3, 10), (3, 20), (3, 30), (10, 30), (30, 30), (500, 30))
WINDOW_EXPECTED = {"0": ("0.05", "2.98"), "-1": ("2.10", "4.24"), "-11": ("10.2", "14.9"), "-100": (">40", ">40"),
                   "-10000": (">40", ">40")}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def step(zL, zN, un, un1, pred, w4):
    z = zL + zN
    if pred == "ab2":
        uP = un + 1.5 * z * un - 0.5 * z * un1
    elif pred == "sbdf2":
        uP = (2 * un - 0.5 * un1 + 2 * zN * un - zN * un1) / (1.5 - zL)
    else:
        uP = np.exp(z) * un
    NP, Nd = zN * uP, zN * z * uP
    N2 = -3.5 * NP + 4 * zN * un - 0.5 * zN * un1 + 3 * Nd
    N3 = -4.5 * NP + 6 * zN * un - 1.5 * zN * un1 + 3 * Nd
    u2 = z * z * uP
    u3 = zL * u2 + N2
    u4 = zL * u3 + N3
    N4 = zN * u4
    w = (7.0 / 1440.0) if w4 == "const" else pv(W.W4, zL)
    F = pv(W.WD, zL) * Nd + w * N4 + pv(W.PCO, zL) * un + pv(W.WN, zL) * zN * un + pv(W.WNM1, zL) * zN * un1
    return F / (pv(W.ECO, zL) - pv(W.WNP1, zL) * zN)


def rho(zL, zN, pred="sbdf2", w4="const"):
    zL = np.asarray(zL, dtype=complex)
    zN = np.asarray(zN, dtype=complex)
    a = step(zL, zN, 1.0, 0.0, pred, w4)
    b = step(zL, zN, 0.0, 1.0, pred, w4)
    d = np.sqrt(a * a + 4 * b)
    return np.maximum(np.abs(0.5 * (a + d)), np.abs(0.5 * (a - d))).real


def _agree(val, printed, cap=3):
    mant = printed.lower().split("e")[0].lstrip("-").replace(".", "").lstrip("0")
    nd = min(max(len(mant), 1), cap)
    return bool(float("%.*e" % (nd - 1, val)) == float("%.*e" % (nd - 1, float(printed)))), nd


def window(zL, pred, w4, zmax=40.0, n=40001, tol=1e-9):
    """Largest |z_N| with rho <= 1 on [0, |z_N|] (contiguous from 0) on the imaginary and the negative real axis."""
    out = []
    for ax in (1j, -1.0):
        zs = np.linspace(0.0, zmax, n)
        r = rho(np.full(n, zL), ax * zs, pred, w4)
        bad = np.where(r > 1.0 + tol)[0]
        bad = bad[bad > 0]
        out.append(">%g" % zmax if bad.size == 0 else float(zs[bad[0] - 1]))
    return out


def measured_marks():
    """(z_L, z_N list) per case, grid, multiple: E2/E4 M4 entries (READ-ONLY), else this study's SPEC entry (J4).
    30x = 1.5 x 20x (E5 D16)."""
    out = {}
    for c in P.CASES:
        s = P.CASE_STATE[c]
        for g in P.GRIDS:
            rec20 = None
            for m in (10, 20):
                pL, pN = P.eig_files(s, g, m)
                key = "%s_%s_%d_x%d" % (c, s, g, m)
                try:
                    zL = float(json.load(open(pL))["row"]["count_detail"]["z_re"])
                    zN = [complex(a, b) for a, b in json.load(open(pN))["row"]["count_detail"]["z10"]]
                    out[key] = {"z_L": zL, "z_N": zN, "src": "E2/E4 M4 entries"}
                except Exception:
                    d = P.load_entry("SPEC|%s" % P.sg(s, g))
                    if d is not None and d["row"].get("status") == "ok":
                        r = d["row"]["z"][str(m)]
                        out[key] = {"z_L": r["z_L"], "z_N": [complex(a, b) for a, b in r["z_N"]],
                                    "src": "E6b SPEC entry (E2 power iteration + 60-step Arnoldi, J4)"}
                    else:
                        out[key] = {"missing": "no E2/E4 entry and no ok SPEC entry"}
                if m == 20:
                    rec20 = out[key]
            k30 = "%s_%s_%d_x30" % (c, s, g)
            if rec20 and "z_L" in rec20:
                out[k30] = {"z_L": 1.5 * rec20["z_L"], "z_N": [1.5 * z for z in rec20["z_N"]],
                            "src": rec20["src"] + "; 30x = 1.5 x 20x (E5 D16)"}
            else:
                out[k30] = {"missing": "no 20x spectra"}
    return out


def run_W3b():
    # (a) table
    tab, ok_a, disc = {}, True, []
    for (pred, w4), printed in TABLE.items():
        row = []
        for (r, m), pr in zip(COLS, printed):
            v = float(rho(-1.1 * m * S_GRID ** 2, 1j * 1.1 * m * S_GRID / r, pred, w4).max())
            ag, nd = _agree(v, pr)
            rel = abs(v - float(pr)) / abs(float(pr))
            row.append({"r": r, "m": m, "computed": v, "printed": pr, "digits": nd, "agree_digits": ag,
                        "rel_diff": rel, "within_1pct": rel <= 0.01})
            if not ag:
                disc.append({"row": "%s_%s" % (pred, w4), "r": r, "m": m, "computed": v, "printed": pr, "rel": rel})
            ok_a = ok_a and (ag or rel <= 0.01)
        tab["%s_%s" % (pred, w4)] = row
    # (b) measured spectra
    marks = measured_marks()
    meas, ok_b, missing = {}, True, []
    for k, mk in marks.items():
        if "missing" in mk:
            meas[k] = mk
            missing.append(k)
            ok_b = False
            continue
        res = {"z_L": mk["z_L"], "z_N": [[z.real, z.imag] for z in mk["z_N"]], "src": mk["src"]}
        for nm, (pred, w4) in (("new", ("sbdf2", "const")), ("old", ("ab2", "poly"))):
            worst, arg = 0.0, None
            for j, zn in enumerate(mk["z_N"]):
                r = rho(S_GRID ** 2 * mk["z_L"], S_GRID * zn, pred, w4)
                i = int(np.argmax(r))
                if r[i] > worst:
                    worst, arg = float(r[i]), {"ritz_index": j, "z_N": [zn.real, zn.imag], "s": float(S_GRID[i])}
            dec_N = max(float(rho(0.0, zn, pred, w4)) for zn in mk["z_N"])
            dec_L = float(rho(mk["z_L"], 0.0, pred, w4))
            res[nm] = {"rho_mode_model": worst, "worst_mode": arg, "rho_decoupled_N_only": dec_N,
                       "rho_decoupled_heat_only": dec_L}
        r = res["new"]["rho_mode_model"]
        res["new"]["pass"] = bool(r <= 1.0 + 1e-12 or (r <= 1.0 + 1e-3 and res["new"]["worst_mode"] is not None))
        ok_b = ok_b and res["new"]["pass"]
        meas[k] = res
    # (c) window map
    win = {}
    for zl in (0.0, -1.0, -11.0, -100.0, -1e4):
        new = window(zl, "sbdf2", "const")
        win["%g" % zl] = {"new_imag_real": new, "expected": WINDOW_EXPECTED["%g" % zl],
                          "new_imag_real_tol1e-12": window(zl, "sbdf2", "const", tol=1e-12),
                          "old_imag_real": window(zl, "ab2", "poly")}
    ok = bool(ok_a and ok_b)
    return {"status": "pass" if ok else "fail", "a_table_ok": ok_a, "a_table_discrepancies": disc, "b_measured_ok": ok_b, "b_missing": missing,
            "a_table": tab, "b_measured": meas, "c_window": win}, {
        "s_grid": "200 points in [0.005, 1]", "window_tolerance": "rho <= 1 + 1e-9 (the tolerance that reproduces the "
        "spec's 0.05 at z_L = 0; 1e-12 values recorded next to it)", "model": __doc__,
        "pass": "(a) every table value reproduced at min(printed digits, 3), or within 1% where the printed digit is "
                "a rounding slip (listed in a_table_discrepancies; E6b deviation 2); (b) new-step rho of the mode model <= 1 "
                "(or <= 1 + 1e-3 with the mode identified) for every case, grid and multiple; spectra missing = fail"}


def run_W0b():
    zs = sorted(set([float(-x) for x in np.logspace(-3, 3, 200)] + [-0.1, -1.0, -5.0, -22.0, -100.0, -1000.0, 0.0]))
    rows = []
    for z in zs:
        new = (7.0 / 1440.0) / float(pv(W.ECO, z))
        ex = W.exact_weights(z)["W4"]
        old = float(pv(W.W4, z) / pv(W.ECO, z))
        rows.append({"z": z, "new_const_over_E": new, "exact_W4": ex, "old_EW4_over_E": old})
    at = {str(z): next(r for r in rows if r["z"] == z) for z in (0.0, -1.0, -22.0, -100.0, -1000.0)}
    return {"status": "ok", "at": at, "expected": {"0": "equal (7/1440)", "-22": "2.66e-7 new vs 1.26e-5 exact"}}, {
        "rows": rows, "note": "report only (spec W0b)"}


def record(entry, row, extra):
    p = P.entry_path(entry["entry_id"])
    if os.path.exists(p):
        return
    os.makedirs(P.ENTRIES_DIR, exist_ok=True)
    rec = {"entry": entry, "row": row, "extra": extra, "job_id": os.environ.get("SLURM_JOB_ID"), "finished_utc": _now(),
           "complete": True}
    tmp = p + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, p)
    os.makedirs(P.LOGS_DIR, exist_ok=True)
    with open(P.PROGRESS_LOG, "a") as fh:
        fh.write("%s [cpu %s] %s %s\n" % (_now(), os.environ.get("SLURM_JOB_ID"), entry["entry_id"], row.get("status")))
    print("recorded", entry["entry_id"], row.get("status"), flush=True)


def main():
    pl = P.plan(cpu_only=True)
    for gid, params, ents in pl:
        for e in ents:
            if os.path.exists(P.entry_path(e["entry_id"])):
                continue
            try:
                row, extra = {"W0b": run_W0b, "W3b": run_W3b}[e["kind"]]()
            except Exception as ex:
                import traceback
                row, extra = {"status": "error:%s" % type(ex).__name__}, {"error": str(ex)[:400],
                                                                         "traceback": traceback.format_exc()[-2000:]}
            record(e, row, extra)
    return 0


def remaining():
    pl, blocked = P.plan(return_blocked=True, cpu_only=True)
    n = sum(1 for _, _, ents in pl for e in ents if not os.path.exists(P.entry_path(e["entry_id"])))
    return n + blocked


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--remaining":
        print(remaining())
        sys.exit(0)
    sys.exit(main())
