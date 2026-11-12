"""truth_manifest.py -- spec G: one manifest per truth run (file list, array shapes and dtypes, units, output times, which
section B/C items are present, which are missing and why) + its checker.  numpy only.

    write(run_dir, step_meta, field_meta, info) -> manifest dict (also written to run_dir/manifest.json)
    check(run_dir) -> list of problems ([] = PASS): every listed file exists with the listed shape, every spec item is
                      either present (all its keys found) or missing WITH a reason; nothing dropped silently
    python -B truth_manifest.py RUN_DIR [RUN_DIR ...]     exit 0 all pass, 1 any failure
"""
import json
import os
import sys

import numpy as np

# every item of TRUTH_RUNS_SPEC.md sections B and C, by id.  'S' = rec_steps meta, 'F' = rec_fields meta, 'R' = runner.
SPEC_ITEMS = {
    "B1.momentum_means": "R", "B2.ledger": "R", "B3.carry_requeue": "R", "B4.versions": "R", "B5.logs_appended": "R",
    "B6.solves_labelled": "R",
    "C0.common_times": "R", "C0.precision": "R", "C0.versions_gpu": "R", "C0.tier2_rule": "R",
    "C1.totals": "S", "C1.drift": "S", "C1.K_Eint": "S", "C1.entropy": "S", "C1.stats": "S", "C1.cfl": "S",
    "C1.heatnum": "S", "C1.probes": "S", "C1.wall_solves": "R",
    "C2.enstrophy": "S", "C2.dilatation": "S", "C2.eps_split": "S", "C2.pdil": "S", "C2.ke_budget": "S",
    "C2.thermal": "S", "C2.enstrophy_budget": "S", "C2.baroclinic": "S", "C2.skew_flat": "S", "C2.helmholtz": "S",
    "C3.spectra3d": "F", "C3.modecount": "F", "C3.spectra1d": "F", "C3.slices": "F", "C3.hist": "F",
    "C3.count100": "R",
    "C4.states": "R", "C4.restricted": "R", "C4.same_times": "R",
    "TG:C5.tier4_times": "R", "TG:C5.mirror": "F", "TG:C5.modes": "S", "TG:C5.peak_times": "R",
    "KH:C6.profiles": "F", "KH:C6.thickness": "S", "KH:C6.fronts": "S", "KH:C6.A_kxkz": "S", "KH:C6.symmetry": "F",
    "KH:C6.ke_budget_y": "F", "KH:C6.tier4_events": "R",
}
RUNNER_MISSING = {
    "TG:C5.peak_times": "P2: spectra and a full state AT the time of maximum enstrophy / -dK/dt need that time in advance; "
                        "the every-step series gives the times, the Tier 3 / Tier 4 grids bracket them (not built)",
    "KH:C6.tier4_events": "event-triggered dumps would differ between runs (not common times): instead 30 evenly spaced "
                          "common Tier 4 times (spacing T/29) bracket the events; the every-step A(kx,kz) and thickness "
                          "series locate them (postprocess). Exact event dumps: not built",
}
GS_UNITS = {"t": "time (code units; box L = 1)", "dt": "time", "step": "1", "wall_s": "s (cumulative over segments)",
            "E_kin": "energy / volume", "E_th": "energy / volume", "E_tot": "energy / volume", "mass": "density",
            "mom_mean_x": "momentum / volume", "mom_mean_y": "momentum / volume", "mom_mean_z": "momentum / volume",
            "dmass_dt": "density / time", "enstrophy": "1 / time^2 (mean |omega|^2, 2nd-order FD)",
            "enstrophy_spectral": "1 / time^2 (mean |omega|^2, spectral)"}


def _arr_info(path):
    out = {}
    if path.endswith(".npy"):
        a = np.load(path, mmap_mode="r")
        out[""] = dict(shape=list(a.shape), dtype=str(a.dtype))
    elif path.endswith(".npz"):
        with np.load(path) as z:
            for k in z.files:
                out[k] = dict(shape=list(z[k].shape), dtype=str(z[k].dtype))
    return out


def _keys_present(run_dir):
    keys = set()
    for f, pre in (("steps.npz", ""), ("spectra.npz", "")):
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            with np.load(p) as z:
                for k in z.files:
                    keys.add(k)
                    for s in ("t1__", "t2__", "sample__"):
                        if k.startswith(s):
                            keys.add(k[len(s):])
    p = os.path.join(run_dir, "scalars.json")
    if os.path.exists(p):
        rows = json.load(open(p))
        if rows:
            keys |= set(rows[0])
    return keys


def _runner_items(run_dir, info, fam):
    """present / missing of the runner's own items, each from the files actually written"""
    have = lambda f: os.path.exists(os.path.join(run_dir, f))        # noqa: E731
    res = json.load(open(os.path.join(run_dir, "result.json"))) if have("result.json") else {}
    ri = json.load(open(os.path.join(run_dir, "run_info.json"))) if have("run_info.json") else {}
    rows = json.load(open(os.path.join(run_dir, "scalars.json"))) if have("scalars.json") else []
    full = (ri.get("schedule") or {}).get("full_fields") or {}
    done = int(res.get("steps_done", 0))
    dumps = [w for w, k in full.items() if k <= done and have("field_%s_N%d.npy" % (w, info["N"]))]
    st = {}
    st["B1.momentum_means"] = bool(rows) and all(k in rows[0] for k in ("mom_mean_x", "mom_mean_y", "mom_mean_z"))
    st["B2.ledger"] = "ledger" in res
    st["B3.carry_requeue"] = "segments" in res and "n_segments" in res
    st["B4.versions"] = "provenance" in ri and "commit" in ri
    st["B5.logs_appended"] = True                    # launcher property (>> per-run logs); stated, not a file
    st["B6.solves_labelled"] = have("solves.json")
    st["C0.common_times"] = "schedule" in ri
    st["C0.precision"] = bool(info.get("precision"))
    st["C0.versions_gpu"] = "provenance" in ri and "device" in ri
    st["C0.tier2_rule"] = info.get("tier2_cost") is not None
    st["C1.wall_solves"] = have("solves.json") and "wall_s" in res
    st["C3.count100"] = len(rows) >= 100 or info.get("frac", 1.0) < 1.0 or info.get("max_steps") is not None
    st["C4.states"] = len(dumps) >= 1
    st["C4.restricted"] = info["N"] <= 64 or all(have("field_%s_restricted64.npy" % w) for w in dumps)
    st["C4.same_times"] = bool(info.get("tier4"))
    if fam == "TG":
        st["TG:C5.tier4_times"] = any("t/t_c" in v for v in (info.get("tier4") or {}).values())
    why = {}
    for k, ok in st.items():
        if not ok:
            why[k] = "not found in the run's files (run incomplete or item not produced)"
    if fam == "KH" or fam == "TG":
        for k, r in RUNNER_MISSING.items():
            if k.startswith(fam + ":"):
                why[k] = r
    if info.get("frac", 1.0) < 1.0 or info.get("max_steps") is not None:
        for k in ("C3.count100",):
            why.pop(k, None)
    return {k for k, ok in st.items() if ok and k not in why}, why


def write(run_dir, step_meta, field_meta, info):
    fam = info["family"]
    applicable = [k for k in SPEC_ITEMS if not (":" in k and not k.startswith(fam + ":"))]
    keys = _keys_present(run_dir)
    present, missing = {}, {}
    rp, rwhy = _runner_items(run_dir, info, fam)
    for k in applicable:
        src = SPEC_ITEMS[k]
        bare = k.split(":", 1)[-1]
        if src == "R":
            if k in rp:
                present[k] = "runner"
            else:
                missing[k] = rwhy.get(k, "not produced")
            continue
        meta = step_meta if src == "S" else field_meta
        if meta is None:
            missing[k] = "recorder module (%s) not loaded in this run" % ("rec_steps" if src == "S" else "rec_fields")
            continue
        if bare in (meta.get("missing") or {}):
            missing[k] = meta["missing"][bare]
            continue
        need = (meta.get("items") or {}).get(bare)
        if not need:
            missing[k] = "the recorder declares no keys for this item"
            continue
        absent = [n for n in need if n not in keys]
        if absent:
            missing[k] = "keys not found in the outputs: %s" % absent[:6]
        else:
            present[k] = need
    files = {}
    for dp, dn, fn in os.walk(run_dir):
        dn[:] = [d for d in dn if d not in ("work", "steps")]
        for f in sorted(fn):
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, run_dir).replace(os.sep, "/")
            files[rel] = dict(bytes=os.path.getsize(p), arrays=_arr_info(p))
    units = dict(GS_UNITS)
    for m in (step_meta, field_meta):
        if m:
            units.update(m.get("units") or {})
    rows = json.load(open(os.path.join(run_dir, "scalars.json"))) if os.path.exists(
        os.path.join(run_dir, "scalars.json")) else []
    ri = json.load(open(os.path.join(run_dir, "run_info.json"))) if os.path.exists(
        os.path.join(run_dir, "run_info.json")) else {}
    sch = ri.get("schedule") or {}
    man = dict(run=info.get("run"), case=info.get("case"), family=fam, N=info.get("N"), files=files, units=units,
               output_times=dict(tier3_sample_t=[r["t"] for r in rows], tier3_sample_step=[r["step"] for r in rows],
                                 tier4=info.get("tier4"), dt_spin=sch.get("dt_spin"), dt_win=sch.get("dt_win"),
                                 n_total=sch.get("n_total"), t_end=(rows[-1]["t"] if rows else None)),
               cadence={**(step_meta or {}).get("cadence", {}), **(field_meta or {}).get("cadence", {})},
               present=present, missing=missing, applicable_items=applicable,
               notes=dict(tier2=info.get("tier2_cost"), d_note=info.get("d_note"), e_assumption=info.get("e_assumption"),
                          derivatives=info.get("derivatives"), renamed_rec_steps_keys=info.get("renamed_rec_steps_keys"),
                          rho0=info.get("rho0"), solve_tol=info.get("solve_tol_module"), h_rk3=info.get("h_rk3")))
    json.dump(man, open(os.path.join(run_dir, "manifest.json"), "w"), indent=1, default=str)
    return man


def check(run_dir):
    bad = []
    p = os.path.join(run_dir, "manifest.json")
    if not os.path.exists(p):
        return ["manifest.json missing"]
    man = json.load(open(p))
    for rel, fi in man["files"].items():
        q = os.path.join(run_dir, rel)
        if not os.path.exists(q):
            bad.append("listed file missing: %s" % rel)
            continue
        if rel == "manifest.json":
            continue
        got = _arr_info(q)
        for k, ai in fi["arrays"].items():
            if k not in got or got[k]["shape"] != ai["shape"] or got[k]["dtype"] != ai["dtype"]:
                bad.append("array %s:%s differs from the manifest" % (rel, k))
    for k in man["applicable_items"]:
        if k in man["present"]:
            continue
        if k not in man["missing"] or not str(man["missing"][k]).strip():
            bad.append("item %s neither present nor missing with a reason" % k)
    for k in man["present"]:
        if k in man["missing"]:
            bad.append("item %s both present and missing" % k)
    for f in ("result.json", "run_info.json", "scalars.json", "spectra.npz"):
        if f not in man["files"]:
            bad.append("core file %s not listed" % f)
    for slice_key, fi in (man["files"].get("spectra.npz") or {}).get("arrays", {}).items():
        if slice_key.startswith("slice_") and fi["dtype"] != "float32":
            bad.append("slice %s is %s (float32 required)" % (slice_key, fi["dtype"]))
        elif not slice_key.startswith("slice_") and fi["dtype"].startswith("float") and fi["dtype"] != "float64":
            bad.append("array %s is %s (float64 required)" % (slice_key, fi["dtype"]))
    return bad


def main(argv):
    fails = 0
    for d in argv:
        b = check(d)
        print("%s %s" % ("PASS" if not b else "FAIL", d))
        for m in b:
            print("   - " + m)
        fails += bool(b)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
