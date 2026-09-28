"""LOCAL generator of the P3 READMEs (family index, case READMEs, run READMEs).  Pure python + numpy.
Numbers (expected first dt, t=0 stiffness ratio, t=0 max Mach) are computed from p3_cases (numpy IC at cell centres).
Job ids / status / headline numbers come from ../family_jobs/status.json (maintained by the build agent; optional).
Usage: python make_p3_readmes.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3_cases as P  # noqa: E402

P3 = os.path.dirname(HERE)
STATUS = os.path.join(P3, "family_jobs", "status.json")


def w(p, txt):
    with open(p, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(txt)


def t0_numbers(fam, i):
    sp = P.spec(fam, i)
    out = {}
    for N in tuple(P.GRIDS) + ((256,) if fam == "BLOBS_cold" and i == 1 else ()):
        f = P.ic_on_grid(fam, N)
        L = P.dt_limits(f, N, sp["kappa0"])
        out[N] = {"dt": L["dt"], "binding": L["binding"], "acoustic": L["acoustic"], "heat_cp": L["heat_cp"],
                  "heat_cv": L["heat_cv"], "viscous": L["viscous"], "ratio": P.stiffness_ratio(f, N, sp["kappa0"])}
    out["mach0"] = P.max_mach(P.ic_on_grid(fam, 32))
    return out


DEVIATIONS = {
    "TGV": ["V0 = 0.35 instead of the spec's 'Mach ~0.1-0.3' (P3_DESIGN 1.1): with c(Tbar) = 1 the t = 0 max local Mach "
            "is ~0.36, needed for the pre-registered moves criterion (max Mach >= 0.3 after the start)."],
    "BLOBS_cold": ["Cold dense clouds (Tb = 0.2, rho_b = 5) replace the hot blobs per the coordinator ruling of 2026-09-26 "
                   "(P3_DESIGN sec. 7): the hot blobs evaporate before the shock arrives at criterion-meeting kappa0.",
                   "The left face of the shocked slab is a Riemann problem whose exact solution is two weak rarefactions, NOT a "
                   "second shock (P3_SPEC wording 'driving two shocks')."],
    "BLOBS": ["SUPERSEDED by the cold-cloud family BLOBS_SHOCK_Ms2_Tb0.2_rhob5 (P3_DESIGN sec. 7); this hot-blob (Tb5) try is "
              "kept as an extra labelled try (not selected).",
              "The left face of the shocked slab is a Riemann problem whose exact solution is two weak rarefactions, NOT a "
              "second shock (P3_SPEC wording 'driving two shocks'; P3_DESIGN 1.4)."],
}


RESULTS = {
    "SLAB_iso": """## Result: NEGATIVE (coordinator, 2026-09-26) - no 64^3 run
All three kappa0 tries fail the pre-registered ratio band at 32^3: in_band = 0.040 for each (ratio64_est falls from
17 / 57 / 171 at t = 0 to a median of 0.75 / 0.81 / 0.92). No shock forms: x_s is null at every output, because the
plane-averaged pressure never reaches 2 p_bg. The thermal front stalls at x_T = 0.043 / 0.038 / 0.033. Max Mach
(t > 0) is 0.127 / 0.208 / 0.316. The pressurized variant (SLAB_pres) is the slab case.
""",
    "SLAB_pres": """## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 0.648 (SLABp_k2). The two shocks meet at x = 0 at t ~ 0.76-0.80 (32^3), so the 64^3/128^3 runs
use t_end = 0.72 (run N64_t0.72; 19 outputs).
""",
    "TGV": """## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 0.05 (TGV_k2) -> N64_t4.5, N128_t4.5.
""",
    "KH": """## Result (32^3 scans; coordinator selection 2026-09-26)
Chosen try: kappa0 = 3e-3 (KH_k2) -> N64_t2.0, N128_t2.0.
""",
    "BLOBS": """## Result: SUPERSEDED - no 64^3 run
The hot blobs evaporate (max T < 3 at t = 9.4e-4 / 3.0e-4 / 1.1e-4) long before the shock reaches blob 1 (t ~ 0.03).
The cold-cloud family replaces them (P3_DESIGN sec. 7).
""",
    "BLOBS_cold": """## Result (32^3 scans; coordinator selection 2026-09-26)
All three tries pass the §2 rule (in_band 1.0); the rule and the coordinator pick kappa0 = 2.5e-2 (BLOBc_k1) ->
N64_t1.0, N128_t1.0. Deployed by the coordinator with Sanaa's direct approval after the pre-flight equivalence check.
""",
}
# Final per-try verdicts (coordinator rulings 2026-09-26; verdict log: spec/P3_DESIGN.md section 8).
VERDICT = {
    "TGV_k2": """## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.915-2.114 (30/30 in [1.7, 2.3]); c8_T 30/30, c8_rho 30/30, E_kin/E_kin0 (t <= 2 t_c = 0.909)
6/6 within 10%.
""",
    "KH_k2": """## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3
G1 ratio of ratios 1.976-2.072 (40/40); theta 19/19, theta_T 19/19 within 10% (t <= 1).
""",
    "SLABp_k2": """## FINAL VERDICT: 128^3 grid test PASS -> P3 case ready for E3 (t_end 0.72)
G1 ratio of ratios 1.978-1.996 (18/18); x_T 18/18, x_s 18/18, binned <rho> 18/18, binned <T> 18/18.
Interpolation/flux limiter counts 0 at 64^3 and 128^3 (at 32^3 the limiter fires only at the shock collision at x = 0
for t > 0.72, after this t_end).
""",
    "BLOBc_k1": """## FINAL VERDICT: 128^3 grid test FAIL (coordinator ruling 2026-09-26: the FAIL stands; no re-windowing; no E3 hand-off)
| gate (P3_DESIGN §3/§7) | result |
|---|---|
| G1 ratio of ratios in [1.7, 2.3] | 39/40, PASS |
| G2 x_s (t < 0.35) | 13/13, PASS |
| G2 binned <p> | 40/40, PASS |
| G2 V_cold = V(T < 0.6) | 29/40 = 0.725, FAIL |
| G2 M_cold = M(T < 0.6) | 28/40 = 0.70, FAIL |

Cloud half-life (M_cold down to 50%) is converged: 0.126 / 0.128 / 0.130 at 32^3 / 64^3 / 128^3. The full-evaporation
time (first output with M_cold = 0) is NOT converged: 0.35 / 0.475 / 0.50. The erosion tail after t ~ 0.15 is
resolution-dependent (128^3 keeps more cold mass).

### 256^3 check (Sanaa 2026-09-26 "run 256"): 128 vs 256 on t <= 0.6, same gates -> FAIL
| gate | result (pass/n, paired outputs 0 < t <= 0.6) |
|---|---|
| G1 ratio of ratios in [1.7, 2.3] | 24/24, PASS (1.942-2.186) |
| G2 x_s (t < 0.35) | 13/13, PASS |
| G2 binned <p> | 24/24, PASS (L1 rel <= 0.005) |
| G2 V_cold | 19/24 = 0.792, FAIL (1 null at t = 0.5, 4 both-zero) |
| G2 M_cold | 18/24 = 0.750, FAIL (1 null at t = 0.5, 4 both-zero) |

M_cold agrees within 6.3% (128 vs 256) up to t = 0.35 and differs by 11-67% in the tail t = 0.375-0.475. Half-life
t50 = 0.128 / 0.130 / 0.132 (64 / 128 / 256; differences grow, observed order p < 0, no Richardson extrapolate).
Time of last cold gas, interpolated at M_cold < 1e-3 M_cold(0): 0.453 / 0.483 / 0.493, p = 1.62, extrapolate 0.497;
first output with M_cold = 0: 0.475 / 0.500 / 0.525 (quantised by save_dt 0.025).
256^3: 77,566 steps (restart chain, 6 segments, bitwise seams), 1.09 s/step, heat_cp binding at every step,
limiters 0, |mass_rel| 4.5e-12, |E_total_rel| 4.3e-12.
""",
}
FAMILY_STATUS = {
    "TGV": "TGV_k2: grid test PASS, ready for E3",
    "SLAB_iso": "negative result (fails the ratio band at all tries; no shock)",
    "SLAB_pres": "SLABp_k2 (t_end 0.72): grid test PASS, ready for E3",
    "KH": "KH_k2: grid test PASS, ready for E3",
    "BLOBS": "superseded by BLOBS_cold (hot blobs evaporate before the shock)",
    "BLOBS_cold": "BLOBc_k1: 128^3 grid test FAIL; 256^3 check (128 vs 256, t <= 0.6) also FAIL (V_cold 19/24, M_cold 18/24; cloud-mass tail not converged); no E3 hand-off",
}


def main():
    st = json.load(open(STATUS)) if os.path.exists(STATUS) else {}
    fam_rows = []
    for fam, i in P.all_cases():
        sp = P.spec(fam, i)
        run = P.run_name(fam, 32)
        cdir = os.path.join(P3, "cases", sp["case"])
        rdir = os.path.join(cdir, "runs", run)
        n = t0_numbers(fam, i)
        s = st.get(sp["lane"], {})
        ic = "\n".join(f"    {line}" for line in P.IC_TEXT[fam])
        dt_tab = "\n".join(f"| {N}^3 | {n[N]['dt']:.6e} ({n[N]['binding']}) | {n[N]['acoustic']:.4e} | {n[N]['heat_cp']:.4e} | "
                           f"{n[N]['heat_cv']:.4e} | {n[N]['viscous']:.4g} | {n[N]['ratio']:.1f} |" for N in P.GRIDS)
        dev = "".join(f"- {d}\n" for d in DEVIATIONS.get(fam, []))
        others = [P.case_name(fam, j) for j in (1, 2, 3) if j != i]
        case_md = f"""# {sp['case']}

**P3 physics variety, family {fam}, kappa0 try {i} of 3 (lane `{sp['lane']}`).**  Spec: [`spec/P3_SPEC.md`](../../spec/P3_SPEC.md),
design: [`spec/P3_DESIGN.md`](../../spec/P3_DESIGN.md).  Other tries of this family: {', '.join(f'`{o}`' for o in others)}.

## Parameters (single source: `code/p3_cases.py`; case JSONs in each run's `setup/`)
| | |
|---|---|
| common | {P.COMMON_TEXT} |
| conductivity | `{sp['kappa']}` (kappa0 = {sp['kappa0_literal']}) |
| geometry (run.json) | `{sp['geometry']}` |
| horizon | t_end = {sp['t_end']!r}: {sp['horizon']} |
| outputs | save_dt = {sp['save_dt']!r}; slice plane z = {sp['slice_z']!r} |
| reference T0 (run.json) | {sp['T0_ref']!r} |
| numerics | JAX-Fluids 819edcd 01_tgv setup (WENO5-Z, HLLC, RK3, CFL 0.5), float64, positivity NASA flux + interpolation limiter; numerical_setup.json byte-identical to P2 |

## Initial condition (P3_DESIGN sec. 1)
{ic}

{('## Deviations from P3_SPEC (flagged)' + chr(10) + dev) if dev else ''}
## Expected numbers at t = 0 (numpy IC at the cell centres; CFL 0.5 included)
| grid | first dt (binding) | acoustic | heat c_p | heat c_v | viscous | lambda_diff/lambda_ac (c_v, 3 max(vmag+c)) |
|---|---|---|---|---|---|---|
{dt_tab}

t = 0 max local Mach {n['mach0']:.3f}.

{VERDICT.get(sp['lane'], '')}
{RESULTS.get(fam, '')}
## Runs
| run | N | t_end | status |
|---|---|---|---|
| [`{run}`](runs/{run}/README.md) | 32^3 | {sp['t_end']!r} | {s.get('status', 'built; not yet run')} |
"""
        for N in (64, 128, 256):
            rn = P.run_name(fam, N)
            if os.path.isdir(os.path.join(cdir, "runs", rn)):
                s2 = st.get(f"{sp['lane']}_{N}", {})
                case_md += f"| `{rn}` | {N}^3 | {P.t_end_for(fam, N)!r} | {s2.get('status', 'built; deployed; see status.json')} |" + chr(10)
        w(os.path.join(cdir, "README.md"), case_md)
        jobs = s.get("jobs", "pre-flight: not yet submitted; 32^3 scan: not yet submitted; diagnostics: not yet submitted")
        head = s.get("headline", "none yet")
        run_md = f"""# {sp['case']} / {run}

| | |
|---|---|
| case | `{sp['case']}` ([case README](../../README.md)) |
| run | `{run}`: N = 32^3 kappa0 scan, end_time {sp['t_end']!r}, save_dt {sp['save_dt']!r} |
| lane | `{sp['lane']}` (family {fam}, try {i}) |
| conductivity | `{sp['kappa']}` |
| viscosity mu | {P.MU} (constant) |
| case JSON | `setup/case_{sp['lane']}_32.json` (64/128 JSONs also built) |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
{ic}

**Purpose.** 32^3 scan for the pre-registered kappa0 selection (P3_DESIGN sec. 2): ratio64_est = 2 x ratio32,
in_band (5..100) >= 0.5, moves (max Mach >= 0.3 after t = 0), steps128_est = 16 x steps32 <= 120000.

**Expected first dt (32^3).** {n[32]['dt']:.6e} ({n[32]['binding']}); 64^3 {n[64]['dt']:.6e}; 128^3 {n[128]['dt']:.6e}.

**Jobs.** {jobs}

**Status.** {s.get('status', 'built; not yet run')}

**Headline numbers.** {head}

## Folder guide
- `code/` byte copies of `shared_code/` (p3_cases, kappa_law, build_case, preflight, run_pilot, diagnostics, compare_grid),
  this run's Slurm files (`P3_{sp['lane']}_{{preflight,scan32,diag}}.slurm`, submit from `code/`, logs to `../logs/`),
  `deploy.sh`, `PROVENANCE.txt`.  The family jobs in `experiments/P3_physics_variety/family_jobs/` run the 3 tries of a
  family in one job (CPU pre-flight, GPU scan).
- `setup/` case JSONs (32/64/128), `numerical_setup.json`, and (ORCD) `run_meta.json` / `conversion.json`.
- ORCD only: `preflight/N32/tables/preflight.json`, `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics,
  profiles, summary, compare_grid_selftest/), `plots/lane_diagnostics_png/`, `logs/`.
"""
        w(os.path.join(rdir, "README.md"), run_md)
        for N in (64, 128, 256):                               # production / grid-test runs
            rn = P.run_name(fam, N)
            pdir = os.path.join(cdir, "runs", rn)
            if not os.path.isdir(pdir):
                continue
            s2 = st.get(f"{sp['lane']}_{N}", {})
            te = P.t_end_for(fam, N)
            purpose = ("64^3 production run of the selected kappa0: the pre-registered §2 test is repeated with the actual "
                       "ratio64." if N == 64 else
                       "128^3 grid test (P3_DESIGN §3): compare_grid.py vs ../N64_* -- G1 ratio of ratios in [1.7, 2.3] "
                       "at >= 80% of outputs, G2 the case's centre/interface quantities within 10%." if N == 128 else
                       "256^3 check (Sanaa 2026-09-26: \"run 256\"): compare_grid.py 128 vs 256 on t <= 0.6 with the SAME "
                       "pre-registered gates (G1 ratio of ratios; G2 x_s t < 0.35, V_cold, M_cold, binned <p>); no "
                       "re-windowing.  HORIZON DEVIATION: t_end = 0.6 instead of the design 1.0 (full cloud evaporation at "
                       "t = 0.475 / 0.50 on 64^3 / 128^3).  Restart-chained (run_chain.py, P2 Q10_128 pattern), 6 h slots with "
                       "the 5.5 h wall guard.  DATA LOCATION: output/ and snapshots/ are symlinks to ORCD POOL "
                       "/orcd/pool/005/sanaamz/P3/BLOBc_k1_N256_t0.6/{output,snapshots} (HOME quota 189.7/200 GB; "
                       "coordinator approval); setup/, tables/ (chain_status.json), logs/ stay in HOME.")
            slurms = (f"P3_{sp['lane']}_{{run{N},diag{N}}}.slurm" + (" + limmap slurms" if fam == "SLAB_pres" else "")
                      if N != 256 else f"P3_{sp['lane']}_{{rt,mem256,pooltest,chain256,diag256}}.slurm")
            prod_md = f"""# {sp['case']} / {rn}

| | |
|---|---|
| case | `{sp['case']}` ([case README](../../README.md)) |
| run | `{rn}`: N = {N}^3, end_time {te!r}, save_dt {sp['save_dt']!r} |
| lane | `{sp['lane']}` (family {fam}, try {i}) |
| conductivity | `{sp['kappa']}` |
| viscosity mu | {P.MU} (constant) |
| case JSON | `setup/case_{sp['lane']}_{N}.json` |
| provenance | `code/PROVENANCE.txt` (local HEAD + sha256 of every file; files uncommitted) |

**Initial condition.**
{ic}

{VERDICT.get(sp['lane'], '') if N == 128 else ''}
**Purpose.** {purpose}

**Expected first dt ({N}^3, numpy IC).** {n[N]['dt']:.6e} ({n[N]['binding']}).

**Jobs.** {s2.get('jobs', 'see logs/')}

**Status.** {s2.get('status', 'built; deployed')}

**Headline numbers.** {s2.get('headline', 'pending')}

## Folder guide
- `code/` byte copies of `shared_code/`, this run's Slurm files (`{slurms}`, submit from `code/`, logs to `../logs/`),
  `deploy.sh` (payload guard + sha256 both sides), `PROVENANCE.txt`.
- `setup/` case JSONs, `numerical_setup.json`, (ORCD) `run_meta.json`, `conversion.json`.
- ORCD only: `output/` (h5), `snapshots/`, `tables/` (steps, diagnostics, profiles, summary{', compare_grid_64_128.*' if N == 128 else ''}),
  `plots/`, `logs/`.
"""
            w(os.path.join(pdir, "README.md"), prod_md)
        fam_rows.append(f"| {fam} | [`{sp['case']}`](cases/{sp['case']}/README.md) | `{sp['lane']}` | {sp['kappa0_literal']} | "
                        f"{n[64]['ratio']:.1f} | {n[32]['dt']:.3e} ({n[32]['binding']}) | {s.get('status', 'built; not yet run')} |")
    sel = st.get("_selection", {})
    sel_md = "\n".join(f"- {k}: {v}" for k, v in sel.items()) if sel else "- not yet evaluated (32^3 scans pending)"
    fam_md = f"""# P3 physics variety — new cases with different physics (nonlinear conduction, low viscosity)

Spec [`spec/P3_SPEC.md`](spec/P3_SPEC.md) (Sanaa, 2026-09-26); design [`spec/P3_DESIGN.md`](spec/P3_DESIGN.md) (supervisor).
Common: {P.COMMON_TEXT}.  Numerics as P2 (JAX-Fluids 819edcd, numerical_setup.json byte-identical to P2).

## Layout
- `shared_code/` master copies of the P3 sources (every run's `code/` holds byte copies) + local tools
  (`make_p3_tree.py`, `make_p3_readmes.py`, `check_p3_local.py`; not deployed).
- `family_jobs/` one CPU pre-flight job and one GPU 32^3 scan job per family (3 tries each, sequential), `deploy_all.sh`,
  `status.json` (job ids / status), logs on ORCD in `family_jobs/logs/`.
- `cases/<case>/README.md`, `cases/<case>/runs/N32_t<t_end>/` (kappa0 scan run).  The chosen try gets `N64_t<t_end>` and,
  if it passes, `N128_t<t_end>`.
- `family_plots/{{png,pdf,json}}/` P3 family figures.
- Runplots (runs' `plots/`): released for P3 after the runplots regression jobs 24039712 and 24040516; produced by the
  runplots agent.

## Final status per family (coordinator rulings 2026-09-26; verdict log: spec/P3_DESIGN.md section 8)
| family | status |
|---|---|
{chr(10).join(f"| {f} | {v} |" for f, v in FAMILY_STATUS.items())}

## Family index (32^3 kappa0 scans; ratio64 at t = 0 from the numpy IC)
| family | case | lane | kappa0 | ratio64 (t=0) | first dt 32^3 (binding) | status |
|---|---|---|---|---|---|---|
{chr(10).join(fam_rows)}

## kappa0 selection (P3_DESIGN sec. 2; the supervisor makes the final choice)
{sel_md}
"""
    w(os.path.join(P3, "README.md"), fam_md)
    print("READMEs written")


if __name__ == "__main__":
    main()
