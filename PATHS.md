# PATH REGISTRY — look here, never search

Standing instruction (Sanaa, 2026-08-06): **do not hunt for directories.**
Every location goes in this file; read it, use it, and add to it the
moment a new one is established. If something you need is not here, ask
for it rather than running `find` across the cluster.

---

## mseas (SGE)

| what | path |
|---|---|
| **DNS fields (fine, 2048²), all ensemble members** | `/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection/` |
| project root | `/gdata/projects/ml_scope/Closure_modeling/QG-closure/` |
| working repo | `.../QG-closure/qg-sgs-closure/` |
| solver package | `.../QG-closure/qg-simple-package-stable/src/qg/` |
| venvs | `.../QG-closure/qg-env/`, `.../QG-closure/qg-env-piff/` |
| rollout pull/staging | `.../QG-closure/nn_rollout_pull/` |
| reports | `.../qg-sgs-closure/reports/` |
| SGE job logs | `.../qg-sgs-closure/ml_closure/logs/` |
| coarse no-closure, ruled j32 UNMASKED (companion record) | `<DNS root>/<MEMBER>/NR_ref_none/` |
| **coarse no-closure, j32 2/3-DEALIASED — PRIMARY reference** | `<DNS root>/<MEMBER>/NR_ref_none_jacdealias/` |
| coarse no-closure + Hou-Li filter | `<DNS root>/<MEMBER>/NR_ref_none_houli/` |
| NN arm (nr_fpc_v4) + Hou-Li, FPC-const | `<DNS root>/FPC-const/NR_ref_nn_houli/` |
| NN + Hou-Li + Pi withheld below k_phys 4 | `<DNS root>/FPC-const/NR_ref_nn_houli_kc4/` |
| Smagorinsky C_s sweep (3 periods) | `<DNS root>/FPC-const/NR_ref_smag_cs{0.10,0.15,0.20}/` |
| Smagorinsky a-priori verification | `<DNS root>/FPC-const/NR_smag_verify/smag_verify.json` |
| 3-way convention comparison | `<DNS root>/FPC-const/NR_ref_compare_FPC-const.json` |
| jac-dealias 3-period pilot (superseded) | `<DNS root>/<M>/NR_ref_none_jacdealias_pilot3p/` |
| NN assets copied from ORCD | `<DNS root>/FPC-const/{SDF_s8_specg_jac32_dl15.npy,DATASET_MANIFEST.md}`, ckpt `.../ml_closure/runs_piff/nr_fpc_v4/best.pt` |
| **new-case preflight runs + measurements (2026-08-07)** | `.../src/qg/outputs/PREFLIGHT_newcases/` — `FPCape-const_short/` (APPROVAL CANDIDATE), `FPCape-const_tall/` (superseded), `FPSub-sail_6000/` — short solver runs for geometry + smoke test; plus `geom_cape_short.{json,npz}`, `crop_cape_{old2,short}.npz`, `flow_{FPCape-const,FPSub-sail_3900}.json`, `reflection_AB.json` (left-boundary old-vs-new A/B) |
| **C2/C4 force + probe extraction (2026-08-07)** | `.../qg-sgs-closure/reports/fp_extract/forces_probes_<MEMBER>.{npz,json}` — produced by `ml_closure/extract_forces_probes.py` via `ml_closure/fp_extract_job.sh` (jobs 1845207/8/9); probe-table stage `ml_closure/fp_stage/<X>_nn/`, ORCD lockstep arm probes relayed to `ml_closure/fp_stage/orcd/probe_arm_<MEMBER>.npz`.  Local copy: `analysis/paper_plots/fp_stage/` |
| **C4 DNS-side forces + B8 Pi co-spectra (2026-08-07)** | same dir: `forces_dns_<MEMBER>.{npz,json}` (body integral of the UNFILTERED fine 2048² `DNS.npy` against the FINE `chi_obs` from `DNS_FR.npz`) and `pi_cospectra_<MEMBER>.{npz,json}` (truth-side `<omega Pi>`, `-<psi Pi>`, `T_Z(k)`, `T_E(k)` from the product's own `pi_ff`, on `m_train`). Payloads `ml_closure/extract_forces_dns.py` + `ml_closure/extract_pi_cospectra.py`, job `ml_closure/fdns_force_job.sh` (SGE **1845281/2/3**, all `rc = 0`), stamp `ml_closure/DEPLOY_STAMP_dnsforce.txt`. `m_train`/`m_rig` are uploaded to `ml_closure/fp_stage/mask_populations_<MEMBER>.npz` because `m_train` cannot be rebuilt on mseas (it needs the dataset SDF, ORCD-only). Local copy: `analysis/paper_plots/fp_stage/` |

| **truth-leg audit (2026-08-07)** | same dir: `audit_truth_leg.json` — proves every delivered arm bundle's truth accumulators reproduce the STORED product over the frames it names (24 seeded pixel probes bit-identical on all 9), and measures each arm's IC against the product frame at `t_start` (corr 1.000000000000). Payload `ml_closure/audit_truth_leg.py`, job `ml_closure/audit_truth_job.sh` (SGE **1845411**, `rc = 0`). Local copy: `analysis/paper_plots/fp_stage/` |

| **FPC-telS-A OOD deliverable inputs (2026-08-09)** | reduced bundles `nn_rollout_pull/final7_geom/telS_{01_smagorinsky_houli,05_coarse_houli}.npz` (SGE **1847147**, payload `pull_final7_mseas_geom.py`) and, from ORCD, `/home/sanaamz/pull_fdns/telS_07_subgrid_plus_brinkman.npz` (Slurm **19987036**) + `mask_populations_FPC-telS-A.npz` + `apriori_bundles/apriori_FPC-telS-A.npz` (Slurm **19986510**, ckpt `nr_fpc_v4`). C2/C4/B8: `reports/fp_extract/{forces_probes,forces_dns,pi_cospectra}_FPC-telS-A.*` (SGE **1847149 / 1847150**), `ml_closure/fp_stage/probe_arm_FPC-telS-A.npz` (SGE **1847151**, payload `make_probe_arm.py`). Truth-leg audit `reports/fp_extract/audit_truth_leg_FPC-telS-A.json` (SGE **1847153**) -- all three arms PASS. Shedding-period probe `reports/fp_extract/shed_period_FPC-telS-A.json` (SGE **1847156**, payload `shed_period_probe.py`). Set-03 staging SGE **1847137 / 1847138 / 1847139**. Local copies under `analysis/paper_plots/fp_stage/` and `Rollout_final_version_vs_fDNS\_pull\`. |

### MODULATED INFLOW -- `T_shed` IS NOT `D/(0.21 U_nominal)`, AND `U` IS NOT A SCALAR

On a member whose inlet varies, two constants that are interchangeable
everywhere else stop being so, and a DEFAULT gets both wrong:

* **`T_shed` = the MEAN of `D/(0.21 U(t))` over `[t_start, record end]`**
  (`nr_common.mean_shed_period`), which both rigs write into their own
  `meta.json`.  For `FPC-telS-A` that is **2.815435513740509**, against
  `D/(0.21 x 2)` = 2.9724019 (FPC-const's value) and `D/(0.21 <U>)` =
  2.4111698.  Re-derived from the member's own inlet table it comes back
  at 2.815434274, i.e. 4.4e-7 relative.  The MEASURED wake period, from
  the dimensional in-loop `F_y`, is 2.890 (half-power 2.68-3.42,
  peak/mean power 2794), 1.027x the defined value; `C_l_inst` and `F_x`
  instead peak at 18.79 and 37.58, which is the TELEGRAPH (the inlet's
  own spectrum peaks at 37.575) and not the wake.
* **`U(t)` is instantaneous in CONVENTIONS 3.**  `FPC-telS-A` runs
  `U = 1.1282 .. 2.8718` (ratio 2.5455) inside the window, so a mean-U
  rescale of a dimensional time average is a DIFFERENT QUANTITY.  Every
  reducer now writes `*_star` accumulators (divide by `U(t)` frame by
  frame -- by `U` only, never by `D`), each leg on its own clock;
  `fr_core.Case`, `pp_abcd` and `dns_fdns_staging/combine.py` consume
  them and set their `U` divisor to exactly 1.  Where `U` is constant
  the two paths are ASSERTED equal to 1e-12, so the legacy path is a
  proven special case rather than a second implementation.  See section
  J of `docs/FINAL_ROLLOUT_PROVENANCE.md`.

### METRIC CADENCE — it is the PRODUCT frame cadence, and it differs by member

`nr_ref_run.py` scores every metric row against a STORED product frame, so
a row can only exist where a product frame does. Consequence: the tracking
metrics start one product frame AFTER `t_start`, never at it.

| member | `t_start` | product / metric-row `dt` | first metric row | rho there (LES / SMAG) |
|---|---|---|---|---|
| FPC-const | 45.09 | **0.27** | 45.36 (+0.27) | 0.7693 / 0.7940 |
| FPCape-const | 45.00 | **0.45** | 45.45 (+0.45) | 0.7545 / 0.7669 |
| FPSub-sail_3900 | 45.00 | **0.45** | 45.45 (+0.45) | 0.5479 / 0.5752 |

`t_start` itself is asserted to BE a stored frame and the coarse IC is
built AS that frame (`om0 = C.om_bar[i0]`), so `rho = 1` / `eps = 0` there
are identities; measured end to end through the recorder at corr
1.000000000000, rel L2 1.15e-17 / 1.12e-17 / 1.92e-18.

### STORED-ARTIFACT DEFECTS — read before consuming these files

Two defects live in files a consumer will reach for by name. Neither is
fixed in place (the artifacts are inputs to finished work); both are
worked around by every current consumer, and this is where the workaround
is written down.

**D1 — `<MEMBER>/scalars.npz`: `Cd_inst` / `Cl_inst` are normalised by the
wrong length.** The fine run's own scalar recorder divides by a stored
`length`, and `length` is **not that body's `D`** on two of three
geometries:

| member | stored `length` | ruled `D` (CONVENTIONS 3, from the coarse `chi_obs`) | stored coefficient is |
|---|---|---|---|
| FPC-const | 1.256637 | 1.2484088 | 1.0066x too large |
| FPCape-const | **1.0** | 2.6471162 | **2.65x too large** |
| FPSub-sail_3900 | **1.2566** | 3.9197387 | **3.12x too large** |

Cape's is the `DATASET_MANIFEST.md` `D = 1.0` error propagated into the
solver's scalar recorder. **The dimensional `Fx` / `Fy` in the same file
are UNAFFECTED and are correct** — they are `sum(chi*u)*dx*dy/eta` on the
fine chi as applied. Rule: **never read `Cd_inst`/`Cl_inst`; read `Fx`/`Fy`
and form `C = 2F/(rho U(t)^2 D)` with the member's own `D` from its coarse
`chi_obs`** (`nr_common.valid_mask_from_chi`). This is what
`ml_closure/extract_forces_dns.py` and `analysis/paper_plots/pp_c2c4.py`
do, and both record the ratio they refused (L002: the fitted constant
defines the units of whatever inverts it).

**D2 — the raw `DNS.npy` / `DNS_FR.npz` of the FAILED members still carry
NaN frames past the last clean one; only the refiltered PRODUCT is
truncated.** Measured 2026-08-07, first non-finite frame of `DNS.npy`
channel 0 against the product's frame count:

| member | `DNS.npy` frames | product frames | product ends | first NaN frame (index, t) |
|---|---|---|---|---|
| FPC-ramp | 267 | 190 | 85.50 | 190, t = 85.95 |
| FPCape-ou | 267 | 200 | 90.00 | 200, t = 90.45 |
| FPCape-ramp | 267 | 135 | 60.75 | 135, t = 61.20 |
| FPCape-tel | 267 | 112 | 50.40 | 112, t = 50.85 |

(`FPC-const_10000` is NaN from t = 0.12 and was qdel'd; the three
constant-inflow members used by the paper deliverable — FPC-const,
FPCape-const, FPSub-sail_3900 — are clean end to end, verified frame by
frame by the same pass.) `DNS_FR.npz['times']` is the FULL 266-entry
array on every member and does **not** stop at the clean end, so a frame
count taken from it is not a clean-frame count either.

**Anything globbing raw frames ingests NaN silently** — the pipeline once
filtered and rendered NaN videos with zero log lines (L018). Rule: gate on
finiteness per frame, record the last clean index, and truncate; never
trust the frame count. `extract_forces_dns.py` does this per frame and
reports `frames_used.truncated_by_nonfinite`.

Grid-scale-sink conventions (env flags on `nr_ref_job.sh` /
`nr_nn_job.sh`): `NR_DEALIAS_JAC=1` = 2/3 mask on j32; `NR_HOULI=1` =
Hou-Li `rho(k)=exp(-36 (|k|/128)^36)` on the coarse state after every
step (`houli.py`; never applied to fine/truth). Both default OFF, so the
unset path is bit-identical to the ruled convention. **Caveat: rho is a
PER-STEP factor, so its damping rate is `-ln(rho)/dt` and is therefore
dt-dependent** — at dt 2.5e-4, 18.8/t at 0.78·Nyq and 414/t at ring 109
(~47x and ~870x the molecular viscous rate there); members at
dt 1.25e-4 get twice those rates for the same rho.

Coarse reference outputs per member (`NR_ref_none*/`): `fields.npz`
(omega,u,v,psi every 5000 steps, f32, + t/step/U_inf/Z_valid/E_valid and
the masks), `progress.csv` (metric_row vs the stored truth frame),
`scalars.csv` (L018 guard scalars), `status.json` (NaN gate),
`meta.json` (t_start/T_shed/periods/hashes). Payload
`ml_closure/nr_ref_run.py`, job `ml_closure/nr_ref_job.sh`, deployed
version in `ml_closure/DEPLOY_SHA`.

`DEPLOY_SHA` is NOT a git commit (it read as one until 2026-08-10 and had
gone stale by two same-day redeploys). The deployed tree on mseas is not
git-managed -- its `.git` worktree pointer is broken -- so nothing git can
name it. It now holds `tree-sha256:<digest>`, a content digest of every
top-level deployed `*.py`/`*.sh`, with the per-file list in
`DEPLOY_MANIFEST.txt` beside it. Both are regenerated by
`ml_closure/make_deploy_sha.sh`, which must be the last step of every
deploy. `nr_perfect_job.sh` does not trust either file: it recomputes its
own `code_sha` from the bytes it is about to run.

SGE rules: never `-q ibamd.q`, never `-l h_vmem=...G`. GPU jobs use
exactly `-q ibgpu.q -l gpu=1`.

## ORCD (Slurm)

| what | path |
|---|---|
| member data / rollout outputs | `/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/<MEMBER>/` |
| campaign code | `/home/sanaamz/qg-closure/ml_closure/` |
| checkpoints | `.../ml_closure/runs_piff/<run>/best.pt` (`nr_fpc_v4`, `nr_cape_v4`, `nr_sub_v4`) |
| slurm logs | `.../ml_closure/slurm_logs/` |
| venv | `~/qg-env-piff` (system `python3` has **no numpy**) |
| stdlib probes | `/home/sanaamz/{bandscan,coldiff,injfrac,check_utab}.py` |
| preflight gate | `.../ml_closure/preflight.py` |

Partition `mit_normal_gpu`, wall cap **6:00:00**, 2-GPU QOS cap per user.

**ACCESS (hard rule):** ORCD only via the mseas control socket — direct
ssh triggers fail2ban.
```
ssh mseas 'ssh -S ~/.ssh/cm-orcd sanaamz@orcd-login.mit.edu "<cmd>"'
```

## Members

Enumerated from the mseas DNS root 2026-08-06. **Runnable coarse (have
config.yaml + U_of_t.npz + DNS_LES_s8_specg_jac32_dl15.npz), 13:**
`FPC-{const,ou,ramp,sine,telS-A}`,
`FPCape-{const,ou,ramp,sine,sine_Phalf,tel}`,
`FPSub-sail_3900`, `FPSub_3900`.

**Not runnable:** `FPC-const_10000`, `FPC-const_10000_4096` (no
DNS_LES product -> no coarse chi/IC), `FPSub-sail` (no `U_of_t.npz`;
its config points at the legacy `SGS_closure_ensemble` path).

`SDF_s8_specg_jac32_dl15.npy` and `DATASET_MANIFEST.md` exist on ORCD
only -- **no member on mseas has them** (they are needed for the NN arm /
`dataset_piff.RunData`, not for the no-closure reference).

Per-member files: `config.yaml`, `U_of_t.npz`, `DATASET_MANIFEST.md`,
`DNS_LES_s8_specg_jac32_dl15.npz`, `SDF_s8_specg_jac32_dl15.npy`.
FPC-const additionally has `fine_ic_t45p09.npz` and `fine_chi_obs.npz`
(the lockstep rig requires both; other members need them extracted from
the mseas DNS above).

## Local (Windows)

| what | path |
|---|---|
| repo / worktree | `C:\Users\mouza\Downloads\qg-closure\tmp\wt-sgs` |
| rollout deliverables | `C:\Users\mouza\Downloads\rollout_new_results\` |
| a-priori deliverables | `C:\Users\mouza\Downloads\training_new_results\` |
| paper figures | `C:\Users\mouza\Downloads\Plots_for_paper*\` |
| training field plots | `C:\Users\mouza\Downloads\training_fields\` |
| **final rollout deliverable, CONSTANT members** | `C:\Users\mouza\Downloads\Final_rollout_constant_results\{FPC,FPCape,FPSub}\` -- PNG ONLY. Record: `docs/FINAL_ROLLOUT_PROVENANCE.md` |
| **final rollout deliverable, OOD members (2026-08-09)** | `C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases\<MEMBER>\` -- PNG ONLY, the same seven folders. `FPC-telS-A` = 291 PNGs. Built with `make_final_rollout.py --member <M> --out <that root>` and `deliver_set06.py --root <that root> --member <M>`. Record: section J of `docs/FINAL_ROLLOUT_PROVENANCE.md` |
| new-DNS-case setup package (2026-08-07) | `C:\Users\mouza\Downloads\newcases_setup\` — approval doc + `FINDING_2026-08-07_left_boundary.md` + `cape_short_geometry_approval.png` + `left_boundary_evidence.png` + the measurement JSONs |

## Timing constants

| case | T_shed | dt | steps/period |
|---|---|---|---|
| FPC-const | 2.9724 | 2.5e-4 | 11,890 |
| FPCape-const | 6.3027 | 1.25e-4 | 50,422 |
| FPSub-sail_3900 | 9.3327 | 1.25e-4 | 74,662 |
| **FPCape-const_short** (new 2026-08-07) | 6.3357 | 1.25e-4 | 50,686 |
| **FPSub-sail_6000** (new 2026-08-07) | 9.3327 | 1.25e-4 | 74,661 |
| **FPC-telS-A** (telegraph inflow) | **2.815435513740509** | 1.25e-4 | 22,523 |

New members (launched 2026-08-07), `D` from their own coarse `chi_obs`:
`FPCape-const_short` D = 2.6609876581600522 (area-preserving short/fat cape,
`y_scale` 4 -> 2.666667, `x_scale` 1 -> 1.5; aspect 3.076 -> 1.371 is the only
variable, nu unchanged); `FPSub-sail_6000` D = 3.9197 (same body as the 3900
member, Re_D 6000 via `nu` = 4.1886667e-4, NOT via U). Horizons **T = 220.5**
and **T = 310.0** -- 30.07 and 30.00 shedding periods above the manifest
spin-up cutoff `t_usable_lo` = 30.0, which is the strictest floor in
circulation (the family developed-flow floors are 18.0 cape / 7.65 sub, so
>= 30 periods holds under either convention). Run as ONE unsegmented job each
(`ibgpu.q` has `h_rt = s_rt = INFINITY`), so `times = arange(1,N+1)*0.45` is
the single monotone axis every product inherits.

**CAVEAT on `FPSub-sail_6000`'s inlet table (L010):** its `Re` column reads
**3900**, because in this ensemble Re IS the inlet-U axis (`U = (2/3900) Re`)
and U is deliberately held at 2. The physical Re_D = 6000 is carried by `nu`
alone. `dataset_piff`'s conditioning `zeta = (Re(t)-3900)/1700` therefore
reads 0 -- correct as a statement about the inflow, and exactly what makes
this member OOD.

`T_shed = D / (0.21 * qg.bc.inlet_velocity)`, D from the member's own
coarse `chi_obs` — reproduces the three constants above exactly. Per
family: FPC D=1.2484 (dt 2.5e-4; **FPC-telS-A dt 1.25e-4**), FPCape
D=2.6471 (dt 1.25e-4), FPSub-sail_3900 D=3.9197 / FPSub_3900 D=3.8439
(T_shed 9.1521, dt 1.25e-4). Developed-flow floors measured from the
family's constant-U member (valid-masked enstrophy reaching 0.8x its
long-run median): FPC 44.55, FPCape 18.0, FPSub-sail_3900 7.65,
FPSub_3900 5.40. DNS record ends: FPC-const 119.88, FPC-ramp 85.50,
FPCape-ou 90.00, FPCape-ramp 60.75, FPCape-tel 50.40, rest 119.70.

Domain `L = 25.132741` (8π) for all; coarse grid 256², fine 2048²,
scale 8. `k_phys = 2π·k_idx/L = k_idx/4`.
