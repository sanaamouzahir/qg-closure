# PAPER NUMBERS — pinned, convention-complete results

Every entry here is PUBLICATION-READY: measured under a frozen convention,
provenance-stamped, and not subject to revision unless the underlying
convention changes (in which case the entry is superseded explicitly, never
edited in place). Entries are pinned by Sanaa. Anything not in this file is
provisional, regardless of how good it looks.

---

## 1. Chaos / decorrelation rates — noreflection system (PINNED 2026-08-05)

**sigma_intrinsic = 0.575 / t** (reference system)
**sigma_coarse    = 0.705 / t** (model system)
**gap = 1.23x** (was 2.16x on the old system)

| flow | eps | fit window [t-t0] | sigma [1/t] | R^2 | t_double | excluded |
|---|---|---|---|---|---|---|
| filtered (fine) | 1e-8 | [2.50, 15.00] | 0.561 +- 0.007 | 0.958 | 1.24 | no |
| filtered (fine) | 1e-4 | [2.50, 14.05] | 0.613 +- 0.005 | 0.987 | 1.13 | no |
| filtered (fine) | 1e-2 | [2.50, 7.35]  | 0.550 +- 0.008 | 0.979 | 1.26 | no |
| filtered (fine) | 1e-1 | — | — | — | — | YES (E>0.1 by 2.80) |
| coarse (model)  | 1e-8 | [2.50, 15.00] | 0.714 +- 0.003 | 0.993 | 0.97 | no |
| coarse (model)  | 1e-4 | [2.50, 11.55] | 0.633 +- 0.004 | 0.989 | 1.10 | no |
| coarse (model)  | 1e-2 | [2.50, 5.17]  | 0.769 +- 0.020 | 0.936 | 0.90 | no |
| coarse (model)  | 1e-1 | — | — | — | — | YES (E>0.1 at 0.00) |
| fine unfiltered (control) | 1e-8/1e-4/1e-2 | see doc | 0.627 / 0.630 / 0.597 | 0.96-0.99 | ~1.1 | 1e-1 YES |

Rung scatter: intrinsic 0.550-0.613 (+-5.5%); coarse 0.633-0.769 (+-9.6%);
control 0.618 (+-2.7%). Common-window [2.5, 11.5] cross-check preserves the
ratio (1.22x).

**Operational definitions (do not paraphrase in the paper):**
- sigma_intrinsic: twin pair of FINE 2048^2 simulations, each FILTERED with
  the certified specg filter, then compared. The REFERENCE system's rate.
- sigma_coarse: twin pair of 256^2 coarse runs, jac32 Jacobian (no Jacobian
  dealias), gmask Brinkman, lrs BC. The MODEL system's rate.
- Perturbation: applied to the IC ONLY, both twins; omega perturbed by
  eps*rms*white noise, then u, v, psi RE-DERIVED via the solver's own puv().
- E(t) = rel-L2 over the population below; slope fitted only on the clean
  exponential window (post-transient, pre-saturation), per-rung windows
  recorded; rung consistency is the Lyapunov certification; saturated rungs
  EXCLUDED, never averaged.
- Population: coarse valid mask, chi_obs <= 0.5 AND chi_sponge <= 1e-2, NO
  upstream cut (58433 / 65536 px). The pre-registered upstream cut was
  dropped by the production ruling before the runs; the pre-registration
  text is retained in the source doc as the timestamp record.

**Conventions:** filter alpha=1.5, delta_les=1.5, no sharp cutoff, spectral
truncation to the coarse square; coarse grid 256^2 (Nyquist k_phys = 32);
jac32 divergence-form Jacobian, gates a-d certified on the rollout
construction; free-stream U-advection present and gate-e checked.

**Provenance:** twin sims mseas job 1840779 (exit 0, sha256 cross-host
verified); coarse ladder ORCD job 19736940, all rungs post-U-fix (fix in
nr_common.py first commit 0554394; gate-e 1.4e-16); analysis + figures ran
off-mseas. Source: docs/Decorrelation_time.md, commit **65d9638**, branch
exp/sgs-closure. Figures: rollout_diags/NR_rollout_certification/
fig_decorr_{filtered,coarse,fine_control,combined}.png.

**Interpretation pinned with the numbers:** the model-vs-reference gap closed
from 2.16x to 1.23x, driven ENTIRELY by the model rate falling (1.19 ->
0.705, decisive) while the reference rate held (0.55 -> 0.575, unchanged
within uncertainty — the predicted increase is NOT claimed). Separately: the
no-model arm's fast divergence from truth is NOT chaos (rel 0.70 by the first
sample at 0.27 t, unreachable at 0.575/t) — it is the O(1) magnitude of the
omitted SGS term; the chaos floor (t_double ~1.2 t) is the closure's headroom.

**Known caveats carried with the numbers:** one seed per eps rung (direction
sampling is the dominant uncertainty on sigma_intrinsic and is why the +4.5%
shift is not claimed); no A/B separating jac32 from the restored U-advection
in the coarse-rate drop; the old-system 0.55/1.19 reference is not a
controlled A/B (different grid, filter, and twin code).

---

## 2. Rollout pipeline verification (PINNED 2026-08-05)

**R-arm residual: 1.79e-16 median** — injecting exactly G[RHS_fine] -
RHS_coarse each step lands the 256^2 coarse trajectory on the filtered truth
at machine precision. New-system equivalent of the old rig's 4.3e-16.
Provenance: NR_rarm/, certification orders 1/2/3/5 (sponge parity, jac32
gates on the rollout construction, IC provenance), cert_orders123.json.
