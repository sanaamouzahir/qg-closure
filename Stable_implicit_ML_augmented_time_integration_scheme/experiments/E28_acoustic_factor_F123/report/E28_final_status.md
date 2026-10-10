# E28 acoustic factor F1/F2/F3: final status (coordinator, 2026-10-10)

Laptop only, float64. Every stream has finished and no E28 process is running. T5, the 16³ copy, was not run; the 3D
work went to lane A1 (E29) instead.

| stream | report | one-line result |
|---|---|---|
| T0 symbols | T0.md | One surviving table; Sanaa's and E18's tables reconciled to ±0.01 by single definition swaps. Every form turns negative at CFL 12–16 (dissipation mismatch). |
| T1 inner solve | T1.md | Heat-free states pass. Every heated state fails "flat". GCRO false convergences on heated chords. M⁻¹ cost: F1 1.3×, F2 1.6×, F3 k2 3.5× heat-only (loaded). |
| T2/T3 marches | T2.md, T3.md | Heated cases cost 0.07–0.4× RK3's f-calls. The split is cheapest at ≥ 1e-3 but never reaches 1e-4. Heated limiters: GCRO recycling on the stiff chord, then the inexact inner solve. Sod: no harm. |
| T4 cost | T4.md | w_S ≈ 0.04–0.05. FFT conditioner flat at 1–4 iterations. F1 COCG+FFT at 1e-1 (0.22 f per μ⁻¹, one-solve); F2 GMRES+FFT at 1e-3 (0.29 f). |
| T6 algebra | T6.md, T6_cost_128.md | F2 elimination 5.5e-15; partial fractions 2.4e-15; one-solve μ⁻¹ 8.7e-17; E18's complex GMRES was non-unitary. |
| T7 dissipation fix | T7_dissipation_fix.md | Candidate (a) passes without heat up to CFL 32; heated FAIL (product limit, inexact heat block). |
| T8 heated fixes | T8_heated_fixes.md | Arm for 3D: P+TH, i.e. the temperature-form heat block. Heated Mach-0.3 wave at CFL 8: 55.6 f/step, where P fails. |
| T9 phase 2 (pe_pfloor) | T9_phase2.md | Recommendation to A1: P+TH + one-solve + stall2g + k3 + chord refresh every pass + portable F2(a). The portable variable-velocity F2(a) is verified to 1.2e-13. Three-set addendum: cost equal; pe_* are 2.2–2.5× less accurate than option B at CFL 4–8 on the heated moving wave. |

**Defaults now in the E28 library** (code/e28_precond.py):
- one-solve μ⁻¹ (Sanaa's ruling; E28_MU_MODE=two restores the old form);
- true-residual check in MONITOR mode: log and count false claims, no restart (main-thread decision 2026-10-10;
  E28_TRUE_CHECK=restart or off).

Every table written before those switches is labelled two-solve or true-check restart in the LOG.

**Open:**
- Heated CFL ≥ 16.
- Heated Mach 0.7 at CFL ≥ 8 (the product limit).
- A cheap variable-velocity conditioner for F2(a).
- Quiet-window wall timing: never possible; the machine stayed loaded and E29 held the RAM. Every wall figure is
  "loaded", and those from 04:03–13:04 are void because the laptop slept.
- Pure adiabatic / pure isothermal / reversed-order march controls (deferred in T2).
- The weight choice per family (A1 / E27).

**Incidents:** see the LOG and docs/INCIDENT_LOG.md (the name-based kill, external terminations, three early test
files removed and regenerated, the laptop sleep). The proposed machine checks (kill and delete hooks) need Sanaa's
approval.
