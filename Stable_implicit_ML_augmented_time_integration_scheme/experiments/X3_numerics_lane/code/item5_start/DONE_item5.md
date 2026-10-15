# DONE — X3 item 5: order of the ramp + Taylor (ts1) start defect (Opus Builder B, 2026-10-15)

Spec: `spec/X3_spec_v1.md` v1.2, §6 and §8.4. Code: `x3_start.py`, a numpy twin of the locked step and the production
ramp. Numbers are from `results/start_report.json` and `run.log`.

## Verdict

**1. The ts1 defect is exactly the predicted O(h_r³) term (spec §8.4 PASS).** The direct test isolates
δ₁ = u_ts1 − u_oracle at t₀ + h_r: two runs that differ only in the history of the first ramp step. It then fits
δ₁ = C·h_r^p.
- **Scalar, non-stiff (λ = 0; ε = 0.5, so N̈ includes the nonlinearity).**
  - K = 1: p = 2.970. C/[(1/96)·N̈₀] → 0.9931 at the smallest h. **PASS** (p within 0.1 of 3, C within 10 %).
  - K = 3: p = 3.011, ratio → 0.9982. **PASS.**
- **Scalar, stiff (fixed λ = −1e2, −1e4).** δ₁ itself fits p = 0.002–2.6, because the damping varies along the ladder.
  δ₁ divided by the predicted stiff factor W_{n−1}(x_r)/W_{n−1}(0) (x_r = λh_r) fits p = 2.966 / 2.988 / 2.970 / 2.993.
  The ratio to the full prediction (1/96)·h_r³·N̈₀·W(x_r)/W(0) is 0.89–0.9998, tending to 1 as h → 0.
  - So the stiff damping factor is confirmed. W(x)/W(0) = 0.561 (−1), 0.083 (−5), 0.0168 (−10), 2.5e-3 (−20),
    2.3e-5 (−100), 2.4e-8 (−1000).
- **1D nonlinear heat (κ₀T³, production CENTRAL4 stencil, + advection; N = 64; vector prediction
  E(X_r)⁻¹·h_r·EW_{n−1}(X_r)·(−h_r²/2)·N̈₀).**
  - Over M ≤ 1: p = 2.994 (pairs 2.998, 2.997, 2.993, 2.986).
  - |δ₁|/|prediction| = 1.0014 to 1.052 over M = 1/16..32.
  - cos(δ₁, prediction) = 0.999999 at M = 1/16, 0.9998 at M = 1, 0.926 at M = 16, 0.859 at M = 32. At large M the
    coupling of the dropped chord term grows.

**2. Global consequence at t₀ + Δt.** Most of δ₁ is carried to t₀ + Δt (δ_end/δ₁ ≈ 1.00–1.08 non-stiff) and is damped
on stiff modes (δ_end/δ₁ → 0 at λ = −1e4). On the 1D heat problem (production K rule = 1 for M ≤ 16), the ratio of
start errors with the ts1 history to those with exact history is:
- M = 1/16: **4800**
- M = 1: 24
- M = 2: 7.4
- M = 4: 2.9
- M = 8: 1.5
- M = 16: 1.1
- M = 32: 0.92

So ts1 dominates the start error only while x_r = h_r|λ|max ≲ 5.

**3. Against the convergence theory.** For a zero-stable or contractive recursion, starting errors pass into the global
error without gain. So global order p = 4 needs start values accurate to O(Δt⁴) (Hairer–Wanner I/II, starting-value
condition; same in the B-convergence setting).
- At fixed K the ts1 defect is O(Δt³) and caps the observed order at 3 in the non-stiff regime. Measured: P1 x = 0,
  K = 1 overall order 2.84; the exact-history oracle gives 5.06, the local error.
- Under the production rule K = max(1, ⌈log₂(M/8)⌉), h_r ∈ (4, 8]·Δt_RK3 for M > 16 and h_r = Δt/2 for M ≤ 16. The
  defect is therefore Δt-independent for M > 16, a floor of size (1/96)·h_r³·N̈₀·W(x_r)/W(0). Its damping factor
  W(x_r)/W(0) is ≤ 1.7e-2 once x_r ≥ 10.

**4. The heater is not start-limited. No GPU run is needed (§6.3).** The recorded GPU cells already compare the ramp with
the exact (+oracle) start on H1_128 (results/R/entries; one change per pair). Final errors, ramp vs oracle:

| M | ramp | oracle |
|---|---|---|
| 10 | 1.57630e-6 | 1.57631e-6 |
| 20 | 3.10675e-6 | 3.10680e-6 |
| 50 | 7.788e-6 | 7.786e-6 |
| 90 | 1.4180e-5 | 1.4175e-5 |
| 450 | 7.070e-5 | 7.047e-5 |
| 1000 | 1.820e-4 | 1.810e-4 |
| 1500 | 2.798e-4 | 2.776e-4 |
| 2250 | 4.076e-4 | 4.028e-4 |

They differ by ≤ 1.2 % at every rung. The ramp's own start error (1.1e-9 at ×10, up to 6.1e-5 at ×2250) is mostly
damped by later steps. That matches the laptop picture: the heater's h_r ≥ 4.4 Δt_RK3 puts x_r in the damped regime.

- consistency check: three independent diagnostics agree. (i) The closed-form prediction (1/96)·h_r³·N̈₀·W(x_r)/W(0),
  with N̈₀ analytic for P1 and from a 4th-order FD of the reference for P2 (FD self-consistency 1e-4). (ii) The measured
  ts1 − oracle difference. (iii) The recorded GPU ramp vs +oracle errors (≤ 1.2 % effect). The order fit itself is
  validated on a smooth problem with a known answer (U3).

## Checks (from `code/item5_start/`: `python x3_start.py` → `run.log`, `results/start_report.json`)

- **U1.** Scalar amplification: one step on u′ = λu gives P/E(x), max error 2.7e-16 (x = 0 … −900).
- **U2.** Cubic exactness of the numpy step (u = t^J, J = 0..3, x ∈ {0, −1, −10, −100, −1000}, exact history): 1.1e-16.
- **U3.** Known answer: λ = 0, u′ = g′(t) ⇒ δ_start = h_r³·g‴(0)/96 + O(h_r⁴). Fitted order 3.016 (pairs 3.047 → 3.002);
  ratio to h_r³·g‴/96 → 1.0014. This validates the order-fit code path.
- **References.** scipy Radau rtol 1e-13, convergence shown by the rtol·10 rerun: self-difference ≤ 2.5e-13 (P1),
  1.0e-13 (P2). Errors below ~3e-13 are not resolved; this affects the P1 λ = −1e4 overall-order rows (errors
  7e-12 → 4e-14), which are therefore not order measurements.
- **Solver robustness.**
  - P1 uses exact Newton (complex-step dG/du). The chord drops f″, which couples the carried time component and
    stalled at x ≤ −100.
  - P2 uses the production chord, then a central-difference dG/du after 8 passes.
  - Stop rule: |G| ≤ 1e-13·|F| or update ≤ 1e-12·|u|. Residuals at stiff x carry Horner round-off ~ eps·|x|⁵·c₅.
  - Unconverged steps return NaN and are excluded by the NaN-safe fit (L016). Remaining NaN cells: P2 oracle K=1 at
    M = 128, and the P2 one-regular-step at M = 64, 128. None is used in a verdict.
- RAM < 0.3 GB. Every run was started only with > 2.5 GB free (gated runner script).

## Files

- `code/item5_start/x3_start.py` (new):
  - step and ramp: `step` (lines 156–231), `ramp` (233–251);
  - helpers: `fit_order` (253–263, NaN-safe), `ref_solve`;
  - `unit_checks` (279–340);
  - the §6 regimes: `run_P1` (fixed-x and fixed-λ families; K = 1, 2, 3; oracle) and `run_P2` (K rule, K = 1, 2, 3,
    oracle; one regular step);
  - the §8.4 direct test: `Wm_ratio`, `direct_P1`, `direct_P2`.
- No runner edit, no switch, no queue: the start is the locked ramp, and the existing +oracle cells answer §6.3.
EOF
cd "C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/X3_numerics_lane/code/item5_start" && grep -n "^def step\|^def ramp\|^def fit_order\|^def unit_checks\|^def run_P1\|^def direct_P1" x3_start.py