# ONE CONVENTION — binding for every result, plot, table and log

Adopted 2026-08-06 (Sanaa). Mixed conventions inside a single results
folder cost us a wrong reconciliation and a void diagnostic; this file
ends that. **Anything shown to Sanaa uses these and only these.** A
deviation is a defect, not a style choice, and must be stated in the
artifact itself.

---

## 1. Wavenumber — PHYSICAL, always

```
k_phys = 2*pi*k_idx / L          L = 25.132741  (= 8*pi, FPC / cape / sub)
```

- Every axis label, band edge, table column and log line uses `k_phys`.
- **Never** report a bare mode index as "k". Ring index may appear only as
  a *secondary* column explicitly named `k_index`, never alone.
- Band edges are quoted in `k_phys`. (The legacy `band_table.csv` bands
  `0-10 / 10-25 / 25-50 / 50-85 / 85-128` are RING INDEX — legacy, do not
  copy that scheme into anything new.)
- L019: any spectral quantity meeting a physical constant uses `k_phys`.
  At `L = 8*pi` the index/physical confusion is a factor `(L/2pi)^2 = 16`
  in anything quadratic — large enough to flip a verdict.

## 2. Population — the TRAINING VALID MASK, always

```
m = 1{ chi_obs <= 0.5  and  chi_sponge <= 1e-2 }   (member's training mask)
```

- Applies to truth, prediction, numerators **and** denominators alike, and
  to injected closure fields as much as to losses (L001).
- **Spectra: valid-zero BEFORE the transform**, the same windowing on both
  sides so the comparison is like-for-like. Windowing convolves the
  spectrum, so band content is that of the *windowed* field — stated, not
  assumed (L013).
- Full-frame transforms are **banned** in model-vs-truth diagnostics. The
  model's Pi is zeroed inside the obstacle by construction while truth is
  large there, and the sharp edge dumps that mismatch into the high-k
  shells, where it reads as model error. This is not hypothetical: it
  produced `nr_jspec` v1's err/Pi = 22.6 at `k_phys` 44, which the
  identity `eps^2 = 1 + amp^2 - 2*amp*coh` proves impossible against a
  measured amplitude ratio of ~0.8.

## 3. Non-dimensionalisation

```
Pi*    = Pi_FF * D^2 / U(t)^2          omega* = omega * D / U(t)
u*     = u / U(t) + 1                  psi*   = psi / (U(t) * D)
```

`U(t)` from the member's inlet table; `D` from the coarse `chi_obs`.
`sigma_loc` is fitted on non-dimensional targets, so inverting it returns
non-dimensional — never re-scale a second time (L002).

## 4. Filter

Deployed `specg` chain, `dl = 1.5`, all-Gaussian, **radial**, no sharp
cutoff; coarsening by spectral truncation to the coarse square, not
avg-pool. `G[...]` always denotes this operator.

## 5. Jacobian

- `j32` = 3/2-padded product, **always unmasked** (the ruled `jac32`
  convention), including as `Pi_jac`'s coarse leg.
- Fine-side quantities are dealiased ON THE FINE GRID, then filtered once,
  and **never** re-dealiased — the filter already band-limits (L007).
- `NR_DEALIAS_JAC` masks `j32`'s output inside `_base_source` only. It must
  stay OFF whenever `Pi_jac` is injected, or the cancellation leaves
  `-[J32 - dealias(J32)]`, an unbalanced negative high-k source.

## 6. Error metrics

```
eps(k) = || arm - truth ||_shell / || truth ||_shell     (complex difference)
amp(k) = || arm ||_shell / || truth ||_shell
eps^2  = 1 + amp^2 - 2*amp*coh          <- record amp separately; this
                                           identity recovers coherence AND
                                           is a free consistency check
```

Never report a ratio of independently-summed band energies as an "error":
a fully decorrelated field with the right spectrum scores ~1.0 on it.
Signed quantities (`Pi`, `T_Z`, `T_E`, `epsZ`) are compared as
sign-coherent lobes, never as a ratio whose denominator crosses zero
(L005).

## 7. Reference rates

`sigma_coarse = 0.705/t`, `sigma_intrinsic = 0.575/t` (`docs/PAPER_NUMBERS.md`).
Drawn as reference lines, never as fits.
