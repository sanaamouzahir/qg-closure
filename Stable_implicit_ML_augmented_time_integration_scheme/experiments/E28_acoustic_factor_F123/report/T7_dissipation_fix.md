# E28 T7: dissipation-matched L_ac (going beyond CFL 12)

Stream T7, laptop only. Code: `code/t7_symbols.py` (symbols). Results: `results/T7/`. Weight set: option B.

## 1. Symbol table (posted early)

What was run: constant-coefficient 1D Fourier symbols of M^-1 A, no march, same definition set as T0
(gamma 5/3, R 0.6, CFL = (c+|u|) dt/dx, the code's heat stencil, linear-weight J with Roe dissipation and Doppler,
w = s/(1+s) from the stencil diagonal). Number = min over theta in (0, pi] of min Re eig(M^-1 A). Wall 4 min.

The candidates. Each one is a single change to the derivative inside L_ac:
- base: central-6, L_ac = -(i s6/dx) Ahat. This is T0's table, reproduced to 0.0 in every cell.
- (a): the upwind-5 flux-split derivative of L_ac's own flux. L_ac = -(i s6/dx) Ahat - (d6/dx) |Ahat|, where |Ahat| is
  the Roe matrix of Ahat itself. In real space the added term is +(1/60 dx) delta^6(|Ahat| x), the same scale as J's d6.
  At w = 0 with the boost, this IS J (checked: difference 3.7e-15).
- (b): central-6 plus J's own dissipation, -(d6/dx) |A_Euler| (velocity u for F2, 0 for F1). The scale is exactly J's d6.
- (c): central-6 plus a scalar Rusanov-type term -(d6/dx) rho I, with rho the spectral radius of Ahat
  (a sub-variant cJ uses J's c+|u|; it lands within 0.05 of (c) and is in the full file).
- F3 means F3-adiabatic (ruling 1): w = 0 in B.

### F2 (Doppler product) and F3ad/F2 (spec F3). Cell = base / a / b / c

| Mach | r_h | CFL 1 | CFL 4 | CFL 8 | CFL 12 | CFL 16 | CFL 24 | CFL 32 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.00 / 1.00 / 1.00 / 0.56 | 1.00 / 1.00 / 1.00 / 0.17 | 0.92 / 1.00 / 1.00 / 0.07 | 0.00 / 1.00 / 1.00 / 0.03 | -1.63 / 1.00 / 1.00 / 0.02 | -7.05 / 1.00 / 1.00 / 0.01 | -15.3 / 1.00 / 1.00 / 0.01 |
| 0 | 30 | 0.91 / 0.90 / 0.71 / 0.60 | 0.57 / 0.59 / -11.0 / 0.19 | 0.42 / 0.49 / -55.8 / 0.07 | 0.35 / 0.32 / -132 / 0.04 | -0.78 / 0.09 / -239 / 0.02 | -5.16 / -0.36 / -546 / 0.01 | -11.8 / -1.03 / -976 / 0.01 |
| 0 | 1000 | 0.90 / 0.88 / -12.2 / 0.59 | 0.55 / 0.57 / -423 / 0.19 | 0.42 / 0.49 / -1912 / 0.07 | 0.36 / 0.34 / -4449 / 0.04 | -0.76 / 0.11 / -8019 / 0.02 | -5.13 / -0.33 / -18243 / 0.01 | -11.8 / -0.77 / -32570 / 0.01 |
| 0.3 | 0 | 1.00 / 1.00 / 1.00 / 0.65 | 1.00 / 1.00 / 1.00 / 0.29 | 0.92 / 1.00 / 1.00 / 0.18 | 0.00 / 1.00 / 1.00 / 0.13 | -1.63 / 1.00 / 1.00 / 0.11 | -7.05 / 1.00 / 1.00 / 0.09 | -15.3 / 1.00 / 1.00 / 0.08 |
| 0.3 | 30 | 0.97 / 0.92 / 0.82 / 0.62 | 0.69 / 0.60 / -0.76 / 0.21 | 0.23 / 0.20 / -6.20 / 0.08 | -0.01 / 0.03 / -11.2 / 0.04 | -1.08 / -0.02 / -15.3 / 0.01 | -5.29 / -0.04 / -21.6 / -0.03 | -11.7 / -0.04 / -25.9 / -0.04 |
| 0.3 | 1000 | 0.95 / 0.89 / -1.58 / 0.60 | 0.67 / 0.57 / -82.1 / 0.20 | 0.19 / 0.18 / -249 / 0.08 | -0.02 / 0.01 / -411 / 0.04 | -1.05 / -0.03 / -548 / -0.00 | -5.24 / -0.05 / -754 / -0.04 | -11.7 / -0.05 / -898 / -0.05 |
| 0.7 | 0 | 1.00 / 1.00 / 1.00 / 0.63 | 1.00 / 1.00 / 1.00 / 0.26 | 0.92 / 1.00 / 1.00 / 0.14 | 0.00 / 1.00 / 1.00 / 0.10 | -1.63 / 1.00 / 1.00 / 0.08 | -7.05 / 1.00 / 1.00 / 0.06 | -15.3 / 1.00 / 1.00 / 0.05 |
| 0.7 | 30 | 0.95 / 0.83 / 0.79 / 0.61 | 0.14 / 0.20 / -0.45 / 0.20 | -0.39 / -0.30 / -3.33 / -0.22 | -1.20 / -1.10 / -6.40 / -0.66 | -2.43 / -2.26 / -9.12 / -1.26 | -4.96 / -4.09 / -13.4 / -2.57 | -11.4 / -4.63 / -16.5 / -3.63 |
| 0.7 | 1000 | 0.90 / 0.79 / -0.50 / 0.59 | 0.05 / 0.12 / -50.4 / 0.14 | -0.43 / -0.35 / -150 / -0.27 | -1.23 / -1.14 / -251 / -0.69 | -2.47 / -2.29 / -341 / -1.29 | -4.93 / -4.13 / -481 / -2.59 | -11.3 / -4.67 / -584 / -3.65 |

### F3ad/F2 (A_lin^-1 exact). Cell = base / a / b / c

| Mach | r_h | CFL 1 | CFL 4 | CFL 8 | CFL 12 | CFL 16 | CFL 24 | CFL 32 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.00 / 1.00 / 1.00 / 0.56 | 1.00 / 1.00 / 1.00 / 0.17 | 0.92 / 1.00 / 1.00 / 0.07 | 0.00 / 1.00 / 1.00 / 0.03 | -1.63 / 1.00 / 1.00 / 0.02 | -7.05 / 1.00 / 1.00 / 0.01 | -15.3 / 1.00 / 1.00 / 0.01 |
| 0 | 30 | 0.96 / 1.00 / 1.00 / 0.74 | 0.84 / 1.00 / 1.00 / 0.48 | 0.76 / 1.00 / 1.00 / 0.38 | 0.37 / 1.00 / 1.00 / 0.34 | -0.90 / 1.00 / 1.00 / 0.32 | -5.20 / 1.00 / 1.00 / 0.30 | -11.8 / 1.00 / 1.00 / 0.29 |
| 0 | 1000 | 0.94 / 1.00 / 1.00 / 0.75 | 0.82 / 1.00 / 1.00 / 0.49 | 0.75 / 1.00 / 1.00 / 0.39 | 0.37 / 1.00 / 1.00 / 0.35 | -0.91 / 1.00 / 1.00 / 0.33 | -5.21 / 1.00 / 1.00 / 0.31 | -11.8 / 1.00 / 1.00 / 0.30 |
| 0.3 | 0 | 1.00 / 1.00 / 1.00 / 0.65 | 1.00 / 1.00 / 1.00 / 0.29 | 0.92 / 1.00 / 1.00 / 0.18 | 0.00 / 1.00 / 1.00 / 0.13 | -1.63 / 1.00 / 1.00 / 0.11 | -7.05 / 1.00 / 1.00 / 0.09 | -15.3 / 1.00 / 1.00 / 0.08 |
| 0.3 | 30 | 1.00 / 1.00 / 1.00 / 0.73 | 0.97 / 1.00 / 1.00 / 0.44 | 0.94 / 1.00 / 1.00 / 0.33 | 0.38 / 1.00 / 1.00 / 0.29 | -0.85 / 1.00 / 1.00 / 0.27 | -4.99 / 1.00 / 1.00 / 0.24 | -11.4 / 1.00 / 1.00 / 0.23 |
| 0.3 | 1000 | 0.98 / 1.00 / 1.00 / 0.73 | 0.94 / 1.00 / 1.00 / 0.44 | 0.91 / 1.00 / 1.00 / 0.33 | 0.38 / 1.00 / 1.00 / 0.29 | -0.85 / 1.00 / 1.00 / 0.27 | -4.99 / 1.00 / 1.00 / 0.25 | -11.4 / 1.00 / 1.00 / 0.23 |
| 0.7 | 0 | 1.00 / 1.00 / 1.00 / 0.63 | 1.00 / 1.00 / 1.00 / 0.26 | 0.92 / 1.00 / 1.00 / 0.14 | 0.00 / 1.00 / 1.00 / 0.10 | -1.63 / 1.00 / 1.00 / 0.08 | -7.05 / 1.00 / 1.00 / 0.06 | -15.3 / 1.00 / 1.00 / 0.05 |
| 0.7 | 30 | 1.00 / 1.00 / 1.00 / 0.65 | 0.98 / 1.00 / 1.00 / 0.29 | 0.95 / 1.00 / 1.00 / 0.17 | 0.38 / 1.00 / 1.00 / 0.13 | -0.84 / 1.00 / 1.00 / 0.11 | -5.00 / 1.00 / 1.00 / 0.09 | -11.4 / 1.00 / 1.00 / 0.08 |
| 0.7 | 1000 | 0.98 / 1.00 / 1.00 / 0.65 | 0.94 / 1.00 / 1.00 / 0.29 | 0.90 / 1.00 / 1.00 / 0.17 | 0.39 / 1.00 / 1.00 / 0.13 | -0.83 / 1.00 / 1.00 / 0.11 | -4.99 / 1.00 / 1.00 / 0.09 | -11.4 / 1.00 / 1.00 / 0.08 |

### F1 (at-rest product). Cell = base / a / b / c

| Mach | r_h | CFL 1 | CFL 4 | CFL 8 | CFL 12 | CFL 16 | CFL 24 | CFL 32 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.00 / 1.00 / 1.00 / 0.56 | 1.00 / 1.00 / 1.00 / 0.17 | 0.92 / 1.00 / 1.00 / 0.07 | 0.00 / 1.00 / 1.00 / 0.03 | -1.63 / 1.00 / 1.00 / 0.02 | -7.05 / 1.00 / 1.00 / 0.01 | -15.3 / 1.00 / 1.00 / 0.01 |
| 0 | 30 | 0.91 / 0.90 / 0.71 / 0.60 | 0.57 / 0.59 / -11.0 / 0.19 | 0.42 / 0.49 / -55.8 / 0.07 | 0.35 / 0.32 / -132 / 0.04 | -0.78 / 0.09 / -239 / 0.02 | -5.16 / -0.36 / -546 / 0.01 | -11.8 / -1.03 / -976 / 0.01 |
| 0 | 1000 | 0.90 / 0.88 / -12.2 / 0.59 | 0.55 / 0.57 / -423 / 0.19 | 0.42 / 0.49 / -1912 / 0.07 | 0.36 / 0.34 / -4449 / 0.04 | -0.76 / 0.11 / -8019 / 0.02 | -5.13 / -0.33 / -18243 / 0.01 | -11.8 / -0.77 / -32570 / 0.01 |
| 0.3 | 0 | 0.96 / 0.87 / 0.87 / 0.73 | 0.60 / 0.68 / 0.68 / 0.40 | -0.17 / -0.16 / -0.16 / -0.02 | -2.03 / -2.04 / -2.04 / -0.90 | -4.80 / -4.81 / -4.81 / -2.06 | -13.0 / -13.0 / -13.0 / -5.04 | -24.7 / -24.7 / -24.7 / -8.79 |
| 0.3 | 30 | 0.83 / 0.69 / 0.72 / 0.65 | 0.10 / 0.06 / -1.74 / 0.07 | 0.02 / 0.01 / -13.4 / 0.01 | 0.01 / 0.00 / -33.6 / 0.00 | -0.83 / -0.86 / -62.8 / -0.20 | -5.57 / -5.58 / -147 / -3.28 | -12.2 / -12.2 / -265 / -7.19 |
| 0.3 | 1000 | 0.17 / 0.09 / -1.11 / 0.14 | 0.00 / 0.00 / -114 / 0.00 | 0.00 / 0.00 / -515 / 0.00 | 0.00 / 0.00 / -1218 / 0.00 | 0.00 / 0.00 / -2212 / 0.00 | 0.00 / 0.00 / -5065 / 0.00 | 0.00 / -0.00 / -9068 / 0.00 |
| 0.7 | 0 | 0.87 / 0.79 / 0.79 / 0.78 | 0.06 / 0.12 / 0.12 / 0.10 | -3.19 / -3.32 / -3.32 / -1.91 | -9.78 / -9.90 / -9.90 / -5.29 | -19.3 / -19.4 / -19.4 / -9.58 | -46.8 / -46.9 / -46.9 / -20.5 | -85.6 / -85.7 / -85.7 / -34.1 |
| 0.7 | 30 | 0.81 / 0.68 / 0.67 / 0.68 | 0.12 / 0.08 / 0.09 / 0.08 | 0.02 / 0.01 / 0.01 / 0.01 | -2.69 / -2.72 / -3.17 / -1.79 | -8.33 / -8.28 / -8.41 / -5.91 | -24.4 / -24.3 / -22.1 / -16.7 | -46.8 / -46.6 / -39.4 / -30.4 |
| 0.7 | 1000 | 0.18 / 0.12 / 0.16 / 0.16 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |

### F3ad/F1. Cell = base / a / b / c

| Mach | r_h | CFL 1 | CFL 4 | CFL 8 | CFL 12 | CFL 16 | CFL 24 | CFL 32 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.00 / 1.00 / 1.00 / 0.56 | 1.00 / 1.00 / 1.00 / 0.17 | 0.92 / 1.00 / 1.00 / 0.07 | 0.00 / 1.00 / 1.00 / 0.03 | -1.63 / 1.00 / 1.00 / 0.02 | -7.05 / 1.00 / 1.00 / 0.01 | -15.3 / 1.00 / 1.00 / 0.01 |
| 0 | 30 | 0.96 / 1.00 / 1.00 / 0.74 | 0.84 / 1.00 / 1.00 / 0.48 | 0.76 / 1.00 / 1.00 / 0.38 | 0.37 / 1.00 / 1.00 / 0.34 | -0.90 / 1.00 / 1.00 / 0.32 | -5.20 / 1.00 / 1.00 / 0.30 | -11.8 / 1.00 / 1.00 / 0.29 |
| 0 | 1000 | 0.94 / 1.00 / 1.00 / 0.75 | 0.82 / 1.00 / 1.00 / 0.49 | 0.75 / 1.00 / 1.00 / 0.39 | 0.37 / 1.00 / 1.00 / 0.35 | -0.91 / 1.00 / 1.00 / 0.33 | -5.21 / 1.00 / 1.00 / 0.31 | -11.8 / 1.00 / 1.00 / 0.30 |
| 0.3 | 0 | 0.96 / 0.87 / 0.87 / 0.73 | 0.60 / 0.68 / 0.68 / 0.40 | -0.17 / -0.16 / -0.16 / -0.02 | -2.03 / -2.04 / -2.04 / -0.90 | -4.80 / -4.81 / -4.81 / -2.06 | -13.0 / -13.0 / -13.0 / -5.04 | -24.7 / -24.7 / -24.7 / -8.79 |
| 0.3 | 30 | 0.99 / 0.91 / 0.91 / 0.82 | 0.81 / 0.78 / 0.78 / 0.59 | 0.60 / 0.61 / 0.61 / 0.48 | 0.40 / 0.57 / 0.57 / 0.43 | -0.02 / 0.55 / 0.55 / 0.41 | -3.61 / 0.54 / 0.54 / 0.38 | -9.54 / 0.53 / 0.53 / 0.36 |
| 0.3 | 1000 | 0.98 / 0.91 / 0.91 / 0.82 | 0.81 / 0.78 / 0.78 / 0.59 | 0.58 / 0.59 / 0.59 / 0.48 | 0.38 / 0.55 / 0.55 / 0.43 | -0.04 / 0.53 / 0.53 / 0.41 | -3.61 / 0.52 / 0.52 / 0.38 | -9.55 / 0.51 / 0.51 / 0.37 |
| 0.7 | 0 | 0.87 / 0.79 / 0.79 / 0.78 | 0.06 / 0.12 / 0.12 / 0.10 | -3.19 / -3.32 / -3.32 / -1.91 | -9.78 / -9.90 / -9.90 / -5.29 | -19.3 / -19.4 / -19.4 / -9.58 | -46.8 / -46.9 / -46.9 / -20.5 | -85.6 / -85.7 / -85.7 / -34.1 |
| 0.7 | 30 | 0.97 / 0.86 / 0.86 / 0.80 | 0.54 / 0.51 / 0.51 / 0.51 | -0.21 / -0.05 / -0.05 / 0.03 | -0.56 / -0.11 / -0.11 / -0.08 | -1.01 / -0.10 / -0.10 / -0.09 | -3.08 / -0.09 / -0.09 / -0.08 | -7.95 / -0.09 / -0.09 / -0.06 |
| 0.7 | 1000 | 0.97 / 0.86 / 0.86 / 0.80 | 0.54 / 0.49 / 0.49 / 0.51 | -0.24 / -0.09 / -0.09 / -0.00 | -0.61 / -0.15 / -0.15 / -0.12 | -1.08 / -0.15 / -0.15 / -0.14 | -3.13 / -0.15 / -0.15 / -0.15 | -8.00 / -0.15 / -0.15 / -0.15 |

Full grid with CFL {0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32}, max |eig| and spread: `results/T7/T7_symbols.md`.

### What the symbol table says

- **Candidate (a) removes the grid-scale failure everywhere.** In the baseline the minimum sits at theta 0.92-0.98 pi in
  every negative cell. With (a), no cell has its minimum there for that reason.
- **No heat:** F2(a) = 1.00 at every Mach number and every CFL up to 32. This is expected, because at w = 0 F2(a) is
  J itself. F1(a) = 1.00 at rest up to CFL 32. In flow, F1(a) is still Doppler-limited (Mach 0.3: -0.16 at CFL 8).
  That is F1's known defect, not dissipation.
- **F3ad/F2 with (a) = 1.00 in every class, CFL 0.5-32.** This is an identity, not a finding. With B = dt J, A_lin
  equals the linear chord A exactly. So "F3-exact" is A^-1. The real F3 quality is set by the k inner iterations and
  their base preconditioner. That is measured on real states in section 4.
- **Heat at rest:** the F1 = F2(a) product gives 0.49 / 0.32 / 0.09 at CFL 8 / 12 / 16 (base: 0.42 / 0.35 / -0.78).
  It turns negative at CFL 24 (-0.36) and CFL 32 (-1.03). The minimum is now exactly at theta = pi. There, the
  dissipation of (a) uses the heat-consistent speed c_e, while J uses the adiabatic c. So a residual dissipation
  mismatch remains in the heated product beyond CFL ~20.
- **Candidate (b) is ruled out.** It uses J's |A| with the heat-consistent central part, and it is far worse with
  heat: -11 at CFL 4, r_h 30, at rest. The dissipation must belong to the same matrix as the central derivative.
- **Moving heated gas, F2(a):**
  - Mach 0.3: 0.20 / 0.03 / -0.02 / -0.04 at CFL 8 / 12 / 16 / 32. Baseline: 0.23 / -0.01 / -1.08 / -11.7.
    The minimum sits at mid wavenumbers (theta 0.3-0.6 pi), so this is the product's heat-Doppler structure, not
    dissipation. The magnitude stays tiny instead of growing like CFL^2.
  - Mach 0.7: negative from CFL 6 in both baseline and (a), with the minimum at 0.55 pi. This is the product limit
    T0 already found, and (a) does not change it.
- **Candidate (c), scalar Rusanov, is ruled out.** It stays positive at rest but is tiny: 0.07 at CFL 8 and 0.01 at
  CFL 24. The term over-damps the entropy mode: M -> 1 + a1 z + a2 z^2 there while A = 1, so the ratio goes to 0.
  In flow it is negative at Mach 0.3 / 0.7 for F1. Its one advantage, a scalar elimination, does not pay for this.
- **Chosen for the next steps: (a).**

## 2. Dense check (`code/t7_dense.py`, `results/T7/T7_dense.md`)

What was run: T0's dense-check protocol with the candidate B swapped in.
- Grid: N = 64.
- States: uniform gas at rest, and a smooth 1e-2 wave at Mach 0, 0.3 and 0.7.
- Heat r_h 0 and 30; CFL 1 / 4 / 8 / 16 / 24 / 32.
- Dense J = FD columns of the real linear-weight f.
- Quantity: dense 3N x 3N eigenvalues of M^-1 A, against the symbol at the mean state.

Results:
- **Uniform state:** dense = symbol in every cell (identity check).
  - With (a): 0 negative eigenvalues at every CFL up to 32 without heat.
  - Baseline: 8-16 negative eigenvalues from CFL 16.
- **Real J vs analytic (a):** at w = 0 the analytic (a) differs from dt x the real linear-weight J by 2.6e-3 to
  3.1e-3 (relative) on the 1 % waves. At the uniform state the difference is 2.9e-8.
- **F3ad/F2 with (a):** dense 0.93-1.00, 0 negative eigenvalues, at every CFL up to 32, on every state and heat level.
  - Baseline: 4-16 negative eigenvalues from CFL 16 (e.g. Mach 0.7, r_h 30, CFL 32: -10.7).
  - So the symbol's identity (A_lin = A) survives on real non-uniform states.
- **F3ad/F1 with (a), in flow:** still negative (Mach 0.3, r_h 0, CFL 8: -0.13). This is the missing Doppler term.
- **Products F1(a) / F2(a):** dense = symbol within 0.05, with one exception: F2 on the HEATED wave at rest.
  - At CFL 16 / 24 / 32, (a) gives dense -0.61 / -3.69 / -6.97 against symbol 0.11 / -0.35 / -0.85.
  - The baseline F2 has the same defect: -0.44 / -4.88 / -28.7 against symbol -0.69 / -4.95 / -11.4.
  - Two one-change probes at the same N and r_h 30 explain it:
    - a wave with u = 0 gives F2 = F1 = symbol ((a): 0.14 at CFL 16);
    - a pure 1 % velocity ripple, with rho and p uniform, reproduces the defect ((a): -0.69 / -7.86 at CFL 16 / 32).
  - Cause: F2's Galilean boost, under a sign-changing small velocity, together with stiff heat (x_heat ~ 1e3).
    It is not the dissipation term, and a constant-coefficient symbol cannot see it.
  - The F1 product ignores u, and it matches its symbol there: 0.03 / -0.33 / -0.76.

## 3. Elimination, partial fractions, extra cost (`code/t7_ops.py`, `code/t7_elim_check.py`, `code/t7_backerr.py`)

**Structure (exact statement).** Candidate (a) adds +(1/(60 dx)) delta6(|Ahat| x) to every row. So the mass row is no
longer (0, 1, 0), and rho is no longer slaved by a division by r.

**F1(a) (at rest) still reduces EXACTLY to one scalar equation on m per shift.**
- At rest, |Ahat0| = Ahat0^2 / c_e cellwise (checked to 6.7e-15).
- Rows 0 and 2 then involve only pi = alpha rho + beta E, which obeys one scalar equation:
  - R pi = -(alpha q0 + beta q2) - dt (alpha D m + beta D(eta m));
  - R = r I - dt [alpha Q(. / c_e) + beta Q(eta . / c_e)], with Q = delta6 / (60 dx).
- The momentum row becomes S m = -r m - dt D pi(m) + dt Q(c_e m) = q1 + dt D pi(q). That is ONE nested scalar R^-1
  per S application.
- Back-substitution is explicit:
  - rho = (-q0 - dt D m + dt Q(pi/c_e)) / r;
  - E = (-q2 - dt D(eta m) + dt Q(eta pi/c_e)) / r.
- R is a symmetric 7-point shifted operator with symbol r + dt c_e d6/dx.
  - |R| >= |r| = 2.83, and its condition is <= 1 + 1.07 CFL/|r| (about 13 at CFL 32).
  - In 1D, R^-1 is a banded LU. In 3D it is an inner solve that a constant-coefficient preconditioner handles
    (the FFT is exact at the mean coefficients).
- Central-6 F1 is the special case Q = 0.

**F2(a) (boosted): |Ahat| is a full 3x3 matrix.**
- At constant coefficients, in the subsonic case, it is a quadratic in the rest-frame matrix:
  |Ahat0 + u| = |u| + (u/c_e) Ahat0 + ((c_e - |u|)/c_e^2) Ahat0^2.
- The same pi trick, in rest-frame variables, then gives one scalar Schur equation with one nested scalar inverse of
  K = r - dt(-u D + |u| Q) - dt (c_e - |u|) Q.
- The variable-velocity version is NOT derived here.
- In 1D, F2(a) is solved by an exact sparse LU of (B - r I), labelled "direct".
- OPEN: the variable-u F2(a) elimination. 3D needs it.

**Verification.** 240 cells: T6's six states (including rough and heater), N 64 / 128, CFL 0.5-32, F1 / F2, w
heat-consistent and adiabatic.

| check | worst |
|---|---|
| sparse (a) B symbol vs t7_symbols (uniform states) | 3.7e-16 |
| F1(a) elimination (direct scalar S) vs dense 3N x 3N complex solve | 5.6e-15 (pass <= 1e-12) |
| F1(a) scalar GMRES (tol 1e-13) vs dense | 3.0e-13 |
| F2(a) direct LU vs dense | 1.5e-14 |
| partial-fraction identity: on a [-40,40]^2 complex grid / on every eigenvalue of B | 7.6e-15 / 5.6e-15 (target 1e-14: pass) |
| mu^-1 (two shifts + partial fractions), normwise backward error on mu(B) | 2.1e-16 (all cells) |
| same, against a dense LAPACK solve of mu(B) | up to 3.1e-10 (see CONTRADICTION) |

**CONTRADICTION (reconciled).**
- Observed: mu^-1 against a dense solve of mu(B) differed by 3.1e-10 on the Mach-0.3 wave (CFL 2, N 128).
  There cond(mu(B)) is about 6, and both shifted solves matched dense to 1.5e-14.
- Resolution: by backward error.
  - The partial-fraction result satisfies mu(B) z = q to 4e-16.
  - The dense reference solve has backward error 4e-10 (1.7e-10 is the worst over all cells).
- So the reference was inaccurate, not the elimination. Pass is therefore stated on the backward error.

**Extra cost per shifted solve, F1(a) vs central F1.**
- Measured at N = 128, shift r1.
- 1D numpy walls are overhead-bound and scatter about 30 % on the shared machine.

| state | CFL | w_S (a) | w_S central | R^-1 / f | rhs+back (a) / f | rhs+back central / f | scalar GMRES its to 1e-6, none/FFT, (a) | same, central |
|---|---|---|---|---|---|---|---|---|
| wave rest h30 | 1 / 8 / 16 / 32 | 0.33 / 0.30 / 0.45 / 0.56 | 0.21 / 0.20 / 0.36 / 0.39 | 0.01-0.02 | 0.55-1.09 | 0.28-0.54 | 6/2, 25/3, 46/3, 81/3 | 5/2, 27/3, 53/3, 98/3 |
| spot rest h30 | 1 / 8 / 16 / 32 | 0.73 / 0.74 / 0.69 / 0.76 | 0.50 / 0.51 / 0.54 / 0.53 | 0.02 | 1.3-3.0 | 0.70-0.76 | 6/3, 26/5, 45/5, 80/5 | 5/3, 28/5, 52/5, 101/5 |

Reading:
- One S matvec of F1(a) costs about 1.4-1.6 x the central S: two extra delta6 and one nested R^-1.
- rhs + back-substitution cost about 2 x central.
- With the FFT conditioner at mean coefficients (T4's best), the scalar solve takes the SAME 2-5 iterations per shift
  as the central one, flat in CFL up to 32.
- So the acoustic part of M^-1 costs about 1.5-2 x the central one.
- In 3D the item to cost is the nested R^-1: one extra flat-conditioned scalar inner solve per S matvec.
- Whole-M^-1 ratios against H: section 4.

## 4. Inner-solve iterations on the real 1D states (`code/t7_sweep.py`, `results/T7/T7_tables.md`, `cells_*.json`)

**What was run.** The T1 harness, unchanged:
- N = 128, dx = 1/128; the state after one RK3 step; one GCRO(10) solve from an empty kept space.
- The chord is built on FD products of the linear-weight f.
- CFL (c+|u|) in {0.5, 1, 2, 4, 8, 12, 16, 24, 32}. M = dt/h_RK3 is in the tables.

Two columns:
- **prod:** right side G0, production tau_in (3e-2 at rest, 3e-3 in flow), cap 100.
- **rnd:** a white-noise right side, tau 1e-3, cap 400.
  - The smooth T1 states put almost nothing at grid scale into G0. So in 'prod' every acoustic form converges in
    1 iteration on unheated states, even where the symbol is negative.
  - 'rnd' excites every wavenumber. It is the column that tests the fix.

Forms (each one named change from its parent):

| form | what it is |
|---|---|
| F1, F2 | baselines (T1 headline, scalar tolerance 1e-6) |
| F1(a) | F1 with candidate (a) L_ac; exact scalar elimination; scalar GMRES with the FFT conditioner |
| F2(a) | F2 with candidate (a); exact sparse LU, labelled "direct" |
| F3ad-k2-F2 | baseline spec F3 |
| F3adA-k2-F2 | spec F3 with (a) in A_lin only |
| F3adA-k2-F2(a) | spec F3 with (a) in both A_lin and the base |

**Unheated states, 'rnd' column (iterations):**

| state | CFL | 4 | 8 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|---|---|
| wave rest | F1 / F1(a) | 26 / 4 | 50 / 4 | 55 / 5 | 58 / 6 | 62 / 7 | 65 / 8 |
| wave rest | F2 / F2(a) | 26 / 2 | 47 / 2 | 49 / 2 | 51 / 2 | 54 / 3 | 56 / 3 |
| wave rest | F3ad-k2-F2 / F3adA-k2-F2 / F3adA-k2-F2(a) | 26 / 14 / 2 | 47 / 45 / 2 | 49 / 66 / 2 | 51 / 63 / 2 | 54 / 67 / 3 | 55 / 71 / 3 |
| wave Mach 0.3 | F2 / F2(a) | 20 / 2 | 39 / 2 | 50 / 2 | 60 / 2 | 67 / 2 | 71 / 2 |
| wave Mach 0.3 | F3ad-k2-F2 / F3adA-k2-F2 / F3adA-k2-F2(a) | 20 / 10 / 2 | 39 / 28 / 2 | 50 / 43 / 2 | 60 / 55 / 2 | 67 / 59 / 2 | 71 / 61 / 2 |
| wave Mach 0.7 | F2 / F2(a) | 20 / 2 | 36 / 2 | 46 / 2 | 53 / 2 | 64 / 2 | 69 / 2 |
| wave Mach 0.7 | F1 / F1(a) | 56 / 70 | 200 / 159 | 254 / 179 | 277 / 180 | 303 / 176 | 310 / 171 |

What this shows:
- **F2(a) and F3adA-k2-F2(a) are flat at 2-3 iterations from CFL 0.5 to 32 at every Mach number.** The baseline grows
  to 55-71. The 'prod' column agrees: 1 iteration everywhere, while heat-only H needs 68-100 (capped) from CFL 12.
- **Putting (a) in A_lin alone (F3adA-k2-F2) is WORSE than the baseline** from CFL 8 at rest (63-71 vs 51-55).
  A_lin then equals A, but the central-6 base is a poor preconditioner for it. That is the two-iteration GMRES
  limit, not a flaw in (a). The base must carry the dissipation too.
- F1(a) in flow stays Doppler-limited, as the symbol predicts (Mach 0.7: 159-180).

**Heated states (r_h 30 / 1000), production heat block (heat CG to 1e-3).**
- Every form, including heat-only H, rises to 60-100 iterations ('prod') from CFL 4-8. The 'rnd' column caps at 400
  from CFL 8.
- Where it does not cap, (a) helps:
  - wave at rest, r_h 30, rnd: F2 / F2(a) = 400 (capped) / 136 at CFL 8, and 400 / 162 at CFL 12;
  - spot at rest, rnd at CFL 8: 400 / 165.
- The binding item there is the inexact heat block, plus the heated product's own limit. It is not dissipation.

**One-change diagnostic: exact heat block** (heat CG to 1e-10; `code/t7_exh_probe.py`, `results/T7/T7_exh_probe.json`).
Each cell is 'prod' / 'rnd'.

| state | form | CFL 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| wave rest r_h 30 | H | 5 / >400 | 25 / >400 | 47 / >400 | 36 / >400 |
| wave rest r_h 30 | F2 | 3 / 54 | 12 / 116 | 37 / 179 | 45 / 192 |
| wave rest r_h 30 | F2(a) | 9 / 37 | 15 / 71 | 54 / 120 | 55 / 140 |
| wave rest r_h 30 | F3adA-k2-F2(a) | 7 / 41 | 21 / 165 | 63 / 196 | 57 / 185 |
| wave Mach 0.3 r_h 30 | F2 | 16 / 62 | 42 / 139 | 79 / >400 | 74 / >400 |
| wave Mach 0.3 r_h 30 | F2(a) | 8 / 40 | 19 / 120 | 95 / >400 | 95 / 185 |
| wave Mach 0.3 r_h 30 | F3adA-k2-F2(a) | 5 / 25 | 10 / 116 | 93 / >400 | 91 / >400 |

Reading:
- With the exact heat block, (a) halves the counts at CFL 4-8 (Mach 0.3, prod: 16 / 42 -> 5-8 / 10-19).
- The counts are NOT flat beyond CFL 12 with heat: 54-95 at CFL 16-32. This matches the symbol and the dense check.
  The heated product turns negative at CFL ~20 at rest, and its mid-wavenumber heat-Doppler defect remains in flow.
  F2 also has the boost-under-variable-velocity defect on the heated wave (section 2).
- So in heated gas the next limiter is the heat-acoustic product structure, plus the inexact heat block. It is not
  the dissipation term.

**Cost of one M^-1 application relative to one H application** (same cell; median over the 51 heated 'prod' cells,
interquartile range in brackets; 1D walls scatter on the shared machine):

| form | M^-1 / H | T1 bound |
|---|---|---|
| F1 baseline | 1.74 (1.38-2.07) | <= 2 |
| F1(a) (elimination + nested R^-1, scalar GMRES-FFT) | 1.48 (1.23-1.87) | <= 2: pass |
| F2 baseline (T6 elimination, scalar GMRES, no conditioner) | 2.53 (1.62-3.66) | <= 2: fail |
| F2(a) (exact sparse LU, 1D only) | 1.10 (0.97-1.31) | <= 2 (optimistic: not the 3D route) |
| F3ad-k2-F2 baseline | 4.81 (3.49-8.02) | <= 4: fail |
| F3adA-k2-F2(a) | 2.42 (1.96-2.97) | <= 4: pass |

Declared bundled change: F1(a)'s scalar solver is GMRES with the FFT conditioner, while the F1 baseline uses
Jacobi-COCG. The 1.48 vs 1.74 is not attributable to (a) alone.
- Ablation available: section 3's per-shift table runs the central F1 with the same FFT-GMRES. It takes 2-5
  iterations, the same as (a), at about 0.65 x the S-matvec wall.
- So with matched scalar solvers, (a) costs about 1.5 x central on the acoustic part. Every F1(a) / F2(a) form stays
  within the T1 bounds.

## 5. Marches, T2 protocol (`code/t7_march.py`, `results/T7/march_optionB/`)

**Protocol.** T2's driver, imported read-only; the T7 arms are registered in-process only. Each cell is 1 RK3 start
plus 30 steps of the adopted step:
- linear-weight f, exact-L SBDF2 predictor, chord on FD products;
- GCRO(10) with the kept space carried across passes, reuse item 2 OFF;
- E1 + guard |G_k| <= 1e-3 |G0| + ruled fail-safe; caps 10 passes / 100 inner; production tau_in.

End time T = 31 dt. The error is against T2's RK3 reference. Stable = 30 steps accepted, no capped pass, err <= 0.1.
Baselines run here use the T1 scalar tolerance 1e-6.

| state | arm | CFL 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| wave rest, no heat (M = 1.1 CFL) | F2 | ok 2.4e-3, 12.8 f/step | ok 9.1e-2, 25.1 | ok 0.93, 72.7 | ok 1.00, 96.0 | FAIL step 8 floor (109 f/step) |
| | F3ad-k2-F2 | ok 2.4e-3, 12.8 | ok 9.1e-2, 24.4 | ok 0.93, 72.0 | ok 1.00, 96.0 | FAIL step 7 floor |
| | **F2(a)** | ok 2.4e-3, **10.0** | ok 9.1e-2, **10.0** | ok 0.93, 10.0 | ok 1.00, 11.0 | **ok 1.00, 11.0** |
| | **F3adA-k2-F2(a)** | ok 2.4e-3, 10.0 | ok 9.1e-2, 10.0 | ok 0.93, 10.0 | ok 1.00, 11.0 | ok 1.00, 11.0 |
| wave Mach 0.3, r_h 30 (M = 33 CFL) | F2 | ok 9.9e-4, 32.3 | FAIL step 3 floor | FAIL step 1 | FAIL step 1 | FAIL step 1 |
| | F3ad-k2-F2 | ok 9.8e-4, 26.2 | ok 9.0e-3, 61.8 | FAIL step 1 | FAIL | FAIL |
| | F2(a) | ok 9.9e-4, 25.9 | ok 9.0e-3, 50.4 | FAIL step 1 floor | FAIL | FAIL |
| | **F3adA-k2-F2(a)** | ok 9.9e-4, **18.0** | ok 9.0e-3, **27.7** | FAIL step 1 floor | FAIL | FAIL |
| wave rest, r_h 30 (M = 33 CFL) | F2 | ok 2.7e-3, 32.8 | FAIL step 1 floor | FAIL | FAIL | FAIL |
| | F3ad-k2-F2 | ok 2.8e-3, 27.8 (but FAIL at CFL 1, step 1 floor) | FAIL step 1 | FAIL | FAIL | FAIL |
| | F2(a) | ok 2.8e-3, 23.0 | FAIL step 1 floor | FAIL | FAIL | FAIL |
| | **F3adA-k2-F2(a)** | ok 2.7e-3, **14.1** | **ok 3.5e-2, 32.4** | FAIL step 1 floor | FAIL | FAIL |

Reading, with cost, stability and accuracy together:
- **Unheated wave.**
  - With (a), the guarded march is accepted at every rung to CFL 32, at 10-11 f/step: 2 passes, 1 inner iteration
    per pass. The baseline grows to 96-109 f/step and fails at CFL 32.
  - Accuracy, not the solver, now ends the useful range. The 32-cells-per-wavelength wave has err 0.09 at CFL 4 and
    0.93-1.00 (wiped out) from CFL 8, for every arm.
  - The gain that counts is at CFL 4: same error 9.1e-2, 10.0 vs 24.4-25.1 f/step, so 2.4-2.5 x cheaper.
  - "Beyond CFL 12" is stable but not accurate on this state.
- **Heated states.**
  - F3adA-k2-F2(a) is the only arm that marches the heated wave at rest at CFL 4 (err 3.5e-2, 32 f/step). There it
    raises the largest guarded step from 2 to 4.
  - On the heated Mach-0.3 wave it is 2.2 x cheaper than the baseline spec F3 at CFL 4 (27.7 vs 61.8 f/step, same
    error 9.0e-3) and 1.8 x cheaper at CFL 2.
  - From CFL 8 (M = 267 dt_RK3) every arm fails at step 1 by "floor". This is the same class as T2/T3's heated
    stops: the guarded iteration's residual stalls or grows ("residual GREW" in T3). That is the next limiter: the
    heat block, the chord and the outer iteration. It is not the acoustic factor.
- One baseline anomaly, recorded and not chased (T3's domain): F3ad-k2-F2 on the heated wave at rest fails at CFL 1
  (step 1, floor, 2 passes) but completes CFL 2.

## 6. Verdict, choice, pass / fail

**Chosen candidate: (a)**, used as **F3adA-k2-F2(a)**: the spec F3 (adiabatic B in A_lin, k = 2) with the
dissipation-matched derivative in BOTH A_lin and the F2 base. F2(a) alone is the cheaper second choice.

Why:
- **Stability.** It is the only candidate with min Re > 0 to CFL 32 at every Mach number without heat, both by symbol
  and by dense check (the dense check finds zero negative eigenvalues). (b) is catastrophic with heat. (c) is
  positive but tends to 0.
- **Cost.**
  - Unheated: flat 2-3 inner iterations to CFL 32; marches at 10-11 f/step against 96-109.
  - Heated, measured: M^-1 / H = 2.42 (bound 4), against the baseline spec F3's 4.81.
- **Accuracy.** Unchanged at equal dt: every arm reaches the same error to 3 digits. The cost at a target error
  drops 2.2-2.5 x at CFL 2-4.

Pass / fail against the ruling (min Re > 0 and counts flat beyond CFL 12, with M^-1 within the T1 bounds):

| class | min Re > 0 beyond CFL 12 | counts flat beyond CFL 12 | M^-1 within bound | verdict |
|---|---|---|---|---|
| no heat, rest / Mach 0.3 / 0.7 (F2(a), F3adA-k2-F2(a)) | yes (symbol 1.00, dense 0.93-1.00) | yes (2-3, white noise; 1, G0) | yes (no heat block: F2(a) about 1.5 x central acoustic part) | **PASS** |
| heat 30 / 1000 at rest | F3ad/F2(a) exact: yes; products: no beyond CFL ~20 (symbol -0.36 at 24) | no (exact heat: 54-63 at CFL 16-32) | yes (2.42) | **FAIL** (heat-acoustic product + heat block) |
| heat 30, Mach 0.3 / 0.7 | F3ad/F2(a) exact: yes; products: no | no | yes | **FAIL** (same) |
| heated marches | guarded step raised 2 -> 4 on the heated wave at rest; floor at CFL 8 for every arm | | | next limiter = outer iteration / heat block |

**Rerun with E27's weights** (every T7 driver reads the weights only through e28_weights.WeightSet.from_env()):

    cd experiments/E28_acoustic_factor_F123/code
    export E28_WEIGHTS=<path to E27 weight json>
    python t7_symbols.py; python t7_elim_check.py; python t7_backerr.py; python t7_dense.py
    python t7_sweep.py <state,...>; python t7_exh_probe.py; python t7_march.py <state> <arm>; python t7_tables.py

Results go to files suffixed with the weight-set name. Note that t7_symbols / t7_dense / t7_elim write fixed names:
move the option-B files first, never delete them.

**Open items**
1. The variable-velocity F2(a) elimination, for 3D. F1(a)'s is exact and verified; F2(a) runs here by sparse LU.
2. The heated product limit beyond CFL ~16-20. It is not dissipation; the T7 data place it in the heat-acoustic
   product structure. Two parts: (i) the theta = pi residual mismatch between |Ahat| at c_e and J's adiabatic c;
   (ii) F2's boost defect under a variable small velocity.
3. The inexact heat block (CG to 1e-3) inflates heated counts by 2-5 x at CFL 4-8 (exact heat: wave rest CFL 8,
   F2(a) 15 vs 67).
4. Heated marches fail by "floor" at CFL 8 for every arm. The next limiter is the guarded outer iteration (T3).
5. Still running at hand-back: runner G (PIDs runner 1378360, python 1378363) is filling the heated
   wave_rest_h1000 'prod' cells at CFL 12-32 and the 'rnd' cells (CFL <= 8) of spot_m03_h30 / wave_rest_h1000.
   Afterwards rerun `python t7_tables.py`.

## 7. ERRATUM (2026-10-09, after hand-back; details in LOG.md [T8] entries)

1. **False convergence.**
   - 173 of the 882 T7 inner-solve cells that claimed "ok" have a true residual above 1.5 tau. The true residual was
     stored in the files but not checked before the verdict.
   - The re-check with GCRO true_check=True is in `results/T7/recheck_<state>__optionB.json`; the originals are kept.
   - **Unheated rows:** the chosen arm and F2(a) are unaffected (re-checked: F2(a) at CFL 32 = 3 iterations, no
     restart). Several BASELINE cells were optimistic, e.g. F2 at CFL 32 'rnd' is 400-capped, not 56. So the
     unheated PASS stands, and the gain over the baseline is larger than stated.
   - **Heated 'rnd' column (white noise):** withdrawn entirely. With true_check every form caps at 400 from CFL 0.5-2
     and the true residual diverges. This is a GCRO arithmetic failure (kept-space drift), not a property of the
     preconditioners. The sentence in section 4 about heated F2(a) 136 / 162 vs 400 is withdrawn.
   - **Heated 'prod' column:** the re-check reproduces the counts to the digit in most cells. Exceptions: Mach-0.3
     CFL >= 12 (several cells become capped) and wave-rest CFL 4, where F2(a) is capped (69 -> >100).
2. **Section 1 reading corrected (T8 item 1).** The heated product's minimum at theta = pi is NOT caused by the
   c_e-vs-c speed in the dissipation. Using the adiabatic c there makes it worse (results/T8/T8_symbols.md).
3. **Section 2 reading refined (T8 item 3).** F2's defect on the heated wave at rest scales with the velocity-ripple
   amplitude and appears without any sign change. It is a velocity-gradient (variable-coefficient) effect of the
   boosted product under stiff heat, not a sign-change effect.
