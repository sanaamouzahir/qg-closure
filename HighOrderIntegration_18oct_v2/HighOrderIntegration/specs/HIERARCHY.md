# Code hierarchy (agreed 18 Oct)

```
HighOrderIntegration/           # repository root
├── HighOrderIntegration/       # the package (no absolute paths; paths.py resolves data/models/results, overridable by HOI_ROOT, HOI_DATA, HOI_MODELS, HOI_RESULTS)
│   ├── equations/              # Equation contract (base.py), stencils (operators.py), families F1..F6, scalar tests, deferred acoustics
│   ├── integrators/            # base.py (Counters, Integrator, ramp/adaptive drivers), sanaa/ (rhem2, rhem3, varstep, coefficients), competitors/, linear/, registry.py (FROZEN production configs)
│   ├── ml/                     # features.py, models.py, training/ (splits.py = membership, datasets.py, train_*.py), validation/ (leak_audit.py, evaluate.py)
│   ├── benchmark/              # protocols.py (FROZEN fairness rules), cost.py, run.py (CLI), compare.py (tables)
│   └── io/                     # naming.py (run labels), records.py (npz records, csv rows)
├── data/<split>/<family>/<run_label>/records.npz + meta.json
├── results/rows/<group>/<run_label>__<integrator>.csv ; results/tables ; results/figures ; results/legacy_18oct (the bench1d rows, tables and figures)
├── models/<name>/weights.pkl + manifest.json
├── theory/                     # proofs, notes, the coefficient/certificate computations, stability_scan_hem3.py
├── tests/                      # run with `python tests/run_tests.py` (pytest if installed)
├── specs/                      # DECISIONS.md, HIERARCHY.md, REVIEW_18OCT.md, AGENT_SPEC.md (to be written together)
└── scripts/                    # cluster job templates
```

Principles: integrators see only `Equation.f`, `Equation.L`, `Equation.jvp` (same as JAX-Fluids); ML lives only under
`integrators/sanaa` and `ml/`; `splits.py` is the single source of truth for membership and the leak audit runs in CI;
`protocols.py` and the production entries of `registry.py` change only with a logged decision; every run writes
`meta.json`; the data split is visible in the folder tree.

Run label: `<family>_<name>_<params>_kappa<k0>T<n>_<diff>_<kmode>_L<variant>[_<conv>]__N<M>_Nt<steps>_t<T>`
(adaptive: `_tol<tol>` instead of `_Nt`); result rows append `__<integrator>.csv`.

## Added 18 Oct 18:55 (campaign)
- `integrators/competitors/imex.py::ARK3NI` — registry `ARK3-NI` (in `PRODUCTION` and `FIGURE_SET`).
- `integrators/linear/banded.py` — the `Banded` back-end (default in `benchmark/protocols.py`; `HOI_BACKEND=krylov` restores the old one).
- `equations/base.py::Equation.f_stiff / jvp_stiff` — the nonlinear stiff part (conduction) every family overrides; needed by ARK3-NI.
- `benchmark/protocols.py` — rows carry `cost1d`, `sigma`, `spec`, `backend`; `run.py ladder` stores the bisection limit in `results/limits/<group>/`.
- `benchmark/stability_regions.py`, `benchmark/figures.py` — F-S, F-M, F-E, F-D exactly as `specs/PLOT_CONVENTIONS_TEST.md`.
- `specs/PLOT_CONVENTIONS_TEST.md`, `specs/sample_figures_mock.py` (the approved samples), `tests/test_campaign.py`.

## Added 19 Oct (v5: operator form of $L$, sparse $\varphi$)
- `equations/banded_operator.py::BandedOperator` — $L$ as diagonals + corner entries; `as_dense`, `is_operator`. `operators.banded_jacobian` returns one; `lowmach.L`, `acoustics.L` embed their blocks.
- `integrators/linear/banded.py` — rewritten: band storage from the operator, Woodbury from the corners, `shifted(a, A, b)`, `_PhiOp` + shift-and-invert Krylov `phi_apply`; counter `nkryphi` (recorded only).
- `integrators/base.py::Integrator._eye()` — the identity as an operator; every competitor forms `I - g h L` with it.
- `linear/solvers.py::DenseExact.phi_dense`, `multigrid.py` — `as_dense` at the dense entry points (reference back-end unchanged).
- `tests/test_operator.py` (30 tests); `tests/run_tests.py -k` matches file names too.
