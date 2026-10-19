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
