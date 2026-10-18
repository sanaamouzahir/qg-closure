# integrators — the integrators package

This package holds three things:
- the **baseline integrators**, i.e. every scheme the experiments compare against;
- **our scheme**, the merged latest agreed version;
- the **RHS adapters**, which wrap the JAX-Fluids physics into the interfaces the integrators consume.

An integrator only sees a right-hand side. No physics and no JAX-Fluids import happen inside an integrator.

The governing text is `spec/integrators_spec.md`. The scheme's elements, and the ruling behind each one, are listed in `scheme/SCHEME.md`.

## What is in it

| folder / file | what it is |
|---|---|
| `scheme/rhem2.py` | **our scheme's step**: rHEM₂(E₃) W-form, production form (E31 ruling 35), with the start rules and the 1-D `march` |
| `scheme/march.py` | the constant-step march with the production restart rule (Δt halved on a failed step, at most 3 times), as the 3-D runs drive it |
| `scheme/addons/` | the add-on registry. Every add-on is a switch, OFF by default, and the scheme with every switch off is bit-identical to the merged scheme |
| `scheme/SCHEME.md` | every element of the scheme with its value and its source; the items that need Sanaa are marked OPEN |
| `baseline/rk3.py` | three-stage TVD (SSP) Runge–Kutta, as JAX-Fluids runs it. It is used for the references (h/4, h/8), the RK3 ladders, the cost baseline (3 f per step) and the split's flow step |
| `baseline/strang.py` | the corrected Strang split: conduction Δt/2 by L-stable SDIRK2 → flow Δt by RK3 on f − f_heat → conduction Δt/2, with the interval cut into acoustic-CFL sub-steps |
| `baseline/sbdf2.py` | SBDF2 with L implicit. This is the retired E-form's exact-L predictor, kept as a comparator |
| `baseline/enright2.py` | Enright's k = 2 second-derivative formula (our scheme at L = 0), solved by dense Newton. It is a check for small 1-D systems |
| `rhs/jaxfluids_heat.py` | the JAX-Fluids residual of an E31 case context as f(u, t), J v, H[v]w, plus the exact heat Jacobian L with its shifted solves (I − gΔtL)w = v. It also holds the envelope check (acoustic CFL ≤ 1.6) |
| `rhs/jaxfluids_split.py` | the physics the baselines need: the flow RHS f − f_heat, the split's conduction stage solves, the acoustic step limit, and the SBDF2 energy-row solve |
| `weights/` | the weight JSONs, copied or transcribed, with sha256 recorded against their source (`SHA256.txt`) |
| `tools/new_run.py` | copies the package into a run folder and stamps it (see below) |
| `tools/promote_addon.md` | how an add-on gets merged, which happens only with Sanaa's agreement |
| `tests/` | identity tests and unit tests (laptop, numpy). `tests/gpu/` holds the GPU identity job |
| `VERSION`, `CHANGELOG.md` | the scheme version; one CHANGELOG entry per merged add-on |

## Inventory of the baseline integrators (what the experiments actually run)

| integrator | where the experiments run it | source the package copies (statement for statement) |
|---|---|---|
| TVD-RK3 | E31 references DH / DS / K (RK3 at h/4, h/8); E26 / E31 RK3 ladders and one-step cells; E2 cost baseline; split flow step | `E12 e12_gpu.build_rk3` / `build_rk3f` (= `e6_core.make_rk3`); 1-D: `E27 e27_step1d.rk3_lin` |
| corrected Strang split (SDIRK2 conduction + RK3 flow) | E26 / E31 'SPL' and 'SPLF' comparators, E19 arm ii / E23 | `E19 make_cond_nl`, `E15 split_substep`, `E26 run_split` subdivision loop |
| SBDF2, exact L | the retired E-form's predictor (E8, E26 gt, E27, E31 locked E); ramp steps (ruling 9) | `E8 e8_scheme.pred_sbdf2_exact` |
| Enright k = 2 | the 1-D identity check of rHEM₂ at L = 0 | `X4 x4_rbench1d.enright2_independent` |

The retired E-form scheme itself is not re-implemented. It lives in `E27 o1_gpu` / `E31 e31_run*.py` (the OURS entries), and ruling 32 retired it.

## Using the scheme

The problem interface has the following members:
- `xp`, `dot(a, b)`, `norm(a)`, `admissible(u)`;
- `f(u, t)`, `jvp(u, v, t)`, `hvp(u, v, w, t)`, `ft(u, t)`;
- `Lmake(u)`, which returns an object with `.apply(v)` and `.solve(gamma, v, dt[, cycles]) -> (w, cycles)`.

```python
from integrators.scheme import addons, march
sch = addons.build(prob)                          # the merged scheme, every switch off
res = march.march(sch, u0, t0, dt, t_end, start="half2")    # 'ramp4' on the hot bump (ruling 30)
res["status"], res["S"]["u"], res["records"], res["halvings"]
```

On the 3-D stack, `prob = rhs.jaxfluids_heat.Prob3D(cx, rhs.jaxfluids_heat.norm_weights(Z, u0))`. Here `cx = e31_run_x4r2_v3.make_ctx31(case)`, taken after `setup_process(case)`. See `tests/gpu/identity_3d.py` (`run_scheme_pkg`) for the complete prelude.

## A new run (spec §5)

```
python integrators/tools/new_run.py experiments/<study>/<run>             # snapshot + stamp
python integrators/tools/new_run.py experiments/<study>/<run> --check     # re-hash against the stamp
```

The tool writes three things into `<run>/code/`:
- `integrators/`, the snapshot;
- `INTEGRATORS_STAMP.txt`, with the VERSION, the git commit, whether `integrators/` had uncommitted changes, and the sha256 of every copied file;
- `integrators_boot.py`.

A run's code starts with `import integrators_boot` from `<run>/code/`. The boot does four things:
- it puts `<run>/code` first on `sys.path`;
- it refuses if any other `integrators` package was imported first;
- it re-checks every sha256;
- it loads the run's own add-ons `<run>/code/addon_*.py`.

So a run always uses its own snapshot, and later merges never change a past run. The tool does not migrate or touch existing experiment folders.

An add-on file registers itself as a switch. The registered add-on keeps status "candidate" until it is merged:

```python
from integrators.scheme import addons as A
def _cls(base):
    class RHEM2_myidea(base):
        ...                                       # override one method: ONE change
    return RHEM2_myidea
A.register("myidea", cls=_cls, doc="what it changes", source="<study> spec §..", status="candidate")
```

Use it as `addons.build(prob, {"myidea": True})`. When the switch is off, the run is bit-identical to the merged scheme, and `tests/test_addons.py` checks this for the registry.

## Tests

On the laptop: numpy and scipy, no jax, small 1-D grids, a few seconds each.

```
python -B -I integrators/tests/test_scheme_identity_1d.py   # scheme vs x4_rhem2_v2 / v3 and x4_re31_v2 / v3 drivers
python -B -I integrators/tests/test_addons.py               # switches off = reference; run add-ons
python -B -I integrators/tests/test_baseline_1d.py          # RK3 vs E27 rk3_lin, Enright2 vs X4
python -B -I integrators/tests/test_new_run.py              # snapshot, boot, tamper detection
```

On the GPU, `tests/gpu/identity_3d.slurm` runs one L40S job. It compares the package with the production code for one case per family (H, S, K), plus the 3-D baselines. See `HANDOFF.md`.

The references are always the original experiment files, imported read-only with their sha256 asserted. The package is never compared with itself (lesson L008).
