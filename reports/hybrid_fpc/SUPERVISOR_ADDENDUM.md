# Supervisor addendum — 2026-08-06 ~05:00

Read alongside `README.md` (written by the rollout agent). That file's
headline banner is correct and was reached independently: **the coarse rig
had an aliasing instability, and every arm ranking measured on the
un-dealiased rig is void.** This addendum records what the README does not
yet contain.

---

## A. A SECOND bug: the closure was not reaching the solver

Between roughly 03:40 and 04:15 a redeploy of `nr_nn_run.py` dropped the
line

```python
solver_c.operator.source = src_inject
```

After that, the run loop computed the conditioned closure into `pih['v']`
and recorded it in every diagnostic column — but **nothing added it to the
solver source**. `grep -n "operator.source" nr_nn_run.py` returned nothing.
`arm=true` and `arm=nn` were integrating the `arm=none` trajectory.

**How it was caught** — internal consistency, not inspection. The exact-Π
run came out identical to the no-closure run on **all 34 state columns over
all 220 rows at max relative difference exactly 0.0** (`corr`, `rel`, every
band, `om_arm_rms`), differing *only* in the 16 `apriori_*` diagnostic
columns and `pi_inj_rms`. A source term of rms ≈ 2 added to a state of
rms ≈ 1.1 cannot leave a trajectory bit-identical.

Left unchecked this would have produced the confident, entirely false
conclusion *"even the exact closure gives no benefit on the fixed rig"* —
a physics finding read off a dead wire.

**Fixed** (`patch_inject.py`, backup `.bak_inject`). Every closure run now
prints `[nn-run] injection wiring ACTIVE`, which is the standing per-run
check — treat its absence as a void run.

**Voided by this bug:** `JD_TRUE_3P`, `JD_TRUE_LONG`, `JD_NN_LONG`,
`JD_NONE_3P`-paired closure arms — i.e. every closure arm on the dealiased
rig before ≈04:15. The **`none` arms are unaffected** (they inject nothing
by definition), so the stability evidence in the README's banner stands.

> Second clobber of a shared ORCD file in one night. Machine check owed
> per the second-occurrence rule: a startup assert that fails loudly when
> `arm != none` and no injection wrapper is installed. A silently no-op
> closure is the worst available failure mode.

---

## B. What the CNN does on a *fixed* rig, with injection verified live

This supersedes README §6.2's off-manifold numbers (17× → 90×), which were
measured on the aliasing rig.

| | ε_rel | ‖ω̄_arm‖/‖ω̄_ref‖ | Z_{k>240}/Z |
|---|---|---|---|
| FPC, t 45.4 → 65.1 | 1.33 → 2.9, **saturating** | 2.5× | 1e-5 |
| cape, t 30.6 → 40.1 | 1.37 → 6.7, creeping | 6× | 2e-5 |
| no closure (reference) | 1.5–1.7 / 1.32 | ~1.2 | 1e-5 |

The blowup is gone in both geometries — the band fraction stays flat at
1e-5, so the CNN no longer destabilises the scheme. What remains is a
**bounded amplitude inflation**: a genuine model/deployment defect that the
rig bug was masking. The CNN is currently *worse than injecting nothing*.

Degradation appears at the **first recorded frame** (FPC ε_rel 1.33 vs
0.76 for no closure). That is a large immediate effect for a model whose
offline a-priori correlation is 0.97, so the **scale/sign/convention of the
injected Π is now the prime suspect, ahead of model quality.**

**Do not draw a CNN verdict yet.** The deciding control is the exact-Π arm
with injection verified live, running now (`IXJD_TRUE_LONG` 19758093 FPC,
`IXJD_TRUE_3P` 19758095 cape). If injecting the stored target *also*
degrades, the fault is in the injection path; if it improves on no closure,
the path is right and the network is merely imperfect. Early sign is
encouraging — cape exact-Π at the first frame reads ρ 0.7400 / ε 0.772
against no closure's 0.7342 / 0.7848.

---

## C. Note on the two dealias implementations

Two were written independently: the agent's `--jac-dealias` CLI flag and my
`NR_DEALIAS_JAC` env gate. They produce **byte-identical** `progress.csv`
on cape — expected for a linear idempotent mask, and useful as mutual
verification. Prefer the CLI flag; both print the convention in the run
banner, so it is provable from the log rather than assumed. Do not stack
them.

---

## D. Figures in this folder

`FPC/long/fig_FPC_long_dealias_before_after.png` and
`FPcape/3P/fig_FPcape_3P_dealias_before_after.png` (regenerate with
`python make_figs.py`). Four panels: ρ(t), ε_rel(t), Z_{k>240}/Z (t), and
amplitude ratio, un-dealiased family against dealiased family, with the
σ_c = 0.705/t and σ_i = 0.575/t envelopes and the √2 decorrelation line.

The bottom-left panel is the mechanism in one picture: four orders of
magnitude separate the two families, and only the top band moves.

**Follow-up worth a look:** all arms, including dealiased no-closure,
decorrelate *faster* than the σ_c envelope over the first few time units.
The pinned rates were measured on twin pairs; a rollout arm additionally
takes an immediate coarse-grid model-error kick at t₀. The envelopes are
drawn as reference lines, not as fits — consistent with the caveat already
in README §8.

---

## D2. The SGS attribution experiment — what it settled

Sanaa's design: take the **certified** R-arm (injecting the exact residual
`pₙ`, verified 2.4e-16) and corrupt it in exactly one place, with every
term rebuilt live at time `t` from the fine-truth and coarse-arm states.

Full detail and figure: `FPC/hybrid/README.md`. The conclusion:

**The CNN captures ~80% of the SGS term.** With everything else exact,
`Π = 0` costs rel 3.20e-4 and `Π = Π_NN` costs 6.32e-5, so
`|Π_NN − Π_jac|/|Π_jac| = 0.197`. That agrees with the model's a-priori
correlation of 0.97, which independently predicts 0.245 — an offline
field comparison and an in-rig dynamical readout reaching the same number.

**The true SGS term alone materially improves tracking:** corr ~0.48 at
3 periods where no closure has decorrelated to ~0.00, holding 2–6× the
baseline correlation from t ≈ 48.5 onward.

**So the fault is the model off-manifold, not the missing Brinkman/sponge
terms.** `Π_jac` keeps reading the true fine field as the arm drifts; the
CNN sees only the drifted coarse state, and its response inflates (21.6×
median, up to 42×). That is Sanaa's branch 2.

Two further facts worth carrying forward. The SGS Jacobian is only ~0.3%
of the injected residual (`|pₙ| ≈ 200` vs `|Π_jac| ≈ 0.5`) — the
Brinkman/sponge commutator dominates the *magnitude*, but magnitude is
not leverage, and the attribution above is what settles importance. And
a concern I raised then refuted by measurement: injecting `Π_jac` also
band-limits the coarse Jacobian, so the gain might have been an aliasing
rescue — but the dealiased and un-dealiased no-closure baselines agree
within noise over 3 periods, so at this horizon the gain is genuine.

## E. Standing on the last resort

The fix that mattered tonight — dealiasing the rig's own Jacobian — touches
**neither the target nor the model**. No Nyquist is lost and no retrain is
implied. The last-resort dealiased-**target** retrain is therefore
**unspent and remains Sanaa's call.**
