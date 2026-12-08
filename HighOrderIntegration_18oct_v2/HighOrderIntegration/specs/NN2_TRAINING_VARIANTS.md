# NN2 training variants — specification (23 Oct 2026; v2 24 Oct 2026, see the changelog at the end)

Three ways to produce the training records of the correction network NN2, on ONE shared contract for inputs, target,
loss and metrics, so that the resulting nets are interchangeable in the scheme and comparable on the same validation
records. Code: `HighOrderIntegration/ml/nn2/` (stepmap, features, sample, inloop, train, evaluate); tests: `tests/test_nn2.py`.

## 0. What NN2 computes, exactly

One pass of the production iteration at the iterate $u_k$:

- plain Picard increment  $d_k = \hat G(u_k) - u_k$, with $\hat G(u) = r_n(L(u)) + \Phi_{L(u)}(u)$ (L rebuilt at the iterate: W-form)
- the step's exact solution $u^* = \hat G(u^*)$ (independent of the iteration path)
- the ideal correction $c^*_k = u^* - \hat G(u_k)$: adding it makes $u_{k+1} = u^*$
- the net's correction $c_k$; applied update $D_k = d_k + c_k$; error after the pass $e_{k+1} = c^*_k - c_k$
- the net's relative error on the pass $\varepsilon_k = \|c_k - c^*_k\| / \|c^*_k\|$ — the one number the stop rule needs
  (stop bound $\|e_{k+1}\| \le \varepsilon_k \frac{q}{1-q}\|d_k\|$, see the stop-rule note)

$u^*$ is what makes everything below possible: `stepmap.StepMap.solve_exact` computes it for any step from any start
(Picard + Anderson(6), tol $10^{-12}$; 4–11 passes on the test cells, verified against the production step in `test_nn2.py`).
Once $u^*$ is known, $c^*$ at ANY point $u$ costs one $\hat G$ evaluation. **The training distribution is therefore a
design choice, not a by-product of the iteration.** That is the idea behind variants 2 and 3.

## 1. The shared contract (`features.py`)

| item | definition | reason |
|---|---|---|
| scale | $s = \max_i |d_{k,i}|$ | no rate in the scale: the scale must not depend on the path (today's $s = \max(q,10^{-3})\max|d|$ made the output jump with the measured rate) |
| target | $y = c^*/s$ | O(1) at any q; at low q it is small, which is correct (nothing to correct) |
| loss | $\varepsilon_r^2 = \sum_i (c_i - c^*_i)^2 / \sum_i (c^*_i)^2$ per record, mean over records | the quantity the stop rule uses; a record counts the same whether its $c^*$ is large or small |
| gate region | records with $\|c^*\|/\|d\| < q_{min} = 0.02$ are dropped | the net is never called there (gate / Φ-first) |
| q bands | $q_{loc} = \|u^* - \hat G(u)\| / \|u^* - u\|$ stored per record; bands $<0.1,\ 0.1\!-\!0.4,\ 0.4\!-\!0.7,\ \ge 0.7$ | exact local contraction at the point; reporting and the A-vs-B decision |

Inputs, **design A (fixed map)**, 7 channels per cell:
`d/s, (u−u_n)/max|u−u_n|, κ(u)/κ_max, |a|/a_max, log10 h, log10(4hκ_max/Δx²), log10 C` with $C = h\,a_{max}/\Delta x$.
$a$ = `features.velocity(eq, u, t_{n+1}, velocity_convention)`: under `transport_speed` (default, Sanaa 24 Oct) the true transport
speed $f'(u)$ (Burgers $u$; Buckley–Leverett, traffic, cubic flux their own $f'$; F6 the prescribed $a(x,t)$; F5 its expansion
velocity; conduction / reaction 0); under `prescribed_only` $a$ = a_face where it exists, else 0.
No history anywhere ⇒ $\hat\Phi(u) = \hat G(u) + c(u, d(u))$ is a map of $u$ alone ⇒ the contraction argument applies to it,
the $D_k$ rate is legitimate, and $\varepsilon$ is a property of the point, not of the pass.

Inputs, **design B (quasi-Newton)**: A + 3 channels: `D_{k−1}/s, (d_k − d_{k−1} + D_{k−1})/s, has_history`.
The second is the secant $\Phi' D_{k-1}$ to first order — the information a quasi-Newton method uses. On pass 0 the two
secant channels are zero and the flag is 0. Path-dependent by design ⇒ the stop rule must use the $\varepsilon$ form.

Optional for both, `--global-ch` (+2 channels): the domain means of $d/s$ and of $(u-u_n)/m$, broadcast to every cell.
A dilated 3-conv net has a reach of ~26 cells; F5's $p_0$ and expansion velocity are domain-wide. This is the cheapest
way to let a local net see a global coupling (to be tested on the generalisation campaign, not assumed).

Net (`train.make_net`): three periodic convolutions, kernel 3, dilations 1/4/8, width $w$, tanh, linear output.
MAC/cell $= 3w\,c_{in} + 3w^2 + 3w$: $w=4$, design A: 84+48+12 = 144; design B: 180. ($w = 8$: 384 / 456.)

## 2. Variant 1 — in-loop under the global rules (`inloop.py`)

**What.** Run the production arm (current net, the six global rules, the chosen stop rule) on the training settings;
record every pass; when a step is accepted, over-solve it to $u^*$; one record per pass. Retrain; repeat until the run
$\varepsilon$ stops moving (2–3 rounds). The records have the sampled schema, so train/evaluate are shared.

**Why it exists.** The iterates the net meets are produced by itself. A net trained on base-scheme iterates saw a
different distribution: validation $\varepsilon$ 0.37 → run $\varepsilon$ 0.89 (offline net), 0.69 (one in-loop round).
Variant 1 is the direct fix: train on exactly the iterates of the deployed loop.

**Why it must be redone now.** The previous in-loop net was trained under threshold 0.9, net on every pass including
the stopping one, no Φ-first, refresh recompute, old stop bound. Under the six rules the passes are different: no net
record on passes Φ-first accepts, passes at $q \in [0.9, 0.98]$ that used to be rejected, far fewer fallbacks, plain
Picard passes between net passes when the drop rule fires.

**Hook contract** (to add to the lanes' `rhem3.py` correction loop, active when `opts['nn2_recorder']` is set):
`begin_step(un, um, uq, t, h)` before pass 0 of an attempt; `on_pass(u_k, d_k, D_prev, d_prev, net_called, c_k)` on
every pass after $d_k$ and after the net decision (`net_called=False, c_k=None` on Φ-first / floor / gate
passes; a c_k the rule dropped is passed with `dropped=True` — v2; history times / f values / weights go to `begin_step`; `D_prev = u_k − u_{k−1}`, `d_prev = d_{k−1}`, both `None` on pass 0); `end_step(u_accepted)` on acceptance;
`abort_step()` on rejection (rejected attempts have no $u^*$ and are discarded). Extra work: one `solve_exact` per
accepted step; $c^*_k = u^* - (u_k + d_k)$ is then free. Records carry `pass_index`, `net_called`, `eps_run` (the
actual $\varepsilon$ of the deployed net on that pass, NaN where no net ran — the number the stop-rule reports want) and `dropped`.

**Output.** `data/nn2_inloop/<arm>/<split>/<family>/<run_label>/records.npz`.
**Cost.** One production run per setting + ~5 passes per step for $u^*$. Rounds: 2–3.
**Limits.** Tied to one arm and one rule set; a rule change means a new round. Only sees what that loop produces
(no coverage of iterates a different net would make). This is the control variant: it answers "does training on the
deployed distribution fix the 0.37 → 0.89 gap", which variants 2/3 must at least match.

## 3. Variant 2 — trajectory-independent, design A (`sample.py`, `--design A`)

**What.** For every accepted step of the existing base records (`data/<split>/...`): recompute $u^*$; build a library of
error fields $e$ and write one record per sampled point $u = u^* - e$: $d$, $c^*$, $q_{loc}$, inputs. No iteration is run
to produce training inputs. The net is a function of the point only (design A).

**The error-field library** (per step, `per_step` records, default 8):

| mode | field | covers |
|---|---|---|
| picard | the actual Picard iterates from the predictor, $e_j = u^* - u_j$, $j \le 2$ | the base scheme's own records (on-policy base) |
| scaled | $\lambda e_j$, $\lambda \in [10^{-3}, 3]$ log-uniform | a net-corrected iterate: same shape, smaller (or an overshoot) |
| smooth | low-pass part of the predictor error (k < M/16), amplitude $\lambda\|e_P\|_\infty$ | iterates whose rough part was already removed |
| rough | its high-pass part | the opposite |
| bump | a Gaussian bump, width 4–16 cells, random position and sign | front-type errors (Burgers, bistable) |
| random | random Fourier modes, $1/k$ spectrum, $k \le M/4$ | anything else |

Inadmissible points (negative state, non-finite $\hat G$) are skipped; records below the gate ($\|c^*\|/\|d\| < 0.02$) are dropped.

**Why.** (i) Coverage: every iterate any rule, net or drop logic can produce is a point $u^* - e$; the library spans the
shapes and sizes, so validation $\varepsilon$ = deployment $\varepsilon$ up to library coverage, which `evaluate.py`
measures per mode. (ii) Rule-independence: a stop-rule change never requires retraining. (iii) No in-loop rounds.
(iv) Design A gives the fixed map the stop rule wants.

**Cost.** Per step: $u^*$ (4–11 $\hat G$ evaluations) + ≤ 3 Picard chain + 8 sampled points ≈ 20 $\hat G$ evaluations
(each: one L build + one $E^{-1}$ action). 1–3 s per setting at M = 128 in this workspace; 0.4 M-cells/s at M = 1024.
**Output.** `data/nn2_sampled/<split>/<family>/<run_label>/records.npz` (same label as the source records).
**Limits.** The library is a guess at the deployed distribution; the per-mode $\varepsilon$ table and one in-loop
validation run (variant 1 records used as a *validation* set only) are the check. If run $\varepsilon$ on in-loop
records is worse than on sampled records, the library is missing a mode — add it, do not add rounds.

## 4. Variant 3 — trajectory-independent, design B (`sample.py`, `--design B`)

**What.** Same sampler, same dataset: for a fraction `p_hist` (default 0.6) of the records the point is reached by one
pass from another sampled point $u_{prev} = u^* - e$ with a *surrogate net* of random quality:

$u = \hat G(u_{prev}) + \rho\,(u^* - \hat G(u_{prev}))$, $\rho \sim U(0, 1.25)$ (20 %: $\rho = 0$),
$D_{prev} = u - u_{prev}$, $d_{prev} = \hat G(u_{prev}) - u_{prev}$.

$\rho = 0$ is plain Picard, $\rho = 1$ a perfect net, $\rho > 1$ an overshooting net. The secant distribution therefore
covers nets of every quality, so the B net is valid whatever net it is combined with (including itself after retraining).
The remaining 40 % of records have no history (pass-0 points, flag 0).

**Why.** The secant is the one piece of history that carries real information about $\Phi'$ (what quasi-Newton uses).
Variant 3 keeps it without keeping the path dependence of today's inputs (no measured rate, no rate-dependent scale).
**Cost.** One extra $\hat G$ evaluation per history record. **Output.** The same dataset as variant 2 (one generator,
`has_history` flag); design A ignores the history channels, design B uses them ⇒ the A-vs-B comparison is on identical points.
**Limits.** Path-dependent ⇒ the stop rule must use the $\varepsilon$ form (not the $D_k$ rate). One extra field to
store per pass in 3-D.

## 5. The decision experiment (what the campaign reports)

1. Train A and B on the sampled records (variants 2, 3), same split, same net width.
2. Train A' and B' on the in-loop records (variant 1) of the current production arm.
3. Evaluate all four on (a) sampled validation records, (b) in-loop validation records (variant 1, held-out settings).
   `evaluate.py` prints median/p90 $\varepsilon$ by q band, family, error mode, history flag.
4. Decide: if A on sampled ≈ B on sampled at q ≥ 0.4 → design A (fixed map; cheaper; the $D_k$ rule becomes legitimate).
   If sampled-trained ≈ in-loop-trained on in-loop validation → variants 2/3 replace in-loop rounds for good.
5. Then and only then: the stop rule, with $\tilde\varepsilon$ from the previous net passes (derived rule) or, with
   design A, the $D_k$ rate with the pass-1 guard.

## 6. Commands

```
# base records must exist: python -m HighOrderIntegration.ml.training.datasets generate train ; ... val
python -m HighOrderIntegration.ml.nn2.sample generate train --per-step 8 --p-hist 0.6 --workers 16 [--velocity-convention transport_speed] [--out-root DIR]
python -m HighOrderIntegration.ml.nn2.sample generate val   --per-step 8 --p-hist 0.6 --workers 16
python -m HighOrderIntegration.ml.nn2.train nn2_A_sampled --design A --width 4 [--sampled-root DIR]
python -m HighOrderIntegration.ml.nn2.train nn2_B_sampled --design B --width 4
python -m HighOrderIntegration.ml.nn2.train nn2_A_sampled_g --design A --width 4 --global-ch
python -m HighOrderIntegration.ml.nn2.inloop generate train --arm <production arm> [--pass-net <model>]    # rhem3 hook: opts['nn2_recorder']
python -m HighOrderIntegration.ml.nn2.train nn2_B_inloop --design B --sources inloop:<arm>:train --val inloop:<arm>:val [--inloop-root DIR]
python -m HighOrderIntegration.ml.nn2.evaluate nn2_A_sampled nn2_B_sampled nn2_B_inloop --records sampled:val [--out-dir DIR]
python -m HighOrderIntegration.ml.nn2.evaluate nn2_A_sampled nn2_B_sampled nn2_B_inloop --records inloop:<arm>:val
```
mseas job (Sanaa 24 Oct: ONE SGE job, resumable, `-q ibgpu.q -l gpu=1`, qg-env, `--dry-run` prints every folder):
`scripts/submit_nn2_training.sh` = generate sampled records (train, val) -> train design A -> train design B -> evaluate both.
Tree (new folders only; models/n2_v3, n2_v3_loop1, n3_v3 never touched): `models/<version>/` (weights.pkl, manifest.json;
versions nn2_A_sampled_w<width>[_g], nn2_B_sampled_w<width>[_g]); `data/training/records/NN2_training_variants/sampled_<date>/{train,val}/`
(shared by A and B); `data/training/{csv,png,json}/NN2_training_variants/<version>/run_<date>_<HHMM>/` (training curve, epsilon
per q band / family / error mode / history, evaluation and A-vs-B tables); `data/training/log/NN2_training_variants/job_<id>/`.
**Compute: the package is pure numpy (CPU).** There is no torch / JAX path; the GPU these jobs hold is not used.

## 7. Scheme integration (24 Oct, opt-in only)

- `pass_net=<model>` whose `models/<model>/manifest.json` says `kind: nn2` loads through `rhem3._nn2_load`
  (`train.load_model`: parameter shapes, MAC/point, channel count and velocity convention checked). The ML-N pass rules are
  on (pass_secant), so Phi-first and the floor rule follow `rules_v` exactly as for the v3 pass net (no NN2-specific floor logic).
  Refused: rules_v legacy_1903709, pass_secant=False, anderson, spectral_newton, ndot, L_at != 'iterate', Lvar 'lagged'.
- Features: `features.runtime_channels` (design and global_ch from the manifest), scale s = max|d_k| (no q), booked in the
  ledger component `feat` (excluded under nofeat_nobk_arith_v1). Forward: `Integrator._nn`, key `nn[NN2:<model>]`, priced at
  arithmetic cost by `benchmark/group.nn_arith_overrides` ((MAC + tanh)/point x n x b_axpy, `group.nn2_arith_specs`).
- Recorder hook (`opts['nn2_recorder']`, a no-op when absent): `begin_step` at the top of `corrections()` (history at its
  actual times, f values, the weights production uses), `on_pass` after `rs.on_pass` (d_{k-1}, D_{k-1} captured at the top of
  the pass; a c_k dropped by the rule is recorded with `dropped=1`, never as epsilon = 1), `end_step` / `abort_step` in
  `RHEM3.step` keyed on `nsubfb`. u* is solved on a private rHEM3 in its own ledger: the run's counts are bit-identical with
  and without the recorder (tests/test_nn2.py).
- Not in this package, on purpose: the epsilon-head (decide after the A/B result).

## Changelog

- v2 (24 Oct 2026, review fixes; Sanaa approved): (1) step map = production primitives on a private rHEM3, HEM3 or varstep
  weights exactly as rhem3._step_core, history values / times from production; lagged L, ndot arm, L_at != 'iterate'
  refused; basin guard; tm / tq and a uniformity flag recorded; every skip counted in meta.json. (2) velocity channel behind
  `features.velocity(eq, u, t, convention)`, conventions transport_speed (DEFAULT, Sanaa 24 Oct: f'(u) per equation, a_face
  where prescribed) and prescribed_only; stored per record set and model; mixed sets refused. (3) tests compare with
  production's recorded dup_k and pass_tight ustar; the recorder checks the map against the live dup_k on every pass.
  (4) rhem3 NN2 branch + recorder hook (section 7). (5) one resumable mseas job, scripts/submit_nn2_training.sh (section 6); train.py writes the training curve and epsilon tables (report.py).
- v1 (23 Oct 2026): the package as delivered (HighOrderIntegration_nn2_variants_23oct.zip).
