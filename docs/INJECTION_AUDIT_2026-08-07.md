# INJECTION AUDIT — what is ACTUALLY injected, every rollout arm, both hosts

Date 2026-08-07. Scope: every rollout run under the noreflection ensemble on
**mseas** (`<DNS root>/<MEMBER>/`) and **ORCD**
(`/home/sanaamz/qg-data/SGS_closure_ensemble_noreflection/<MEMBER>/`).
Mandate (Sanaa): *"verify that any injected closure we think is injected is
ACTUALLY injected"*, and *"on both mseas and orcd we are never ever injecting
a stored truth"*. Enforcing CONVENTIONS §10.

Read-only on both clusters. No run was started, stopped or re-run.
`FPCape-const/NR_SGSBRINK_11P` and `FPSub-sail_3900/NR_SGSBRINK_8P` were
RUNNING throughout and were not touched.

> **RULINGS RECEIVED AND ACTIONED (Sanaa, 2026-08-07)** — see §11 for the
> disposition of each.
> 1. The ×100 magnitude gate is mis-specified → **re-specified as a
>    PROVENANCE test**, threshold unchanged. Done, 16-case test passing.
> 2. Commit the deployed code to the branch, do not push → **done**, commit
>    `a0722b1`, not pushed, not merged.
> 3. Input mask: change nothing → **nothing changed**; the three options are
>    in §9 for Sanaa.
> 4. Population: model assessment on the TRAINING mask; arm-state-vs-truth
>    may use the rig mask but must NAME it. CONVENTIONS §2 amendment is the
>    convention-sweep agent's, not mine — **I did not touch CONVENTIONS.md**.

---

## 0. Headlines

**H1 — Nine ORCD runs injected a STORED, frame-interpolated Pi. mseas has
none.** Confirmed and now complete (the prior audit's list was right and is
not extended). All nine are `nr_nn_run.py --arm true` →
`ClosureForcing._true_forcing`. Interpolation span 1080 solver steps (FPC),
3600 (cape), 7200 (cape at `--dt-divisor 2`). §3, §4 arm 7.

**H2 — The CONVENTIONS §10 guard is live on BOTH clusters but was ABSENT from
the tracked repo.** `closure_forcing.py` sha256 `f6472a80…` is byte-identical
on mseas and ORCD and carries the refusal; the repo's copy (`9b03cb55…`) did
not. **Any redeploy from git would have silently deleted the guard.** Fixed in
this audit (§7). This is the same failure mode as the dropped injection wire.

**H3 — Every COMPLETED ORCD lockstep run recorded the scheme residual `p_n`
in the model-side Pi slot, except the three post-fix `sgs_brink` runs.** The
recorder was fixed on ORCD between **2026-08-06 22:44:05** and
**2026-08-07 00:17:09 EDT** (bracketed by `nr_perfect_run.py.bak_pirec` and
`nr_perfect_run.py.bak_20260807_001709`). 33 runs were launched before that
window; 7 after. §5.

**H4 — CORRECTION TO MY OWN FIRST READING, and to the proposed discriminator.**
`rms(arm_s_Pi)/rms(truth_s_Pi)` **cannot** separate a corrupt from a healthy
lockstep run, and "a healthy run should be O(1)" is false. Measured on
FPC-const at t = 45.09: `|commut_brink| = 196.72` against `|Pi_jac| = 0.606`.
Any arm whose injected term carries the Brinkman commutator is legitimately
O(200) against a product-convention `Pi_truth` of O(1). `NR_SGSBRINK_20P` is
**post-fix and correctly recorded** and still scores **225.5** on that ratio.
I initially inferred "pre-fix" from that number; the launch timestamp
(01:42:10, after the fix) and the presence of the post-fix-only `brink_split`
meta key settle it the other way. The ×100 gate must be read as
withhold-and-ask, not as a verdict of corruption. §5, §6.

**H5 — THE HEADLINE FINDING (Sanaa promotion 2026-08-07). The case-1
injection conditioning DESTROYS the D2 valid-masking.** `ClosureForcing`
zeroes Pi outside the training-valid mask in physical space — verified,
`max|Pi_raw|` outside = **8.9e-14** — and then `condition_pi()` applies a
spectral dealias and a radial `k<5` cut. Both are non-local, so they smear
that physical-space zero back across the whole frame. The field actually
added to the RHS is **not masked at all**.

**Both denominators, both sampled frames, stated together — they are two true
statements about the same number, not a contradiction:**

| | frame 3, t = 45.90 | frame 33, t = 54.00 |
|---|---|---|
| `rms(Pi_inj)` outside train-valid | **0.960** | **1.085** |
| `max|Pi_inj|` outside train-valid | **71.45** | **46.84** |
| `rms(Pi_truth)` INSIDE train-valid | 0.969 | 1.089 |
| → leak **vs the true closure inside** | **99%** | **100%** |
| `rms(Pi_inj)` INSIDE train-valid | 13.50 | 19.65 |
| → leak **vs the arm's own injection** | **7.1%** | **5.5%** |
| `max|Pi_raw|` outside (D2 as intended) | 8.9e-14 | 1.0e-13 |

Read it as: **the injected closure OUTSIDE the region the model was trained
on is as large as the true closure INSIDE it** (99–100% of it), while being
only 5.5–7.1% of the arm's own in-mask injection. The second number is small
precisely *because* the in-mask injection is itself ~20× over-predicted
(19.65 against a true 1.089) — the same off-manifold amplitude inflation
reported in §4 arm 4. Quoting either ratio alone misleads; quote both.
§4 arm 4, §6.

**H6 — No completed post-fix lockstep NN arm exists.** All three post-fix
`hybrid` runs died: `NR_HYBRID_20P` non-finite at step 21612, `NR_HYBRID_8P`
non-finite at step 9692, `NR_HYBRID_11P` cancelled. Every completed lockstep
NN arm is pre-fix, i.e. its recorded Pi is `p_n`. §5.

**No arm was found injecting something other than what its name claims.** The
name→expression mapping is correct in every case checked, on both hosts. The
defects are in what was RECORDED, in what the conditioning does to the mask,
and in the repo/cluster code divergence.

---

## 1. Code paths (the authority for "what is injected")

Three runners, one injection mechanism each. All wrap `operator.source` so the
closure rides the AB2 explicit group.

| runner | host | arms | injection site |
|---|---|---|---|
| `nr_ref_run.py` | mseas | `none`, `smag` | `src_smag()` = `_base(st) + pi_of(st.qh)` — `nr_ref_run.py:266-269` |
| `nr_nn_run.py` | both | `none`, `nn`, `true` | `src_inject()` = `base(st) + pih['v']` — mseas `nr_nn_run.py:278-285` |
| `nr_perfect_run.py` | ORCD | 13 `NR_SGS` modes | `src_inject()` = `base(st) + pih['v']` — ORCD `nr_perfect_run.py:174-177` |

Shared coarse operator, `nr_common.py:273-283` (identical sha `c933937a…` on
both hosts and in the repo):

```python
def _source(st):
    s = sum(f(op, st) for f in op.patch_list[:-1])   # BC/sponge + Brinkman
    _j = self.j32(st.qh)                             # 3/2-padded Jacobian
    if self.dealias_jac: _j = solver.derivative.dealias(_j)
    out = solver.derivative.dealias(s) + _j
    if self.with_U: out = out - _U_of(st.t) * (ikx * st.qh)
    return out
```

---

## 2. Populations — three different masks are in play

Measured on FPC-const, 256² (65,536 px):

| mask | definition | px | share |
|---|---|---|---|
| **rig / metric** (`nr_common.valid_mask_from_chi`) | `chi_obs ≤ 0.5 & chi_sponge ≤ 1e-2` | 58,433 | 89.2% |
| **training / injection** (`dataset_piff.RunData.valid`) | above **+** manifest sponge strips **+** `x < x_c − 1.5 D` | 34,136 | 52.1% |
| rig \ training | the upstream strip + extra sponge strips | 24,297 | 37.1% |
| training \ rig | — | **0** | strict subset |

> **Documentation defect.** CONVENTIONS §2 writes
> `m = 1{chi_obs ≤ 0.5 and chi_sponge ≤ 1e-2}` and labels it *"(member's
> training mask)"*. That formula is the **rig** mask. The actual training mask
> is 24,297 px smaller. "The training valid mask" therefore names two
> different populations depending on which document you read. This must be
> ruled on (§8).

---

## 3. The stored-injection ban (CONVENTIONS §10)

**Guard, verbatim, `closure_forcing.py:382-399` (ORCD; byte-identical on
mseas):**

```python
def _true_forcing(self, state, t):
    # CONVENTIONS 10 (Sanaa 2026-08-07): nothing STORED is ever
    # injected during a rollout. ...
    if not int(os.environ.get('NR_ALLOW_STORED_INJECTION', '0') or 0):
        raise SystemExit(
            'REFUSED (CONVENTIONS 10): true_closure would inject a '
            'STORED Pi interpolated between saved frames. ...')
```

The code it guards, `closure_forcing.py:400-412`:

```python
j  = int(np.clip(np.searchsorted(self.times, t) - 1, 0, self.times.size - 2))
w  = float(np.clip((t - t0) / max(t1 - t0, 1e-12), 0.0, 1.0))
pi = (1.0 - w) * r.pi[j] + w * r.pi[j + 1]      # <- the banned form
```

**PRESENT and ACTIVE on both hosts.** `sha256(closure_forcing.py)` =
`f6472a80f6e39b36e8b3b7af2686b9ee0f7c8f9630b03ddd911bf769d0f4ad82` on mseas
(`.../qg-sgs-closure/ml_closure/`) **and** ORCD
(`~/qg-closure/ml_closure/`). `import os` is present on both (line 42), so the
refusal raises `SystemExit` as intended, not `NameError`.

**Can it be bypassed silently? Before this audit: yes, twice over.**

1. `NR_ALLOW_STORED_INJECTION=1` was an env escape hatch that appeared in **no**
   manifest, meta or log. A run could set it and nothing downstream would know.
   **Fixed** — `ClosureForcing.manifest()` now emits
   `stored_injection_allowed` (§7).
2. The guard existed **only** as an untracked edit on the two clusters. The
   repo copy had no guard, so the next `git`-based deploy would have removed
   it with no diff to notice. **Fixed** — guard added to the tracked file (§7).

**The nine banned runs (ORCD only).** Found by
`find /home/sanaamz/qg-data -maxdepth 6 -name meta.json | xargs grep -l true_closure`.
(My first sweep used `-maxdepth 3` and returned nothing — too shallow; and the
run dirs do not match the `NR_*` glob. Both traps are recorded here so the
next sweep does not repeat them.)

| run | member | frame cadence | dt | **steps interpolated across** |
|---|---|---|---|---|
| `TRUE_3P` | FPC-const | 0.27 | 2.5e-4 | **1080** |
| `TRUEneg_3P` | FPC-const | 0.27 | 2.5e-4 | **1080** |
| `TRUE_LONG` | FPC-const | 0.27 | 2.5e-4 | **1080** |
| `JD_TRUE_LONG` | FPC-const | 0.27 | 2.5e-4 | **1080** |
| `IXJD_TRUE_LONG` | FPC-const | 0.27 | 2.5e-4 | **1080** |
| `TRUE_3P` | FPCape-const | 0.45 | 1.25e-4 | **3600** |
| `JD_TRUE_3P` | FPCape-const | 0.45 | 1.25e-4 | **3600** |
| `IXJD_TRUE_3P` | FPCape-const | 0.45 | 1.25e-4 | **3600** |
| `TRUE_3P_dt2` | FPCape-const | 0.45 | 6.25e-5 | **7200** |

**mseas: zero.** `grep -rl true_closure --include=meta.json --include=manifest.json`
over the whole mseas outputs tree returns nothing, and no mseas run dir
contains a `manifest.json` at all (`rollout_piff.py`, the other stored-Pi
path, was never run there).

Empirical signature of these runs, and it is unambiguous: recorded arm-Pi rms
**1.017** vs truth **1.037** (ratio 0.98) with mean-map correlation **+0.973**
— the injected field *is* the stored target. `TRUEneg_3P` scores the same
magnitudes at correlation **−0.974**, which is the `--pi-sign -1` control
behaving exactly as designed.

---

## 4. The six arms

### Arm 1 — Smagorinsky (mseas, `nr_ref_run.py --arm smag`)

**(a) Expression.** `nr_ref_run.py:241-248`

```python
def pi_of(qh):
    z = smag(qh)                                   # smagorinsky.Smagorinsky.__call__
    if not args.no_smag_dealias:
        z = solver.derivative.dealias(z)
    return z
```
with `Pi = curl(div(2 ν_t S))`, `ν_t = (C_s Δ)²|S|`, `|S| = 2√(S₁₁²+S₁₂²)`
(`smagorinsky.py:106-137`), `Δ = δ_les · dx_coarse` read from the member's own
product (`_delta_les`, `_scale`), never a new constant.

**(b) LIVE.** `pi_of(stt.qh)` is called inside the wrapped source every step
from the live coarse state. Nothing stored.

**(c) EMPIRICAL PROOF — two independent positives.**

*Independent recomputation.* I re-implemented the formulation in numpy from the
`smagorinsky.py` docstring and evaluated it on the run's **own stored ω dump**,
then compared against the Pi the run recorded at the same dump:

| run | t | corr(recomputed, recorded) | rms ratio | rel-L2 |
|---|---|---|---|---|
| FPC-const `NR_ref_smag_cs0.15` | 45.09 | **0.9917** | 1.0101 | 0.130 |
| FPC-const `NR_ref_smag_cs0.15` | 50.09 | 0.9878 | 1.0138 | 0.158 |
| FPCape-const `NR_ref_smag_cs0.15_11p` | 45.00 | **0.9959** | 1.0042 | 0.091 |

(residual is the float32 field storage + the exact dealias mask; the
un-dealiased comparison drops to corr 0.94, which identifies the dealias as
genuinely applied.)

*C_s² scaling across three independent runs*, valid-masked rms of the recorded
Pi at the shared IC (t = 45.09):

| C_s | 0.10 | 0.15 | 0.20 |
|---|---|---|---|
| rms(Pi) | 0.180120 | 0.405269 | 0.720500 |
| ratio to previous | — | **2.2500** (predicted 2.2500) | **1.7777** (predicted 1.7778) |

*Wiring guard, from the run log:* `[ref] smag injection guard PASSED:
|Pi|max=2.769913e-03, source-base-Pi residual=2.8e-16 (rel 1.0e-13)`
(`nr_ref_run.py:271-293`).

**(d) MASK and CUT.** Coarse 2/3 dealias only. **No valid mask, no low-k cut.**
Measured `max|Pi_smag|` OUTSIDE the rig valid mask: 4.61 (C_s 0.10), 10.38
(0.15), 18.5 (0.20) at t = 45.09, rising to 155 / 2588 late in the runs — i.e.
the Smagorinsky arm injects into the obstacle interior and the sponge. Meta
records `pi_dealiased: true` and says nothing about a mask, which is
technically accurate but reads as if masking were not a question.

**(e) RECORDER matches injection.** `dump_fields` writes exactly
`to_physical(pi_of(qh))` (`nr_ref_run.py:250-253`) — the same call, same
argument. ✔

**(f) TIME PAIRING.** `assert abs(times[idx] - t_np1) < 1e-8`
(`nr_ref_run.py:356-358`), and the stride is asserted to be an exact integer
number of steps. Exact frames, no interpolation. ✔

---

### Arm 2 — Jonly / sub-grid term (ORCD, `NR_SGS=sgsonly`)

**(a) Expression.** ORCD `nr_perfect_run.py:558,573-574`

```python
Pi_jac = Jbar_n - C.j32(st_c.qh)
...
elif SGS_MODE == 'sgsonly':
    inj = Pi_jac
```
`Jbar_n` is built at the TOP of the step from the **live fine twin**
(`nr_perfect_run.py:522-527`): `jacobian_pq(solver_f.operator, st_f)` →
fine-grid dealias → `filt.from_spectral(...)`. `C.j32(st_c.qh)` is the
3/2-padded coarse Jacobian of the **live coarse state**.

This is exactly `Pi_jac(t) = Jbar(t) − j32(qbar(t))`, recomputed every step.
**No stored array anywhere in the path.**

**(b) LIVE.** ✔ By construction, and the fine twin is stepped in lockstep in
the same loop.

**(c) EMPIRICAL PROOF — three positives.**

*The magnitude tracks the arm's own drifting state.* `|Pi_jac|` from
`NR_SGSONLY_20P` (237,792 steps): 0.6063 (it=0) → 6.516 (1900) → 14.815
(19900) → 14.438 (79900) → 12.591 (149900) → 13.934 (229900). A stored array
sampled on the truth trajectory cannot grow 24× as the *arm* piles up
enstrophy; this quantity is a function of the live coarse state.

*A nosource control differs.* Same rig, same IC, only `+Pi_jac` differs:
`NR_E_SGS_ONLY` err_rel median **1.50** vs `NR_E_NOSOURCE` **1.02**;
arm ω rms 1.871 vs 1.879. Not a dead wire (the failure mode that once gave
34/34 identical columns).

*Its sibling closes to machine precision.* Same `Pi_jac` term inside the
`commut` branch drives `NR_E_OPENLOOP_COMMUT_3P` to err_rel median
**2.58e-14** over 35,669 steps — only reachable if the fine-side quantity is
recomputed live each step.

**Scientific note that belongs with this arm.** `|Pi_jac| = 0.606` against
`|p_nonjac_open| = 196.73` at t = 45.09: the true sub-grid Jacobian term is
**0.31%** of the total missing source. Injecting it *alone* makes the run
worse than injecting nothing (err_rel 1.50 vs 1.02), because it is dwarfed by
the un-injected Brinkman commutator. Any claim about the sub-grid closure's
a-posteriori value must carry this ratio.

**(d) MASK and CUT.** **Neither.** `inj = Pi_jac` goes in raw — no valid mask,
no dealias (the ruled Jacobian-only no-mask convention), no low-k cut. This is
the documented asymmetry: **`sgsonly` and the NN arms are not like-for-like.**
The dedicated control for it, `NR_SGS=sgsonly_chain` (ORCD
`nr_perfect_run.py:575-590`, which pushes the live `Pi_jac` through the NN
arm's D2 mask + low-k cut) exists in the deployed source but **has never been
run** — no output directory for it exists on either host.

**(e) RECORDER — FAILS for every completed sgsonly run.** All 11 are pre-fix,
so `arm_s_Pi` holds `p_n`, not `Pi_jac`. Discriminating numbers in §5.

**(f) TIME PAIRING.** Arm and truth both at `t_{n+1}`; the recorded Pi is the
`t_n` pre-step source — a one-dt skew, `dt/T_shed ≈ 8.4e-5`, declared in meta.
✔

---

### Arm 3 — NN + Brinkman + Hou-Li + sponge (ORCD, `NR_SGS=hybrid`)

**(a) Expression.** ORCD `nr_perfect_run.py:559-560, 668-673`

```python
commut         = RHSf_bar_n - S_n
p_nonjac_open  = commut - Pi_jac
...
else:                                  # 'hybrid' / 'nn'
    st_c.update_uv()                   # staleness guard
    _pnn_raw = sgs_forcing(st_c)       # ClosureForcing, nn_closure, chain='none'
    _pnn = _pnn_raw if sgs_lowcut is None else _pnn_raw * sgs_lowcut
    inj = p_nonjac_open + _pnn
```

So the injected term is
`[commut_brink + commut_bc(BC **and** sponge) + mean_adv + jac_order] + Pi_NN`.
The arm's name is accurate: Brinkman commutator ✔, sponge ✔ (bundled inside the
BC patch — `param.bc` is one solver callable, stated in the run's own
`brink_split.withheld` string), NN ✔, Hou-Li ✔ (below).

Hou-Li: `nr_perfect_run.py:716-718`, `st_c.qh = st_c.qh * houli` after every
step, coarse arm only, fine twin never filtered. Confirmed from the run log of
`NR_HL_NN` (job 19800387): `[hou-li] rho(k)=exp(-36(k/128)^36) … rho at
0.78/0.85/0.94/1.0 of Nyquist = 0.9953/0.9016/0.0206/2.32e-16 | fine twin NOT
filtered`.

**(b) LIVE.** ✔ `RHSf_bar_n` is a filtered `solver_f.operator.source()` on a
**clone** of the live fine state (`:528-535`); `Pi_NN` is a forward pass on the
live coarse state.

**(c) EMPIRICAL PROOF.** The nosource control at the same Hou-Li setting
differs: `NR_HL_NN` err_rel median **3.38** vs `NR_HL_NOSOURCE` **1.24**; arm ω
rms 5.98 vs 1.22. The injection is doing (a great deal of) work. Also
`|commut| = 196.63` with `corr(p_n, commut) = +1.000000` at it=0 — the
open-loop commutator reproduces the exact required source at the truth state,
which is the correctness statement for the non-NN leg.

**(d) MASK and CUT.** Asymmetric **within the arm**: the `p_nonjac_open` leg is
raw (no mask, no cut); the `Pi_NN` leg carries D2 valid-masking from
`ClosureForcing` plus, when set, the low-k cut. Confirmed per run from the log
banners — `NR_BL_NN`: no cut; `NR_BL_NN_kc1p25`: `[sgs-lowcut] withheld below
k_phys=1.25 (k_index=5.0), kept fraction 0.999`; `NR_BL_NN_kc4`: `k_phys=4
(k_index=16.0), kept 0.988`.

**(e) RECORDER — FAILS for every completed hybrid run.** All are pre-fix (H6:
the three post-fix hybrid runs all died). `arm_s_Pi` holds `p_n`.

**(f) TIME PAIRING.** As arm 2. ✔

---

### Arm 4 — NN + Hou-Li (mseas, `NR_ref_nn_houli` family)

**(a) Expression.** Model Pi through the production forcing path, then case-1
conditioning. mseas `nr_nn_run.py:333-339`:

```python
def condition_pi(ph_):
    raw = ph_; z = raw.clone()
    if not args.no_inject_dealias:
        z = solver_c.derivative.dealias(z)
    z = z * keep_k * args.pi_sign * args.pi_alpha
    return z, raw
```
`keep_k = (kmag_t >= args.k_cut)` with `k_cut = 5` (mode index), optionally
extended by `NR_SGS_KMIN_PHYS`. `ph_` comes from
`ClosureForcing._nn_forcing`: `pi_phys = y_std · σ_loc(x) · U²/D²`, then
`torch.where(valid_t, pi_phys, 0)` (D2, `closure_forcing.py:534`).

**(b) LIVE.** ✔ CNN forward on the live coarse state every step, after an
explicit `st.update_uv()` staleness guard.

**(c) EMPIRICAL PROOF.** Startup wiring probe, from the job log
(`nr_nn_run.py:336-350`): a known Pi of 1.234e-03 injected into
`solver.operator.source` moved it by **1.234000e-03** — `assert |Δ − 1.234e-3|
< 1e-12`. Convention gate at step 0: `|coef| above k_dealias = 0.000e+00`,
`below k<5 = 0.000e+00`, and `assert |raw|.sum() > 0` (model output non-empty).
Recorded `pi_inj_rms` median **22.26** against `pi_truth_rms` **1.168**; the
`none` control at the same Hou-Li setting has no Pi and a completely different
trajectory (corr median 0.062 vs 0.152).

**(d) MASK and CUT — H5, the finding.** Meta claims `valid_masked: true`. The
measurement on `NR_ref_nn_houli`, snapshot frame 3 (t = 45.90), against the
training-valid mask:

| field | rms **inside** train-valid | **max** outside | rms outside |
|---|---|---|---|
| `Pi_raw` (pre-conditioning) | 14.06 | **8.9e-14** | 3.3e-15 |
| `Pi_inj` (what is added to the RHS) | 13.50 | **71.45** | **0.96** |
| `Pi_truth` (reference) | 0.969 | 29.50 | 0.435 |

Same at frame 33 (t = 54.0): `Pi_raw` outside max 1.0e-13; `Pi_inj` outside max
46.84, rms 1.08. The dealias and the radial `k<5` cut are spectral, hence
non-local, so they smear the sharp physical-space zero across the whole frame.
**D2 holds for the raw prediction and is void for the injected field.** The
`kc4` run halves the leak (outside rms 0.57–0.60) but does not remove it. The
statement "verified: max|Pi| outside = 1.0e-13" is true of `Pi_raw` only, and
must not be quoted for the injected field.

**(e) RECORDER matches injection.** `pi_arm = to_physical(inj_f)[0]`
(mseas `nr_nn_run.py:682`), `pi_arm_raw = to_physical(raw_f)[0]` (`:683`), and
the field recorder dumps `to_physical(pi_of_state(st_c)[0])` — the conditioned
field. Both objects stored under distinct names. ✔ rms ratio to truth is
**16.95**, below the ×100 gate, and it is a genuine physical result (model
amplitude inflation), not a recorder artefact.

**(f) TIME PAIRING.** `assert abs(times[idx] - t_np1) < 1e-8`
(`nr_nn_run.py`, comparison-frame block); stats cadence is locked to the stored
frame cadence, so every comparison is an exact stored frame. ✔

**Result worth surfacing** (it is what this arm is for): on the **truth** state
the model is excellent — `apriori_truth_raw_corr` median **0.983**, rms ratio
**1.000**. On its **own trajectory** it collapses — `apriori_arm_inj_corr`
median **0.0040**, rms ratio **18.25**. Pure off-manifold failure, with the
on-manifold control in the same file.

---

### Arm 5 — Coarse + Hou-Li, no closure (mseas, `NR_ref_none_houli`)

**(a) Expression.** `solver.operator.source = C._base_source`
(`nr_ref_run.py:256`) — the bare coarse operator. Then
`houli.apply_(st)` after every step (`nr_ref_run.py:311-312`).
**Nothing is injected**, by design.

**(b) LIVE.** N/A — no closure term. The Hou-Li factor is applied to the live
coarse state, never to the truth frames (asserted in meta:
`never: 'fine / truth fields are NOT filtered'`).

**(c) EMPIRICAL PROOF that the arm is what it claims (i.e. the filter is
actually on).** `meta.has_Pi = false` and `fields.npz` carries **no `Pi` key**
— the correct negative. Positive: FPC-const `NR_ref_none_houli` vs
`NR_ref_none` at identical `t_start`, `periods` and IC — corr median
**0.0617** vs a different trajectory, arm ω rms 1.166 vs the unfiltered
companion; the two runs are not the same run. The Hou-Li banner appears in the
job log with `rho(1.00 Nyq) = 2.320e-16`.

**(d) MASK and CUT.** N/A (no injected term). Hou-Li is a state filter with
`rho(k) = exp(-36(|k|/128)^36)`, radial, **mode index** — legitimate, it is an
index-defined convention. Note PATHS.md's standing caveat: rho is a per-step
factor, so its damping rate is dt-dependent.

**(e) RECORDER.** Nothing to mismatch — the Pi slot is absent, not zero-filled.
✔ (This is the right pattern: no authoritative-looking key holding a
placeholder — L010.)

**(f) TIME PAIRING.** Exact stored frames, same assert as arm 1. ✔

---

### Arm 6 — Commut (ORCD, `NR_SGS=commut`)

**(a) Expression.** ORCD `nr_perfect_run.py:559, 571-572`

```python
commut = RHSf_bar_n - S_n              # G[source_fine(t)] - source_coarse(t)
...
elif SGS_MODE == 'commut':
    inj = commut
```
i.e. the **full** filtered-fine-minus-coarse RHS residual — the non-Jacobian
commutators **and** `Pi_jac` together. `RHSf_bar_n` is computed on a clone of
the live fine state (`:528-535`, with the F1 note that `obstacle.py` reassigns
`state.uh/vh` non-idempotently, so the live fine state must never see an extra
`source()` call).

**(b) LIVE.** ✔

**(c) EMPIRICAL PROOF — the strongest in the campaign.**
`NR_E_OPENLOOP_COMMUT_3P` holds the coarse trajectory on filtered truth at
**err_rel median 2.58e-14, max 3.09e-14** over 35,669 steps / 3 shedding
periods. An open-loop injected term can only do that if it is recomputed every
step from the live fine twin; a stored or interpolated field would diverge
within a few hundred steps. Corroborating identity at it=0:
`|p_n| = 1.966283e+02`, `|commut| = 1.966283e+02`, `corr = +1.000000`.

**(d) MASK and CUT.** **Neither.** Raw. Same asymmetry as arm 2.

**(e) RECORDER — FAILS.** `NR_E_OPENLOOP_COMMUT_3P` (launched 13:16, pre-fix)
recorded `p_n`. Here the damage is mild — `inj = commut ≈ p_n` to
`corr = +1.000000` on this arm specifically — but it is coincidence, not
correctness, and the run cannot be used to demonstrate that the recorder was
right.

**(f) TIME PAIRING.** As arm 2. ✔

---

### Arm 7 (not in the six, but it is the ban) — `true` / `true_closure`

**STORED.** `pi = (1-w)·r.pi[j] + w·r.pi[j+1]`. Nine ORCD runs, §3. Guard now
refuses it on both hosts.

---

### Bonus — `sgs_brink`, the arm the coordinator flagged as the campaign's best

**(a) Expression.** ORCD `nr_perfect_run.py:600-612`

```python
_brink_c     = solver_c.derivative.dealias(_p1c)      # coarse Brinkman patch
commut_brink = brinkf_bar_n - _brink_c                # G[dealias_f(Brinkman_fine)] - dealias_c(Brinkman_coarse)
inj          = Pi_jac + commut_brink
```
BC/sponge commutator and the coarse-only mean-flow restoration are
**deliberately withheld** (`brink_split.withheld` in meta).

**(b) LIVE.** ✔ Both legs recomputed per step; CONVENTIONS §10 compliant by
construction.

**(c) EMPIRICAL PROOF — I verified the split identity independently, and it
does hold, with corrected numbers.** From the run's own
`brink_split.csv` (`FPC-const/NR_SGSBRINK_20P`), which has **200 data rows**
(201 lines incl. header), steps 0–199, t = 45.090 → 45.140:

| step | t | \|p_nonjac_open\| | \|commut_brink\| | \|commut_bc\| | \|mean_adv\| | \|jac_order\| | max abs resid | **rel resid** |
|---|---|---|---|---|---|---|---|---|
| 0 | 45.090000 | 1.967254e+02 | 1.967156e+02 | 2.043371e+00 | 4.079998e+00 | 4.079998e+00 | 1.332e-15 | **3.558e-16** |
| 1 | 45.090250 | 1.967174e+02 | 1.967092e+02 | 1.881679e+00 | 4.080169e+00 | 4.080090e+00 | 9.930e-16 | 2.652e-16 |
| 48 | 45.102000 | 1.964080e+02 | 1.964078e+02 | 3.574234e-01 | 4.085579e+00 | 4.083529e+00 | 9.930e-16 | 2.630e-16 |
| 118 | 45.119500 | 1.959791e+02 | 1.959789e+02 | 2.384873e-01 | 4.089149e+00 | 4.086407e+00 | 9.930e-16 | 2.595e-16 |
| 198 | 45.139500 | 1.955372e+02 | 1.955371e+02 | 2.112205e-01 | 4.088879e+00 | 4.086013e+00 | 9.930e-16 | 2.561e-16 |

`p_nonjac_open == commut_brink + commut_bc + mean_adv + jac_order` closes at
rel residual ~2.6e-16, and the run's own meta records
`brink_split.max_rel_residual = 4.735e-16` over those 200 steps. **Corrections
to the figures I was given: the number is 4.73e-16 (max), not 2.38e-16, and
the window is 200 steps, not 250.** The claim stands; the numbers should be
quoted as measured. The in-run `assert _rel < 1e-9` is a genuine cross-boundary
check (independently-produced fine and coarse patch evaluations — not an
`f(x)==f(x)` tautology, L008), and it **earned its keep**: the first three
`NR_BRINKVERIFY` attempts (jobs 19819217/19819416/19819608) died on it at
`rel residual 5.834e-02`, catching the patch-ordering bug (Brinkman must be
read *after* BC on the same clone) before it reached a production run.

**(d) MASK and CUT.** Neither; `lowk_cut.form = "none"` in meta.

**(e) RECORDER — PASSES.** `NR_SGSBRINK_20P` launched 2026-08-07 01:42:10,
after the fix window, and its meta carries the post-fix-only keys
`brink_split`, `lowk_cut`, `sgs_arm_label`, `sgs_mode`. Recorded Pi is the
injected field. ✔

**(f) TIME PAIRING.** As arm 2. ✔

**Caveat that must travel with this arm.** `err_rel median 3.97e-03`, final
corr 0.9999956 — genuinely excellent, and genuinely live. But at t = 45.09 the
injected term is `|Pi_jac| = 0.606 + |commut_brink| = 196.72`. **99.7% of the
correction is the Brinkman commutator, 0.3% is the sub-grid closure.** This arm
demonstrates that the coarse rig's dominant error is the obstacle
penalisation commutator, not the SGS term. It should not be presented as a
closure result.

---

## 5. The pre-fix / post-fix split, per run

**Fix window: 2026-08-06 22:44:05 → 2026-08-07 00:17:09 EDT** (ORCD
`nr_perfect_run.py.bak_pirec`, 43,088 B, last copy with
`pi_arm = to_physical(p_n)[0]`, → `nr_perfect_run.py.bak_20260807_001709`,
first copy with `_inj_rec = pih['v']`).

**Why the ratio is not the discriminator (H4).** For every branch except
`nosource`, `inj` and `p_n` are dominated by the same Brinkman commutator and
agree in norm to <0.1%. The reliable discriminators are:

1. **Launch timestamp** vs the fix window (from the `[job]` line in each slurm log). Primary.
2. **`nosource` runs**: post-fix ⇒ `pi_arm ≡ 0` exactly. All three score 4083–5556 ⇒ all pre-fix. Corroborates (1).
3. **Post-fix-only meta keys**: `brink_split` / `lowk_cut` / `sgs_arm_label` / `sgs_mode`.

> Note for the record: `recorder_version` stayed `nr_perfect_v3` across the
> fix — an **L009 violation** (metric/recorder definition changed without a
> version bump), which is precisely why the split had to be reconstructed from
> file mtimes. Fixed in the tracked source (§7).

---

## 6. THE RUN TABLE — one row per run, both hosts

Columns: `LIVE/STORED` · `ratio` = rms(arm_s_Pi)/rms(truth_s_Pi) on the run's
own valid mask · `GATE` = CONVENTIONS §9 ×100 · `REC` = recorder matches
injection · `PAIR` = time pairing OK.

### mseas — 41 runs, ALL LIVE, zero stored injection

| run | member | arm | injected expression | LIVE | proof (number) | mask | cut | ratio | REC | PAIR |
|---|---|---|---|---|---|---|---|---|---|---|
| `NR_ref_nn_houli` | FPC-const | NN+HL | `dealias(Pi_NN)·1{k≥5}` | LIVE | wire probe Δ=1.234000e-03; pi_inj rms 22.3 vs truth 1.17 | train-valid, **voided by conditioning** (outside max 71.5) | k<5 | 16.95 | **y** | y |
| `NR_ref_nn_houli_kc4` | FPC-const | NN+HL+kc4 | as above, also `k_phys<4` withheld | LIVE | wire probe Δ=1.234000e-03; `[sgs-kmin]` 412/33024 cells withheld | same, outside max 31.2 | k<5, k_phys<4 | 12.10 | y | y |
| `NR_ref_nn_houli_nocut` | FPC-const | NN+HL | as above, no cut | — | **no meta/stats — incomplete** | — | — | — | — | — |
| `NR_ref_nn_houli_smooth` | FPC-const | NN+HL | tapered cut | — | **no meta/stats — incomplete** | — | — | — | — | — |
| `NR_ref_smag_cs0.10` | FPC-const | Smag | `dealias(curl div 2ν_t S)`, C_s 0.10 | LIVE | recompute corr 0.99; rms 0.18012 = 0.405269/2.25 | **none** (outside max 4.61) | none | n/a | y | y |
| `NR_ref_smag_cs0.15` | FPC-const | Smag | C_s 0.15 | LIVE | recompute corr **0.9917**, rms ratio 1.0101 | **none** (outside max 10.38) | none | n/a | y | y |
| `NR_ref_smag_cs0.15_20p` | FPC-const | Smag | C_s 0.15, 20 periods | LIVE | Pi rms 0.405 → 24.3 | **none** | none | n/a | y | y |
| `NR_ref_smag_cs0.20` | FPC-const | Smag | C_s 0.20 | LIVE | rms 0.7205 = 0.405269×1.7777 | **none** (outside max 18.5) | none | n/a | y | y |
| `NR_ref_smag_cs0.15_11p` | FPCape-const | Smag | C_s 0.15 | LIVE | recompute corr **0.9959**, rms ratio 1.0042 | **none** (outside max 38.1) | none | n/a | y | y |
| `NR_ref_none_houli` | FPC-const | none+HL | — (bare `_base_source`) | n/a | `has_Pi=false`, no `Pi` key; corr median 0.0617 | n/a | n/a | n/a | y | y |
| `NR_ref_none_houli` | FPCape-const, FPSub-sail_3900 | none+HL | — | n/a | as above | n/a | n/a | n/a | y | y |
| `NR_ref_none_houli_t45` | FPCape-const | none+HL | — | n/a | as above | n/a | n/a | n/a | y | y |
| `NR_ref_none` ×11 | all members | none | — | n/a | `has_Pi=false` | n/a | n/a | n/a | y | y |
| `NR_ref_none_jacdealias` ×13 | all members | none, J32 dealiased | — | n/a | `jacobian_dealiased=true` in meta | n/a | n/a | n/a | y | y |
| `NR_ref_none_jacdealias_pilot3p` ×3 | FPC/FPCape/FPSub | none | — | n/a | superseded (PATHS.md) | n/a | n/a | n/a | y | y |
| `NR_ref_smoke3` | FPC-const | none+HL | — | n/a | 0.5-period smoke | n/a | n/a | n/a | y | y |
| `NR_smag_verify` | FPC-const | a-priori only | — (no rollout) | n/a | `smag_verify.json` | n/a | n/a | n/a | n/a | n/a |
| `NR_twin_fine` ×3 | FPC/FPCape/FPSub | fine twin | — (reference, not an arm) | n/a | — | n/a | n/a | n/a | n/a | n/a |

### ORCD — lockstep rig (`nr_perfect_run.py`)

| run | member | NR_SGS | injected expression | LIVE | ratio | GATE | REC | PAIR |
|---|---|---|---|---|---|---|---|---|
| `NR_SGSBRINK_20P` | FPC-const | sgs_brink | `Pi_jac + commut_brink` | **LIVE** | **225.5** | fail* | **y (post-fix)** | y |
| `NR_SGSBRINK_11P` | FPCape-const | sgs_brink | as above | LIVE | *RUNNING* | — | y (post-fix) | y |
| `NR_SGSBRINK_8P` | FPSub-sail_3900 | sgs_brink | as above | LIVE | *RUNNING* | — | y (post-fix) | y |
| `NR_BRINKVERIFY` | FPC-const | sgs_brink | as above | LIVE | n_stats=0 | n/a | y (post-fix) | y |
| `NR_HYBRID_20P` | FPC-const | hybrid | `p_nonjac_open + Pi_NN` | LIVE | **DIED** non-finite step 21612 | — | — | — |
| `NR_HYBRID_11P` | FPCape-const | hybrid | as above | LIVE | **CANCELLED** | — | — | — |
| `NR_HYBRID_8P` | FPSub-sail_3900 | hybrid | as above | LIVE | **DIED** non-finite step 9692 | — | — | — |
| `NR_perfect_long` | FPC-const | exact | `p_n` | LIVE | 225.3 | fail* | **y** (inj==p_n) | y |
| `NR_hyb_EXACTVERIFY` | FPC-const | exact | `p_n` | LIVE | n_stats=0 | n/a | y | y |
| `NR_hyb_CERT` | FPC-const | cert | `(p_n − Pi_jac) + Pi_jac` | LIVE | n_stats=0 | n/a | y | y |
| `NR_E_OPENLOOP_COMMUT_3P` | FPC-const | commut | `commut` | LIVE | 233.2 | fail | **n (pre-fix)** | y |
| `NR_hyb_COMMUT` / `_smoke` | FPC-const | commut | `commut` | LIVE | n_stats=0 | n/a | n (pre-fix) | y |
| `NR_E_SGS_ONLY` | FPC-const | sgsonly | `Pi_jac` | LIVE | 4254 | fail | **n (pre-fix)** | y |
| `NR_E_SGS_ONLY_dlz` | FPC-const | sgsonly | `Pi_jac`, J32 dealiased | LIVE | 4262 | fail | n | y |
| `NR_E_SGS_ONLY_30P` | FPC-const | sgsonly | `Pi_jac` | LIVE | incomplete | — | n | y |
| `NR_E_OPENLOOP_SGSONLY_3P` | FPC-const | sgsonly | `Pi_jac` | LIVE | 4254 | fail | n | y |
| `NR_BL_SGSONLY` | FPC-const | sgsonly | `Pi_jac` | LIVE | 4254 | fail | n | y |
| `NR_HL_SGSONLY` | FPC-const | sgsonly + HL | `Pi_jac` | LIVE | 4375 | fail | n | y |
| `NR_SGSONLY_20P` | FPC-const | sgsonly | `Pi_jac` | LIVE | 4450 | fail | n | y |
| `NR_SGSONLY_30P` | FPC-const | sgsonly | `Pi_jac` | LIVE | incomplete | — | n | y |
| `NR_SGSONLY_11P` | FPCape-const | sgsonly | `Pi_jac` | LIVE | 4877 | fail | n | y |
| `NR_SGSONLY_8P` | FPSub-sail_3900 | sgsonly | `Pi_jac` | LIVE | **3.05e7** (arm blew up: ω rms 5063 vs truth 1.26) | fail | n | y |
| `NR_HL_NN` | FPC-const | hybrid + HL | `p_nonjac_open + Pi_NN` | LIVE | 15820 | fail | **n (pre-fix)** | y |
| `NR_BL_NN` | FPC-const | hybrid | as above, no cut | LIVE | incomplete | — | n | y |
| `NR_BL_NN_kc1p25` | FPC-const | hybrid, k_phys≥1.25 | as above | LIVE | 22990 | fail | n | y |
| `NR_BL_NN_kc4` | FPC-const | hybrid, k_phys≥4 | as above | LIVE | 18810 | fail | n | y |
| `NR_E_OPENLOOP_NN_3P` / `_SHORT` | FPC-const | hybrid | as above | LIVE | incomplete | — | n | y |
| `NR_HL_NNONLY` | FPC-const | nnonly + HL | `Pi_NN` alone | LIVE | 10950 | fail | n | y |
| `NR_E_OPENLOOP_NOSGS_3P` | FPC-const | nosgs | `p_nonjac_open` | LIVE | 4543 | fail | n | y |
| `NR_BL_NOSGS` | FPC-const | nosgs | `p_nonjac_open` | LIVE | 4543 | fail | n | y |
| `NR_E_PERF_MINUS_SGS` | FPC-const | p_minus_sgs | `p_n − Pi_jac` | LIVE | 233.2 | fail | n | y |
| `NR_E_PERF_NN_SGS` (+`_dlz`,`_30P`) | FPC-const | p_swap_nn | `(p_n − Pi_jac) + Pi_NN` | LIVE | 233.2 | fail | n | y |
| `NR_E_NOSOURCE` | FPC-const | nosource | **nothing** | n/a | 5487 ⇒ **proves pre-fix** | fail | n | y |
| `NR_E_NOSOURCE_dlz` | FPC-const | nosource | nothing | n/a | 4262 ⇒ pre-fix | fail | n | y |
| `NR_HL_NOSOURCE` | FPC-const | nosource + HL | nothing | n/a | 4031 ⇒ pre-fix | fail | n | y |

\* `fail` on a post-fix row is a **false positive** of the ×100 gate — see H4.

### ORCD — `nr_nn_run.py` runs

| run | member | arm | injected | LIVE/**STORED** | ratio | corr(mean maps) | REC | PAIR |
|---|---|---|---|---|---|---|---|---|
| `TRUE_3P` | FPC-const | true | `(1−w)·pi[j] + w·pi[j+1]` | **STORED**, 1080 steps | 0.979 | +0.974 | y | y |
| `TRUEneg_3P` | FPC-const | true, sign −1 | as above | **STORED**, 1080 | 0.979 | −0.974 | y | y |
| `TRUE_LONG` | FPC-const | true | as above | **STORED**, 1080 | 0.980 | +0.973 | y | y |
| `JD_TRUE_LONG` | FPC-const | true, J32 dlz | as above | **STORED**, 1080 | 0.980 | +0.973 | y | y |
| `IXJD_TRUE_LONG` | FPC-const | true | as above | **STORED**, 1080 | 0.980 | +0.973 | y | y |
| `TRUE_3P` | FPCape-const | true | as above | **STORED**, 3600 | 0.978 | +0.921 | y | y |
| `JD_TRUE_3P` | FPCape-const | true | as above | **STORED**, 3600 | 0.978 | +0.921 | y | y |
| `IXJD_TRUE_3P` | FPCape-const | true | as above | **STORED**, 3600 | 0.978 | +0.921 | y | y |
| `TRUE_3P_dt2` | FPCape-const | true, dt/2 | as above | **STORED**, **7200** | 0.978 | +0.921 | y | y |
| `NN_case1_3P` | FPC-const | nn | `dealias(Pi_NN)·1{k≥5}` | LIVE | 35.3 | −0.051 | y | y |
| `NN_case1_LONG` | FPC-const | nn | as above | LIVE | 298.4 (arm blew up, ω rms 233) | −0.100 | y | y |
| `NN_clamp2_3P` / `3_3P` / `4_3P` | FPC-const | nn, y_clamp 2/3/4 | as above + std clamp | LIVE | 1.59 / 2.09 / 2.60 | −0.21/−0.19/−0.22 | y | y |
| `NN_clamp2_LONG` | FPC-const | nn, y_clamp 2 | as above | LIVE | 1.92 | −0.128 | y | y |
| `GJD_NN_LONG` | FPC-const | nn | as above | LIVE | 22.5 | −0.010 | y | y |
| `IXJD_NNC2_3P` | FPC-const | nn | as above | LIVE | 1.44 | −0.174 | y | y |
| `FP_nn` | FPC-const | nn | as above | LIVE | 31.1 | −0.029 | y | y |
| `GJD_NN_3P` | FPCape-const | nn | as above | LIVE | 34.9 | +0.002 | y | y |
| `IXJD_NNC2_3P` | FPCape-const | nn | as above | LIVE | 1.21 | −0.092 | y | y |
| `NONE_3P` / `NONE_LONG` / `NONE_LONG_jacdlz` / `FP_none` | FPC-const | none | nothing | n/a | **0.000** ✓ | n/a | y | y |
| `NONE_3P` / `_dt2` / `_jacdlz` / `JD_NONE_3P` | FPCape-const | none | nothing | n/a | **0.000** ✓ | n/a | y | y |
| `NN_certify` ×2 | FPC/FPCape | certify only | no rollout | n/a | n/a | n/a | n/a | n/a |
| `IXJD_NONE_3P` | FPSub-sail_3900 | none | nothing | n/a | incomplete | — | — | — |

The `none` rows scoring **exactly 0.000** are the positive control for the
`nr_nn_run.py` recorder: when nothing is injected the Pi slot is exactly zero,
which is what the lockstep rig failed to do pre-fix.

---

## 7. Figures and tables that must be WITHDRAWN or CAVEATED

**WITHDRAW — any figure or table whose model-side curve is a Pi field from a
PRE-FIX lockstep run.** That is every ORCD `nr_perfect_run.py` run except
`NR_perfect_long` / `NR_hyb_EXACTVERIFY` / `NR_hyb_CERT` (where `inj == p_n` by
construction) and the three `sgs_brink` runs. Affected stored channels:
`arm_s_Pi`, `arm_s_Pi2`, `arm_s_Pi_pos/neg`, `arm_s_PiZ`, `arm_s_PiE`,
`arm_s_epsZ_pos/neg`, `arm_s_TZ`, `arm_s_TE` (+`_ap`), the `Pi_arm` axis of
`joint_hist.npz` (S7/S8 scatter and PDFs), and `snapshots.npz['*_Pi']`.
Concretely: all Pi-transfer, Pi-PDF, backscatter-split and Pi-field panels for
`NR_SGSONLY_*`, `NR_E_SGS_ONLY*`, `NR_BL_*`, `NR_HL_*`, `NR_E_OPENLOOP_*`,
`NR_E_PERF_*`, `NR_E_NOSOURCE*`. **State-side channels (`s_om`, `s_u`,
`s_Zk`, `s_Ek`, err_rel, progress.csv) are UNAFFECTED** — the trajectories are
real, only the recorded Pi is the wrong object.

**RE-INSTATE (do not withhold) — `FPC-const/NR_SGSBRINK_20P`.** Post-fix,
correctly recorded, live. It currently trips
`pp_rarm._arm_pi_integrity` at ratio 225.5 and would be withheld for the wrong
reason. Its Pi figures are usable **provided** the caption states that the arm
Pi is a SOURCE-convention field dominated by the Brinkman commutator and is not
commensurate with the product-convention `Pi_truth`.

**CAVEAT — every NN-vs-true comparison table.** `sgsonly` / `commut` /
`sgs_brink` inject **raw** (no valid mask, no low-k cut); the NN arms inject
through D2 + `k<5`. Different operators on different populations. No table may
put them in adjacent columns without saying so. The control that would make
them like-for-like, `NR_SGS=sgsonly_chain`, exists in code and **has never
been run**.

**CAVEAT — every "D2 masks the injection" statement.** True of `Pi_raw`
(8.9e-14 outside), false of the injected field (71.45 outside). Any population
claim about the injected NN closure must be restated.

**CAVEAT — any `sgs_brink` or `hybrid` result presented as a closure result.**
99.7% Brinkman commutator, 0.3% sub-grid closure (`|commut_brink|` 196.72 vs
`|Pi_jac|` 0.606).

**RETAIN with a provenance note — the nine `TRUE_*` runs.** They are not
admissible as rollout arms (CONVENTIONS §10) and no figure may present them as
a truth-injection *ceiling*. They remain valid as what they physically are: a
stored-target-injection experiment at a 1080–7200-step sampling cadence.

---

## 8. Code changes made in this audit (repo only; clusters untouched)

The mandate permits adding guards. All four changes are in the tracked repo,
which is where a redeploy would come from.

1. **`ml_closure/closure_forcing.py`** — added `import os` and the
   CONVENTIONS §10 refusal in `_true_forcing`, byte-equivalent to the version
   already live on both clusters, with a provenance comment saying why it must
   not be deleted again.
2. **`ml_closure/closure_forcing.py`** — `manifest()` now emits
   `stored_injection_allowed`, so the `NR_ALLOW_STORED_INJECTION` escape hatch
   can never again be used without appearing in the run's own metadata.
3. **`ml_closure/nr_perfect_run.py`** — ported the ORCD recorder fix: both the
   stats accumulator and the snapshot writer now store the field actually
   injected (`pih['v']`, zeros when `inj is None`) instead of `p_n`. Without
   this the next deploy from git silently reverts the fix.
4. **`ml_closure/nr_perfect_run.py`** — L009/L014 fixes: `recorder_version`
   bumped to `nr_perfect_v4_injrec` so pre/post-fix runs are separable from
   metadata alone; the stale `pi_arm_registration` and `Pi_convention.arm`
   strings, which asserted `Pi_arm = p_n` while the code recorded the injected
   field, corrected; new `Pi_convention.arm_is_injected_field` flag.
5. **`analysis/paper_plots/pp_rarm.py`** — `_arm_pi_integrity` docstring and
   failure message corrected: they asserted the recorder writes `p_n`
   "unconditionally", which is no longer true, and presented a high ratio as
   proof of corruption, which H4 disproves. The threshold is **unchanged** —
   relaxing it is Sanaa's call, not mine.

**NOT done, and it needs a decision.** The tracked `nr_perfect_run.py` (780
lines) is a much older vintage than the ORCD deployment (1160 lines). The repo
is missing `sgs_brink`, `nnonly`, `sgsonly_chain`, the Hou-Li block, the
low-k/box cuts, the band logger and the brink split assert. **A redeploy from
git today would silently delete all of them.** Hand-porting 400 lines of
cluster-only code was out of scope tonight; it should be one reviewed commit,
not an audit side-effect. Same divergence, smaller, for `nr_nn_run.py`
(repo 971 / mseas 1004 / ORCD 882 — three vintages).

---

## 9. THE INPUT-MASK CONFLICT — for Sanaa to rule on

**Sanaa's requirement.** *"NN only ever sees training-valid masked inputs and
is only assessed on training-valid-mask target regions."*

**What TRAINING feeds.** `dataset_piff.py:340` — *"Loss-side only — inputs
never zeroed (S1.5)"*. Inputs are masked **only** when `upstream_blend` is not
None, and `upstream_blend` is built **only** when
`data.upstream_reconstruct_inputs` is true (`dataset_piff.py:371-375`). The
deployed v4-NR config sets it FALSE:

```yaml
# conf_piff_nr_fpc_v4.yaml
upstream_mask_x_lo_D: -1.5      # loss exclusion KEPT (as v3r)
upstream_reconstruct_inputs: false   # ...but NO input rebuild (spec item 1)
```

so `upstream_blend = None` and **training inputs are entirely raw, full-frame,
unmasked.** Only the LOSS and the TARGETS are masked. The config's own header
records this as Sanaa's ruling: *"item 1 … 'I don't want re-imposed
v=0/omega=0 anywhere'"*.

**What DEPLOYMENT feeds.** `closure_forcing._build_inputs`:
`wcol = self.blend_t if r.upstream_blend is not None else None` → `None` →
`oms/us/vs` pass through untouched. **Identical to training.**

> **Training/deployment input parity currently HOLDS, and it holds because
> both sides are unmasked.**

**The two masks, measured (FPC-const, 256²).**

| | px | share of frame |
|---|---|---|
| input-side mask (both training and deployment) | **65,536** | 100% — none |
| loss/target-side mask (`RunData.valid`) | **34,136** | 52.1% |
| rig/metric mask (`nr_common`) | 58,433 | 89.2% |
| geometry of the difference | obstacle interior + manifest sponge strips + the whole upstream half-plane `x < x_c − 1.5 D` | |

**Exact consequence of enforcing the input half literally.** Zeroing (or
freestream-blending) inputs outside the loss mask would blank **47.9% of the
frame** at inference — a region the network never saw blanked in training. The
CNN's receptive field straddling the `x = x_c − 1.5 D` line would meet a
discontinuity that does not exist in its training distribution. **It would
BREAK training/deployment parity, not restore it**, and it would re-enable
exactly the `upstream_reconstruct_inputs: true` path that the v4-NR spec
deliberately switched off on Sanaa's own instruction. **I have not changed the
deployed input path.**

**Three ways to resolve, none of which I should pick:**
- **(A)** Read the requirement as output/assessment-only. Zero code change;
  the input half is already satisfied vacuously (nothing is masked on either
  side, so they match).
- **(B)** Re-enable `upstream_reconstruct_inputs: true` **and retrain** so
  training and deployment are both masked. Restores the letter of the
  requirement at the cost of a retrain and a reversal of the item-1 ruling.
- **(C)** Mask inputs at deployment only. **Breaks parity — do not do this.**

**The assessment half IS unambiguous, and here is its status.**

| metric family | current population | matches "training-valid mask"? |
|---|---|---|
| a-priori Pi metrics, `nr_nn_run.py` (`apriori_*_corr`, `*_rmsratio`) | **training valid** (primary), `_rigmask` companions | ✔ already correct |
| injection zeroing (D2) | training valid — but **voided by the conditioning** (H5) | ✘ needs the H5 fix or a restated claim |
| state trajectory metrics (`corr`, `rel`, `om_*_rms`) — all three runners | **rig** mask (58,433 px) | ✘ 24,297 px too many |
| spectra / transfer accumulators (`s_Zk`, `s_Ek`, `s_TZ`, `s_TE`) | **rig** mask | ✘ |
| Smagorinsky injected Pi | **no mask at all** | ✘ |

**And a prerequisite conflict Sanaa must settle first.** CONVENTIONS §2 defines
the binding population as `m = 1{chi_obs ≤ 0.5 and chi_sponge ≤ 1e-2}` and
*calls* it "the member's training mask". That formula **is** the rig mask; the
real training mask is 24,297 px smaller. So CONVENTIONS §2 and Sanaa's
assessment requirement, read literally, mandate **two different populations**.
Every state and spectral metric in the campaign currently follows CONVENTIONS
§2. I have **not** switched them — changing the population of every metric in
the campaign on my own reading is precisely the kind of unilateral
reconciliation that produces a void diagnostic. **Ruling needed: which
population is "the" population — and CONVENTIONS §2's label should be
corrected either way.**

---

## 10. Consistency check (L003)

The three numbers this audit turns on were each confirmed against an
independent diagnostic:

- *Live-ness of the sub-grid leg*: `|Pi_jac|` grows 0.606 → 14.8 with the
  arm's own drift **and** `commut` (same fine-side path) holds truth at
  2.58e-14 **and** the sgsonly/nosource controls differ. Three independent
  routes, same conclusion.
- *Smagorinsky identity*: independent numpy recompute (corr 0.9917) **and**
  the C_s² scaling across three separate runs (2.2500 / 1.7777 against
  2.2500 / 1.7778). Analytic prediction and empirical recompute agree.
- *Pre/post-fix split*: file mtimes **and** the `nosource` zero-Pi signature
  **and** the post-fix-only meta keys agree on the same boundary.

One contradiction was found and resolved rather than reported: the ratio 225.5
for `NR_SGSBRINK_20P` first read as "pre-fix, p_n recorded", which contradicted
its launch timestamp and its post-fix meta keys. The reconciliation is H4 —
the ratio is not a discriminator when the Brinkman commutator dominates — and
it is why that gate needed its docstring corrected rather than its threshold
moved.

---

## 11. DISPOSITION OF THE 2026-08-07 RULINGS

### Ruling 1 — the x100 gate re-specified as a PROVENANCE test

`analysis/paper_plots/pp_rarm.py::_arm_pi_integrity` now asks *"does the
recorded model-side Pi equal the INJECTED quantity?"* instead of *"is it
big?"*. **Threshold unchanged at 100.** Two legs:

**(a) Provenance.** Passes if `recorder_version` is in
`RECORDERS_STORE_INJECTED` = {`nr_perfect_v4_injrec`, `nr_nn_v2_fieldrec`},
or if the run's own `meta['Pi_convention']['arm_is_injected_field']` is true.
**Fails closed** — every pre-fix run lacks both, so absence is evidence.
`RECORDER_FIX_WINDOW` records the 2026-08-06 22:44:05 -> 2026-08-07 00:17:09
EDT boundary as the documented classifier for runs that predate the field.

**(b) An empirical identity, chosen per ARM CLASS** — this is the part the
magnitude test got wrong:

| arm class | members | empirical check | magnitude test? |
|---|---|---|---|
| no-injection | `none`, `nosource` | `rms(arm Pi)` must be **exactly 0** | no |
| `sgs_brink` | `sgs_brink` | producer's own cross-boundary split identity `brink_split.max_rel_residual < 1e-9` | no |
| closure-comparable | `nn`, `nnonly`, `sgsonly`, `sgsonly_chain` | rms ratio vs `Pi_truth` < 100 | **yes** |
| source-convention | `exact`, `cert`, `commut`, `nosgs`, `hybrid`, `p_minus_sgs`, `p_swap_nn`, `sgs_brink` | provenance only | **no** |

The `sgs_brink` identity leg is L008-compliant: fine-side and coarse-side
patches are evaluated independently, so it is a real cross-boundary check and
not `f(x)==f(x)`.

**What the gate CANNOT do, stated in its own docstring so nobody assumes it
did.** A full recompute of an injected expression such as
`Pi_jac = Jbar - j32(qbar)` needs the fine twin, which no run directory
stores. That check belongs to an audit probe against a live rig, not to the
plotting loader. The gate verifies provenance plus the identities its inputs
can actually support.

**Machine check installed** (retro rule — L010 has now recurred):
`analysis/paper_plots/tests_arm_pi_gate.py`, 16 cases drawn from the real
runs and their independently-established classification. **16/16 pass.** The
decisive rows:

| case | gate | expected |
|---|---|---|
| `NR_SGSBRINK_20P` post-fix, ratio 225.6 | **PASS** | PASS |
| same run with a loose split identity (5.8e-2) | FAIL | FAIL |
| `NR_perfect_long` pre-fix recorder | FAIL (provenance) | FAIL |
| `NR_E_NOSOURCE` pre-fix, arm Pi 5556 | FAIL | FAIL |
| post-fix `nosource`, arm Pi exactly 0 | PASS | PASS |
| post-fix `sgsonly`, ratio 4450 | FAIL (magnitude applies) | FAIL |
| post-fix `sgsonly`, ratio 0.58 (real `Pi_jac`) | PASS | PASS |
| post-fix `hybrid`, ratio 1.58e4 | PASS (no magnitude test) | PASS |
| mseas `NR_ref_nn_houli`, ratio 16.9 | PASS | PASS |

`pp_apriori._require_arm_pi` now names the **right remedy per failure mode**:
a provenance failure asks for a re-run on the current rig; an identity
failure says plainly that the recording is fine and the *arm* is what failed
(L014 — the wrong remedy sends the reader to the wrong fix).

**Status: complete and passing in the working tree, deliberately NOT
committed.** `pp_rarm.py` and `pp_apriori.py` carry another agent's
concurrent uncommitted work (+320 and +133 lines); committing them would
entangle it with Sanaa's review of commit `a0722b1`. Needs sequencing with
that agent.

### Ruling 2 — deployed code committed to the branch, not pushed

Commit **`a0722b1`**, branch `exp/sgs-closure`, **not pushed, not merged**.
Four files, nothing else swept in: `ml_closure/nr_perfect_run.py` (738 ->
1160 lines), `ml_closure/closure_forcing.py`, this document, and the new gate
test. Provenance byte-hashes per host are enumerated in the commit message.
The executable injection path is byte-identical to the deployed ORCD file
(`788bcb47…`); the only deltas are the three metadata/L014 fixes, confirmed
by a unified diff showing exactly three hunks, all inside the meta dict.

**Still unreconciled and needing a decision:** `ml_closure/nr_nn_run.py` has
**three** vintages — repo 971 / mseas 1004 / ORCD 882 lines. The two hosts run
*different* files, so it cannot be fixed by copying one in; it needs a merge
decision, not a restore.

### Ruling 3 — input mask unchanged

Nothing in the deployed input path was touched. §9 carries the finding and
the three options. Restating the two halves plainly, because they have
different answers:

* **OUTPUT / assessment side: Sanaa's requirement is ALREADY SATISFIED** —
  D2 zeroes the prediction outside the training-valid mask, and the a-priori
  Pi metrics are computed on that mask as primary. (With the H5 caveat: the
  *injected* field is no longer masked after conditioning.)
* **INPUT side: a genuine conflict with her own earlier ruling, not an
  oversight.** Training feeds raw unmasked full-frame inputs by design;
  v4-NR sets `upstream_reconstruct_inputs: false` on her item-1 ruling
  (*"I don't want re-imposed v=0/omega=0 anywhere"*). Enforcing the input
  half would blank 47.9% of the frame at inference that the network never
  saw blanked — breaking training/deployment parity rather than restoring
  it.

### Ruling 4 — population

Decided: **model assessment uses the TRAINING mask** (`RunData.valid`,
34,136 px on FPC-const); **arm-state-vs-truth-state comparisons may use the
rig mask but must NAME it**. Current state against that ruling is tabulated
in §9 — the a-priori Pi metrics already comply; the state and spectral
accumulators use the rig mask and do name it in `meta['population']`, so they
comply with the second clause.

**CONVENTIONS §2 is NOT amended by me.** Its formula is the rig mask while
its label says "training mask"; the amendment (naming both, with pixel
counts) belongs to the convention-sweep agent. The numbers it needs:
rig **58,433** px, training **34,136** px, difference **24,297** px, and
training ⊂ rig strictly (0 px in training \ rig).

---

## 12. DELIVERABLE LABEL vs ARM IDENTITY — a deliberate, ruled divergence

Sanaa has ruled (2026-08-07) that the `sgs_brink` arm is labelled
**`LES-CNN`** in `Final_rollout_constant_results/`. She has been told plainly,
and accepts, that **this arm contains no network**. She wants the token so it
sits beside her other LES-CNN models in her own comparison.

**In her deliverable, her token is correct. In this audit document and in any
provenance record, the arm's true identity stays explicit.** The two are
allowed to differ; they are not allowed to drift apart silently, which is what
this section exists to prevent.

| in the deliverable | actual arm | what is injected | evidence |
|---|---|---|---|
| **`LES-CNN`** | `NR_SGS=sgs_brink` | `Pi_jac + commut_brink`, i.e. the exact sub-grid Jacobian term **plus** the exact Brinkman commutator, both recomputed every step from the **live fine twin** | `meta.sgs_mode = "sgs_brink"`; **no `ckpt` key**; `NR_SGS_CKPT = ""`; `brink_split` block present |
| — | — | **no neural network is loaded or evaluated** | `sgs_forcing` is constructed only for `NR_SGS in (nn, hybrid, p_swap_nn, nnonly, sgsonly_chain)` — `sgs_brink` is not in that set (`nr_perfect_run.py:153-154`) |

Three consequences that must travel with the label wherever it is used:

1. **It is an oracle arm, not a model.** Both legs come from a live fine twin
   that a deployed closure would not have. It is an upper bound, never a peer
   of `04_nn_houli` or `01_smagorinsky`.
2. **99.7% of what it injects is the Brinkman commutator, 0.3% is the
   sub-grid closure** (`|commut_brink|` 196.72 vs `|Pi_jac|` 0.606, FPC-const
   t = 45.09). Its `corr` 0.9999956 measures the boundary-force term.
3. **Its `eps` is against its own twin, not the archived DNS** (section 1):
   at 20 T_shed the twin has `corr` −0.05 with the DNS.

A reader who meets `LES-CNN` in the deliverable and `sgs_brink` here must be
able to identify them as one run. The mapping above is that identification.
The coordinator records the same in `docs/FINAL_ROLLOUT_PROVENANCE.md`.

## 13. STROUHAL — withdrawn from plots, with Sanaa's stated cause

Sanaa has forbidden any Strouhal number appearing on a plot (2026-08-07).

Her stated physical reason, recorded here as **her attribution** rather than
an agent's inference: the campaign is **2D** and uses **Brinkman
penalization**, and she reports that **Brinkman introduces additional error
above Re ~ 1000**. FPC-const runs well above that.

This supersedes two items that this campaign had been carrying as open
anomalies with no attributed cause:

* **The measured St = 0.1547** against the nominal 0.21 used to define
  `T_shed = D/(0.21 U) = 2.9724`. A "T_shed" on our axes is ~36% shorter than
  a real shedding period. The nominal unit is retained for continuity and is
  stated on every figure; it is not silently redefined.
* **The absent recirculation bubble.**

Both are now attributable to the 2D + penalization regime rather than left
open. Two things follow and neither is optional: `T_shed` remains a **nominal
label**, and no figure carries a Strouhal number. Where a shedding timescale
must be named in text, it is named as the nominal constant with its formula,
never as a measured St.
