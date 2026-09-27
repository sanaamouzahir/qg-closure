# E3 pre-registration: why is the RK3 ladder order about 2?

Written 2026-09-26, before any S, P1 or T1 ladder result existed (queue: S, S@12, P1, P1@6, T1, T1@6; chain job 24068029).
Coordinator request (after INTERIM 3). The deploy sha256 stamp of this file in the job logs is its timestamp.

## Observation to explain
Q1 restart ladder from u_ref(t = 0.1) (rungs 2 dt0, dt0, dt0/2, dt0/4 against dt0/8): global error ~ h^p with
p_fit = 1.8..2.1 in the core, ambient and shell (1.0 at t = 1.2 in the shell). The one-step error matches h^4 PE in
every cell where it is above round-off.

## Hypotheses
(a) Stiff order reduction. The slaved conduction modes with h lambda_diff = O(0.1-1) reduce explicit RK3 to about
    order 2 (stage order + 1).
(b) Non-C^1 switches in f: WENO-Z tau = |beta0 - beta2|, HLLC/Einfeldt min/max, the shock.

## Measured quantity
p on consecutive rung pairs and p_fit over all rungs (e3_combine: p_succ, p_up, p_fit_all_rungs), per smooth
population and field (rho, mom, E). h lambda_diff,max per population and rung (post: lambda_diff_max = max over the
population of 12 kappa(T)/(rho c_v)/dx^2; combine: h_lambda_diff_max).

## Predictions (fixed now)
| case | conduction stiffness | shock / switches | (a) predicts | (b) predicts |
|---|---|---|---|---|
| S (kappa = 0) | none (lambda_diff = 0) | shock yes, WENO switches yes | p in [2.7, 3.3] in core/ambient | p in [1.7, 2.3] |
| P1 hot spots (kappa 4.5e-7 T^3) | h lambda_diff ~ 0.2 at dt0 (plan heat limit; acoustic binds) | no shock, WENO switches in smooth flow | p rising to >= 2.7 on the finest pair, where h lambda_diff < 0.1 | p in [1.7, 2.3] (or ~3 if the WENO weight switches alone are too weak to matter) |
| T1 (HIT, Prandtl conduction) | h lambda_diff << 0.1 | no shock, WENO switches in turbulence | p in [2.7, 3.3] | "WENO switches alone suffice": p in [1.7, 2.3]; otherwise ~3 |
Trend test within any case: under (a), p on the finest pair (dt0/2 -> dt0/4) must be higher than on the coarsest pair
wherever h lambda_diff,max(dt0/4) < 0.1. Under (b), p shows no trend with h lambda_diff.

## Evidence already in hand (reported before S/P1/T1, so it cannot be tuned to them)
Q1 restart, core, E, t = 0.6: pair orders 2.3 (2dt0 -> dt0), 2.1 (dt0 -> dt0/2), 1.9 (dt0/2 -> dt0/4). The JAX-Fluids
heat formula gives h lambda_diff ~ 0.83, 0.41, 0.21, 0.10 on those rungs (exact per-population values come from
the post rerun). So p falls as h lambda -> 0.1, the opposite of the (a) trend. This preliminary evidence favours (b).

## Decision rule
Only (a) confirmed: h_acc uses the h^3 (RK-PE / norm) bases above an h lambda threshold.
Only (b) confirmed: the measured law (RK3_fit, p ~ 2) is the RK3 basis. The exact-LMM rows stay valid for
multistep schemes (the switch error is a property of f, not of the time scheme, but it caps every scheme's
observed order; state it).
Mixed outcome: report per population and case, no single basis.
