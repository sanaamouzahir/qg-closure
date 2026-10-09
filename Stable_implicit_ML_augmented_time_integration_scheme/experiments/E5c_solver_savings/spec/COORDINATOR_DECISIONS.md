# E5c coordinator decisions (2026-10-02) — override E5c_SPEC.md where they conflict; cite each in the report

C1. Norms and population. e_est, the residual ‖r − Aδ_k‖ and the floor all use the SAME norm: the 2-norm over all cells with all five conservative fields stacked (E5's true-residual convention). Also record energy-row-only and per-field RMS versions of e_est and of the solve-induced error, for interpretation.

C2. e_est with R = 0 is NOT guaranteed to bound the step error: the omitted remainder R enters r as Δt⁵[−(19/720) + …]R, so the ML-free step's local error has an O(Δt⁵·R) part. Wherever E5's S5 computes R exactly (E3 heater and blast, 64³), also record e_R := ‖Δt⁵[−(19/720)I + (1/288)ΔtL − (1/96)Δt²L²] R‖ and the ratio e_R/e_est, so the "conservative scale" claim is measured, not assumed. No verdict.

C3. Change A check. For a fixed preconditioner applied exactly (direct line solves), Z y = M⁻¹(V y) is an identity by linearity: require agreement to round-off (not merely the inner tolerance). With inexact inner solves, record the difference against the inner tolerance. Change A is evaluated within E5c only; E5's own cost split (with its final M⁻¹) stays as E5 specified.

C4. Dependencies and order: E5c needs E5b's best two configurations per case, so it runs after E5b's 20× stage: E5b 20× → E5c 20× → E5b 10× → E5c 10× → E5 C2–C5 (per E5b B7) → 5×/1×. The marched check (2.4) reuses E5b §5's marching machinery and finiteness guard (E5b B9).

C5. Floor: 10 × the S1 round-off floor of r for that state, computed as 10 × ε_mach × Σ_terms ‖term‖ over the Horner terms of r (measured in the same job) — state-specific, not the generic 1e-16‖u_n‖.

C6. Infrastructure and rules as in E5 D7 (L40S, self-resubmitting chains, WSL socket only, sha-checked LF deploys, POOL, never delete, agents do not commit, INCIDENT_LOG, lessons.yaml, stop on permission refusal).
