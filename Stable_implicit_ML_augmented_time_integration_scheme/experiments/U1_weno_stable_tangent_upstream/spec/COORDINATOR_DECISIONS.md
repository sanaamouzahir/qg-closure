# U1 coordinator decisions (override the spec where they conflict; cite in the report)

K1. NOTHING PUBLIC. No issue, PR, comment, fork, branch push, star or reaction on GitHub. Read-only access only: git clone/fetch of the public repo, and read-only gh/web API queries for issues, PRs and discussions. Never run gh issue create, gh pr create, gh api with POST/PATCH, git push, or anything else that writes. The local branch lives only in a local clone under experiments/U1_weno_stable_tangent_upstream/code/jaxfluids_upstream (gitignored, not committed).

K2. Must not delay E6. CPU work (sections 1, 2.1, 2.2-1D, 3, 4 C1–C8 on 1D and the standalone checks, 5, 6) runs on the laptop CPU or as CPU Slurm jobs (never JAX on the ORCD login node). GPU work (2.2-3D, 2.3, C1–C2 and C6 on 3D, C9, C10 if it needs a GPU, C11) runs only on ORCD's preemptable GPU partition, or on L40S slots when E6 is not using both. The E6 supervisor's chains have priority; never cancel or requeue E6 jobs. C9 timings must be on an L40S, recorded with the node name.

K3. Algebra already checked by the coordinator: with WENO5 candidates p0 = (2u0 − 7u1 + 11u2)/6, p1 = (−u1 + 5u2 + 2u3)/6, p2 = (2u2 + 5u3 − u4)/6, the spec's p0 − p1 = (u0 − 3u1 + 3u2 − u3)/3 and p2 − p1 = (u1 − 3u2 + 3u3 − u4)/6 are exact. Verify them in code (sympy) against the CURRENT upstream class's candidate definitions, which may index or orient the stencil differently (left vs right face; mirrored stencils). Use their convention.

K4. C11 "bitwise identical" is a measurement, not an assumption: if the custom_jvp wrapper changes XLA fusion so that outputs differ in the last bits, report the max difference and its location. Do not hide it.

K5. Environment: a separate venv for upstream JAX-Fluids (do not touch the E2/E5/E6 venvs); record JAX/jaxlib versions. If upstream needs a newer JAX than our pinned stack, use theirs and record both.

K6. Rules as in E5 D7 where they apply (ORCD via the WSL socket only, probe once, never retry logins; sha-checked deploys; no deletes; agents do not commit; INCIDENT_LOG; lessons.yaml; stop on any permission refusal).
