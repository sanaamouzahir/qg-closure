# E13: sound in L — team study (2026-10-07)

Status: IN PROGRESS. This file is the coordinator's consolidated report. Each part's full per-test record is in
`report/parts/PART_<X>.md`; this file summarises them and carries the final sections.

## Rulings received during the study
- 2026-10-07, user: stop rule = floor over passes only (never ‖G0‖); accept on the floor only if floor ≤ 1e-3‖G0‖,
  otherwise the step fails and the march ends; 1e-6 clause and caps unchanged. Shared code `code/tools/stop_rule.py`.

## Team
| part | question | file |
|---|---|---|
| A | frozen-weight residual order and remedies | report/parts/PART_A.md |
| B | stop rule (decided by ruling) + baseline under the ruled rule; U7, U8 | report/parts/PART_B.md |
| C | moving gas: relaxed-weight limits, weights for |z_N| ≤ 3, advection preconditioners, hybrids; U5 | report/parts/PART_C.md |
| D | at-rest blocker in 3D (pilot with frozen-at-u_n residual); U10 | report/parts/PART_D.md |
| E | cost vs heat-only step, largest stable Δt; U3 | report/parts/PART_E.md |
| L | literature | docs/papers/E13_shortlist.md, report/parts/PART_L.md |
| COORD | U1, U2, U4, U6, U8, U9, U11 | report/parts/PART_COORD.md |

(sections filled as parts report)
