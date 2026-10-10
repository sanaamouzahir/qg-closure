# E27 lane O2 — gate-configuration one-change cells (o2_cg.py)

Gate cell = o1_gate.run_new_gate (pe_run weights, production Horner form, E25 guard with band, deterministic XLA ops; hot bump from u_n). ONE change per row: tau_in (GCRO inner tolerance), stall2 (floor registered after two consecutive no-progress passes) or tau_cg (heat-CG tolerance in the 6c factors). Baselines = the gate's own NEW entries. f raw = counted f calls of the scheme steps; wall = measured step seconds.

| cell | one change | status | steps | passes | f raw | wall s | heat-CG its | deferred stalls | error at last checkpoint |
|---|---|---|---|---|---|---|---|---|---|
| TGVL_128 x20 | tau_cg 1e-05 | ok | 19/19 | 57 | 600 | 73 | 29303 | - | 1.638e-09 |
| H1_128 x1000 | stall2 | ok | 8/8 | 35 | 231 | 55 | 46265 | 5 | 1.433e-04 |
| H1_128 x450 | stall2 | ok | 19/19 | 51 | 227 | 39 | 25204 | 0 | 7.052e-05 |
| Q1a_128 x400 | stall2 | ok | 5/5 | 23 | 229 | 50 | 30698 | 4 | 4.140e-04 |
| TGVL_128 x120 | stall2 | ok | 2/2 | 4 | 488 | 74 | 29634 | 0 | 6.915e-07 |
| TGVL_128 x150 | stall2 | failed_step | 1/1 | 4 | 810 | 117 | 47711 | 2 | 1.185e-06 |
| TGVL_128 x20 | stall2 | ok | 19/19 | 57 | 602 | 67 | 16727 | 0 | 1.777e-09 |
| H1_128 x1000 | tau_in 3e-03 | failed_step | 1/8 | 2 | 24 | 6 | 5292 | - | 4.983e-05 |
| H1_128 x1000 | tau_in 3e-04 | failed_step | 1/8 | 2 | 26 | 7 | 6028 | - | 4.981e-05 |
| H1_128 x450 | tau_in 3e-03 | ok | 19/19 | 51 | 271 | 51 | 35726 | - | 7.052e-05 |
| H1_128 x450 | tau_in 3e-04 | ok | 19/19 | 48 | 348 | 73 | 54525 | - | 7.051e-05 |
