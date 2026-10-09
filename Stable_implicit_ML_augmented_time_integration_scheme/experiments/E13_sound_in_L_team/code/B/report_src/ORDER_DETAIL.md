(population: every step of the three marches; error = ‖u − u_RK3(t)‖/‖u_RK3(t) − u_bg‖ at that step)
   - Wave, full residual, floored norm, M = 4: steps 1–2 are shared (1e-6 stop at 4.9e-7; pass-cap acceptance at
     1.1e-6). At step 3, pass 2 stalls with floor ‖G‖/‖G0‖ = 9.0e-3 and the ruled rule fails. Old S0 accepts it and
     goes on: 6 more floor acceptances (up to 2.8e-2) and 4 pass-cap acceptances (up to 3.0e-5) in 15 steps. Its
     error grows smoothly, from 4.5e-5 at step 3 to 1.7e-4 at step 15, with no jump at any accepted stall. The stall
     is the full residual's FD round-off floor, not a bad iterate: a false alarm.
   - Spot, full residual, floored norm, M = 4: steps 1–2 shared (floor acceptance at 8.3e-6, pass-cap acceptance at
     3.6e-6). Step 3 stalls at 2.1e-2: the ruled rule fails. Old S0 accepts it (error 8.5e-5, still fine), then at
     step 4 accepts a "floor" of 1.9‖G0‖ (its first pass is worse than G0): the error jumps to 1.4e-3, then 1.3e-2 …
     8.5e-2, and step 11 is non-finite. The harm came one step after the step the ruled rule rejected, through old
     S0's G0-in-the-floor defect.
   - Spot, full residual, floored norm, M = 8: step 1 stalls at pass 5 with floor 5.0e-2: the ruled rule fails. Old S0
     accepts it (error 9.6e-4 after one step, against 1.5e-3 at T for the frozen form), then accepts 1.9, 1.1, 2.8,
     1.5, 1.9, 2.1‖G0‖ at pass 1–2 of every step: the error doubles every step, to 0.37 at T. A silent wrong answer.
