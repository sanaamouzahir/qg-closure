# REVISE item 23 (lead, 2026-10-15) — small; the math is accepted

Verified independently: pe_x3r sup 2.47964e-4, peak |R(iy)| 1.000000, Taylor 1.1e-16, poles as stated, W(0) exact;
pe_x3r0 sup 3.39361e-5, peak 9.345; E27 copy byte-identical. Remez/KKT work accepted; my 1.134e-4 was a stall — correct.

Fix:
1. **Identity id is not fresh.** `SMOKE|TGVm_64|x10|n23` is the h1order queue's id (skip-if-done would skip it and the
   identity would not be re-measured). X3 id registry (lead): n31 item 1, n32 item 4, **n33 item 23**, n34 item 2a,
   n35 item 5. Use `SMOKE|TGVm_64|x10|n33`.
2. **ONE cells: state the comparator.** Recorded `ONE|H1_128|x10|ts100` / `x90|ts100` ran on the pre-E36 (FD-product)
   base; no `ONE|...+e36` entries exist. Either (a) confirm in the runner that `+e36` is legal on ONE ids and write
   `ts100+e36+x3r` with the matching `ts100+e36` base cell added to the queue, or (b) keep `ts100+x3r` and say in the
   queue header that the one-change comparator is the recorded FD-base `ONE|...|ts100`. Prefer (a) if legal.
3. Queue header: add the L017 deploy note (the X3 item23 dir + the E27 set copy must be deployed git-anchored with sha
   stamps; `x3r_switch` asserts the set sha) and the launch form like item 4's.
4. DONE wording: D1 ("the fifth Taylor condition is free under A-stability") rests on an unpolished SLSQP grid search;
   label it "no improvement found", not a result. (You mostly do; make the Verdict bullet say so too.)
Then re-post DONE_item23.md (append a "Revision 1" section).
