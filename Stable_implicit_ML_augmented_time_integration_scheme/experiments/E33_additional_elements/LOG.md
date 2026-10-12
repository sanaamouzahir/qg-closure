# E33 — Additional elements: LOG

## 2026-10-12 18:55 EDT
Spec filed (`spec/E33_spec.md`, version 1.1). E33 supersedes every text named E32; the retired E32 folder keeps a pointer with the arm map. Not started: E33 begins strictly after E31 Stage 3 is confirmed by Sanaa.

## 2026-10-12 (evening) — code preparation (laptop only; nothing run on a GPU, nothing submitted)
Read against E33 spec v1.1 and E31 spec v2.2. The building blocks listed in ORDERS "Spec update 2026-10-12" are reused: stall2g install, the K chord-rebuild class logic, the hot-bump u0 = u_n path, H_RAMP, the o1_frozen limiter capture and the o2_stall HLLC codes.

Prepared in `code/`:
- `e33_arms.py`: the switch registry and T8 combiner; T2a and T2b–T2d rules, with pass 2 rerun in a shadow on a 10 % sample; the T3a rebuild class (E12 StepRB verbatim, plus the item-5 chord point); T3b items; the T4a restart and T4b u0 = u_n predictor; T7 h_ramp 32; the T1 instrument class with a 40-vector Arnoldi–Ritz run.
- `e33_ledger.py`: per-pass rows, the mechanism classifier, band records, mask constancy, the identity check and the T1 tables.
- `e33_run.py`: the driver. It imports `e31_run.py` unchanged and drift-checks the runner names it patches.
- `test_e33.py`: 27 laptop tests, all pass.
- `README.md`: arm → switch → test.

Every switch is off by default. Switch off = base, shown two ways: by construction (the same objects) and by identical decisions and logs on the real E31 rule chain. No runner hook is needed.

Open for the reviewer (README "Interpretations"):
- no guard on the T2c/T2d clauses (the literal spec; the guard status is recorded);
- "first scheme step" for the Ritz run = the first step at dt after the ramp;
- the ledger thresholds;
- E33 §1 reconstruction vs E31 v2.2 (the plan follows E31 v2.2);
- T4a's "slab 100×" is not on the ladder.
