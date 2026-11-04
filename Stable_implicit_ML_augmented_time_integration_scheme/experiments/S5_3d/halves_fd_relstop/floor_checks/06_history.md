# 06 — History: earlier 3-D order-of-accuracy results, floors, and references

Laptop files only. Read-only. All errors are relative l2 at T against RK3 at h_RK3/4 unless stated.
"M" below is quoted only where a source file uses it; Δt is given in absolute units next to it.

## Verdict
- The three-step order-5 scheme was NEVER shown at order 5 in 3-D. Best observed: about 2–3.6 on KH/TGV 64³.
- The only order ≈ 4 in 3-D came from a different, older scheme (E31 locked scheme, design order 4) on Taylor–Green P3 64³.
- The 1e-7-level floor was already seen and attributed (job 27728303) to the stop tolerances: piece stop 1e-7·(1+|u|) and the start ramp's 1e-7 tolerance. Not to the reference.
- The reference used now (job 27818706) is byte-identical to the one of job 27728303, and its first 400/600 h_RK3 are the same stored E31 files used by every earlier 3-D job.

## Chronological list

1. **E31 lock scheme, 15–16 Oct** (older two-step scheme, design order 4, SBDF2 predictor; NOT the current three-step scheme).
   `experiments/E31_lock_scheme/report/DETAILED_RESULTS_20261016.md:41`, `report/LOCKED_SCHEME_20261014.md:96`.
   - Taylor–Green P3 64³ (h_RK3 2.731e-4, window 400, reference e_ref 4.4e-12), converged solves: oracle 2.184e-10 at Δt 5·h → 3.431e-9 at 10·h, order 3.97. Ramp start 3.33.
   - Taylor–Green 128³ late window (e_ref 6.52e-14): oracle orders 2.50 / 2.68 (2→5→10·h).
   - Kelvin–Helmholtz 64³: order 1.6 "a property of the case".
   - References: RK3 at h/4, stored at `/orcd/pool/005/sanaamz/E31/DS/ref/<case>/h4_%06d.npy` (`report/stage0_refs_S.md:8`). TGV 64³ own error 2.80e-12 at window 200 and 600 (`stage0_refs_S.md:25-26`).

2. **22 Oct, job 26560873** (first 3-D run of the order-5 scheme): orders 0.8–2.3 vs RK3 references. Sanaa ruled this expected (non-smooth semi-discrete problem; RK3 also below design). Source: memory note `weno-low-order-expected.md` only; no local results file found.

3. **25 Oct, cost_at_matched_accuracy, three-step scheme (production)**, window 200·h_RK3, TGVL_64 t0 1.2 (h_RK3 4.080e-4), KHr_64 (h_RK3 3.835e-4).
   `S5_3d/cost_at_matched_accuracy/run_20261025/md/tables/RESULTS.md` §1, §4 (identical in `full_campaign_four_test_cases/run_20261025`).
   - TGV: 2.5·h 4.42e-10, 5·h 2.14e-9, 10·h 5.46e-9, 20·h 4.68e-8 → orders 2.27, 1.35, 3.10.
   - KH: 2.5·h 6.99e-9, 5·h 2.89e-8, 10·h 1.07e-7, 20·h 5.09e-7 → orders 2.05, 1.89, 2.25.
   - RK3 on the same cases: 3.12/3.04/2.99 (KH), 3.17/3.05/2.99 (TGV) = clean third order.
   - Stops: newton_tol 1e-9, picard_rate 0.9; TGV 10·h steps all stopped on 'tight_abs' = |D| ≤ 1e-9·(1+|u|) (`json/best_ml_augmented_three_step_scheme/cells/TGVL_64_M10.json`, stops list).

4. **1 Nov, full-T group-meeting job 27564772** (commit 42aed9cf), window 400·h_RK3, same t0, picard_rate 0.98, solve_tol 1e-12, fallback h/16,h/16,h/8,h/4,h/2.
   `S5_3d/fullT_group_meeting_plots_3d/run_fullT3d/RESULTS_NOTE_fullT3d_20261101.md` §2; stop kinds from `json/cells/plain_picard/*.json`.
   - TGV plain Picard, full steps accepted: 2.5·h (Δt 1.020e-3) 1.43e-10 [stops: floor 156, theta 1]; 5·h 6.81e-10 [floor 68, theta 9]; 10·h 2.75e-9 [floor 37]; 20·h 2.23e-8 [floor 16, theta 1]. Orders 2.25, 2.01, 3.02.
   - TGV all-fallback band: 25·h 6.0e-8, 30.8·h 1.07e-7, 40·h 2.55e-7, 50·h 2.83e-7.
   - KH plain: 2.5·h 1.08e-9 [theta 157]; 5·h 4.23e-9; 10·h 2.07e-8 [theta 37]; 14.8·h 8.53e-8. Orders 1.97, 2.29, 3.6. All-fallback band 20–40·h: 2.5e-7, 4.6e-7, 5.5e-7, 3.8e-7 (non-monotone).
   - Reference: stored E31 h/4 files reproduced bit-exactly from u0 (own_h4_vs_stored 0.0); own error h/4 vs h/8 at T: TGV 1.82e-12, KH 2.31e-11 (`json/reference/*_h4_vs_h8.json`).
   - Floor not named in this note; the fallback-band non-monotonicity was not analysed.

5. **2 Nov, ARK3 comparator job 27632634** (part A full T, part C halves). `S5_3d/ark3_comparator/run_ark3cmp/RESULTS_NOTE_partA_20261102.md:44-45`, `RESULTS_NOTE_partC_20261102.md:57-60`.
   - ARK3 orders: KH 2.3–3.1 (≤ 25·h), TGV 2.7–2.9 (≤ 30.8·h). Same reference as job 27564772 (line 25).
   - Part C: "step-end errors sit at the piece stop tolerance, not at the truncation error"; identical Δt/2+Δt/2 pieces still differ ×1.72 (median) between arms. Piece root-vs-reference error not recorded (line 76).

6. **3 Nov, halves full T vs ARK3, job 27728303** (commit d65444c6), window 2000·h_RK3. `S5_3d/halves_fullT_vs_ark3/run_hfa/RESULTS_NOTE_hfa_20261103.md` §2.
   - Errors flat: KH 7.3e-8 – 3.3e-7, TGV 5.7e-8 – 8.7e-7 over 20–100·h. "Observed order" random in sign, −5.5 to +7.4.
   - Attributed to TOLERANCE: piece stop min(1, rate)·|D| ≤ 1e-7·(1+|u|) (|u| ≈ 0.64 → 1.64e-7 absolute); error at T = 0.2–3.3 × one piece's tolerance; error grows with piece COUNT, not piece size (KH 10·h pieces 1.6–3.3e-7 vs 15·h pieces 0.9–1.2e-7, opposite to truncation).
   - Start ramp at the same 1e-7 tolerance: error already 0.7–5e-7 at the first grid point after the start, no systematic growth afterwards.
   - Reference own error 3.2e-11 (KH), 5.0e-12 (TGV); 2200× / 11000× below the smallest arm error. TGV key absent from refs.json; taken from base_dir E31/DS/ref/TGV64 directly.

7. **3 Nov, current job 27818706** (commit 3160b723, piece_stop 'relative', FD Jacobian): TGV arm 4 still 2.1e-8 – 1.1e-7 (FLOOR_BRIEF.md:7).
   - `rhem3.py` at 3160b723, lines 206-213: the new relative piece stop has floor PIECE_FLOOR = 1e-9·(1+|u|) (line 241), but "The start ramp always keeps 'abs'" = 1e-7·(1+|u|) (START_TOL_1D, line 276). So the start-ramp 1e-7 named in item 6 was NOT changed by this job.

## Is the current reference the same?
Yes. sha256 of the stored reference records, hfr vs hfa: KHr_64.json d157c060… = d157c060…; TGVL_64.json 151804f5… = 151804f5… (identical bytes; both written by job 27728303, utc 2026-11-03T02:38/02:48).
- Base: the E31 stored h/4 files (KHr_64 c_base 400, TGV64 c_base 600), the same files as jobs 27564772 and 27632634; extension to 2000·h_RK3 by job 27728303 (RK3 h/4, h/8 check from u0).
- Own error h/4 vs h/8 at T = 2000: KH 3.24e-11, TGV 4.95e-12. 400–20000× below the current floor.
- Same t0 (TGV 1.2000, KH 1.6004) and h_RK3 (4.0802e-4, 3.8346e-4) in every job above from 25 Oct on.

## Consistency note
- Item 4 TGV 25·h (6.0e-8) and item 6/7 TGV 25·h (1.6e-7 / 4.4e-8) differ by window (400 vs 2000) and fallback schedule; no contradiction.
- Caveat on item 6's start-ramp attribution: job 27564772 used the same 1e-7 start-ramp tolerance yet reached 1.43e-10 (TGV 2.5·h) and 1.08e-9 (KH 2.5·h) at T. So a 1e-7 start tolerance does not by itself force a 1e-7 error. The stop bound is min(1, rate)·|du|, and at small Δt the rate is small. The ramp's actual error at large Δt has to be measured (see 02_start.md), not inferred from the tolerance.
- Every full-step-accepted 3-D rung that showed a slope (items 3, 4) stopped on the 1e-9·(1+|u|) floor or the θ·e_prev test, never on the 1e-7 piece/start tolerance. The 1e-7 regime appears only where fallbacks or a 2000-window start ramp dominate.
