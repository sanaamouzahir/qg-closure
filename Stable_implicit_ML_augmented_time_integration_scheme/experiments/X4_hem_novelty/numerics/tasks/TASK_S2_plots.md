# Task S2 (Sonnet helper, mechanical only: plotting) — X4 numerics lane, 2026-10-15

Repo root: C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme
NUM = experiments/X4_hem_novelty/numerics.  Read ONLY the JSON files named below (in NUM/out/). Write ONLY into NUM/figs/
(a plotting script NUM/figs/plot_x4n.py plus the PNGs plus NUM/figs/CAPTIONS.md). No numerical method of your own: plot the
numbers as stored. No ORCD, no launches, no deletions, no git. Run with `python -I -B`. Check free RAM first
(powershell -c "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"); keep < 500 MB.
Style rules (binding): PNG only; no text annotations or arrows on the canvas beyond axis labels, ticks and a legend; all
explanation goes into CAPTIONS.md. If you ever use imshow, interpolation='gaussian'. Axis labels in plain words.

Figures:
1. fig1_rho_real_zL.png — from out/x4_d_real_rows.json (list of {zL, rho, y, absPE}): x-axis |z_L| (log, skip zL = 0),
   y-axis (log): rho (label "largest root modulus over the imaginary z_N axis") and absPE (label "|P/E(z_L)|").
2. fig2_estimator_ratio.png — from out/x4_c_estimator.json key "c_table" (list of {x, W_om_exact, W_om_rat, ratio}):
   x-axis -x (log, skip x = 0), y-axis ratio (linear). Second panel: -W_om_exact and -W_om_rat... no: plot |W_om_exact|
   and |W_om_rat| vs -x on log-log, plus the line 4/|x|^3 (label "4/|x|^3").
3. fig3_gamma_sweep.png — from out/x4_e_gamma.json key "sweep" (list of dicts): x-axis "g"; panel A (log y): "sup_err",
   with a horizontal line at the json's "pfloor_sup" (legend "locked denominator"); panel B: "max_|PE(iy)|_y>0";
   panel C (log y): "max_|PE|_neg_axis" is always 1, so plot abs("min_PE_neg_axis") instead (label "size of the negative
   lobe of P/E on the negative axis").
4. fig4_sum_stability.png — from out/x4_ijk.json key "i_complex" (list with angle, r, max_rho_closed): one line per
   angle, x-axis r (log), y-axis max_rho_closed; horizontal line at 1.
Then write CAPTIONS.md: one caption per figure saying exactly which json key each curve is.
When done write NUM/tasks/S2_DONE and report in <= 8 lines.
