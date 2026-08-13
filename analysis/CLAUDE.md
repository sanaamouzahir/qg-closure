# analysis/ — sub-agent brief
Validation & figures: convergence (step1–3), truncation operators R3–R6, stability,
rollout comparisons. Root CLAUDE.md rules apply, especially:
- Convergence sweeps restart from a shared developed-flow snapshot, never t=0.
- Plots: FIELD plots cmap='bwr', ERROR/difference plots cmap='seismic' (Sanaa 2026-08-13;
  root rule 10). Always 257 levels so 0 is exact white. Use pp_style.CMAP_FIELD /
  pp_style.CMAP_ERROR rather than naming a colormap by hand.
  Aspect-preserving centered fit, no \tfrac in mathtext.
- replot_rollout_multistep.py exists so figures iterate WITHOUT re-running rollouts —
  prefer it over recompute.
