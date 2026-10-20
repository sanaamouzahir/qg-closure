#!/bin/bash
# Comparator lane: the exact launch lines (Sanaa spec 19 Oct night + R13). PREPARED, NOT RUN: this file only prints them.
# Run from the deployed repo root on ORCD (…/HighOrderIntegration_18oct_v2/HighOrderIntegration), after v5 is live there.
# Nothing is submitted until Sanaa says exactly what to launch. Pair counts are for the commit this file ships with.
cat <<'LINES'
mkdir -p logs
# ---- 0. the three pilots (exclusive node, one thread; reference build timed, then one pair) ----
REFGROUPS=T3sweep,T3,T7,T1,T2,T4,T5,T6,T0campaign REFINDEX=18 GROUP=T3sweep SCHEMES="SANAA5-num" PAIR=28 sbatch scripts/orcd_pilot.sbatch   # F5 M=2048 (dense-Jacobian Radau)
REFGROUPS=T3sweep,T3,T7,T1,T2,T4,T5,T6,T0campaign REFINDEX=20 GROUP=T3 SCHEMES="SANAA5-num" PAIR=1 sbatch scripts/orcd_pilot.sbatch         # F3 sindecay M=4096
REFGROUPS=T3sweep,T3,T7,T1,T2,T4,T5,T6,T0campaign REFINDEX=3 GROUP=T3sweep SCHEMES="ETDRK4" PAIR=5 sbatch scripts/orcd_pilot.sbatch              # ETDRK4 F1 M=4096 (w_phi)

# ---- 1. the reference cache, M >= 512 (27 settings; the 3 pilot indices are skipped as 'present' if built) ----
REFGROUPS=T3sweep,T3,T7,T1,T2,T4,T5,T6,T0campaign sbatch --array=0-26 scripts/orcd_refcache.sbatch

# ---- 2. comparator arrays (startable now: no v2 nets needed). One pair per task, <= 400 per submission, %50. ----
COMP="ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num"        # comparators + rHEM3 + the no-ML arm (R13, R17)
GROUP=T0campaign SCHEMES="$COMP" sbatch --array=0-89%50  scripts/orcd_benchmark.sbatch                     # 90 pairs
GROUP=T0campaign SCHEMES="SANAA-ML" sbatch --array=0-8%50 scripts/orcd_benchmark.sbatch   # 9: SANAA-ML on the T0 tables (R13); SANAA5-ML-clean dropped (R16). OPEN: the 18 Oct-net SANAA5-ML reproduction key after arms.patch
GROUP=T1 SCHEMES="$COMP" sbatch --array=0-259%50 scripts/orcd_benchmark.sbatch                             # 260
GROUP=T2 SCHEMES="$COMP" sbatch --array=0-59%50  scripts/orcd_benchmark.sbatch                             # 60
GROUP=T4 SCHEMES="$COMP" sbatch --array=0-49%50  scripts/orcd_benchmark.sbatch                             # 50
GROUP=T5 SCHEMES="$COMP" sbatch --array=0-359%50 scripts/orcd_benchmark.sbatch                             # 360
GROUP=T6 SCHEMES="$COMP" sbatch --array=0-59%50  scripts/orcd_benchmark.sbatch                             # 60
GROUP=T7 SCHEMES="ARK3 ARK3-NI ROS3P rHEM3 SANAA5-num" sbatch --array=0-44%50 scripts/orcd_benchmark.sbatch   # 45 (adaptive; refs M >= 512 cached)
GROUP=T3sweep SCHEMES="$COMP" sbatch --array=0-287%50 scripts/orcd_benchmark.sbatch                        # 288 (refs M >= 512 cached first)
GROUP=T3 SCHEMES="$COMP" sbatch --array=0-19%50 scripts/orcd_benchmark.sbatch                              # 20 (the 2 new F3 sindecay settings)
# ---- 2b. PER-SETTING mode (Sanaa, 20 Oct): M <= 256, one task = one setting x all its schemes, one process, in-task reference ----
#   (mit_normal, 1 CPU, 4G, 12 h: scripts/orcd_benchmark_setting.sbatch; finished schemes are skipped on resubmission)
for G in T0campaign T1 T2 T4 T5 T6; do N=$(python3 -m HighOrderIntegration.benchmark.group count-settings $G "$COMP" 256); GROUP=$G SCHEMES="$COMP" sbatch --array=0-$((N-1)) --time=<2x estimate> scripts/orcd_benchmark_setting.sbatch; done   # 9+26+6+5+36+6
GROUP=T7 SCHEMES="ARK3 ARK3-NI ROS3P rHEM3 SANAA5-num" sbatch --array=0-2 --time=<2x estimate> scripts/orcd_benchmark_setting.sbatch   # 3
GROUP=T3sweep SCHEMES="$COMP" sbatch --array=0-9 --time=<2x estimate> scripts/orcd_benchmark_setting.sbatch                            # 10 (M <= 256 of 29)
# a task that hits 12 h: resubmit the same index (finished rungs are kept):  GROUP=... SCHEMES=... sbatch --array=<i> scripts/orcd_benchmark.sbatch
# timing reruns at M >= 512 on exclusive nodes (spec §3):  HOI_RERUN_MMIN=512 GROUP=T3sweep SCHEMES="$COMP" sbatch --exclusive --array=<indices> scripts/orcd_benchmark.sbatch

# ---- 3. the v2 nets into this deploy (from the frozen 673d8444 deploy; FROZEN = its repo root), with a sha256 manifest ----
FROZEN=<path of the 673d8444 deploy>/HighOrderIntegration_18oct_v2/HighOrderIntegration
for d in estimator3_v2 predictor3_v2; do cp -r "$FROZEN/models/$d" models/; done
sha256sum models/estimator3_v2/* models/predictor3_v2/* | tee models/V2_MANIFEST.sha256
( cd "$FROZEN" && sha256sum models/estimator3_v2/* models/predictor3_v2/* ) | diff - models/V2_MANIFEST.sha256 && echo "v2 nets identical to the frozen deploy"
export HOI_NET_MAP=estimator3=estimator3_v2,predictor3_small_h3=predictor3_v2     # the five R17 arms -> the v2 nets (paths.model_path)

# ---- 4. the four ML arms (R17) on every group, v2 nets (HOI_NET_MAP exported above; sbatch passes the environment) ----
ARMS="SANAA5-mlPred SANAA5-mlEst SANAA5-ML SANAA5-ML-only"
for G in T0campaign T1 T2 T3 T3sweep T4 T6; do N=$(python3 -m HighOrderIntegration.benchmark.group count $G "$ARMS"); GROUP=$G SCHEMES="$ARMS" sbatch --array=0-$((N-1))%50 scripts/orcd_benchmark.sbatch; done   # 36+104+24+8+116+20+24 = 332
GROUP=T5 SCHEMES="$ARMS" sbatch --array=0-143%50 scripts/orcd_benchmark.sbatch      # 144
GROUP=T7 SCHEMES="SANAA5-ML" sbatch --array=0-8%50 scripts/orcd_benchmark.sbatch   # 9 (the sixth adapting scheme)

# ---- 5. lane 4: ML vs no-ML a-posteriori validation, the 24 val settings, each ML arm against SANAA5-num (v2 nets) ----
for A in SANAA5-mlPred SANAA5-mlEst SANAA5-ML SANAA5-ML-only; do ML=$A NOML=SANAA5-num sbatch --array=0-23 scripts/orcd_aposteriori.sbatch; done   # 96 tasks
# when all four have drained:  for A in SANAA5-mlPred SANAA5-mlEst SANAA5-ML SANAA5-ML-only; do python3 -m HighOrderIntegration.ml.validation.aposteriori table ML=$A; done
LINES
