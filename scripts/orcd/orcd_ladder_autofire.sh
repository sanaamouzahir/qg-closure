#!/bin/bash
# orcd_ladder_autofire.sh -- ORCD (Slurm) port of the sgs ladder state machine
# (sgs_ladder_autofire.sh), updated to the 2026-07-31 chain (Sanaa order, ORCD
# migration day):
#
#   1. piff_g_cnn_v3r blocks of 600 ep until the <5%-per-block plateau
#      (min 2 blocks). Base block warm-GROWS from the v3 champion
#      (--init-ckpt-grow); ext blocks warm from the previous block.
#   2. On v3r plateau: fire the v3r eval suite (pred-filter ylp75+iso+lowk +
#      shape/energy/tails/mean-prediction) AND diag_transfer_budgets (the
#      8-scalar + 8-spectra true-Pi' budgets, CPU partition) for the geometry.
#   3. PENALTY stage (v3p): GATED on a human decision. The transfer budgets
#      decide whether the loss adds energy and/or enstrophy transfer terms and
#      whether they are global or per-region ([[enstrophy-in-loss-decision]],
#      pre-registered). The ladder fires v3p ONLY once
#      $STATE/penalty_flags_$g exists (its CONTENT = the extra train_cnn.py
#      flags, e.g. "--transfer-penalty ..." or "--enscon-beta 0.1"); until
#      then it writes one FLAG note and holds. Warm from the v3r champion;
#      blocks to the same plateau rule; suite on plateau.
#   4. ladder_check_v3e.py penalty-champion vs v3r-champion: GO -> gpres
#      (train_gp_residual.py on the penalty champion) + eval_residual_gp;
#      HOLD -> FLAG note, no auto-gpres.
#
# Idempotent one-shot: safe from cron/scrontab OR driven repeatedly over ssh.
# Notes land in $STATE/notes/ (the mseas mail relay does not exist here; the
# local supervisor reads notes + slurm logs and reports to Sanaa).
set -u
B=$HOME/qg-closure
M=$B/ml_closure
STATE=$M/runs_piff/.ladder_state
LOCK=/tmp/orcd_ladder_$USER.lock
# ORCD mit_normal_gpu caps walltime at 6h -> 300-ep blocks (each fits with
# margin on H200/L40S). The plateau rule below compares PAIRED 600-ep
# super-blocks, so the recorded <5%-per-600-ep semantics are preserved.
BLOCK=300
mkdir -p "$STATE/notes" "$B/logs"
exec 9>"$LOCK"; flock -n 9 || exit 0
cd "$B" || exit 1

note() {  # subject body
    printf '%s\n\n%s\n' "$1" "$2" > "$STATE/notes/$(date +%s)_$$_${1//[^A-Za-z0-9_-]/_}.txt"
}

jcount() { squeue -u "$USER" -h -o %j 2>/dev/null | grep -c "$1"; }

best_of() {
    [ -f "$M/runs_piff/$1/final.yaml" ] || { echo ""; return; }
    awk '/^best_val_loss:/{print $2; exit}' "$M/runs_piff/$1/final.yaml"
}

blocks_of() {  # prefix -> completed block names, cumulative-epoch order
    local pfx=$1 n k
    {
        [ -n "$(best_of "$pfx")" ] && echo "$BLOCK $pfx"
        for d in "$M"/runs_piff/${pfx}_ext*/; do
            [ -d "$d" ] || continue
            n=$(basename "$d")
            [ -n "$(best_of "$n")" ] || continue
            k=$(echo "$n" | sed -n 's/.*_ext\([0-9][0-9]*\)$/\1/p')
            [ -n "$k" ] && echo "$k $n"
        done
    } | sort -n | awk '{printf "%s ", $2}'
}

champion() {
    local best="" bv="" b v
    for b in $(blocks_of "$1"); do
        v=$(best_of "$b")
        [ -z "$v" ] && continue
        if [ -z "$bv" ] || awk "BEGIN{exit !($v < $bv)}"; then
            best=$b; bv=$v
        fi
    done
    echo "$best"
}

plateaued() {
    # paired 600-ep super-blocks: best over the last TWO 300-ep blocks vs
    # best over the two before them (>= 4 blocks = the recorded 2x600 minimum)
    local bl n a b c d prev last
    bl=($(blocks_of "$1"))
    n=${#bl[@]}
    [ "$n" -ge 4 ] || return 1
    a=$(best_of "${bl[$((n - 4))]}"); b=$(best_of "${bl[$((n - 3))]}")
    c=$(best_of "${bl[$((n - 2))]}"); d=$(best_of "${bl[$((n - 1))]}")
    prev=$(awk "BEGIN{print ($a < $b) ? $a : $b}")
    last=$(awk "BEGIN{print ($c < $d) ? $c : $d}")
    awk "BEGIN{exit !( ($prev - $last)/$prev < 0.05 )}"
}

fire_block() {  # geometry prefix conf warm_arg warm_path extra_flags name_tag epochs_total
    local g=$1 pfx=$2 conf=$3 warmarg=$4 warmpath=$5 extra=$6 tag=$7 tot=$8
    local rn
    if [ "$tot" -eq $BLOCK ]; then rn=$pfx; else rn=${pfx}_ext$tot; fi
    [ -d "$M/runs_piff/$rn" ] && return 0            # EXISTS guard
    local T
    T=$(sbatch --parsable -J "$tag" -o "$B/logs/$tag.%j.log" \
        scripts/orcd/cnn_train_orcd.sbatch --config "$conf" --run-name "$rn" \
        --epochs $BLOCK $warmarg "$warmpath" $extra) || return 1
    note "$rn fired (slurm $T)" \
        "block $rn: $BLOCK ep, conf $conf, warm $warmarg $warmpath $extra"
}

fire_suite() {  # geometry run_name
    local g=$1 rn=$2 mk=$STATE/suite_$2
    [ -f "$mk" ] && return 0
    local CK=runs_piff/$rn/best.pt
    sbatch -J "sEv_$rn" -o "$B/logs/suite_eval_$rn.%j.log" \
        scripts/orcd/tool_orcd.sbatch eval_cnn.py --ckpt "$CK" \
        --pred-filter ylp75+iso+lowk >/dev/null
    # diagnostics: CPU partition (diagnostics-never-GPU); 12h CPU cap.
    # --mem is REQUIRED: the default allocation OOM'd both sDg jobs on the
    # first plateau (2026-07-31).
    sbatch -J "sDg_$rn" -p mit_normal --gres="" -t 12:00:00 -c 8 --mem=64G \
        -o "$B/logs/suite_diag_$rn.%j.log" --wrap "
        source \$HOME/qg-env-piff/bin/activate
        export QG_SGS_DATA_ROOT=\$HOME/qg-data/SGS_closure_ensemble
        export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
        cd $M
        python -u diagnose_shape_amplitude.py --ckpt $CK --device cpu --no-mail
        python -u diag_energy_weighted_rel.py --ckpt $CK --levels 0.15 0.25 0.5 1.0 2.0 --frame-stride 4
        python -u diagnose_error_tails.py --ckpt $CK --config conf_piff_${g}_cnn_v3r.yaml
        python -u diagnose_mean_prediction.py --ckpt $CK --config conf_piff_${g}_cnn_v3r.yaml
        " >/dev/null
    touch "$mk"
    note "eval suite fired for $rn" "eval (pred-filter chain) + shape/energy/tails/mean-prediction"
}

fire_budgets() {  # geometry  (transfer budgets on filtered TRUTH -- ckpt-free)
    local g=$1 mk=$STATE/budgets_$g
    [ -f "$mk" ] && return 0
    sbatch -J "tb_$g" -p mit_normal --gres="" -c 8 --mem=64G -t 12:00:00 \
        -o "$B/logs/transfer_budgets_$g.%j.log" \
        scripts/orcd/tool_orcd.sbatch diag_transfer_budgets.py \
        --conf "conf_piff_${g}_cnn_v3r.yaml" >/dev/null
    touch "$mk"
    note "transfer budgets fired for $g" \
        "8 scalars + 8 co-spectra of true Pi' (full + body/formation/rest) -> penalty decision input"
}

for g in fpc cape; do
    V3CHAMP=$STATE/v3_champ_$g
    if [ ! -f "$V3CHAMP" ]; then
        c=$(champion "piff_${g}_cnn_v3"); [ -z "$c" ] && continue
        echo "$c" > "$V3CHAMP"
    fi
    v3c=$(cat "$V3CHAMP")

    # ---- stage 1: v3r blocks ------------------------------------------------
    if ! plateaued "piff_${g}_cnn_v3r"; then
        [ "$(jcount "R${g:0:1}3r_tr")" -gt 0 ] && continue
        bl=($(blocks_of "piff_${g}_cnn_v3r"))
        n=${#bl[@]}
        if [ $n -eq 0 ]; then
            fire_block "$g" "piff_${g}_cnn_v3r" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt-grow "runs_piff/$v3c/best.pt" "" "R${g:0:1}3r_tr" $BLOCK
        else
            last=${bl[$((n - 1))]}
            fire_block "$g" "piff_${g}_cnn_v3r" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt "runs_piff/$last/best.pt" "" "R${g:0:1}3r_tr" \
                $(( (n + 1) * BLOCK ))
        fi
        continue
    fi
    v3rc=$(champion "piff_${g}_cnn_v3r")
    fire_suite "$g" "$v3rc"
    fire_budgets "$g"

    # ---- stage 2: penalty blocks (v3p) -- gated on the human decision ------
    PFLAGS=$STATE/penalty_flags_$g
    if [ ! -f "$PFLAGS" ]; then
        if [ ! -f "$STATE/penalty_flag_mailed_$g" ]; then
            touch "$STATE/penalty_flag_mailed_$g"
            note "$g v3r PLATEAU -- penalty decision needed" \
"v3r champion: $v3rc. Transfer budgets + suite fired. Write the chosen
train_cnn.py penalty flags to $PFLAGS to release stage v3p
(decision: energy and/or enstrophy transfer terms; global vs per-region)."
        fi
        continue
    fi
    pextra=$(cat "$PFLAGS")
    if ! plateaued "piff_${g}_cnn_v3p"; then
        [ "$(jcount "R${g:0:1}3p_tr")" -gt 0 ] && continue
        bl=($(blocks_of "piff_${g}_cnn_v3p"))
        n=${#bl[@]}
        if [ $n -eq 0 ]; then
            fire_block "$g" "piff_${g}_cnn_v3p" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt "runs_piff/$v3rc/best.pt" "$pextra" \
                "R${g:0:1}3p_tr" $BLOCK
        else
            last=${bl[$((n - 1))]}
            fire_block "$g" "piff_${g}_cnn_v3p" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt "runs_piff/$last/best.pt" "$pextra" \
                "R${g:0:1}3p_tr" $(( (n + 1) * BLOCK ))
        fi
        continue
    fi
    v3pc=$(champion "piff_${g}_cnn_v3p")
    fire_suite "$g" "$v3pc"

    # ---- stage 3: verdict + gpres ------------------------------------------
    mk=$STATE/gpres_$g
    [ -f "$mk" ] && continue
    gm=$([ "$g" = fpc ] && echo flow_past_cylinder || echo flow_past_cape)
    ok=1
    for rn in "$v3rc" "$v3pc"; do
        # NOTE: dir name must match fire_suite's --pred-filter chain exactly
        # (2026-08-01 fix: stale ylp75-only name kept the gate closed forever)
        [ -f "$M/results/$gm/$rn/evaluation_predfilter_ylp75+iso+lowk/metrics_by_member.csv" ] || ok=0
    done
    [ "$ok" -eq 1 ] || continue
    if (cd "$M" && source "$HOME/qg-env-piff/bin/activate" \
        && QG_SGS_DATA_ROOT=$HOME/qg-data/SGS_closure_ensemble \
           python ladder_check_v3e.py --geometry "$g" \
            --new-run "runs_piff/$v3pc" --base-run "runs_piff/$v3rc" \
            > "$STATE/verdict_$g.txt" 2>&1); then
        GP=$(sbatch --parsable -J "gpr${g:0:1}3p" -o "$B/logs/gpres_v3p_$g.%j.log" \
            scripts/orcd/tool_orcd.sbatch train_gp_residual.py \
            --cnn-ckpt "runs_piff/$v3pc/best.pt" --run-name "piff_${g}_gpres_v3p")
        sbatch -J "gpe${g:0:1}3p" --dependency=afterok:$GP \
            -o "$B/logs/gpres_v3p_ev_$g.%j.log" \
            scripts/orcd/tool_orcd.sbatch eval_residual_gp.py \
            --ckpt "runs_piff/piff_${g}_gpres_v3p/best.pt" >/dev/null
        touch "$mk"
        note "$g v3p GO -> gpres fired ($GP)" "$(cat "$STATE/verdict_$g.txt")"
    else
        if [ ! -f "$STATE/hold_mailed_$g" ]; then
            touch "$STATE/hold_mailed_$g"
            note "$g v3p HOLD -- gpres NOT fired (diagnose first)" \
                "$(cat "$STATE/verdict_$g.txt")"
        fi
    fi
done
exit 0
