#!/bin/bash
# sgs_ladder_autofire.sh -- the v3r -> v3e -> gpres ladder state machine
# (Sanaa chain order 2026-07-27). Runs on the MSEAS CRONTAB every 10 min
# (mseas is the ONLY SGE submit host -- the 2026-07-14 compute-node
# "not a submit host" lesson; same pattern as autofire_check.sh).
# Idempotent: every fire is guarded by run-dir EXISTS checks + marker files;
# every transition spools a pending_mail message.
#
# Ladder, per geometry g in {fpc, cape}:
#   1. piff_g_cnn_v3r blocks of 600 ep (base then _extNNNN, warm from the
#      previous block's best) until the <5%-per-block plateau (min 2 blocks).
#      Base block warm-GROWS (6->8 channels) from the v3 champion.
#   2. On v3r plateau: fire the v3r eval suite (both filters + shape/energy/
#      tails/mean-prediction diagnostics) AND the v3e base block
#      (--enscon-beta 0.1, strict warm from the v3r champion best).
#   3. piff_g_cnn_v3e blocks (every block carries --enscon-beta 0.1) to the
#      same plateau rule; on plateau fire the v3e suite.
#   4. ladder_check_v3e.py (PRE-REGISTERED bars, see that file) v3e-champion
#      vs v3r-champion: GO -> fire gpres (piff_g_gpres_v3e) + its eval;
#      HOLD -> spool a FLAG mail, no auto-gpres (a session diagnoses first).
#
# Plateau rule: improvement of best_val_loss between the last two completed
# blocks < 5% (and >= 2 completed blocks). val_loss is the unweighted
# standardized-MSE selection scalar (EnsCon never enters it).
set -u
# --- SGE bootstrap (cron runs a non-login shell: no SGE_ROOT, PATH lacks
# /opt/gridengine/bin/lx-amd64, and this cell runs qmaster on port 536 not
# the built-in 6444, so PATH alone is not enough and qsub fails looking
# like a queue error). Same block as run_watch_autofire.sh, which is
# verified working under a true `env -i` cron environment.
export SGE_ROOT=${SGE_ROOT:-/opt/gridengine}
export SGE_CELL=${SGE_CELL:-default}
# settings.sh appends to MANPATH without defaulting it -> aborts under set -u
set +u
[ -r "$SGE_ROOT/$SGE_CELL/common/settings.sh" ] && . "$SGE_ROOT/$SGE_CELL/common/settings.sh"
set -u
export PATH=$SGE_ROOT/bin/lx-amd64:/opt/rocks/bin:${PATH:-/usr/bin:/bin}
export USER=${USER:-$(id -un)}
QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
B=$QG_ROOT/qg-sgs-closure
M=$B/ml_closure
CARD=$B/diagnostics/baseline_cards/SGS_piff_cnn.json
STATE=$M/runs_piff/.ladder_state
PEND=$QG_ROOT/reporting/pending_mail
LOCK=/tmp/sgs_ladder_autofire.lock
BLOCK=600
mkdir -p "$STATE" "$PEND" "$B/logs"
exec 9>"$LOCK"; flock -n 9 || exit 0
cd "$B" || exit 1

mail_note() {  # subject body
    local f
    f=$PEND/ladder_$(date +%s)_$$.mail
    { echo "To: sanaamz@mit.edu"; echo "Subject: [QG][LADDER][sgs] $1"
      echo; echo "$2"; } > "$f"
}

qcount() { qstat -u sanaamz 2>/dev/null | grep -c "$1"; }

best_of() {  # run dir -> best_val_loss or empty
    [ -f "$M/runs_piff/$1/final.yaml" ] || { echo ""; return; }
    awk '/^best_val_loss:/{print $2; exit}' "$M/runs_piff/$1/final.yaml"
}

blocks_of() {  # prefix -> completed block names, cumulative-epoch order
    # ext names follow the house convention: _extNNNN = CUMULATIVE epochs
    # (base block = BLOCK epochs, next = _ext$((2*BLOCK)), ...). Sort by a
    # numeric decoration (base -> BLOCK; extNNNN -> NNNN) — bash 4.2-safe,
    # no negative indices, no fragile field splitting.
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

champion() {  # prefix -> completed block with the LOWEST best_val_loss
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

plateaued() {  # prefix -> 0 if plateaued (>=2 blocks, last gain <5%)
    local bl n prev last
    bl=($(blocks_of "$1"))
    n=${#bl[@]}
    [ "$n" -ge 2 ] || return 1
    prev=$(best_of "${bl[$((n - 2))]}")
    last=$(best_of "${bl[$((n - 1))]}")
    awk "BEGIN{exit !( ($prev - $last)/$prev < 0.05 )}"
}

fire_block() {  # geometry prefix conf warm_arg warm_path extra_flags name_tag epochs_total
    local g=$1 pfx=$2 conf=$3 warmarg=$4 warmpath=$5 extra=$6 tag=$7 tot=$8
    local rn
    # _extNNNN = CUMULATIVE epochs (matches the v1/v2 chain convention)
    if [ "$tot" -eq $BLOCK ]; then rn=$pfx; else rn=${pfx}_ext$tot; fi
    [ -d "$M/runs_piff/$rn" ] && return 0            # EXISTS guard
    local T TL
    T=$(qsub -terse -q ibgpu.q -l gpu=1 -N "$tag" -j y -cwd -V -m ea \
        -M sanaamz@mit.edu -o "$B/logs/$tag.\$JOB_ID.log" \
        scripts/sge/cnn_train_job.sh --config "$conf" --run-name "$rn" \
        --epochs $BLOCK $warmarg "$warmpath" $extra) || return 1
    TL="$B/logs/$tag.$T.log"
    qsub -q all.q -N "${tag}L" -j y -cwd -V -o "$B/logs/${tag}L.\$JOB_ID.log" \
        scripts/sge/piff_monitor_job.sh "$TL" "$rn" "$T" "$CARD" >/dev/null
    qsub -q all.q -N "${tag}F" -hold_jid "$T" -v QG_MONITOR_FINALIZE=1 -j y \
        -cwd -V -o "$B/logs/${tag}F.\$JOB_ID.log" \
        scripts/sge/piff_monitor_job.sh "$TL" "$rn" "$T" "$CARD" >/dev/null
    mail_note "$rn fired (trainer $T)" \
        "block $rn: $BLOCK ep, conf $conf, warm $warmarg $warmpath $extra"
}

fire_suite() {  # geometry run_name  (eval suite on a champion; marker-guarded)
    local g=$1 rn=$2 mk=$STATE/suite_$2
    [ -f "$mk" ] && return 0
    local CK=runs_piff/$rn/best.pt
    qsub -q ibgpu.q -l gpu=1 -N "sE${g:0:1}$(date +%M%S)" -j y -cwd -V \
        -o "$B/logs/suite_eval_$rn.\$JOB_ID.log" scripts/sge/piff_tool_job.sh \
        eval_cnn.py --ckpt "$CK" --pred-filter ylp75+iso+lowk >/dev/null
    qsub -q all.q -N "sD${g:0:1}$(date +%M%S)" -j y -cwd -V \
        -o "$B/logs/suite_diag_$rn.\$JOB_ID.log" <<EOF >/dev/null
#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -V
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
source $QG_ROOT/qg-env-piff/bin/activate
cd $M
TBL=\$(mktemp)
{ python -u diagnose_shape_amplitude.py --ckpt $CK --device cpu --no-mail
  python -u diag_energy_weighted_rel.py --ckpt $CK --levels 0.15 0.25 0.5 1.0 2.0 --frame-stride 4
} 2>&1 | tee "\$TBL"
python -u diagnose_error_tails.py --ckpt $CK --config conf_piff_${g}_cnn_v3r.yaml
python -u diagnose_mean_prediction.py --ckpt $CK --config conf_piff_${g}_cnn_v3r.yaml
# diagnostics-table convention (2026-07-19): the chain mails its TABLE
MF=$PEND/suite_${rn}_\$(date +%s).mail
{ echo "To: sanaamz@mit.edu"
  echo "Subject: [QG][REPORT][sgs] ladder suite tables: $rn"
  echo
  echo "shape/amplitude (Murphy) + energy-weighted rel-error for $rn"
  echo "(error-tails + mean-prediction summaries land in their own dirs)"
  echo
  grep -vE "^\\[|FutureWarning|pynvml" "\$TBL" | tail -80
} > "\$MF"
rm -f "\$TBL"
EOF
    touch "$mk"
    mail_note "eval suite fired for $rn" "eval (both filters) + shape/energy/tails/mean-prediction"
}

for g in fpc cape; do
    V3CHAMP=$STATE/v3_champ_$g          # the frozen v3 warm source, written once
    if [ ! -f "$V3CHAMP" ]; then
        # v3 champion at ladder start: fpc ext-chain vs base handled by champion()
        c=$(champion "piff_${g}_cnn_v3"); [ -z "$c" ] && continue
        echo "$c" > "$V3CHAMP"
    fi
    v3c=$(cat "$V3CHAMP")

    # ---- stage 1: v3r blocks ------------------------------------------------
    if ! plateaued "piff_${g}_cnn_v3r"; then
        # a block in flight? (trainer job name pattern)
        [ "$(qcount "R${g:0:1}3r_tr")" -gt 0 ] && continue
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

    # ---- stage 2: v3e blocks (EnsCon 0.1) ----------------------------------
    if ! plateaued "piff_${g}_cnn_v3e"; then
        [ "$(qcount "R${g:0:1}3e_tr")" -gt 0 ] && continue
        bl=($(blocks_of "piff_${g}_cnn_v3e"))
        n=${#bl[@]}
        if [ $n -eq 0 ]; then
            fire_block "$g" "piff_${g}_cnn_v3e" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt "runs_piff/$v3rc/best.pt" "--enscon-beta 0.1" \
                "R${g:0:1}3e_tr" $BLOCK
        else
            last=${bl[$((n - 1))]}
            fire_block "$g" "piff_${g}_cnn_v3e" "conf_piff_${g}_cnn_v3r.yaml" \
                --init-ckpt "runs_piff/$last/best.pt" "--enscon-beta 0.1" \
                "R${g:0:1}3e_tr" $(( (n + 1) * BLOCK ))
        fi
        continue
    fi
    v3ec=$(champion "piff_${g}_cnn_v3e")
    fire_suite "$g" "$v3ec"

    # ---- stage 3: verdict + gpres ------------------------------------------
    mk=$STATE/gpres_$g
    [ -f "$mk" ] && continue
    # verdict needs BOTH champions' predfilter evals on disk
    for rn in "$v3rc" "$v3ec"; do
        gm=$([ "$g" = fpc ] && echo flow_past_cylinder || echo flow_past_cape)
        [ -f "$M/results/$gm/$rn/evaluation_predfilter_ylp75/metrics_by_member.csv" ] \
            || continue 2
    done
    if (cd "$M" && source "$QG_ROOT/qg-env-piff/bin/activate" \
        && python ladder_check_v3e.py --geometry "$g" \
            --new-run "runs_piff/$v3ec" --base-run "runs_piff/$v3rc" \
            > "$STATE/verdict_$g.txt" 2>&1); then
        GP=$(qsub -terse -q ibgpu.q -l gpu=1 -N "gpr${g:0:1}3e" -j y -cwd -V \
            -m ea -M sanaamz@mit.edu -o "$B/logs/gpres_v3e_$g.\$JOB_ID.log" \
            scripts/sge/gp_residual_job.sh --cnn-ckpt "runs_piff/$v3ec/best.pt" \
            --run-name "piff_${g}_gpres_v3e")
        qsub -q ibgpu.q -l gpu=1 -N "gpe${g:0:1}3e" -hold_jid "$GP" -j y -cwd -V \
            -m ea -M sanaamz@mit.edu -o "$B/logs/gpres_v3e_ev_$g.\$JOB_ID.log" \
            scripts/sge/piff_tool_job.sh eval_residual_gp.py \
            --ckpt "runs_piff/piff_${g}_gpres_v3e/best.pt" >/dev/null
        touch "$mk"
        mail_note "$g v3e GO -> gpres fired ($GP)" "$(cat "$STATE/verdict_$g.txt")"
    else
        if [ ! -f "$STATE/hold_mailed_$g" ]; then
            touch "$STATE/hold_mailed_$g"
            mail_note "$g v3e HOLD -- gpres NOT fired (diagnose first)" \
                "$(cat "$STATE/verdict_$g.txt")"
        fi
    fi
done
exit 0
