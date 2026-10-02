#!/bin/bash
# Sanity check after the upstream aie4ml merge: write + AIE compile (make compile, no PL/link) every dummy ViT,
# all-AIE (dvit_*) and LN+SM-on-PL (dvitpl_*), into NEW project dirs (suffix _upstream); old builds untouched.
# 2 at a time. Per design: logs/<cfg>_upstream.log; summary lines "RESULT ..." on stdout.
cd "$(dirname "$0")"
unset LD_LIBRARY_PATH
source ../env_source.sh advent_rigel > /dev/null
mkdir -p logs
export PROJ_SUFFIX=_upstream
export NO_STAGING_CONTRACT=1   # option (a): no forced add staging_contract (upstream add.v1 rejects it)
export AIE4ML_MAX_PARTIALS=1000000   # search budget 20x the default (50k and 200k abort on dvit_100k)
export PIN_FROM_OLD=1   # pin layers to the pre-merge builds' cas_num/cas_length (unpinned search explodes)
one() {
    cfg=$1; script=dummy_vit.py; [[ $cfg == dvitpl_* ]] && script=dummy_vit_pl.py
    log=logs/${cfg}_upstream.log; t0=$(date +%s)
    echo "START $cfg $(date +%H:%M)"
    if ! PYTHONPATH=$PWD ../.env/bin/python $script $cfg > $log 2>&1; then echo "RESULT $cfg: WRITE FAILED $(date +%H:%M)"; return; fi
    proj=$(ls -d proj_aie_${cfg}_*_upstream | head -1)
    if (cd "$proj" && make compile) >> $log 2>&1 && [ -f "$proj/libadf.a" ]; then
        echo "RESULT $cfg: AIE COMPILE OK $(date +%H:%M) ($(( ($(date +%s)-t0)/60 )) min)"
    else echo "RESULT $cfg: AIE COMPILE FAILED $(date +%H:%M)"; fi
}
export -f one
# dvit_100k is compiled separately (compile_one_upstream.sh); wait for it, so at most 2 aiecompilers run.
# dvitpl_* left out: the input-adjacent ln1 PL cut is refused by the merged compiler (open issue).
while pgrep -f 'compile_one_upstream.sh dvit_100k' > /dev/null; do sleep 60; done
printf "%s\n" dvit_200k dvit_500k dvit_750k dvit_1m \
    | xargs -P 2 -I{} bash -c 'one {}'
echo "ALL DONE"
