#!/bin/bash
# Full hardware build (make all: AIE compile, PL kernels, v++ link, host, SD package) of one _upstream project.
cd "$(dirname "$0")"; unset LD_LIBRARY_PATH; source ../env_source.sh advent_rigel > /dev/null
p=$(ls -d proj_aie_${1}_*_upstream | head -1); t0=$(date +%s)
if (cd $p && make all) > logs/${1}_upstream_hw.log 2>&1 && [ -d $p/output/sd_card ]; then r=OK; else r=FAILED; fi
echo "RESULT $1: HW BUILD $r $(date +%H:%M) ($(( ($(date +%s)-t0)/60 )) min)"
