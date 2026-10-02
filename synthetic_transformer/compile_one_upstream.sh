#!/bin/bash
# AIE compile (make compile = aiecompiler -> libadf.a) of one already-written _upstream project.
cd "$(dirname "$0")"; unset LD_LIBRARY_PATH; source ../env_source.sh advent_rigel > /dev/null
p=$(ls -d proj_aie_${1}_*_upstream | head -1); t0=$(date +%s)
if (cd $p && make compile) > logs/${1}_upstream_compile.log 2>&1 && [ -f $p/libadf.a ]; then r=OK; else r=FAILED; fi
echo "RESULT $1: AIE COMPILE $r $(date +%H:%M) ($(( ($(date +%s)-t0)/60 )) min)"
