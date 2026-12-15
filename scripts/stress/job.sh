#!/bin/bash
# job.sh NAME COMMAND...: run a stress job in its own process group, nice 10, on 20 CPU threads, under the watchdog.
D=${GENREL_STRESS_DIR:-$HOME/genrel-data/stress}; mkdir -p "$D"; n=$1; shift
setsid nice -n 10 taskset -c 0-9,12-21 "$@" > "$D/$n.log" 2>&1 < /dev/null &
p=$!; echo $p >> "$D/pgids"; wait $p; r=$?
sed -i "/^$p\$/d" "$D/pgids"; echo "$r" > "$D/$n.done"; exit $r
