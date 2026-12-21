#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# job.sh NAME COMMAND...: run a stress job in its own process group, nice 10, under the watchdog (Linux).
# GENREL_STRESS_CPUS pins it to a CPU list, e.g. 0-9,12-21.
D=${GENREL_STRESS_DIR:-$HOME/genrel-data/stress}; mkdir -p "$D"; n=$1; shift
setsid nice -n 10 ${GENREL_STRESS_CPUS:+taskset -c $GENREL_STRESS_CPUS} "$@" > "$D/$n.log" 2>&1 < /dev/null &
p=$!; echo $p >> "$D/pgids"; wait $p; r=$?
sed -i "/^$p\$/d" "$D/pgids"; echo "$r" > "$D/$n.done"; exit $r
