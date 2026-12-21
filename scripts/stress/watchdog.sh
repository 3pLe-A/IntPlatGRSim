#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Linux, one NVIDIA GPU and an AMD CPU (k10temp sensor).
# Temperature guard for stress jobs: logs every 5 s and pauses (SIGSTOP) every process group listed
# in $D/pgids when the GPU is >= 83 C for 30 s or the CPU >= 90 C for 30 s; resumes 10 C lower.
D=${GENREL_STRESS_DIR:-$HOME/genrel-data/stress}; mkdir -p "$D"; touch "$D/pgids"
exec 9> "$D/watchdog.lock"; flock -n 9 || { echo "watchdog already running"; exit 0; }
CPU=$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = k10temp ] && echo $h/temp1_input; done | head -1)
hotg=0; hotc=0; paused=0
sig() { while read -r p; do [ -n "$p" ] && kill -"$1" -- "-$p" 2>/dev/null; done < "$D/pgids"; }
while sleep 5; do
  IFS=', ' read -r g pw clk ut mem < <(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader,nounits)
  g=${g%.*}; c=$(( $(cat "$CPU") / 1000 ))
  hotg=$(( g >= 83 ? hotg + 5 : 0 )); hotc=$(( c >= 90 ? hotc + 5 : 0 ))
  if [ $paused = 0 ] && { [ $hotg -ge 30 ] || [ $hotc -ge 30 ]; }; then sig STOP; paused=1; echo "$(date +%s) PAUSE gpu $g cpu $c" >> "$D/events.log"; fi
  if [ $paused = 1 ] && [ $g -le 73 ] && [ $c -le 80 ]; then sig CONT; paused=0; echo "$(date +%s) RESUME gpu $g cpu $c" >> "$D/events.log"; fi
  echo "$(date +%s) $g $c $pw $clk $ut $mem $paused" >> "$D/thermal.log"
done
