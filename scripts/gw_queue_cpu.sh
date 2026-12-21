#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# CPU queue (Bilby/dynesty, one process per CPU thread; set BILBY_NPOOL to change), seeded by the jim aligned-spin runs.
cd "$(dirname "$0")/.."; source scripts/env.sh
P=${GENREL_DEPS:-$HOME/genrel-deps}/gw/bin/python; D=${GENREL_DATA:-$HOME/genrel-data}; R=$D/runs; mkdir -p "$R"
export LAL_DATA_PATH=${LAL_DATA_PATH:-${GENREL_DEPS:-$HOME/genrel-deps}/lal_data} OMP_NUM_THREADS=1
$P scripts/gw_bilby_event.py GW150914 IMRPhenomXPHM $R/GW150914_jim_IMRPhenomXAS/samples.npz 20 40 2000 > $R/bilby_gw150914.out 2>&1
until [ -s $R/GW250114_082203_jim_IMRPhenomXAS/summary.json ]; do sleep 60; done
$P scripts/gw_bilby_event.py GW250114_082203 IMRPhenomXPHM $R/GW250114_082203_jim_IMRPhenomXAS/samples.npz 20 45 1500 > $R/bilby_gw250114.out 2>&1
echo CPU_QUEUE_DONE > $R/cpu_queue.done
