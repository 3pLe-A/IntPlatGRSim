#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# GPU queue (jim): runs one after another, logs in $GENREL_DATA/runs.
# The IMRPhenomXPHM runs need ~148 GiB of GPU memory as written; gw_queue_gpu2.sh fits a 16 GB card.
cd "$(dirname "$0")/.."; source scripts/env.sh
P=${GENREL_DEPS:-$HOME/genrel-deps}/gw/bin/python; D=${GENREL_DATA:-$HOME/genrel-data}; R=$D/runs; mkdir -p "$R"
export LAL_DATA_PATH=${LAL_DATA_PATH:-${GENREL_DEPS:-$HOME/genrel-deps}/lal_data}
$P scripts/gw_jim_event.py GW150914 IMRPhenomXPHM 1 20 40 2000 > $R/gw150914_xphm.out 2>&1
$P scripts/gw_jim_event.py GW250114_082203 IMRPhenomXAS 0 20 45 1500 > $R/gw250114_xas.out 2>&1
$P scripts/gw_jim_event.py GW250114_082203 IMRPhenomXPHM 1 20 45 1500 > $R/gw250114_xphm.out 2>&1
$P scripts/gw_pp.py 50 $D/pp > $R/pp.out 2>&1
echo GPU_QUEUE_DONE > $R/gpu_queue.done
