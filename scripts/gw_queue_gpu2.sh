#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# GPU queue: P-P test (aligned spins), then precessing jim runs with ripple's IMRPhenomPv2,
# chains evaluated in batches (all-at-once IMRPhenomXPHM needs ~148 GiB of GPU memory).
cd "$(dirname "$0")/.."; source scripts/env.sh
P=${GENREL_DEPS:-$HOME/genrel-deps}/gw/bin/python; D=${GENREL_DATA:-$HOME/genrel-data}; R=$D/runs; mkdir -p "$R"
export LAL_DATA_PATH=${LAL_DATA_PATH:-${GENREL_DEPS:-$HOME/genrel-deps}/lal_data}
$P scripts/gw_pp.py 50 $D/pp > $R/pp.out 2>&1
export JIM_CHAIN_BATCH=100
$P scripts/gw_jim_event.py GW150914 IMRPhenomPv2 1 20 40 2000 > $R/gw150914_pv2.out 2>&1
$P scripts/gw_jim_event.py GW250114_082203 IMRPhenomPv2 1 20 45 1500 > $R/gw250114_pv2.out 2>&1
echo GPU_QUEUE2_DONE > $R/gpu_queue2.done
