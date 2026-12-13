#!/bin/bash
# GPU queue (jim): runs one after another, logs in ~/genrel-data/runs
cd ~/genrel; P=~/genrel-deps/gw/bin/python; R=~/genrel-data/runs; mkdir -p $R
export LAL_DATA_PATH=~/genrel-deps/lal_data
$P scripts/gw_jim_event.py GW150914 IMRPhenomXPHM 1 20 40 2000 > $R/gw150914_xphm.out 2>&1
$P scripts/gw_jim_event.py GW250114_082203 IMRPhenomXAS 0 20 45 1500 > $R/gw250114_xas.out 2>&1
$P scripts/gw_jim_event.py GW250114_082203 IMRPhenomXPHM 1 20 45 1500 > $R/gw250114_xphm.out 2>&1
$P scripts/gw_pp.py 50 ~/genrel-data/pp > $R/pp.out 2>&1
echo GPU_QUEUE_DONE > $R/gpu_queue.done
