#!/bin/bash
# GPU queue, second pass: P-P test first (aligned spins, fast), then precessing jim runs with
# chains evaluated in batches (all-at-once IMRPhenomXPHM needs ~148 GiB of GPU memory).
cd ~/genrel; P=~/genrel-deps/gw/bin/python; R=~/genrel-data/runs
export LAL_DATA_PATH=~/genrel-deps/lal_data
$P scripts/gw_pp.py 50 ~/genrel-data/pp > $R/pp.out 2>&1
echo GPU_QUEUE2_DONE > $R/gpu_queue2.done
