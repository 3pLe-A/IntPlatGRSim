#!/bin/bash
# Regular suites of milestones 1-5; prints one line per suite.
cd "$(dirname "$0")/../.."; source scripts/env.sh; P=~/genrel-deps/conda/bin/python; export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
(cd build && ctest 2>&1 | grep -E "tests passed|Failed|\*\*\*")
cd python; for f in tests/test_*.py; do case $f in *gw*) Q=~/genrel-deps/gw/bin/python; export LAL_DATA_PATH=~/genrel-deps/lal_data;; *) Q=$P;; esac
echo "$(basename $f): $(timeout 900 $Q -m pytest -q -p no:faulthandler $f < /dev/null 2>&1 | tail -1)"; done
