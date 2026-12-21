#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# All regular test suites; prints one line per suite. Needs the environments of docs/INSTALL.md under $GENREL_DEPS.
cd "$(dirname "$0")/../.."; source scripts/env.sh; E=${GENREL_DEPS:-$HOME/genrel-deps}; P=$E/conda/bin/python; export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
(cd build && ctest 2>&1 | grep -E "tests passed|Failed|\*\*\*")
cd python; for f in tests/test_*.py; do case $f in *gw*) Q=$E/gw/bin/python; export LAL_DATA_PATH=${LAL_DATA_PATH:-$E/lal_data};; *) Q=$P;; esac
echo "$(basename $f): $(timeout 900 $Q -m pytest -q -p no:faulthandler $f < /dev/null 2>&1 | tail -1)"; done
