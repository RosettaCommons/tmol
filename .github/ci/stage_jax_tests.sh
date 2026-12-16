#!/usr/bin/env bash
# Stage scientific tests and their data, without exposing source runtime modules.
set -euo pipefail
destination=${1:?test source destination required}
mkdir -p "${destination}/tests" "${destination}/tmol/tests" \
  "${destination}/tmol/database/default"
cp conftest.py "${destination}/"
cp -R tests/__init__.py tests/core tests/scientific "${destination}/tests/"
cp -R tmol/tests/data "${destination}/tmol/tests/"
cp -R tmol/database/default/scoring "${destination}/tmol/database/default/"
cp -R tmol/database/score_functions "${destination}/tmol/database/"
