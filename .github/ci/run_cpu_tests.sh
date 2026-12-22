#!/usr/bin/env bash
# CPU pytest lane (runs on a GitHub-hosted runner).
set -euo pipefail

: "${GITHUB_WORKSPACE:?}"

source .venv/bin/activate

CPU_PYTEST_WORKERS="${CPU_PYTEST_WORKERS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# Only the Linux x86-64 report is uploaded. Avoid tracing the other platforms.
coverage=()
if [[ ${RUNNER_OS:-Linux} == Linux && ${RUNNER_ARCH:-X64} == X64 ]]; then
  export COVERAGE_FILE="${GITHUB_WORKSPACE}/.coverage.cpu"
  coverage=(--cov=tmol --cov=tmol_core --cov-report=)
fi
CUDA_VISIBLE_DEVICES="" pytest -p no:rerunfailures -ra --durations=25 \
  -n "${CPU_PYTEST_WORKERS}" --dist=worksteal "${coverage[@]}" \
  --junitxml="${GITHUB_WORKSPACE}/testing.cpu.junit.xml" -k "not cuda" \
  . .github/scripts

# Report from the checkout root so identical basenames keep their package paths.
if (( ${#coverage[@]} )); then
  python -m coverage xml -o "${GITHUB_WORKSPACE}/coverage.cpu.xml"
fi
