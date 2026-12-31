#!/usr/bin/env bash
# Build an editable CPU-only tmol package on a GitHub-hosted runner.
set -euo pipefail

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip uv
if [ "$(uname -s)" = Darwin ]; then
  # PyPI supplies the native Apple Silicon build; the PyTorch CPU index is
  # specific to Linux and Windows.
  uv pip install torch
else
  uv pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
if [ "$(uname -m)" = aarch64 ]; then
  # biotraj has no Linux aarch64 wheel, and its sdist omits both build
  # requirements and VCS version metadata. Build the matching tag explicitly.
  uv pip install numpy Cython hatchling hatch-vcs
  uv pip install --no-build-isolation \
    'biotraj @ git+https://github.com/biotite-dev/biotraj.git@v1.2.2'
fi
uv pip install 'cmake>=3.24,<4' 'scikit-build-core>=0.12' ninja \
  'packaging>=24.2' 'pybind11>=2.12' build 'setuptools>=77' wheel

core_dist=$(mktemp -d)
trap 'rm -rf "${core_dist}"' EXIT
python scripts/build_packages.py core --no-isolation --outdir "${core_dist}"

runtime_dir=${RUNNER_TEMP:-"$core_dist"}/linked-cpu
python scripts/build_packages.py native --no-isolation --outdir "$runtime_dir"
uv pip install --no-deps "$runtime_dir"/tmol_native-*.whl
library=$(python -c 'from importlib.metadata import distribution
d = distribution("tmol-native")
lib, = [d.locate_file(p) for p in d.files if p.name.startswith("libtmol_plan.")]
print(lib)')
cmake_args=(-Ccmake.define.TMOL_ENABLE_CUDA=OFF "-Ccmake.define.TMOL_PLAN_CPU_LIBRARY=$library")
if command -v ccache >/dev/null; then
  ccache --max-size="${CCACHE_MAXSIZE:-750M}"
  ccache --zero-stats
  cmake_args+=(
    -Ccmake.define.CMAKE_CXX_COMPILER_LAUNCHER=ccache
  )
fi
extras="${TMOL_INSTALL_EXTRAS:-dev}"
build_jobs="${MAX_JOBS:-4}"
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-${build_jobs}}" \
  MAX_JOBS="${build_jobs}" uv pip install --find-links "${core_dist}" \
  --no-build-isolation-package tmol -e ".[${extras}]" \
  "${cmake_args[@]}"
