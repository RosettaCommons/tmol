#!/usr/bin/env bash
# Test installed wheels outside the checkout with no Torch runtime.
set -euo pipefail

device=${1:?usage: test_jax.sh cpu|cuda}
root=$PWD
dist=${JAX_DIST:-jax-dist}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
py="$work/env/bin/python"
native="$work/native-dist"
case "$device" in
  cpu)
    python -m venv "$work/env"
    builder=$py
    workers=2
    jax_spec=${JAX_SPEC:-jax>=0.11.2}
    export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    if [[ -z "${CXX:-}" ]] && command -v ccache >/dev/null; then
      ccache --max-size="${CCACHE_MAXSIZE:-500M}"
      ccache --zero-stats
      export CCACHE_NOHASHDIR=true
      export CCACHE_BASEDIR="$work"
      export CXX="ccache c++"
    fi
    ;;
  cuda)
    workers=0
    : "${GPU_ALLOC_SENTINEL:?}"
    # shellcheck source=/dev/null
    source .github/ci/gpu_env.sh
    touch_gpu_sentinel
    strip_cuda_compat_from_ld_path
    builder=${JAX_BUILD_PYTHON:-.venv/bin/python}
    native=${JAX_CUDA_DIST:-jax-cuda-dist}
    "$builder" -m venv "$work/env"
    "$builder" -m pip install 'jax>=0.11.2'
    major=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -1)
    case "$major" in
      12|13) jax_spec="jax[cuda$major]>=0.11.2" ;;
      *) echo "CUDA 12 or 13 is required" >&2; exit 1 ;;
    esac
    ;;
  *) echo "Expected cpu or cuda" >&2; exit 1 ;;
esac

"$py" -m pip install --upgrade pip
"$py" -m pip install pytest pytest-cov pytest-xdist 'pytest-benchmark>=5.3.1' 'ipython>=8.0' "$jax_spec"
"$builder" -m pip install build 'setuptools>=77' wheel 'scikit-build-core>=0.12' 'cmake>=3.24,<4' ninja
# The GPU allocation already built both runtimes for the Torch tests.
if [[ $device == cpu ]]; then
  "$builder" scripts/build_packages.py native --outdir "$native"
fi
"$builder" scripts/build_linked.py jax cpu --runtime-dir "$native" --outdir "$native"
adapters=("$native"/tmol_jax_native-*.whl "$native"/tmol_native-*.whl)
manifest_args=(--runtime-wheel "$native"/tmol_native-*.whl)
if [[ $device == cuda ]]; then
  "$builder" scripts/build_linked.py jax "cu$major" --runtime-dir "$native" \
    --outdir "$native" --cuda-architectures "${TMOL_CI_CUDA_ARCHITECTURES:-native}"
  plugin=("$native"/tmol_jax_native_cu"$major"-*.whl)
  adapters+=("${plugin[@]}" "$native"/tmol_native_cu"$major"-*.whl)
  manifest_args+=(--cuda-wheel "${plugin[@]}" --runtime-wheel "$native"/tmol_native_cu"$major"-*.whl)
fi
"$builder" scripts/check_native_abi.py "${adapters[@]}"
"$py" -m pip install "$dist"/tmol_core-*.whl "$dist"/tmol_jax-*.whl "${adapters[@]}"
"$py" -m pip check
"$builder" scripts/jax_release_manifest.py --revision "$(git rev-parse HEAD)" \
  --core-wheel "$dist"/tmol_core-*.whl --wheel "$dist"/tmol_jax-*.whl \
  --native-wheel "$native"/tmol_jax_native-*.whl "${manifest_args[@]}" --output "$work/release.json"

# Only expose test modules, data and reference tables.
destination="$work/source"
mkdir -p "${destination}/tests" "${destination}/tmol/tests"
cp conftest.py "${destination}/"
cp -R tests/*.py tests/core tests/scientific "${destination}/tests/"
cp -R tmol/tests/data "${destination}/tmol/tests/"

export JAX_ENABLE_X64=true
version=$("$py" -I -c 'from importlib.metadata import version; print(version("tmol-jax"))')
(
  cd "$destination"
  COVERAGE_FILE="$work/.coverage" "$py" -I -m pytest -n "$workers" --dist=loadfile \
    --cov=tmol_core --cov=tmol_jax --cov-report= \
    --benchmark-disable --durations=25 --backend "jax-$device" -ra tests
  "$py" -I "$root/scripts/smoke_installed_jax.py" \
    --pdb tmol/tests/data/pdb/1ubq.pdb --version "$version" \
    --device "$device" --expect-no-torch --shared --manifest "$work/release.json"
)

# Remap installed wheel paths only after the isolated tests have finished.
export COVERAGE_FILE="$root/.coverage.jax-$device"
"$py" -I -m coverage combine "$work/.coverage"
"$py" -I -m coverage xml -o "$root/coverage.jax-$device.xml"

if [[ $device == cuda ]]; then
  "$builder" -I scripts/benchmark_scoring.py torch-cuda --save-reference "$work/scoring.npz"
  "$py" -I scripts/benchmark_scoring.py jax-cuda --reference "$work/scoring.npz"
fi
