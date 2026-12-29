#!/usr/bin/env bash
# Run inside the matching manylinux_2_28 image.
set -euo pipefail

python_tag=$1
torch_version=$2
torch_index=$3
cuda_version=${4:-}

unset PYTHONPATH PIP_CONSTRAINT
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1
"/opt/python/cp$python_tag-cp$python_tag/bin/python" -m venv /tmp/tmol-build
export PATH="/tmp/tmol-build/bin:$PATH"
python -m pip install --upgrade pip
# Only headers and shared libraries are needed here. The install jobs exercise
# the repaired wheel with each supported Torch runtime and its dependencies.
python -m pip install --no-deps "torch==$torch_version" --index-url "$torch_index"
python -m pip install 'cmake>=3.24,<4' 'scikit-build-core>=0.10' ninja \
  'packaging>=24.2' 'pybind11>=2.12' auditwheel

if [[ -z $cuda_version ]]; then
  python -m pip wheel . --no-build-isolation --no-deps -w dist \
    -Ccmake.define.TMOL_ENABLE_CUDA=OFF
else
  repo=$(uname -m)
  if [[ $repo == aarch64 ]]; then repo=sbsa; fi
  dnf install -y dnf-plugins-core
  dnf config-manager --add-repo \
    "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/$repo/cuda-rhel8.repo"
  suffix=${cuda_version/./-}
  dnf install -y --nobest "cuda-nvcc-$suffix" "cuda-cudart-devel-$suffix" \
    "cuda-cccl-$suffix" "libcurand-devel-$suffix" "cuda-nvtx-$suffix"

  export CUDA_HOME="/usr/local/cuda-$cuda_version"
  export PATH="$CUDA_HOME/bin:$PATH"
  nvcc --version
  # Bound Ninja parallelism as well as threads per nvcc invocation.
  CMAKE_BUILD_PARALLEL_LEVEL=4 python -m pip wheel "packages/cu${cuda_version%%.*}" \
    --no-build-isolation --no-deps -w dist \
    -Cbuild.verbose=true \
    -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=all \
    -Ccmake.define.CMAKE_CUDA_FLAGS=--compress-mode=size \
    -Ccmake.define.TMOL_NVCC_THREADS=1

  # Require native code for each supported GPU and PTX for the newest.
  mapfile -t supported < <(nvcc --list-gpu-code | sed -n 's/^sm_\([0-9]*\)$/\1/p' | awk '$1 >= 75' | sort -nu)
  test "${#supported[@]}" -gt 0
  cache=$(find build -name CMakeCache.txt -print -quit)
  ninja=$(dirname "$cache")/build.ninja
  expected=""
  for arch in "${supported[@]}"; do
    grep -Fq "arch=compute_$arch," "$ninja"
    expected="${expected:+$expected;}$arch-real"
  done
  grep -Fx "CMAKE_CUDA_ARCHITECTURES:STRING=${expected%-real}" "$cache"
fi

bash scripts/repair_linux_wheel.sh dist
python scripts/check_native_abi.py dist/*.whl
ls -lh dist/
for wheel in dist/*.whl; do
  test "$(wc -c < "$wheel")" -le 100000000
done
