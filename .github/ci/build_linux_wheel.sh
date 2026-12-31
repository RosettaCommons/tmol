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
git config --global --add safe.directory "$PWD"
python -m pip install 'cmake>=3.24,<4' 'scikit-build-core>=0.12' ninja \
  'packaging>=24.2' 'pybind11>=2.12' auditwheel build 'setuptools>=77' wheel
mode=${5:-adapters}
target=cpu
arches=()
if [[ -n $cuda_version ]]; then
  repo=$(uname -m)
  if [[ $repo == aarch64 ]]; then repo=sbsa; fi
  dnf install -y dnf-plugins-core
  dnf config-manager --add-repo \
    "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/$repo/cuda-rhel8.repo"
  suffix=${cuda_version/./-}
  dnf install -y --nobest "cuda-nvcc-$suffix" "cuda-cudart-devel-$suffix" \
    "cuda-cuobjdump-$suffix" unzip "cuda-cccl-$suffix" "libcurand-devel-$suffix" "cuda-nvtx-$suffix"

  export CUDA_HOME="/usr/local/cuda-$cuda_version"
  export PATH="$CUDA_HOME/bin:$PATH"
  nvcc --version
  target=cu${cuda_version%%.*}
  # Share the exact SM list across all three components. Include PTX for the newest.
  mapfile -t supported < <(nvcc --list-gpu-code | sed -n 's/^sm_\([0-9]*\)$/\1/p' | awk '$1 >= 75' | sort -nu)
  test "${#supported[@]}" -gt 0
  expected=""
  for arch in "${supported[@]}"; do
    expected="${expected:+$expected;}$arch-real"
  done
  arches=(--cuda-architectures "${expected%-real}")
  export CMAKE_ARGS="-DTMOL_NVCC_THREADS=1"
fi

export CMAKE_BUILD_PARALLEL_LEVEL=4
if [[ $mode == runtime ]]; then
  component=native
  if [[ $target != cpu ]]; then
    component="native-$target"
    export NVCC_APPEND_FLAGS=--compress-mode=size
  fi
  python scripts/build_packages.py "$component" --no-isolation --outdir dist "${arches[@]}"
  bash scripts/repair_linux_wheel.sh dist
else
  # Only the Torch headers and libraries are needed on the builder.
  python -m pip install --no-deps "torch==$torch_version" --index-url "$torch_index"
  python -m pip install 'jax>=0.11.2'
  for frontend in torch jax; do
    if [[ $frontend == jax && $target != cpu ]]; then
      export NVCC_APPEND_FLAGS=--compress-mode=size
    fi
    python scripts/build_linked.py "$frontend" "$target" --runtime-dir runtimes \
      --repair --outdir dist "${arches[@]}"
  done
fi
python scripts/check_native_abi.py dist/*.whl
ls -lh dist/
for wheel in dist/*.whl; do
  test "$(wc -c < "$wheel")" -le 100000000
  if [[ -n $cuda_version ]]; then
    # Inspect the packaged image, including kernels outside the CMake build.
    mapfile -t binaries < <(unzip -Z1 "$wheel" | grep -E '/(_C\.|_tmol_cuda|libtmol_plan_cu).*\.so$')
    test "${#binaries[@]}" -eq 1
    unzip -p "$wheel" "${binaries[0]}" > /tmp/tmol-binary.so
    cuobjdump -lelf /tmp/tmol-binary.so > /tmp/cubins
    for arch in "${supported[@]}"; do grep -Fq "sm_$arch." /tmp/cubins; done
    cuobjdump -lptx /tmp/tmol-binary.so > /tmp/ptx
    grep -Fq "sm_${supported[-1]}." /tmp/ptx
  fi
done
