# Development

For platform support, see {doc}`installation </installation>`. For JAX alone,
follow the [JAX source build](../jax.md#source-build-with-embedded-kernels).

## Local setup

The PyTorch development build defaults to CPU. Use a C++17 compiler for
production extensions and C++20 for tests and JIT with recent PyTorch.
CUDA builds also need `nvcc`.

```bash
git clone https://github.com/RosettaCommons/tmol.git
cd tmol
pip install "torch>=2.14" "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging build
python scripts/build_packages.py core --outdir dist/core
pip install --no-build-isolation dist/core/tmol_core-*.whl -e ".[dev]" \
  -Ccmake.define.TMOL_BUILD_TESTS=ON
```

After editing `tmol_core/` or switching branches,
[refresh the core wheel](../installation.md#refresh-the-core-wheel).

TMol locates PyTorch and pybind11 through the active Python interpreter.
Production extensions use PyTorch 2.14+ headers to target the stable C ABI
in PyTorch 2.11+. Test-only and JIT extensions use the local PyTorch C++ API.
Rebuild them when changing PyTorch versions.

## Build extensions

TMol builds extensions with CMake through `scikit-build-core`.

```bash
# Production extensions
pip install --no-build-isolation -e .

# Include test-only C++/CUDA extensions
pip install --no-build-isolation -e ".[dev]" \
  -Ccmake.define.TMOL_BUILD_TESTS=ON

# CUDA development build, including GPU test helpers
pip install --no-build-isolation -e ".[dev]" -Ccmake.define.TMOL_ENABLE_CUDA=ON \
  -Ccmake.define.TMOL_BUILD_TESTS=ON -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="80;90"

# Separate distribution containing only CUDA operators
pip wheel --no-build-isolation --no-deps ./packages/cu13

# Control parallelism
MAX_JOBS=4 pip install --no-build-isolation -e . -Ccmake.define.TMOL_NVCC_THREADS=2
```

Build settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CMAKE_CUDA_ARCHITECTURES` | `native` | `native` compiles only for GPUs visible at configure time. `all` emits SASS for every sm_75+ target reported by `nvcc --list-gpu-code`, plus PTX for the newest target. Release builds pass an explicit architecture list. |
| `TMOL_BUILD_TESTS` | `OFF` | Build test-only extensions. |
| `TMOL_NVCC_THREADS` | `4` | Threads per `nvcc` invocation. |
| `TMOL_ENABLE_CUDA` | `OFF` | Enable CUDA in a development build; CUDA operator packages enable it automatically. |
| `TMOL_ENABLE_MPS` | `ON` on Apple | Build the Metal (MPS) kernels that CPU scoring offloads to the Apple GPU. Shaders compile at runtime, so no Metal toolchain is needed. |
| `TMOL_STABLE_HEADERS` | build-time Torch include directory | Optional PyTorch 2.14+ headers when testing production modules against an older runtime; test helpers retain that runtime's headers. |
| `MAX_JOBS` | auto | Maximum parallel build jobs. |

## Extension loading

PyTorch loads ahead-of-time (AOT) extensions by default. In 1.3 release
wheels the adapters link to a [shared runtime](#testing-shared-runtime-wheels)
installed automatically. Direct source builds embed kernels by default.
Just-in-time (JIT) builds compile on first use through `torch.utils.cpp_extension`.

Environment variables:

| Variable | Effect |
| --- | --- |
| `TMOL_USE_JIT=1` | Force JIT mode. |
| `TMOL_JIT_FALLBACK=1` | Try AOT first, then JIT if AOT is unavailable. |

JIT mode requires a source checkout and build tools.
On Linux, the JIT loader detects PyTorch's OpenMP CPU backend and propagates
the corresponding compiler and linker flags, so `at::parallel_for` has the
same thread behavior as the CMake-built extension. `OMP_NUM_THREADS` and
`torch.set_num_threads()` therefore apply consistently in both modes.

## Tests

Write a [shared scientific test](../shared_core.md#writing-a-shared-test)
in `tests/scientific/` to exercise each selected frontend and device.
Keep framework-independent checks in `tests/core/`, PyTorch internals in
`tmol/tests/` and packaging checks in `tests/release/`.

```bash
# Run shared tests on both CPUs or select one frontend across devices
pytest tests/core tests/scientific --backend torch-cpu,jax-cpu
pytest tests/core tests/scientific --backend torch
pytest tests/core tests/scientific --backend jax

# Inspect the cases generated for one module
pytest tests/scientific/test_scoring_and_ad.py --collect-only -q

# Include PyTorch internals and collect coverage from all three packages
pytest tests tmol/tests --cov=tmol --cov=tmol_core --cov=tmol_jax --junitxml=results.xml

# Benchmarks
pytest --benchmark-enable --benchmark-only --benchmark-max-time=.1
```

The `--backend` option selects scientific tests. PyTorch internals use
their own device fixtures. A JAX-only run excludes `tmol/tests/` from
repository discovery. Use `-rs` for skip reasons and `-m slow` to select
the slow checks omitted by default.

## Containers

Both recipes use the PyTorch 2.15 CUDA 13.2 development image. They install
the build and test dependencies, leaving TMol itself in your checkout.
Run the commands for your container engine from the repository root.

Docker:

```bash
docker build -t tmol-dev -f containers/docker/tmol-dev.Dockerfile .
docker run --gpus all -it -v "$PWD:/tmol_host" --entrypoint bash tmol-dev
```

Apptainer:

```bash
apptainer build tmol-dev.sif containers/apptainer/tmol-dev.def
apptainer shell --nv --bind "$PWD:/tmol_host" --pwd /tmol_host tmol-dev.sif
```

Inside either container, use a writable environment that can see the image's
dependencies. In `/tmol_host`, run

```bash
uv venv --seed --system-site-packages --python /usr/bin/python build/container-venv
source build/container-venv/bin/activate
python scripts/build_packages.py core --outdir dist/core
pip install --no-build-isolation dist/core/tmol_core-*.whl -e ".[dev]" \
  -Ccmake.define.TMOL_BUILD_TESTS=ON -Ccmake.define.TMOL_ENABLE_CUDA=ON
```

To build for CPU only, set `TMOL_ENABLE_CUDA=OFF` in the last command.
For later sessions, activate the same environment from `/tmol_host`.

## CI

GitHub Actions runs linting, the Linux x86-64, Linux aarch64, and Apple Silicon
CPU suites, and CPU documentation builds on hosted runners for every PR and
master push. Maintainers with repository write access can request CUDA tests,
benchmarks, and tutorial smoke tests on the self-hosted DIGS runner from
Actions → CI → Run workflow, selecting the branch to validate and enabling
`gpu`, or with `gh workflow run ci.yml --ref <branch> -f gpu=true`. Ordinary
CI does not wait for a GPU allocation; a manually requested GPU run must pass
its CUDA lane. The Wheel smoke test workflow also exercises installed CUDA
wheels when dispatched manually. Release publication always requires CUDA
wheel scoring. PR docs builds upload rendered HTML artifacts; same-repository PRs also
publish previews under the Pages site.

## Native interface

Operators register directly with PyTorch's stable dispatcher. Python autograd
owns differentiation and saved-variable version checks; saved tensors cross the
boundary in batches. Native allocations, dispatch, streams, and generator access
use the stable C API. PyTorch 2.14+ provides direct Python tensor interop; older
runtimes exchange real tensor handles through a private stable operator. Neither
path copies tensor storage. Whole-pose scoring groups eligible precomputed
coordinate derivatives into one autograd context and CUDA reduction. This path
checks that static tensors are frozen before skipping per-term gradient queries;
custom Python wrappers, hooks, trainable parameters, and weighted/parallel execution
retain their ordinary differentiation paths. The engine schedules remaining
term graphs directly, without a nested backward call. Saved derivatives stay
under PyTorch's saved-variable ownership; CUDA reduction receives the entire
tensor list through one native dispatcher call on every supported runtime.
New native operations must preserve this boundary.
`scripts/check_native_abi.py` catches accidental C++ ABI imports and unversioned
Linux C++ runtime imports. Production uses C++17 to retain the manylinux floor.
CUDA packing draws phase seeds through Torch's public dispatcher rather than
accessing `CUDAGeneratorImpl`; fixed seeds remain reproducible, but trajectories
can differ from releases before this refactor.

### Standalone whole-pose pilot

Use the same checkout for `tmol-core`, the native runtime and the C++ client.
The fixture builder reads 1UBQ, resolves residues and missing atoms, and
prepares beta2016 tables using NumPy and the CPU library. Neither Torch
nor JAX is needed. The private interface in `native/plan.h` accepts trusted
contiguous arrays. The fixture format is only for testing one build.

```bash
cmake -S native -B build/plan -DCMAKE_BUILD_TYPE=Release \
  -DTMOL_PLAN_FIXTURE=/tmp/tmol-ubq.bin
cmake --build build/plan
ext=so
if [ "$(uname)" = Darwin ]; then ext=dylib; fi
PYTHONPATH=. python tests/native/prepare_fixture.py /tmp/tmol-ubq.bin \
  --library "build/plan/libtmol_plan.$ext"
ctest --test-dir build/plan -V
```

With the matching `tmol-native` wheel installed, omit `--library` to use
the packaged CPU runtime. To link the C++ clients against that same
binary without recompiling the runtime, pass its path to CMake as well.

```bash
runtime=$(python -c 'from tmol_core._native import runtime_path; print(runtime_path())')
cmake -S native -B build/client -DCMAKE_BUILD_TYPE=Release \
  -DTMOL_PLAN_LIBRARY="$runtime" -DTMOL_PLAN_FIXTURE=/tmp/tmol-ubq.bin
cmake --build build/client
ctest --test-dir build/client --output-on-failure
```

Add `--check-torch` to the fixture builder in a Torch environment to
compare the initial and perturbed energies and gradients. The host builder
accepts unpadded structures with known residue parameters and rebuildable
missing atoms. It resolves terminal and metal-donor variants, including
virtual sites on ions and metal clusters. It skips hydrogen optimization.
The separate
[packing example](../workflows/packing.md) builds sparse rotamer energies
from the structure and passes them to a standalone C++ annealer.

The `prepared_optimizer` test runs an L-BFGS history update, search direction
and Armijo step on caller-owned buffers. See `tests/native/optimizer_consumer.cpp`
for a standalone CPU and CUDA example. The caller supplies objective values
and gradients and controls the iteration loop.

For CUDA configure a separate build directory with `-DTMOL_PLAN_CUDA=ON`
and an explicit target such as `-DCMAKE_CUDA_ARCHITECTURES=86`. To reuse a
prebuilt GPU runtime, set `TMOL_PLAN_LIBRARY` to the absolute path of
`libtmol_plan_cu12.so` or `libtmol_plan_cu13.so` matching the toolkit major.
Use `runtime_path("cu12")` or `runtime_path("cu13")` for the installed path.
Keep the CPU runtime for Python preparation. The CUDA client
uploads constants once. It borrows inputs and uses caller-owned outputs,
scratch and a nondefault stream. Keep all buffers alive until completion.
Use one plan and scratch allocation per concurrent call. The test changes
coordinates and checks an energy, a gradient and CUDA graph replay. This
is a host entry point for enqueuing kernels on a stream.

To compare both adapters against this library in a local development
build, pass the absolute path to the matching library as the CMake cache
variable `TMOL_PLAN_CPU_LIBRARY` or `TMOL_PLAN_CUDA_LIBRARY` for Torch,
and as the corresponding environment variable for the JAX native build.
The adapter passes its current executor or stream into the same scoring
implementation as the standalone client. Absolute library paths are for
local builds only. Use relative paths for release wheels. Unset the
variables and clear the corresponding CMake cache entries for ordinary
builds. Verify the loaded library paths and compare
`scripts/benchmark_scoring.py --shared-api` with the original build using
the same saved reference and thread settings.

### Testing shared runtime wheels

The 1.3 release workflow builds one runtime per platform and target, then
links both frameworks and every Python version to those same wheels.
The runtime ABI is private to the release. Build candidates in a fresh directory
with the native build dependencies installed. The CPU example needs pip, build, packaging,
setuptools, wheel, scikit-build-core, CMake, Ninja, pybind11 and the
headers for the requested frameworks. For JAX alone skip the Torch alias
and adapter. For Torch alone build `core` in place of `jax-python` and
skip the JAX adapter.

```bash
out=dist/linked
python scripts/build_packages.py native --outdir "$out"
python scripts/build_packages.py jax-python --outdir "$out"
python scripts/build_packages.py torch-alias --outdir "$out"
python scripts/build_linked.py torch cpu --runtime-dir "$out" --outdir "$out"
python scripts/build_linked.py jax cpu --runtime-dir "$out" --outdir "$out"
```

For CUDA, keep the CPU wheels and add the matching CUDA ones. This
example uses CUDA 12 and a single SM 86 GPU. Substitute `cu13` for a
CUDA 13 toolkit. Match the architecture list across all three builds.

```bash
python scripts/build_packages.py native-cu12 --cuda-architectures 86 --outdir "$out"
python scripts/build_linked.py torch cu12 --cuda-architectures 86 --runtime-dir "$out" --outdir "$out"
python scripts/build_linked.py jax cu12 --cuda-architectures 86 --runtime-dir "$out" --outdir "$out"
```

Use only a trusted wheelhouse. The builder checks the runtime's platform,
version and staged source hashes. Each adapter declares exact dependencies
and searches for its runtime relative to its installed location. In a clean
environment with the matching framework builds (including JAX's CUDA extra
for JAX on GPU), install the files from this single build together.

```bash
pip install "$out"/*.whl
pip check
```

[Verify each frontend](../installation.md#verify-the-installation) and
check scores and gradients from outside the checkout.
Keep these candidates separate from embedded source builds, which use the
same distribution names. Linked adapters share whole-pose scoring, workspace
sizing, first coordinate derivatives, leaf-atom placement, histidine resolution,
hydrogen completion, general and batched kinematic scans, inverse kinematics,
conformer updates, nucleic acid rotamer topology, grid scoring and annealing.
The Torch adapter also calls the runtime for segmented L-BFGS and Armijo
operations. JAX retains its compiled array loop. Individual score terms and
parts of packing still compile into the adapters.

Release builders pass `--repair` to `build_linked.py`. Repair excludes
the runtime library, then checks the adapter's imports and relative search
path. Install tests verify the actual loaded paths, gradients, both import
orders and removal of either frontend. Use `publish.yml` in validation-only
mode before release. It checks all 52 wheels and three source distributions
before publication. PyPI credentials need access to every distribution.

### Regenerating portable tables

The default YAML, weights and NPZ arrays live under `tmol_core/default`.
The historical Torch archives are source inputs for the conversion
check. With a matching Torch checkout installed, reproduce the portable
tables and compare all files before committing changes.

```bash
python scripts/build_packages.py convert-legacy --outdir build/converted
python scripts/build_packages.py check-export --outdir build/converted
```

### Local component wheels

Run `python scripts/build_packages.py torch-alias` to build a metadata-only
`tmol-torch` that forwards to this version of `tmol`, including `cu12` and
`cu13`. The import stays `tmol`. For a Torch-free install see
{doc}`the JAX wheel instructions </jax>`. The `jax-native-cu12` and
`jax-native-cu13` targets build distinct CUDA adapters. Use the toolkit
matching the target and specify `--cuda-architectures`. Build a single
`jax-native` CPU wheel for both GPU profiles. Install only one CUDA major
in a given environment.

The `native`, `native-cu12` and `native-cu13` targets build platform
wheels containing the runtime, provenance and license files. The release
workflow links against these wheels. Direct source builds can still embed
kernels for development and performance comparisons.

## Releasing

Versioned wheel and sdist publication happens from `v*` tags. The tag version
must match `[project].version` in `pyproject.toml`.

`scripts/release_matrix.py` defines 21 Torch and 21 JAX adapter wheels
across Python 3.12–3.14, seven Python-independent runtime wheels and
three pure Python wheels. Source distributions cover `tmol`, `tmol-core`
and `tmol-jax`. CUDA builds use toolkit 12.8 or 13.0. Recovery requires
the original run's `core-dist`, `sdist`, runtime and adapter artifacts.
Keep the root, CUDA and JAX versions and dependency pins in sync.
The core, alias and runtime packages take their version from the root.

CI audits native wheels for unstable PyTorch C++ imports and tests the **same
binary** against PyTorch 2.11 and 2.14 where CUDA availability permits. It also
checks native scoring/gradients, actual pip resolution through staging indexes,
source metadata, wheel contents, and RECORD hashes before publication.

The `PYPI_API_TOKEN` repository secret needs permission to upload to all
12 projects, including permission to create new projects on first upload.
Publication starts with `tmol-core` and the three `tmol-native` distributions.
Next come `tmol-jax-native`, its two CUDA adapters, and the two `tmol-ops`
CUDA packages. Finally the workflow publishes `tmol-jax`, `tmol` and the
`tmol-torch` alias. Verify public wheel availability and run the installed
CPU smoke tests after publication.

## Code style

TMol uses Black for Python formatting, Flake8 for linting, and clang-format for
C++/CUDA formatting. Public API names follow the
{doc}`style guide </style_guide>`, which pre-commit checks with
`scripts/check_api_style.py`.

```bash
black --check .
black .
flake8
```

Run pre-commit before opening a PR:

```bash
pre-commit run --all-files
```
