# Installation

In a fresh Python 3.12–3.14 environment, choose the package for your workload.

- For **PyTorch**, use `python -m pip install tmol` (or `tmol-torch`) for CPU,
  including Apple silicon. For NVIDIA GPUs, see [GPU installation](#gpu-installation).
- For **JAX or both frameworks**, install `tmol-jax` or both frontends from the
  [matrix below](#choosing-a-frontend-in-1-3) (or use the
  [JAX source build](jax.md#install)).
- For **host preparation only**, use `python -m pip install tmol-core` and
  [import the core directly](shared_core.md#using-the-core-without-a-frontend).
- For **native C++ or CUDA**, build the [standalone example](user_guide/development.md#standalone-whole-pose-pilot)
  from the same revision as the prepared inputs. The interface is private.

## Choosing a frontend in 1.3

For PyTorch GPU support install a compatible PyTorch build first.
The JAX extras install the corresponding JAX CUDA dependencies.

| Target | PyTorch | JAX | Both |
| --- | --- | --- | --- |
| CPU | `python -m pip install tmol-torch` | `python -m pip install tmol-jax` | `python -m pip install tmol-torch tmol-jax` |
| CUDA 12 | `python -m pip install "tmol-torch[cu12]"` | `python -m pip install "tmol-jax[cu12]"` | `python -m pip install "tmol-torch[cu12]" "tmol-jax[cu12]"` |
| CUDA 13 | `python -m pip install "tmol-torch[cu13]"` | `python -m pip install "tmol-jax[cu13]"` | `python -m pip install "tmol-torch[cu13]" "tmol-jax[cu13]"` |

Use `import tmol` for PyTorch and `import tmol_jax as tmol` for JAX.
`tmol-torch` is an alias with no Python modules. Both frontends pull in
matching versions of the core and shared runtime automatically. CUDA
extras include CPU execution. Use one CUDA major per environment. Install
or upgrade both frontends together and run `python -m pip check`.

Ligand preparation and noncanonical residue parameterization need no extra
packages.

## Requirements

- Python 3.12–3.14. The PyTorch frontend requires PyTorch 2.11 or newer.
  The JAX frontend requires JAX 0.11.2 or newer and a compatible jaxlib.
- AtomWorks 3.1.2 or newer with Biotite 2.0.0 and NumPy 2.1 or newer.
- Linux `x86_64` or `aarch64` with glibc 2.28 or newer, or Apple Silicon with
  macOS 14 or newer. Native Windows and Intel Mac wheels are not provided;
  Windows users can use Linux through WSL2.
- For GPU execution: Linux, an NVIDIA GPU with compute capability 7.5 or newer,
  a CUDA build of the selected framework and a compatible NVIDIA driver. See
  [driver compatibility](#cuda-driver-errors).

For Python 3.11, TMol 0.3.0 remains available with AtomWorks 3.0 and Biotite 1.6.

TMol wheels include compiled kernels and need no local CUDA toolkit (`nvcc`).
A dependency such as BioTraj can still need a C compiler if it has no wheel
for your platform and Python version. To check before installing, run
`python -m pip install --dry-run --only-binary=:all: tmol` in a fresh
environment. If pip reports a missing BioTraj wheel, use a Python version
with a compatible wheel or install a C compiler and allow source builds.

## CPU-only PyTorch

On Linux, install CPU-only PyTorch first to avoid downloading its CUDA libraries:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install tmol
```

## GPU installation

For JAX alone, choose the JAX column above and skip the PyTorch steps.
For PyTorch or a combined environment, follow the steps here.

First install CUDA-enabled PyTorch using the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Choose a build supported by your NVIDIA driver, then inspect its CUDA runtime:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Choose the TMol extra from `torch.version.cuda`: `12.x` uses `cu12`, and `13.x`
uses `cu13`. For example, with CUDA 13-enabled PyTorch:

```bash
python -m pip install "tmol[cu13]"
```

Use `"tmol[cu12]"` for CUDA 12. If `torch.version.cuda` is `None`, install a
CUDA-enabled PyTorch build first. Pip does not detect your GPU or replace an
installed CPU build of PyTorch just because a TMol GPU extra is requested.
The CUDA version shown by `nvidia-smi` describes driver capability; it does not
select the TMol backend. TMol selects operators using PyTorch's CUDA major.

## Verify the installation

Run `python -m pip check`, then check each installed frontend.

**JAX** reports both the compiled adapter and the devices that JAX can use.

```python
import jax
import tmol_jax

print(tmol_jax.__version__, tmol_jax.has_cuda(), jax.devices())
```

For GPU execution, check that `tmol_jax.has_cuda()` is true and
`jax.devices("gpu")` lists the intended device. Try [scoring with JAX](jax.md#scoring-minimization-packing-and-fastrelax).

**PyTorch** reports the CUDA version and device availability separately.

```python
import torch
import tmol

print("TMol:", tmol.__version__)
print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda)
print("TMol CUDA operators:", tmol.has_cuda())
print("GPU available:", torch.cuda.is_available())
```

Use `torch.device("cpu")` for CPU execution, including on Apple silicon.
TMol automatically runs selected pair energies, the packer's interaction
graph and simulated annealing on Metal when available. Poses, coordinates
and returned scores stay on the CPU.

Float64 coordinates, gradients with respect to score weights and gradients
through sparse rotamer scores use the CPU scorer. If you also need hooks
or edits on a rendered Metal term, set `TMOL_MPS_OFFLOAD=0` before rendering
and apply them to the CPU term. See {doc}`Scoring </user_guide/scoring>`.

For GPU execution with CUDA, both CUDA checks must be true. Applications
that require a GPU should fail explicitly:

```python
if not (tmol.has_cuda() and torch.cuda.is_available()):
    raise RuntimeError("Install matching TMol/PyTorch CUDA packages and check GPU access")
device = torch.device("cuda")
```

`tmol.has_cuda()` reports compiled capability, not a successful kernel launch or
driver compatibility. Run the {doc}`Quickstart <quickstart>` on your chosen
device to check structure loading, scoring, gradients, and refinement.

## Upgrade or change backends

Upgrade the frontends you use together, keeping the same extra. For a
dual 1.3 installation on CUDA 13, run

```bash
python -m pip install --upgrade "tmol-torch[cu13]" "tmol-jax[cu13]"
python -m pip check
```

For PyTorch alone, `python -m pip install --upgrade "tmol[cu13]"` still works.
Use a fresh environment when switching CUDA majors or returning to CPU.
Changing extras does not remove previously installed GPU packages.
Changing PyTorch minor does not require rebuilding TMol if it meets the
runtime requirements.

For reproducible environments, pin your chosen versions in a requirements or
lock file. The ordinary install commands above select the latest compatible
release.

## Use TMol in another package

Declare `tmol` for PyTorch, `tmol-jax` for JAX in 1.3, or `tmol-core`
for host-only preparation. Applications can forward the `cu12` and `cu13`
extras to their chosen frontend.
Set a minimum TMol version when your application requires a particular API.
Users still choose a compatible PyTorch build; retain runtime capability checks
when GPU execution is required.

## Google Colab and notebooks

Select a GPU runtime in Colab, then run the tutorial's setup cell. The shared
bootstrap installs TMol 1.3.0 with the matching `cu12` or `cu13`
extra and preserves Colab's installed PyTorch. The requirements above still
apply. No Python- or PyTorch-specific wheel URL is needed.

For local tutorials, use an editable {doc}`development installation
<user_guide/development>` with the `docs` extra (`-e ".[docs]"`) for notebook
dependencies and viewers. This also makes the checkout’s fixtures available;
release wheels omit test data. Colab setup downloads the matching release
fixtures automatically.

<span id="from-source"></span>

## Build from source

For JAX alone see the [Torch-free build](jax.md#install). To reproduce the
release layout, [build shared runtime wheels](user_guide/development.md#testing-shared-runtime-wheels).

The PyTorch source build requires PyTorch 2.14+ **build headers**, a C++17 compiler, CMake,
and Ninja. The resulting production binary supports PyTorch 2.11+ at runtime.
A direct Git URL installs only the root project and asks the package index
for its dependencies. For unreleased changes, build the matching `tmol-core`
wheel from the checkout and pass it to pip alongside the root project. If
`dist/core` contains several versions, use the new wheel's exact filename.

```bash
python -m pip install "torch>=2.14" "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging build
python scripts/build_packages.py core --outdir dist/core
python -m pip install --no-build-isolation dist/core/tmol_core-*.whl -e .
```

Build optional GPU operators with a CUDA toolkit of the requested major and
CUDA-enabled build-time PyTorch:

```bash
python -m pip install --no-build-isolation ./packages/cu13
# Or, with a CUDA 12 toolkit:
python -m pip install --no-build-isolation ./packages/cu12
```

The toolkit minor need not match PyTorch's CUDA minor. See
{doc}`Development <user_guide/development>` for compiler requirements,
test extensions, JIT compilation, and build flags.

### Refresh the core wheel

`-e .` makes `tmol` editable. Outside the checkout, Python loads `tmol-core`
from its installed wheel. After you edit `tmol_core/` or switch branches,
pip can keep an older build with the same version. To replace just that
wheel in an existing environment, run these commands from the checkout:

```bash
python scripts/build_packages.py core --outdir dist/core
python -m pip install --force-reinstall --no-deps dist/core/tmol_core-*.whl
python -m pip check
```

<span id="linux-runtime-notes"></span>

## Troubleshooting

### CUDA driver errors

The CUDA wheels contain compressed device code, which requires a driver from
CUDA 12.4 or later, as well as a driver compatible with your PyTorch CUDA
runtime. See NVIDIA's [compression restriction](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#cmdoption-compress-mode).
An older driver can expose the GPU to PyTorch but fail when TMol launches a
kernel, for example with `device kernel image is invalid`. Update the driver
or use a compatible system. Compatibility-library recovery on older drivers
has not been verified.

### CUDA subprocess aborts after backward

If a short-lived Python process computes a valid CUDA gradient and then
aborts during interpreter shutdown, see [issue #756](https://github.com/RosettaCommons/tmol/issues/756).
A PyTorch autograd worker can still be releasing tensors as Python exits.
In the child process, run the backward pass on the calling thread with
[PyTorch’s multithreading context](https://docs.pytorch.org/docs/main/generated/torch.autograd.grad_mode.set_multithreading_enabled.html).

```python
with torch.autograd.set_multithreading_enabled(False):
    loss.backward()
```

This leaves the tensors on CUDA. Keep checking the child’s exit status.

### Linux ARM64 dependency metadata

Some PyTorch builds pin NVIDIA cuSPARSELt wheels whose internal platform tag
is `manylinux2014_sbsa` instead of `aarch64`. Installation succeeds, but
`python -m pip check` reports that cuSPARSELt is unsupported. If you encounter
this error, use the metadata repair supplied with the
[TMol release](https://github.com/RosettaCommons/tmol/releases):

```bash
curl -fLO https://github.com/RosettaCommons/tmol/releases/download/v0.2.0/repair_cuda13_arm64_metadata.py
python repair_cuda13_arm64_metadata.py
python -m pip check
```

This deliberately versioned repair verifies known library hashes and ARM64
headers before correcting metadata; it leaves native code and versions intact
and refuses unknown files. Repeat it after reinstalling an affected NVIDIA
package. Do not independently upgrade cuSPARSELt against PyTorch's exact pins.

### C++ runtime errors

If importing TMol reports `GLIBCXX_* not found`, use a newer system C++ runtime
or a recent container image. A source build against your system libraries is
another option; follow the build instructions above. JIT development also needs
a source checkout and build tools; setting an environment variable alone does
not repair an installed wheel.
