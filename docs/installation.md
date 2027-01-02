# Installation

Use `pip install` or `uv pip install` in a fresh Python 3.12–3.14 environment.

- `pip install tmol` installs the **PyTorch backend only**. It supports CPU
  and Apple silicon Metal offload. For NVIDIA GPUs, see [GPU installation](#gpu-installation).
- `pip install tmol-core` provides [host preparation](shared_core.md#using-the-core-without-a-frontend)
  without PyTorch or JAX.
- For **JAX or both frameworks**, choose a [1.3 install](#choosing-a-frontend-in-1-3).
- `pip install tmol-core tmol-native` adds CPU kernels for standalone scoring,
  [packing and Cartesian relaxation](workflows/packing.md#native-side-chain-sampling-and-rotamers-from-numpy).
  For C++ or CUDA, build the [native example](user_guide/development.md#standalone-whole-pose-pilot)
  from the same revision as the prepared inputs. The interface is private.

## Choosing a frontend in 1.3

For CUDA with PyTorch, [install the matching PyTorch build first](#gpu-installation).
The [JAX CUDA extras](jax.md#install) install the matching JAX dependencies.
Pass one cell to `pip install`. For example, `pip install tmol-torch tmol-jax`
installs both frontends on CPU.

| Target | PyTorch | JAX | Both |
| --- | --- | --- | --- |
| CPU | `tmol-torch` | `tmol-jax` | `tmol-torch tmol-jax` |
| CUDA 12 | `"tmol-torch[cu12]"` | `"tmol-jax[cu12]"` | `"tmol-torch[cu12]" "tmol-jax[cu12]"` |
| CUDA 13 | `"tmol-torch[cu13]"` | `"tmol-jax[cu13]"` | `"tmol-torch[cu13]" "tmol-jax[cu13]"` |

`tmol-torch` is an alias for `tmol`. Use `import tmol` for PyTorch and
`import tmol_jax as tmol` for JAX. Both frontends install matching versions
of the core and shared runtime automatically. Ligand preparation and
noncanonical residue parameterization need no extra packages.

## Requirements

- Python 3.12–3.14. The PyTorch frontend requires PyTorch 2.11 or newer.
  The JAX frontend requires JAX 0.11.2 or newer and a compatible jaxlib.
- AtomWorks 3.1.2 or newer with Biotite 2.0.0 and NumPy 2.1 or newer.
- Linux `x86_64` or `aarch64` with glibc 2.28 or newer, or Apple Silicon with
  macOS 14 or newer. Native Windows and Intel Mac wheels are not provided;
  Windows users can use Linux through WSL2.
- CUDA execution requires Linux, an NVIDIA GPU with compute capability 7.5 or
  newer, a CUDA build of the selected framework and a compatible NVIDIA driver. See
  [driver compatibility](#cuda-driver-errors).

For Python 3.11, TMol 0.3.0 remains available with AtomWorks 3.0 and Biotite 1.6.

TMol wheels include compiled kernels and need no local CUDA toolkit (`nvcc`).
A dependency such as BioTraj can still need a C compiler if it has no wheel
for your platform and Python version. To check before installing, run
`pip install --dry-run --only-binary=:all: tmol` in a fresh
environment. If pip reports a missing BioTraj wheel, use a Python version
with a compatible wheel or install a C compiler and allow source builds.

## CPU-only PyTorch

On Linux, install CPU-only PyTorch first to avoid downloading its CUDA libraries.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install tmol
```

## GPU installation

CUDA extras include CPU support. Use one CUDA major per environment.
For **JAX alone**, the JAX column installs the matching JAX CUDA packages
and TMol kernels. Skip ahead to [verification](#verify-the-installation).

For **PyTorch or both frontends**, install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/)
supported by your driver. Check which runtime PyTorch uses.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

Match the extra to `torch.version.cuda`. Use `pip install "tmol[cu12]"` for
`12.x` or `pip install "tmol[cu13]"` for `13.x`. To include JAX, use the
**Both** column for that CUDA version. If the result is `None`, replace the
CPU build of PyTorch first. A TMol extra cannot switch the installed PyTorch
build. The version in `nvidia-smi` describes driver capability.

## Verify the installation

Run `pip check` or `uv pip check` outside the checkout, then verify each
installed frontend.

### JAX

```python
import jax
import tmol_jax

print(tmol_jax.__version__, tmol_jax.has_cuda(), jax.devices())
```

For GPU execution, check that `tmol_jax.has_cuda()` is true and
`jax.devices("gpu")` lists the intended device. Try [scoring with JAX](jax.md#scoring-minimization-packing-and-fastrelax).

### PyTorch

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

On Apple silicon with macOS 15 or newer, linked Torch and JAX wheels
use the same native Metal runtime as standalone TMol for float32 whole-pose
LJ/LK, electrostatics, hydrogen bonds and LK-ball, including water placement
and coordinate gradients. Large unmasked batches can build neighbors and
score these terms in one Metal command buffer. By default, multithreaded
Torch keeps its persistent MPS inputs and overlaps CPU LK-ball work with
Metal pair scoring. Set `offload=True` to request the shared native path
for supported terms. JAX can also offload unscaled
float32 receptor-grid scores and their coordinate gradients when the
batch is large enough to offset copying the grid. Use
`beta2016_score_function(device="cpu", offload=True)` to try it on smaller
batches, or `offload=False` for strict CPU execution, including packing
and relaxation with that score function. In JAX and standalone packing,
`offload=True` also enables Metal for large pages of fused, weighted
float32 LJ/LK and electrostatic rotamer energies. Smaller pages and
JAX transformations stay on CPU. In JAX, this setting also selects
Metal annealing when available. The default JAX annealer keeps
its CPU proposal stream so seeded packing remains reproducible. JAX keeps
its arrays on the CPU and needs neither PyTorch nor a JAX Metal plugin.
Set `TMOL_MPS_OFFLOAD=0`
before rendering to disable automatic Apple GPU work process-wide.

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
pip install --upgrade "tmol-torch[cu13]" "tmol-jax[cu13]"
pip check
```

For PyTorch alone, `pip install --upgrade "tmol[cu13]"` still works.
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
bootstrap installs TMol 1.2.0 with the matching `cu12` or `cu13`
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
pip install "torch>=2.14" "scikit-build-core>=0.10" "cmake>=3.24,<4" "pybind11>=2.12" ninja packaging build
python scripts/build_packages.py core --outdir dist/core
pip install --no-build-isolation dist/core/tmol_core-*.whl -e .
```

Build optional GPU operators with a CUDA toolkit of the requested major and
CUDA-enabled build-time PyTorch:

```bash
pip install --no-build-isolation ./packages/cu13
# Or, with a CUDA 12 toolkit:
pip install --no-build-isolation ./packages/cu12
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
pip install --force-reinstall --no-deps dist/core/tmol_core-*.whl
pip check
```

<span id="linux-runtime-notes"></span>

## Troubleshooting

### CUDA driver errors

The CUDA wheels contain compressed device code. Use a driver from CUDA 12.4
or later that also supports the CUDA runtime of each installed framework.
See NVIDIA's [compression restriction](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/#cmdoption-compress-mode).
An older driver can expose the GPU to a framework but fail when TMol launches a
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
`pip check` reports that cuSPARSELt is unsupported. If you encounter
this error, use the metadata repair supplied with the
[TMol release](https://github.com/RosettaCommons/tmol/releases):

```bash
curl -fLO https://github.com/RosettaCommons/tmol/releases/download/v0.2.0/repair_cuda13_arm64_metadata.py
python repair_cuda13_arm64_metadata.py
pip check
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
