---
name: tmol-setup
description: >
  Install and verify TMol on CPU or CUDA for PyTorch and JAX. Use for wheel
  selection, source or editable builds, JAX wheel builds and verification, AOT
  versus JIT extension loading, PyTorch/CUDA compatibility, and import or
  compiler failures. Do not use for scoring or modeling once an installation
  already works.
allowed-tools: Bash, Read, Write, AskUserQuestion
license: BSD-3-Clause
---

# TMol setup

Produce a verified TMol installation using the least expensive path compatible
with the user's Python, frontend, platform, and device. Run commands from the TMol
repository root only when building a checkout.

Use Python 3.12-3.14. For PyTorch use 2.11+ at runtime and 2.14+ headers
for source builds. JAX needs 0.11.2+ and a compatible jaxlib. Native
source builds need a C++ compiler and CUDA builds also need `nvcc`.

## Select the installation path

1. Check Python, platform, installed frameworks and device availability.
2. Use `tmol-core` for host preparation alone. For PyTorch use `tmol`
   from PyPI or match `tmol[cu12]` or `tmol[cu13]` to `torch.version.cuda`.
3. Use the matrix in `docs/installation.md` for 1.3 candidates. Install
   `tmol-torch`, `tmol-jax` or both together, with the same CUDA extra.
   JAX alone needs no PyTorch. Until publication use matching candidates
   or a source build.
4. For development see `docs/user_guide/development.md` for editable
   PyTorch builds and linked runtime wheels.

## PyTorch source builds

```bash
git clone https://github.com/RosettaCommons/tmol.git
cd tmol
python -m pip install build
python scripts/build_packages.py core --outdir dist/core
python -m pip install dist/core/tmol_core-*.whl -e ".[dev]"
```

For a CPU build without development dependencies, use this final command.

```bash
python -m pip install dist/core/tmol_core-*.whl -e .
```

For an existing PyTorch environment, install the small build dependencies and
use `--no-build-isolation`; see `docs/user_guide/development.md`. Control build
parallelism with `MAX_JOBS` and CUDA compiler parallelism with
`TMOL_NVCC_THREADS` instead of oversubscribing a scheduler allocation.

## JAX source builds

Follow `docs/jax.md#install` to build and install all three wheels with
`python scripts/build_packages.py jax --outdir dist/jax`. For CUDA add
`--cuda` and install the matching JAX CUDA extra.

## PyTorch AOT and JIT loading

Normal wheel installs use ahead-of-time compiled extensions. During kernel
development, force source compilation with:

```bash
TMOL_USE_JIT=1 python -c "import tmol; print(tmol.__version__)"
```

Use `TMOL_JIT_FALLBACK=1` only when the desired behavior is AOT first and JIT
after an AOT load failure. CPU JIT needs a C++ compiler and Ninja; CUDA JIT also
needs a compatible `nvcc`.

## Verify

Run `python -m pip check` outside the source tree. For JAX check the
adapter and the devices independently.

```bash
python -c "import jax, tmol_jax as tmol; print(tmol.__version__, tmol.has_cuda(), jax.devices())"
```

For PyTorch check the installed build and CUDA support.

```bash
python - <<'PY'
import torch
import tmol

print("tmol", tmol.__version__)
print("backends", tmol.available_backends() if hasattr(tmol, "available_backends") else ("torch",))
print("torch", torch.__version__)
print("torch CUDA", torch.version.cuda)
print("TMol CUDA kernels", tmol.has_cuda())
print("CUDA available", torch.cuda.is_available())
print("CPU threads", torch.get_num_threads())
PY
```

For a source checkout, run this test for each installed frontend. For
JAX substitute `jax-cpu` for `torch-cpu`.

```bash
python -m pytest -q tests/scientific/test_public_api.py --backend torch-cpu -k test_default_score_parameters
```

## Failure routing

- Python/platform or CUDA-major mismatch: install a matching wheel rather
  than debugging symbols in an incompatible binary.
- `GLIBCXX_* not found`: use a newer runtime/compiler or build against the host;
  do not copy arbitrary C++ runtime libraries into the package.
- no CUDA compiler: choose CPU-only or install a toolkit whose `nvcc` is
  compatible with the active PyTorch build.
- extension changes not appearing: use a fresh `TORCH_EXTENSIONS_DIR` or rebuild
  the editable install, then record which mode was tested.

Do not modify shell startup files, install system packages, or download large
toolchains unless the user authorized those environment changes.
