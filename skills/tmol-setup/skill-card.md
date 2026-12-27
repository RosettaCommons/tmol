# Skill Card

## Description

`tmol-setup` selects and verifies a compatible TMol CPU or CUDA installation
for PyTorch and JAX, including release wheels, editable source builds, JAX
wheel builds, and JIT extension loading.

## Owner and license

TMol maintainers. BSD-3-Clause; see the repository `LICENSE`.

## Requirements

Python 3.12+ and a supported platform; PyTorch 2.11+ for the PyTorch backend
or JAX for the Torch-free JAX backend. Source builds use the checkout's
`tmol-core` wheel, CMake, and (for PyTorch) PyTorch 2.14+ headers. Source and
JIT builds need Ninja and a C++ compiler; CUDA builds additionally need `nvcc`.

## Risks and mitigations

- Binary tags follow Python/platform; optional operators follow the CUDA major.
  Production wheels use the stable PyTorch ABI (2.11+). The
  skill inspects these before selecting a wheel.
- Source builds can consume substantial CPU, memory, and time. The skill exposes
  `MAX_JOBS` and does not install system toolchains without authorization.
- JIT caches can hide stale builds. The skill records the loading mode and uses
  a fresh cache when validating changed native sources.

## References and output

References: `docs/installation.md`, `docs/jax.md`, and
`docs/user_guide/development.md`.

Output: a working import, reported TMol/backend/CUDA versions, device
availability, and a bounded test result. Installation may modify only the
selected Python environment and explicitly chosen build/cache directories.

## Skill version

1.2.0 (2026-12)
