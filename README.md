<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RosettaCommons/tmol/master/docs/_static/brand/tmol-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/RosettaCommons/tmol/master/docs/_static/brand/tmol-logo-light.svg" alt="TMol" width="440">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/tmol/"><img src="https://img.shields.io/pypi/v/tmol.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/tmol/"><img src="https://img.shields.io/pypi/pyversions/tmol.svg" alt="Python versions"></a>
  <a href="https://pypi.org/project/tmol/"><img src="https://img.shields.io/pypi/dm/tmol.svg" alt="PyPI downloads"></a>
  <a href="https://github.com/RosettaCommons/tmol/actions/workflows/ci.yml"><img src="https://github.com/RosettaCommons/tmol/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="https://rosettacommons.github.io/tmol/"><img src="https://github.com/RosettaCommons/tmol/actions/workflows/docs.yml/badge.svg" alt="Documentation"></a>
  <a href="https://codecov.io/gh/RosettaCommons/tmol"><img src="https://codecov.io/gh/RosettaCommons/tmol/graph/badge.svg" alt="Code coverage"></a>
  <a href="https://github.com/RosettaCommons/tmol/blob/master/LICENSE"><img src="https://img.shields.io/github/license/RosettaCommons/tmol.svg" alt="License"></a>
</p>

TMol provides all-atom scoring, packing, minimization, and FastRelax in
PyTorch and JAX. Both frontends support batches of proteins, nucleic acids,
ligands, and complexes on CPU or CUDA, with gradients through coordinate
scoring. On Apple silicon, the PyTorch frontend can offload work to Metal.

[Documentation](https://rosettacommons.github.io/tmol/) ·
[Tutorials](https://rosettacommons.github.io/tmol/latest/examples_index.html) ·
[API reference](https://rosettacommons.github.io/tmol/latest/api_reference.html)

## Install

Use Python 3.12 or newer. For **JAX** alone or alongside PyTorch, follow
the [JAX source build guide](https://rosettacommons.github.io/tmol/latest/jax.html#install).

For **PyTorch** 2.11 or newer, install TMol from PyPI. For GPU use, first
install [PyTorch](https://pytorch.org/get-started/locally/) with the matching
CUDA major, then choose one command:

```bash
python -m pip install tmol          # CPU, including Apple Silicon
python -m pip install "tmol[cu12]"   # CUDA 12-enabled PyTorch
python -m pip install "tmol[cu13]"   # CUDA 13-enabled PyTorch
```

The base package includes the PyTorch API, data and compiled CPU kernels.
GPU extras add `tmol-ops-cu12` or `tmol-ops-cu13` at the same version. GPU use
also needs a compatible NVIDIA driver; pip does not detect GPUs or select a
PyTorch CUDA build.
The [installation guide](https://rosettacommons.github.io/tmol/latest/installation.html)
covers requirements, verification, upgrades, and source builds. TMol wheels work
across supported PyTorch minor versions; no per-Torch wheel selection is needed.

```python
import torch, tmol
print(tmol.__version__, tmol.has_cuda(), torch.cuda.is_available())
```

## Quick start

Score a structure on CPU. With matching CUDA-enabled PyTorch and TMol operators,
use `torch.device("cuda")`:

```python
import torch
import tmol

device = torch.device("cpu")
pose = tmol.pose_stack_from_file("input.pdb", device=device)

score_function = tmol.beta2016_score_function(device=device)
score = score_function.render_whole_pose_scoring_module(pose)
print(score(pose.coords))
```

See the [quickstart](https://rosettacommons.github.io/tmol/latest/quickstart.html) for
scoring, minimization, repacking, FastRelax, batching, and ligand preparation.
The [visual glossary](https://rosettacommons.github.io/tmol/latest/terminology.html) explains
the concepts, and the [score playground](https://rosettacommons.github.io/tmol/latest/playground.html)
lets you rotate a side chain and inspect TMol scores in the browser. The
[tutorials](https://rosettacommons.github.io/tmol/latest/examples_index.html) are
runnable notebooks, each also available in Colab.

## Development

Use the [source build instructions](https://rosettacommons.github.io/tmol/latest/installation.html#build-from-source)
to install the matching core and PyTorch frontend from a checkout.
The [development guide](https://rosettacommons.github.io/tmol/latest/user_guide/development.html#local-setup)
covers native test extensions, tests, benchmarks, and releases. See the
[contributor guide](https://rosettacommons.github.io/tmol/latest/contributor_guide.html)
for code and documentation conventions, or [agent skills](https://github.com/RosettaCommons/tmol/blob/master/skills/README.md)
for reusable coding-agent instructions.

## Citation

If you use TMol in your work, please cite:

> Andrew Leaver-Fay\*, Kieran Didi\*, Jeff Flatten\*, Alex Ford, Guangfeng Zhou,
> Nathaniel Corley, Hahnbeom Park, Maxwell W. Kazman, Rafael I. Brent,
> Joseph Kleinhenz, Henry Solberg, Andrew M. Watkins, Brian Kuhlman, David Baker,
> Frank DiMaio, *tmol: a GPU-accelerated implementation of the Rosetta energy
> function for machine learning*
> (manuscript in preparation).

\* Core contributor.

TMol is available under the terms in [LICENSE](https://github.com/RosettaCommons/tmol/blob/master/LICENSE).
