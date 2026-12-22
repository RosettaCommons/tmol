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

## Quick start

Try the [interactive tutorial in Colab](https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/tutorial/01_tmol_tutorial.ipynb)
with a GPU runtime, or use the
[score playground](https://rosettacommons.github.io/tmol/latest/playground.html)
in your browser without installing anything.

### Install

Use Python 3.12–3.14. For **JAX**, follow the
[JAX build guide](https://rosettacommons.github.io/tmol/latest/jax.html#install).
The published TMol 1.1.0 wheel predates the JAX frontend. Build both frontends
from the same checkout to switch between them.

For **PyTorch** 2.11 or newer, choose one installation. For GPU use, first
install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/) and
check `torch.version.cuda` in Python. Match its major version to the extra.

| Device | Install |
| --- | --- |
| CPU, including Apple silicon | `python -m pip install tmol` |
| NVIDIA GPU with CUDA 12 PyTorch | `python -m pip install "tmol[cu12]"` |
| NVIDIA GPU with CUDA 13 PyTorch | `python -m pip install "tmol[cu13]"` |

GPU extras include CPU support and require a compatible NVIDIA driver.
See [installation and troubleshooting](https://rosettacommons.github.io/tmol/latest/installation.html)
for supported platforms, CPU-only PyTorch and source builds.

### Score a protein

This example downloads ubiquitin from the Protein Data Bank and prints one
weighted score per pose. You can also pass a local PDB or CIF path to
`pose_stack_from_file`.

```python
from io import StringIO

import torch
import tmol
from tmol.io import fetch_cif

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
pose = tmol.pose_stack_from_file(StringIO(fetch_cif("1UBQ")), device=device)
sfxn = tmol.beta2016_score_function(device=device)
score = sfxn.render_whole_pose_scoring_module(pose)
print(score(pose.coords))
```

Reuse the scorer when only coordinates change. Render a new one after packing
or changing the atom layout. The [quickstart](https://rosettacommons.github.io/tmol/latest/quickstart.html)
covers gradients, minimization, repacking, FastRelax and batches.
For predictions from a model, try the
[model input notebook](https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/model_input_example.ipynb).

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
