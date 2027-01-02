<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RosettaCommons/tmol/master/docs/_static/brand/tmol-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/RosettaCommons/tmol/master/docs/_static/brand/tmol-logo-light.svg" alt="TMol" width="440">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.21857"><img src="https://img.shields.io/badge/arXiv-2611.21857-b31b1b.svg" alt="arXiv"></a>
  <a href="https://pypi.org/project/tmol/"><img src="https://img.shields.io/pypi/v/tmol.svg" alt="PyPI version"></a>
  <a href="https://pypi.org/project/tmol/"><img src="https://img.shields.io/pypi/pyversions/tmol.svg" alt="Python versions"></a>
  <a href="https://pepy.tech/projects/tmol"><img src="https://static.pepy.tech/badge/tmol" alt="PyPI downloads"></a>
  <a href="https://github.com/RosettaCommons/tmol/actions/workflows/ci.yml?query=branch%3Amaster+event%3Apush"><img src="https://github.com/RosettaCommons/tmol/actions/workflows/ci.yml/badge.svg?branch=master&event=push" alt="CI status"></a>
  <a href="https://rosettacommons.github.io/tmol/"><img src="https://github.com/RosettaCommons/tmol/actions/workflows/docs.yml/badge.svg?branch=master" alt="Documentation"></a>
  <a href="https://app.codecov.io/gh/RosettaCommons/tmol"><img src="https://codecov.io/gh/RosettaCommons/tmol/branch/master/graph/badge.svg" alt="Code coverage"></a>
  <a href="https://github.com/RosettaCommons/tmol/blob/master/LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-blue.svg" alt="License"></a>
</p>

TMol provides all-atom scoring, packing, minimization, FastRelax and ligand
placement in PyTorch and JAX. Both frontends support batches of
proteins, nucleic acids, ligands and complexes on CPU or CUDA, with gradients
through coordinate scoring. PyTorch also supports genetic-algorithm docking.

[Paper](https://arxiv.org/abs/2611.21857) ·
[Documentation](https://rosettacommons.github.io/tmol/) ·
[Tutorials](https://rosettacommons.github.io/tmol/latest/examples_index.html) ·
[API reference](https://rosettacommons.github.io/tmol/latest/api_reference.html)

## Quick start

Try the [interactive tutorial in Colab](https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/tutorial/01_tmol_tutorial.ipynb)
with a GPU runtime, or explore the
[score playground](https://rosettacommons.github.io/tmol/latest/playground.html)
in your browser without installing anything.

### Install

Use `pip install` or `uv pip install` in a fresh Python 3.12–3.14 environment.

- `pip install tmol` installs the **PyTorch backend only**.
- `pip install tmol-core` provides [host preparation](https://rosettacommons.github.io/tmol/latest/shared_core.html#using-the-core-without-a-frontend)
  without PyTorch or JAX.
- `pip install tmol-core tmol-native` adds CPU scoring, [repacking and Cartesian relaxation](https://rosettacommons.github.io/tmol/latest/workflows/packing.html#native-side-chain-sampling-and-rotamers-from-numpy)
  without either frontend. The [standalone C++ and CUDA example](https://rosettacommons.github.io/tmol/latest/user_guide/development.html#standalone-whole-pose-pilot)
  uses a private interface and requires matching source revisions.

For PyTorch on NVIDIA GPUs, install [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/)
first. Match `torch.version.cuda` with `pip install "tmol[cu12]"` or
`pip install "tmol[cu13]"`.

**TMol 1.3** adds `tmol-torch` as an alias for `tmol` and `tmol-jax` for JAX
without PyTorch. For custom builds, see the
[JAX source build instructions](https://rosettacommons.github.io/tmol/latest/jax.html#source-build-with-embedded-kernels).
Pass one cell to `pip install`, for example `pip install tmol-torch tmol-jax`.

| Target | PyTorch | JAX | Both |
| --- | --- | --- | --- |
| CPU | `tmol-torch` | `tmol-jax` | `tmol-torch tmol-jax` |
| CUDA 12 | `"tmol-torch[cu12]"` | `"tmol-jax[cu12]"` | `"tmol-torch[cu12]" "tmol-jax[cu12]"` |
| CUDA 13 | `"tmol-torch[cu13]"` | `"tmol-jax[cu13]"` | `"tmol-torch[cu13]" "tmol-jax[cu13]"` |

CUDA extras include CPU support and require a compatible NVIDIA driver.
Both frontends install the same shared runtime automatically. See the
[installation guide](https://rosettacommons.github.io/tmol/latest/installation.html)
for platform requirements and verification.

### Score a protein

Download ubiquitin or use your own PDB or mmCIF file.

```bash
curl -fL https://files.rcsb.org/download/1UBQ.pdb -o 1ubq.pdb
```

Choose one import. The same calls return one score per pose in either framework.

```python
import tmol                  # PyTorch
# import tmol_jax as tmol    # JAX

device = "cpu"  # NVIDIA GPU: "cuda" for PyTorch, "gpu:0" for JAX
pose = tmol.pose_stack_from_file("1ubq.pdb", device=device)
sfxn = tmol.beta2016_score_function(device=device)
score = sfxn.render_whole_pose_scoring_module(pose)
print(score(pose.coords))
```

On Apple silicon with macOS 15 or newer, both frontends can accelerate
eligible CPU workloads with Metal while keeping arrays on the CPU. Use
`tmol.beta2016_score_function(device="cpu", offload=False)` for strict CPU execution.

In 1.3, `energies, gradients = tmol.score_and_grad(score, pose.coords)`
works with either import. Reuse the scorer when only coordinates change.
Render a new one after packing or changing atom layout. See the
[quickstart](https://rosettacommons.github.io/tmol/latest/quickstart.html) for
gradients, minimization, repacking, FastRelax, and batching, or the
[model input notebook](https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/model_input_example.ipynb)
for scoring model predictions.

### Choose the fastest workflow

| Task | Entry point | Guide |
| --- | --- | --- |
| Live full-atom scoring, gradients, and CUDA graph replay | `beta2016_score_function` + `render_whole_pose_scoring_module` | [Scoring and analysis](https://rosettacommons.github.io/tmol/latest/user_guide/scoring.html) |
| Heavy-atom scoring & ML dataset training (PyTorch + JAX) | `EnergyTensorPlan` / `EnergyTensorStore` | [Fixed-topology energy batches](https://rosettacommons.github.io/tmol/latest/workflows/tensor_energy.html) |
| Repeated OptH on a live `PoseStack` | `PreparedOptHTask` + `pack_rotamers` | [Reusing OptH preparation](https://rosettacommons.github.io/tmol/latest/workflows/prepared_opth.html) |
| Side-chain packing, minimization, and FastRelax | `pack_rotamers`, `run_cart_min`, `run_kin_min`, `fast_relax` | [Packing](https://rosettacommons.github.io/tmol/latest/workflows/packing.html) · [Optimization](https://rosettacommons.github.io/tmol/latest/user_guide/optimization.html) |
| Ligand placement and torsion sampling (PyTorch, JAX or NumPy) | `LigandAligner.dock`, `LigandTorsions` | [Rigid placement](https://rosettacommons.github.io/tmol/latest/workflows/ligand_docking.html#rigid-placement) · [Torsions](https://rosettacommons.github.io/tmol/latest/workflows/ligand_docking.html#sampling-ligand-torsions) |
| Genetic-algorithm docking (PyTorch) | `GridBackend` + `run_docking` | [Ligand docking](https://rosettacommons.github.io/tmol/latest/workflows/ligand_docking.html) |
| Torch-free JAX or dual-install switching | `import tmol_jax as tmol` / `with tmol.use_backend("jax"):` | [JAX frontend](https://rosettacommons.github.io/tmol/latest/jax.html) |
| C++ or CUDA execution on prepared inputs | Private native API, built from the same revision | [Standalone example](https://rosettacommons.github.io/tmol/latest/user_guide/development.html#standalone-whole-pose-pilot) |

## Development

Follow the [source build instructions](https://rosettacommons.github.io/tmol/latest/installation.html#build-from-source)
to install `tmol-core` and `tmol` from a checkout. See the
[development guide](https://rosettacommons.github.io/tmol/latest/user_guide/development.html#local-setup)
for native tests, benchmarks, and releases, the
[contributor guide](https://rosettacommons.github.io/tmol/latest/contributor_guide.html)
for conventions, and [agent skills](https://github.com/RosettaCommons/tmol/blob/master/skills/README.md)
for reusable coding-agent instructions.

## Citation

If you use TMol in your work, please cite our [manuscript](https://arxiv.org/abs/2611.21857):

> Andrew Leaver-Fay\*, Kieran Didi\*, Jeff Flatten\*, Alex Ford, Guangfeng Zhou,
> Nathaniel Corley, Hahnbeom Park, Maxwell W. Kazman, Rafael I. Brent,
> Joseph Kleinhenz, Henry Solberg, Andrew M. Watkins, Brian Kuhlman, David Baker,
> Frank DiMaio.
> *[tmol: a GPU-accelerated implementation of the Rosetta energy function for machine learning](https://arxiv.org/abs/2611.21857)*.
> arXiv:2611.21857 (2026).

\* Core contributor.

```bibtex
@misc{leaverfay2026tmol,
  title         = {tmol: a GPU-accelerated implementation of the Rosetta energy function for machine learning},
  author        = {Andrew Leaver-Fay and Kieran Didi and Jeff Flatten and Alex Ford and Guangfeng Zhou and Nathaniel Corley and Hahnbeom Park and Maxwell W. Kazman and Rafael I. Brent and Joseph Kleinhenz and Henry Solberg and Andrew M. Watkins and Brian Kuhlman and David Baker and Frank DiMaio},
  year          = {2026},
  eprint        = {2611.21857},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.21857},
  url           = {https://arxiv.org/abs/2611.21857},
}
```

TMol is available under the terms in [LICENSE](https://github.com/RosettaCommons/tmol/blob/master/LICENSE).
