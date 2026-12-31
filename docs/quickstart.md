# Quickstart

Load a protein, inspect its score, change its side chains, and relax it in PyTorch.
For the same workflow in JAX, see {doc}`jax`.
The examples share the same `pose`, `device`, and `sfxn`.
For an interactive introduction, try the {doc}`score playground <playground>`.

## Install and load a protein

This example uses the PyTorch frontend. For [CPU-only PyTorch](installation.md#cpu-only-pytorch)
or [CUDA](installation.md#gpu-installation), follow the installation guide first.

```bash
pip install tmol
curl -fL https://files.rcsb.org/download/1UBQ.pdb -o 1ubq.pdb
```

The example selects CUDA when available and otherwise uses CPU.

```python
import torch
import tmol
from tmol import file_from_pose_stack, pose_stack_from_file, beta2016_score_function

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
pose = pose_stack_from_file("1ubq.pdb", device=device)
sfxn = beta2016_score_function(device=device)
scorer = sfxn.render_whole_pose_scoring_module(pose)
```

A {ref}`PoseStack <glossary-posestack>` holds one or more molecular systems.
The rendered scorer is reusable while only their coordinates change.

## Score and inspect contributions

```python
score = scorer(pose.coords)
contributions = scorer(pose.coords, sum_terms=False)

print("Total:", score.tolist())  # one value per pose
for term, values in zip(sfxn.all_score_types(), contributions):
    print(term.name, values.tolist())
```

The contributions already include the score-function weights. They sum to the
total. See {ref}`score terms <glossary-score-function>` for what each measures.

Use PyTorch autograd to differentiate the sum of energies with respect to
coordinates. This also works for a custom loss and upstream Torch operations.

```python
coords = pose.coords.detach().clone().requires_grad_(True)
scorer(coords).sum().backward()
print(coords.grad.shape)  # [n_poses, n_atoms, 3]
```

In **TMol 1.3**, PyTorch and JAX also share a shortcut for the same
derivative. It returns one energy per pose and a gradient with the
shape, device and dtype of the coordinates.

```python
energies, gradient = tmol.score_and_grad(scorer, pose.coords)
```

## Minimize coordinates

```python
from tmol import run_cart_min

minimized = run_cart_min(pose, sfxn)
print("Before:", scorer(pose.coords).tolist())
print("After:", scorer(minimized.coords).tolist())
file_from_pose_stack(minimized, "minimized.pdb")
```

This optimizes atom positions continuously. Pass `coord_mask` to restrict
movement to selected atoms; see {doc}`masks and constraints <user_guide/optimization>`.

## Repack side chains

{ref}`Repacking <glossary-repacking>` searches side-chain conformations while
keeping the amino-acid sequence fixed.

```python
from tmol import PackerPalette, PackerTask, pack_rotamers, ParameterDatabase
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)

task = PackerTask(pose, PackerPalette())
task.restrict_to_repacking()
task.add_conformer_sampler(
    create_dunbrack_sampler_from_database(ParameterDatabase.get_default(), device=device)
)
task.add_conformer_sampler(FixedAAChiSampler())
task.add_conformer_sampler(IncludeCurrentSampler())
packed = pack_rotamers(pose, sfxn, task)

packed_scorer = sfxn.render_whole_pose_scoring_module(packed)
print(packed_scorer(packed.coords).tolist())
```

Render a new scorer after packing because the output atom layout can change.
See the {ref}`scoring and optimization section </tutorial/01_tmol_tutorial.ipynb#2.-scoring-and-optimization>` for
fixed residues, mutation scans, and residue-level results.

## Combine packing and minimization

{ref}`FastRelax <glossary-fastrelax>` alternates the two operations while
ramping steric repulsion back to its full weight.

```python
from tmol import fast_relax

relaxed = fast_relax(pose, sfxn)
relaxed_scorer = sfxn.render_whole_pose_scoring_module(relaxed)
print(relaxed_scorer(relaxed.coords).tolist())
file_from_pose_stack(relaxed, "relaxed.pdb")
```

This uses Cartesian minimization with all atom coordinates free. For torsion
or jump control, pass `minimizer=KinematicRelaxMinimizer()`, which frees every
torsion and jump, or give it a configured `MoveMap`; see
{doc}`kinematic optimization <user_guide/optimization>`.

## Score a batch

```python
from tmol import PoseStackBuilder

batch = PoseStackBuilder.from_poses([pose, minimized], device=device)
batch_scorer = sfxn.render_whole_pose_scoring_module(batch)
with torch.no_grad():
    scores = batch_scorer(batch.coords)
print(scores.tolist())
```

Group similarly sized systems to reduce padding. The same code runs on CUDA
when the inputs and score function are on that device.
See the {ref}`how-to guide </tutorial/01_tmol_tutorial.ipynb#1.-basics>` for timing and memory.

## Load a protein–ligand complex

Use mmCIF to retain ligand bond information. This example downloads 3PTB.
Score with the extended parameter database returned during preparation.

```python
from io import StringIO

from tmol import ParameterDatabase, atom_array_from_file, pose_stack_from_atom_array
from tmol.io import fetch_cif

structure = atom_array_from_file(StringIO(fetch_cif("3PTB")))
complex_pose, context = pose_stack_from_atom_array(
    structure,
    device=device,
    prepare_ligands=True,
    ligand_seed=0,
    packer_seed=0,
    param_db=ParameterDatabase.get_default(),
    return_context=True,
)
complex_sfxn = beta2016_score_function(device=device, param_db=context.parameter_database)
complex_scorer = complex_sfxn.render_whole_pose_scoring_module(complex_pose)
print(complex_scorer(complex_pose.coords).tolist())
```

Continue with the {ref}`ligands section </tutorial/01_tmol_tutorial.ipynb#4.-ligands-and-ncaas>` or
{ref}`metals and nucleic acids section </tutorial/01_tmol_tutorial.ipynb#3.-metals-and-nucleic-acids>` for those systems.
To search for a ligand's placement rather than score a known one, see
{doc}`Ligand docking <workflows/ligand_docking>`.

## Choose the right scoring path

TMol uses fast defaults automatically, including lazy whole-pose plan compilation on the first `scorer(pose.coords)` call and shared parameter caching across poses. Pick the workflow that matches how your structures change:

| Workload | Recommended API | Key defaults and notes |
| :--- | :--- | :--- |
| Full-atom scoring or minimization on one layout | `sfxn.render_whole_pose_scoring_module(pose)` | Reuse while only coordinates change; re-render after packing or topology edits. |
| Repeated fixed-shape CUDA full-atom scoring | `render_whole_pose_scoring_module(pose, cuda_graph="forward")` | Use `"forward_backward"` for gradients; clone outputs needed across replays. |
| Heavy-atom scoring with leaf build & OptH (1 topology) | `EnergyTensorPlan.from_pose(pose)` + `plan.bind()` | PyTorch `bind()` defaults to `float64`; pass `dtype=torch.float32` or `optimize_hydrogens=False` when appropriate. |
| Heavy-atom scoring/training across a dataset | `EnergyTensorStore.from_poses(...)` / `from_files(...)` | Prepare offline once, then iterate with `store.score_batch(...)` and `store.prefetch_loader(...)`. |
| Repeated OptH on a live `PoseStack` | `PreparedOptHTask(pose, flip_NHQ=...)` | Reuses topology setup with `pack_rotamers(live, sfxn, prepared, seed=...)`. |
| Ligand docking (rigid or flexible pocket) | `GridBackend.from_pose_stack(...)` + `run_docking(...)` | Precomputed receptor grids with optional `select_pocket_residues(...)` and exact `finalize=True` refinement. |

See {doc}`Scoring and analysis <user_guide/scoring>`, {doc}`Fixed-topology energy batches <workflows/tensor_energy>`, {doc}`Reusing OptH preparation <workflows/prepared_opth>`, {doc}`GPU batching <workflows/gpu_batching>`, {doc}`Ligand docking <workflows/ligand_docking>`, and {doc}`JAX frontend <jax>` for full guidance.

## Further workflows

{doc}`Tutorials <examples_index>` are runnable notebooks with plots and exercises.
The {doc}`workflow reference <workflows/index>` covers preparation options,
interaction scores, constraints, threading, and extension points.

```{toctree}
:hidden:

workflows/index
```
