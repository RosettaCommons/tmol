# Working with TMol

TMol scores, repacks, docks, and relaxes molecular structures on CPU or CUDA
with PyTorch (`tmol`) and supports Torch-free or dual-install JAX scoring and
autodiff (`tmol_jax`, `TMOL_BACKEND=jax`, or `tmol.use_backend("jax")`). Prefer
its public APIs and existing workflows before adding custom code.

## Find the right workflow

- Install or troubleshoot: [installation](docs/installation.md) and
  [setup skill](skills/tmol-setup/SKILL.md).
- Load structures, score, or differentiate: [quickstart](docs/quickstart.md),
  [JAX frontend](docs/jax.md), and [scoring skill](skills/tmol-score/SKILL.md).
- Precompile heavy-atom scoring plans/datasets or reuse OptH setup:
  [tensor energy workflow](docs/workflows/tensor_energy.md) and
  [prepared OptH workflow](docs/workflows/prepared_opth.md).
- Repack, design, minimize, dock, or relax:
  [packing and relax skill](skills/tmol-pack-relax/SKILL.md) and
  [ligand docking workflow](docs/workflows/ligand_docking.md).
- Prepare ligands or noncanonical chemistry: [structure I/O](docs/workflows/structure_io.md)
  and [ligand preparation](docs/user_guide/ligands.md).
- Runnable examples: [tutorial index](docs/examples_index.rst).

## Start small

```python
import torch
from tmol import pose_stack_from_file, beta2016_score_function

device = torch.device("cpu")  # Use CUDA with a matching CUDA-enabled installation.
pose = pose_stack_from_file("input.pdb", device=device)
sfxn = beta2016_score_function(device=device)
scorer = sfxn.render_whole_pose_scoring_module(pose)
scores = scorer(pose.coords)  # One weighted total per pose, in TMol score units.
```

- Keep the pose, score function, and tensors on the same device. Check finite
  scores and, when needed, finite coordinate gradients.
- For prepared ligands, use the returned `context.parameter_database` when
  constructing the score function. Preserve atom identities and input chemistry.
- Reuse a rendered scorer for coordinate changes; render again after changing
  types, connectivity, atom layout, or batch layout, including after packing.
- Prefer fast defaults by workload: `render_whole_pose_scoring_module` for live
  full-atom scoring (with `cuda_graph="forward"` or `"forward_backward"` for
  fixed-shape CUDA replay), `EnergyTensorPlan` / `EnergyTensorStore` for
  heavy-atom scoring and dataset training (choose `dtype=torch.float32` and
  `optimize_hydrogens=False` when appropriate), and `PreparedOptHTask` for
  repeated OptH on a live `PoseStack`.
- Use `sum_terms=False` for weighted term contributions and additionally
  `apply_weights=False` for unweighted values.
- Repacking preserves sequence only when the task restricts it. Set fixed
  residues and movement masks explicitly; a new `MoveMap` enables no movement.
  Constraints need both pose attachment and a nonzero score weight.
- Batch similarly sized structures. Synchronize CUDA timings and record device,
  versions, seeds, thread counts, and peak memory for reproducible comparisons.

## Changing TMol itself

Read [the development skill](skills/tmol-develop/SKILL.md) before implementation
work; it covers native builds, focused CPU/CUDA tests, and matched benchmarks.
Include a migration entry for each breaking public signature change.
Follow the [style guide](docs/style_guide.md) for public names and signatures;
`python scripts/check_api_style.py` checks it.
Use the [kernel and backend guide](docs/style_guide.md#native-kernels-and-backend-architecture)
to place shared code, device implementations and adapters. Shared tests live
in `tests/` and Torch-specific tests in `tmol/tests/`. Keep public APIs and
scientific behavior intact.
Use a source checkout with development dependencies and any required test
extensions; runtime wheels need not contain tests or fixtures.

Run the affected tests and `git diff --check`; use the repository's pre-commit
checks, and build docs for changed examples or public behavior. Performance
changes need correctness checks and matched measurements of time and memory,
not just fewer operations. Keep temporary benchmarks and build artifacts out
of production commits, and state validation limitations explicitly.
