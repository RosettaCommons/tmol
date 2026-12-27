# Scoring and analysis

Calculate whole-pose scores, coordinate gradients, and block-pair contributions.

`beta2016_score_function()` provides the default all-atom weights and terms.

```python
import torch
import tmol

from tmol import (
    atom_array_from_file,
    pose_stack_from_atom_array,
    beta2016_score_function,
)

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
structure = atom_array_from_file("1ubq.cif")
pose_stack = pose_stack_from_atom_array(structure, device=device)

sfxn = beta2016_score_function(device=device)
scorer = sfxn.render_whole_pose_scoring_module(pose_stack)
score = scorer(pose_stack.coords)
```

Reuse the scorer while coordinates change. Render a new one after changing
block types, connectivity, atom offsets or batch layout. Scorers accept
dense or sparse bond distances, copy NumPy topology arrays at render time, and
validate `float32` or `float64` coordinate tensors on the matching device
(non-tensor inputs and reduced-precision dtypes such as `float16`/`bfloat16`
raise immediately). `beta2016_score_function()` returns an independent clone
per call, so weight or option edits never leak to other callers.
Set score options and edit parameters before rendering. Rendering again
applies the new settings while existing scorers keep their original pair
parameters. Each scorer has its own weights. To change them in place, use
`scorer.weights.copy_(new_weights)` under `torch.no_grad()`. Assigning a
tensor created in `torch.inference_mode()` copies it so the scorer can
track further edits and compute coordinate gradients.

If you plan to differentiate later, create the pose outside
`torch.inference_mode()`. You can render and evaluate the scorer under
inference mode, then use fresh coordinates with gradients enabled:

```python
coords = pose_stack.coords.detach().clone().requires_grad_(True)
score = scorer(coords).sum()
score.backward()
```

For gradients with respect to the rendered weights, call
`scorer.weights.requires_grad_(True)` before scoring. On Apple silicon,
TMol uses the original CPU scorer for these gradients, for float64 input
and for differentiable rotamer scoring. If you attach a hook or edit a
parameter on a Metal term, those CPU calls raise an error. Set
`TMOL_MPS_OFFLOAD=0` before rendering to use the same CPU term throughout.

## Choose a fast default workflow

Default scoring already compiles a reusable whole-pose execution plan lazily on
the first `scorer(pose_stack.coords)` call and caches per-topology setup tables
across renders. Match the entry point to your workload to avoid redundant setup:

| Workload | Entry point | Why use it |
| :--- | :--- | :--- |
| Full-atom scoring or minimization on one layout | `sfxn.render_whole_pose_scoring_module(pose_stack)` | Fast eager CPU/CUDA path; reuse across coordinate updates without re-rendering. |
| Repeated fixed-shape CUDA full-atom scoring | `render_whole_pose_scoring_module(pose_stack, cuda_graph="forward")` | Captures CUDA launches; use `"forward_backward"` for coordinate gradients. See {doc}`GPU batching </workflows/gpu_batching>`. |
| Heavy-atom scoring/training on one topology | `EnergyTensorPlan.from_pose(pose)` + `plan.bind(...)` | Rebuilds missing hydrogens/virtuals and optionally runs OptH from heavy atoms only. See {doc}`Fixed-topology energy batches </workflows/tensor_energy>`. |
| Heavy-atom scoring/training on a dataset | `EnergyTensorStore.from_files(...)` or `from_poses(...)` | Deduplicates shared parameter tables once on disk and batches CUDA OptH with async prefetch. |
| Repeated OptH on a live `PoseStack` | `PreparedOptHTask(pose, flip_NHQ=...)` | Skips per-call OptH topology setup while keeping full `pack_rotamers` support (including `flip_NHQ=True`). See {doc}`Reusing OptH preparation </workflows/prepared_opth>`. |

Practical defaults to keep in mind:

- Reuse one `ScoreFunction` across poses sharing a `ParameterDatabase`.
- Pass `optimize_hydrogens=False` to `pose_stack_from_file(...)` or `pose_stack_from_atom_array(...)` when loading structures whose hydrogens will be rebuilt or scored without initial OptH.
- For `EnergyTensorPlan.bind` and `EnergyTensorStore`, PyTorch defaults to `dtype=torch.float64`; pass `dtype=torch.float32` when single-precision scoring matches your accuracy target, and `optimize_hydrogens=False` when heavy-atom leaf geometry suffices without OptH annealing.

## CPU batch throughput

Whole-pose CPU scoring follows PyTorch's process-wide intra-op thread budget.
Inspect the active value and, when needed, override it before rendering a
scorer:

```python
print(torch.get_num_threads())
torch.set_num_threads(8)
```

TMol parallelizes independent poses and score terms and can shard the dominant
pair traversal for a single pose. Small workloads may use fewer threads when
additional shards would cost more than they save. When several processes or
data-loader workers score at once, divide the available cores between them to
avoid oversubscription. See {doc}`CPU threading </user_guide/cpu_threading>`
for affinity-aware discovery, scheduler examples, launch-time overrides, and
benchmarking guidance.

## Scoring prepared ligands

When a structure introduces ligand residue types at load time, the score
function must be created from the ligand-extended parameter database:

```python
from tmol import beta2016_score_function

sfxn = beta2016_score_function(
    device=pose_stack.device,
    param_db=context.parameter_database,
)
```

Using the default database for a pose containing newly prepared ligands means
the ligand block type has no scoring parameters in that score function.

## Block-pair scores

Block-pair scoring reports score contributions between blocks:

```python
block_pair_scorer = sfxn.render_block_pair_scoring_module(pose_stack)
block_pair_scores = block_pair_scorer(pose_stack.coords, sum_terms=False)
```

The result has shape `[n_terms, n_poses, n_blocks, n_blocks]`. Utilities in
`tmol.ops` build masks and summarize common interaction scores,
including cross-mask protein-ligand interaction scores.

By default, `calculate_block_pair_ddg(minimize=True)` Cartesian-minimizes
masked atoms before scoring. For a fixed-coordinate interaction score, pass
`minimize=False` and `pack=False` explicitly:

```python
from tmol.ops import calculate_block_pair_ddg

ddg = calculate_block_pair_ddg(
    pose_stack,
    ligand_mask,
    sfxn=sfxn,
    minimize=False,
    pack=False,
    param_db=context.parameter_database,
)
```

With both flags disabled, the result sums weighted cross-mask interactions in
one fixed complex.

`pack=True` additionally repacks the masked region and adjacent blocks before
any requested minimization. Use `return_pose_stack=True` when the refined
coordinates are part of the result, and `sum_terms=False` to inspect score
terms separately.

## Fragmented-ligand attribution

For a ligand represented by connected fragment blocks, attribute its
interaction with an explicit partner mask in one connected-pose score:

```python
from tmol import calculate_fragment_interactions

fragment_scores = calculate_fragment_interactions(
    pose_stack,
    protein_block_mask,
    sfxn=sfxn,
    sum_terms=False,
)
```

`fragment_scores.scores` has shape
`[n_terms, n_poses, n_fragments]`; set `sum_terms=True` for
`[n_poses, n_fragments]`. The fragment columns follow
`fragment_scores.mapping`. Every pose in the stack must use the same fragment
block layout, and the partner mask must exclude those fragment blocks.

Keep fragments connected in one `PoseStack`. This call scores once, reduces
all fragment columns, and preserves autograd. Scoring separate fragment poses
adds overhead and changes the system by removing inter-fragment connections.

## Examples and reference

{ref}`Scoring tutorial </tutorial/01_tmol_tutorial.ipynb#2.-scoring-and-optimization>` · {doc}`Scoring API </api/score>` · {doc}`Score terms </api/score_terms>`
