# Fixed-topology energy batches

Use `EnergyTensorPlan` for one structure or `EnergyTensorStore` for a dataset.
Prepare one unpadded pose per topology. Reuse it while only coordinates change.
Prepare a new plan if atom order, connectivity, residue types or scoring parameters change.
For ions and metal clusters, supply the real heavy atoms only. The plan refits
virtual sites from the current coordinates using the original donor assignments.
Gradients follow translation of the metal center. The fitted orientation is held
fixed during differentiation.

## Score one structure

Run these examples in order in a fresh directory. For CUDA, change the PyTorch
device to `"cuda"` and keep the pose, scorer and coordinates on that device.

```python
import torch
from tmol import extended_pose_stack_from_sequences
from tmol.score import EnergyTensorPlan, EnergyTensorStore

device = torch.device("cpu")
pose = extended_pose_stack_from_sequences("ASL", device=device)
plan = EnergyTensorPlan.from_pose(pose)
scorer = plan.bind()
heavy = scorer.heavy_coords(pose).detach().requires_grad_()
energy = scorer(heavy, seed=42)
energy.sum().backward()
assert torch.isfinite(energy).all() and torch.isfinite(heavy.grad).all()
```

Plans and stores use standard beta2016 weights by default. To use your own
weights, pass the configured `ScoreFunction` as `scorer=` to `from_pose`
or `writer.add_pose`. Both backends take a snapshot during preparation.
When preparing many poses with the same chemistry, reuse a `ScoreFunction`
to avoid recreating its terms for every pose.

OptH uses the same parameter database with its own search weights. Pass
`orientation_score=` to choose a different search score. If you pass a rendered
PyTorch scorer, keep its `ScoreFunction` or database alive until preparation
finishes, or pass `orientation_score=` explicitly.

For custom ligands, load with `prepare_ligands=True, return_context=True` and
unpack `pose, context`. Pass `scorer=beta2016_score_function(device=device, param_db=context.parameter_database)`
to `from_pose` or `writer.add_pose` so both stages use the prepared ligand parameters.
When rebuilding a store, [set the input seeds](../user_guide/benchmarking.md#compare-fastrelax-outcomes)
as well. The scorer's `seed` controls hydrogen optimization during replay.

To save and reuse the plan, call `plan.save("pose.bin")` and then
`scorer = EnergyTensorPlan.load("pose.bin", device=device)`. Loading binds the
scorer for you. Use `EnergyTensorPlan.from_file(path, device=device)` to start from a file.

To share tables across a few plans, create `params = ScoringTensorParameters()`
from the same score package. Pass `parameters=params` to each `from_pose` or
`from_file` call, then use `plan.bind(params)`. A failed preparation leaves
the bundle available for the other plans. Save it once with `params.save("parameters.bin")`
and pass the loaded bundle to `EnergyTensorPlan.load` along with each plan file.

## Use the stages independently

For a custom loss, render only the stages you need. Both frontends accept
the same calls. The builder takes heavy coordinates in angstroms. OptH and
the scorer take complete coordinates shaped `[1, n_atoms, 3]`. For a custom
search score, use `render_opt_h_module(pose, orientation_sfxn)`.

```python
from tmol import beta2016_score_function
from tmol.score import TensorModule, render_leaf_atom_module, render_opt_h_module

builder = render_leaf_atom_module(pose)
opth = render_opt_h_module(pose)
sfxn = beta2016_score_function(device=device)
score = sfxn.render_whole_pose_scoring_module(pose)
x = pose.coords[0, builder.source_heavy_to_packed].detach().requires_grad_()
energy = score(opth(builder(x), seed=42))
energy.sum().backward()
assert torch.isfinite(x.grad).all()

opth.save("opth.bin")
opth = TensorModule.load("opth.bin", device=device)
```

The standalone stages use float32 coordinates. To save a full-pose scorer,
pass a `ScoreFunction` to `render_scoring_module(pose, sfxn)` from the same
score package. PyTorch also accepts a whole-pose scorer rendered for that
topology. Export takes a snapshot of the topology, parameters and weights.
After changing any of them, pass the `ScoreFunction` again to prepare
fresh tables.
The builder, OptH and this portable scorer each support `.save(path)` and
`.to(device)`. Load each file with `TensorModule.load` in either frontend.
OptH keeps heavy atoms fixed (`flip_NHQ=False`). In PyTorch you can prepare
or load these modules and plans in `torch.inference_mode()` and reuse them
for training. Create the differentiable input coordinates outside inference
mode. In JAX use eager `jax.value_and_grad`.

Use the live scorer for custom scoring code, constraint callbacks or a
`movable_blocks` mask. Portable plans store registered kernels and their
parameters. They cannot preserve Python overrides, restricted neighbor
selection or a frozen-energy offset.

For repeated training calls use the plan or store. The plan prepares the
shared leaf geometry once and preserves float64 heavy coordinates for scoring.
Plans preserve the score function's weight precision on disk. Bind with
`dtype=torch.float64` or `dtype=jnp.float64` to score in double precision.
Enable JAX x64 first. PyTorch defaults to float64. JAX defaults to float64
when x64 is enabled and float32 otherwise. After `bound = plan.bind(...)`:

- `bound(heavy)` accepts float32 or float64 heavy-atom coordinates and handles
  reconstruction, optional OptH and conversion to the scoring precision.
- `bound.scorer(full)` scores a complete pose directly. Use the shape of
  `pose.coords` and the dtype and device you selected when binding.
- In PyTorch, call `bound.scorer.weights.requires_grad_(True)` to train the
  score weights and coordinates together. The total score then keeps the
  reconstruction graph until backward. With fixed weights, the plan saves
  only the heavy-atom gradient. JAX uses the weights fixed at export.

## Score a batch

Prepare the store once offline. The store can anneal several poses together
on CUDA. Here two coordinate samples share one plan.

```python
root = EnergyTensorStore.from_poses("store", {"example": pose})
with EnergyTensorStore(root, device=device) as store:
    coords = heavy.detach().repeat(2, 1, 1).requires_grad_()
    energies = store.score_batch(["example", "example"], coords, seed=[42, 43])
    energies.mean().backward()
    assert energies.shape == (2,) and torch.isfinite(coords.grad).all()
```

- Pass float32 or float64 coordinates in angstroms, in the order returned by
  `heavy_coords`. Use a list of `[n_heavy, 3]` arrays or a padded
  `[batch, max_n_heavy, 3]` array. Trailing padding is ignored.
- Keys, samples, per-pose seeds and energies follow batch order. A single seed
  applies to every sample. Use integers in `[-2**63, 2**64)` for plans,
  stores and standalone OptH. Booleans and floating-point values are rejected.
- `store.acquire_batch(keys)` returns a plan for each distinct key in order
  of first use. Like `store[key]`, these plans share the store's read-only
  topology and parameter tables. In PyTorch, editing `bound.scorer.weights`
  affects only the returned plan. JAX weights are fixed at export.
- Use `sum_terms=False` for per-term diagnostics. All keys must have the same
  score channels in the same order. Weights can differ. For different channels,
  request totals or call `store.score(key, coords, sum_terms=False)` per key.
- Total-score gradients include how hydrogens move with their heavy atoms.
  OptH chooses an orientation once per evaluation. Both backends hold that
  choice fixed while differentiating the hydrogen positions. The energy can
  change abruptly where OptH switches orientations.
- For training, open the store once and iterate over `store.prefetch_loader(loader, "ids")`.
  Group structures of similar size and check `store.stats()` when tuning memory use.
  Use a `with` block to stop prefetching and clear the cache on exit.
  Plans you already acquired remain usable. Open a new store for further reads.
- To normalize VAL/LEU labels on either backend, pass `methyl_branches` to `score_batch`.
  Map only the keys you want to normalize to lists or tuples of `MethylBranch`
  entries from `tmol.io` or `tmol_jax.io`. Other samples keep their atom order.

### Set memory limits

Pass byte limits when opening `EnergyTensorStore`:

- `max_batch_bytes` limits the decoded records for distinct keys in a batch.
- `max_parameter_bytes` covers shared tables, including conversions for the
  scoring precision and native indices.
- `max_cached_gpu_bytes` limits cached plans and layouts for batched OptH.
  Plans take priority. Each plan counts for at least its decoded record
  size. Both backends include the device arrays they retain for coordinate
  building, OptH and scoring. A plan larger than the limit can still run
  without entering the cache. Set the limit to zero to disable caching.

Leave room for input coordinates, active batches, working memory and any
plans you keep after the store evicts them.

## Prepare a dataset

`EnergyTensorStore.from_files("store", "structures/")` finds PDB and CIF files
recursively, including `.ent`, `.mmcif`, `.bcif` and files compressed with gzip
or Zstandard. Keys omit the format and compression suffixes:
`structures/set.1/sample.v2.pdb.gz` becomes `set.1/sample.v2`.
Pass a mapping of unique keys to paths if names collide.
For incremental preparation, open one `EnergyTensorStore.writer` per worker.
Writers sharing a shard merge their parameter tables when they save. To
avoid waiting for other workers to write the same file, assign each worker
a separate `shard_index` with a common `shard_count`. For `from_files` and
`from_poses`, also pass `seal=False` and give every worker the same ordered
inputs. Call `EnergyTensorStore.seal("store")` once after all writers finish.

By default, reusing a key keeps its original record, even if the pose or
weights changed. To replace it, call
`writer.add_pose(key, pose, scorer=sfxn, overwrite=True)` and pass any
`metadata` you want to keep. Call `EnergyTensorStore.seal(root)` again
before reopening the store.

Pass JSON-compatible `metadata` to `writer.add_pose` or `writer.add_file` for
one record, or `manifest_extra` to `writer` for the whole dataset. Resumed
writers can add new dataset fields. Existing fields must agree across shards.
`store.metadata(key)` returns a copy. To persist edits, use
`writer.update_metadata(key, updates)` and call `seal` again before reading.
For SQLite indexes, keep each JSON row, including its record descriptor,
within 16 MiB before compression.

PyTorch and [JAX](../jax.md#shared-pytorch-jax-precompiled-energy-stores) read the
same binary plans and sealed stores when runtime IDs match. Only PyTorch
reads legacy `parameters.pt` tables.

The move to portable tables in `tmol_core/default` changes the runtime ID.
Regenerate any plans and stores created with the earlier frontend-specific
tables, even if the score weights and molecular inputs are unchanged.

Rebuild plans and stores whenever the runtime ID or scoring parameters change.
Use a new store directory when the ID changes. The ID does not track custom
parameters or `TMOL_JAX_DATABASE`. If you use that override,
[refresh the JAX tables](../jax.md#install) and restart Python before
rebuilding. Saved plans keep the tables used at export.

## Preprocessing cookbook

### Share parameter tables across plans on one device

When binding multiple topologies on CUDA without a full `EnergyTensorStore`,
move one `ScoringTensorParameters` bundle to the target device once instead of
binding inline tables repeatedly:

```python
import torch
from tmol import extended_pose_stack_from_sequences
from tmol.score import EnergyTensorPlan, ScoringTensorParameters

device = torch.device("cpu")  # Use "cuda" when CUDA is available.
poses = [
    extended_pose_stack_from_sequences(seq, device=device)
    for seq in ("ASL", "VSL")
]
params = ScoringTensorParameters()
plans = [
    EnergyTensorPlan.from_pose(p, parameters=params, optimize_hydrogens=False)
    for p in poses
]
device_params = params.to(device)
scorers = [
    plan.bind(device_params, dtype=torch.float32)
    for plan in plans
]
totals = [s(s.heavy_coords(p)) for s, p in zip(scorers, poses)]
```

Moving `params` once avoids copying the ~60 MB shared beta2016/OptH tables to
the GPU on every `plan.bind()` call.

### Stream a dataset with prefetching and `float32`

For training or batched evaluation loops over a sealed store, open the store
once in a `with` block, choose `dtype` explicitly, and wrap your batch iterator
with `prefetch_loader`:

```python
with EnergyTensorStore(
    root,
    device=device,
    dtype=torch.float32,
    max_batch_bytes=256 * 2**20,
    max_parameter_bytes=256 * 2**20,
    max_cached_gpu_bytes=1 * 2**30,
) as store:
    loader = [
        {"ids": ["example", "example"], "coords": heavy.detach().repeat(2, 1, 1)}
    ]
    for batch in store.prefetch_loader(loader, "ids"):
        coords = batch["coords"].detach().requires_grad_(True)
        loss = store.score_batch(batch["ids"], coords, seed=[42, 43]).mean()
        loss.backward()
        assert torch.isfinite(coords.grad).all()
    stats = store.stats()
```

### Prepare a large dataset across parallel workers

Assign each worker a distinct `shard_index` with a shared `shard_count` and
`seal=False`, then seal the store once after all workers finish:

```python
shard_count = 2
ordered_poses = [
    (f"seq_{i}", extended_pose_stack_from_sequences(seq, device=device))
    for i, seq in enumerate(("ASL", "VSL", "GSL", "TSL"))
]
for shard_index in range(shard_count):
    EnergyTensorStore.from_poses(
        "sharded_store",
        ordered_poses,
        shard_index=shard_index,
        shard_count=shard_count,
        optimize_hydrogens=False,
        seal=False,
    )
manifest = EnergyTensorStore.seal("sharded_store")
```

In production, run each `shard_index` in its own process or cluster job with
the same ordered input list or directory.

## Sizing, precision, and common gotchas

| Choice | Default | When to change it |
| :--- | :--- | :--- |
| `dtype` in `bind()` / `EnergyTensorStore` | PyTorch: `float64`; JAX: `float64` if `jax_enable_x64` else `float32` | Pass `dtype=torch.float32` (or `jnp.float32`) to match single-precision scoring/training bandwidth and avoid allocating derived `float64` copies of parameter tables. |
| `optimize_hydrogens` in `from_pose` / `from_poses` / `from_files` | `True` | Pass `optimize_hydrogens=False` when ideal leaf hydrogen geometry suffices; plans are much smaller and skip OptH table export and annealing. |
| `optimize_hydrogens` when loading source poses with `pose_stack_from_file` | `True` | Pass `optimize_hydrogens=False` if you are only loading topologies to build an `EnergyTensorStore` and do not need load-time OptH on the initial coordinates. |
| `scorer` in `from_pose` / `writer.add_pose` | `None` (standard beta2016) | Leave `None` for standard beta2016 (TMol reuses private default score functions internally). Pass one shared `ScoreFunction` across poses when using custom weights or prepared ligands. |

Key rules of thumb and pitfalls:

- **Parameter table memory:** Default standard-protein `float32` beta2016 + OptH
  parameter tables occupy roughly 59 MB once deduplicated. Opening a store with
  `dtype=torch.float64` materializes derived `float64` copies alongside the base
  tables (~163 MB total in PyTorch). Size `max_parameter_bytes` with margin
  above that, especially when custom ligands add residue-type tables.
- **Per-plan cache memory:** Use `store.stats()` after a representative epoch
  to inspect cache hits, evictions, and resident bytes before tuning
  `max_cached_gpu_bytes` and `max_batch_bytes`.
- **When not to use `EnergyTensorPlan`:** Use the live
  `WholePoseScoringModule` for custom Python score terms, forward hooks, or
  `movable_blocks`. Use {doc}`PreparedOptHTask <prepared_opth>` when you want
  repeated OptH on a live `PoseStack` or need `flip_NHQ=True`.
- **Overwrite and re-seal:** Re-adding an existing key is a no-op unless you
  pass `overwrite=True`; always call `EnergyTensorStore.seal(root)` after
  mutating rows or metadata before reopening the store.
