# Fixed-topology energy batches

Prepare each unpadded pose once with PyTorch (`tmol.score`) or JAX
(`tmol_jax.score`). Both backends read the same binary plans and sealed stores
when their runtime IDs match. Torch also reads legacy `parameters.pt` tables.
Regenerate artifacts when the chemistry or force field changes.

## Prepare and score a dataset

```python
from tmol.score import EnergyTensorStore

# Offline, from a directory, list of paths or mapping of keys to paths.
EnergyTensorStore.from_files("store", "structures/", device="cuda")

# In training, supply source-heavy coordinates in angstroms.
with EnergyTensorStore("store", device="cuda", cuda_streams=4) as store:
    for batch in store.prefetch_loader(dataloader, "ids"):
        energies = store.score_batch(batch["ids"], batch["heavy_coords"], seed=42)
        (model_loss + 1e-4 * energies.mean()).backward()
```

Use `from_poses` for in-memory poses or `writer(...).add_pose` for custom metadata.
For parallel preparation, pass `shard_index`, `shard_count` and `seal=False` to
`from_files` or `from_poses`. After all writers finish, call `EnergyTensorStore.seal("store")`.
The store shares parameter tables, indexes large datasets in SQLite and limits
the device plan cache with `max_cached_gpu_bytes`.

Pass a list of `[n_heavy, 3]` arrays or one padded `[batch, max_n_heavy, 3]` array.
Repeated keys share a plan. Coordinates and optional per-pose seeds follow batch
order. In Torch, pass `methyl_branches={key: plan, ...}` with a tuple of
`tmol.io.MethylBranch` entries per key, including empty tuples for unaffected poses.

Scoring completes missing atoms, runs seeded OptH and returns one energy per pose.
Gradients hold the chosen hydrogens fixed. In JAX, enable x64 for float64 scoring
and use eager `jax.value_and_grad` on a scalar loss. The store does not support `jax.jit`.

## Reuse a single structure

```python
from tmol.score import EnergyTensorPlan

EnergyTensorPlan.from_file("1ubq.pdb", device="cuda").save("1ubq.bin")
scorer = EnergyTensorPlan.load("1ubq.bin", device="cuda")
heavy = scorer.heavy_coords(pose).clone().requires_grad_()
scorer(heavy, seed=42).sum().backward()
```

Use the same atom order and topology as the prepared pose.
