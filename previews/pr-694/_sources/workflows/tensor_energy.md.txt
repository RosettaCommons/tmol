# Precompiling fixed-topology energy datasets for fast training

When training or sampling generative models against TMol `beta2016` energies,
reconstructing `PoseStack` objects, resolving residue/force-field tables, and
rendering scorers inside every training step dominates step latency and GPU
memory. `tmol.score.EnergyTensorStore` and `tmol.score.EnergyTensorPlan` move
all topology-only preparation offline into compact, version-bound `zstandard`
tensor records while running leaf/virtual-site completion, seeded `OptH`
hydrogen optimization, `float64` whole-pose scoring, and exact fixed-H
heavy-atom gradients on live model coordinates at every step.

## Whole-dataset workflow (`EnergyTensorStore`)

`EnergyTensorStore` deduplicates global force-field and canonical residue
tables once into `parameters.pt` (~60 MiB), shards per-structure `.bin` plans
into `records/00..ff/`, indexes large datasets (`> 4,096` structures) in a
read-only `rows.sqlite` database, retains hot plans in a byte-bounded GPU LRU
cache (`max_cached_gpu_bytes`), and prefetches upcoming batches asynchronously
via background CPU `zstandard` decode into pinned memory + a dedicated side
CUDA stream.

### 1. Preprocess a dataset of PDB/CIF files once offline

```python
from tmol.score import EnergyTensorStore

# Directory, list of paths, or {key: path} mapping of .pdb / .cif / .bcif files
EnergyTensorStore.from_files("energy_dataset", "raw_structures/", device="cuda")
```

For large clusters or custom `PoseStack` pipelines (such as Biotite / custom
ligands), write shards in parallel and seal once:

```python
import tmol
from tmol.score import EnergyTensorStore

# In each parallel worker (0 <= shard_index < shard_count):
with EnergyTensorStore.writer(
    "energy_dataset", shard_index=shard_index, shard_count=shard_count
) as writer:
    for key, pdb_path in my_shard_items:
        pose = tmol.pose_stack_from_file(
            pdb_path, optimize_hydrogens=False, device="cuda"
        )
        writer.add_pose(key, pose)

# Once after all shards finish:
EnergyTensorStore.seal("energy_dataset")
```

### 2. Stream, prefetch, and differentiate batches in training

```python
from tmol.score import EnergyTensorStore

store = EnergyTensorStore(
    "energy_dataset",
    max_cached_gpu_bytes=512 * 2**20,
    prefetch_workers=4,
    cuda_streams=4,
    device="cuda",
)

for batch in store.prefetch_loader(dataloader, "ids"):
    # batch["heavy_coords"]: list of [n_heavy_i, 3] tensors or [B, max_n_heavy, 3] tensor
    energies = store(batch["ids"], batch["heavy_coords"], seed=42)
    loss = model_loss + 1e-4 * energies.mean()
    loss.backward()
```

`store(...)` (alias for `store.score_batch(...)`) overlaps distinct topologies
across persistent CUDA streams (`cuda_streams=4`), captures eager first-order
heavy-atom derivatives so native term buffers are released immediately (making
multi-head losses like `scorer(head_1) + scorer(head_2)` safe without
`.fork()`), and performs a single batched finiteness check at the end of the
batch. `prefetch_loader` accepts a batch key name (e.g. `"ids"`), a callable
`batch_keys=lambda b: ...`, or `None` (auto-detecting `"keys"`/`"ids"`).
Individual structures can also be scored via `store.score(key, coords, seed=42)`
or `scorer = store[key]`.

## Single-structure workflow (`EnergyTensorPlan`)

For one or a few structures without a dataset directory:

```python
import tmol
from tmol.score import EnergyTensorPlan, ScoringTensorParameters

# Offline
params = ScoringTensorParameters()
pose = tmol.pose_stack_from_file("1ubq.pdb", optimize_hydrogens=False, device="cuda")
EnergyTensorPlan.from_pose(pose, params).save("plans/1ubq.bin")
params.save("plans/parameters.pt")

# Training
params = ScoringTensorParameters.load("plans/parameters.pt", device="cuda")
scorer = EnergyTensorPlan.load("plans/1ubq.bin", params)

loss = scorer(predicted_heavy_coords, seed=42).sum()
loss.backward()
```

*(Omitting `params` in `EnergyTensorPlan.from_pose(pose)` embeds tables inline
for a single self-contained `.bin` file.)*

## Artifact contract

Tensor plans and stores are version-bound runtime caches (`weights_only`-safe
aligned tensor blobs verified by SHA-256 and TMol runtime digest), not a
cross-version chemical interchange format. Regenerate the store whenever
upgrading TMol or changing force-field parameters.
