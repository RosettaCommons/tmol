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

`EnergyTensorStore` deduplicates shared force-field and canonical residue
tables once into `parameters.pt`, shards per-structure `.bin` plans into
`records/00..ff/`, indexes large datasets (`> 4,096` structures) in a read-only
`rows.sqlite` database, retains hot plans in a byte-bounded GPU LRU cache
(`max_cached_gpu_bytes`), and prefetches upcoming batches asynchronously via
background CPU `zstandard` decode into pinned memory + a side CUDA stream.

### 1. Preprocess a dataset once offline

From a directory, list of paths, or `{key: path}` mapping of `.pdb` / `.cif` / `.bcif` files:

```python
from tmol.score import EnergyTensorStore

EnergyTensorStore.from_files("energy_dataset", "raw_structures/", device="cuda")
```

Or from custom in-memory `PoseStack` objects (`{key: pose_stack}` or `[(key, pose_stack)]`):

```python
EnergyTensorStore.from_poses("energy_dataset", {"id_1": pose_1, "id_2": pose_2})
```

For multi-node cluster jobs, write shards in parallel (`0 <= shard_index < shard_count`) and seal once:

```python
with EnergyTensorStore.writer(
    "energy_dataset", shard_index=shard_index, shard_count=shard_count
) as writer:
    for key, pdb_path in my_shard_items:
        writer.add_file(key, pdb_path, device="cuda")  # or writer.add_pose(key, pose)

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

## Single-structure workflow (`EnergyTensorPlan`)

For single-structure optimization or bespoke loops without a dataset store:

```python
from tmol.score import EnergyTensorPlan

# Offline once (self-contained single .bin file; pass ScoringTensorParameters to share tables)
EnergyTensorPlan.from_file("1ubq.pdb", device="cuda").save("1ubq.bin")

# Online scoring + gradient
scorer = EnergyTensorPlan.load("1ubq.bin", device="cuda")
loss = scorer(predicted_heavy_coords, seed=42).sum()
loss.backward()
```

## Artifact contract

Tensor plans and stores are version-bound runtime caches (`weights_only`-safe
aligned tensor blobs verified by SHA-256 and TMol runtime digest), not a
cross-version chemical interchange format. Regenerate the store whenever
upgrading TMol or changing force-field parameters.
