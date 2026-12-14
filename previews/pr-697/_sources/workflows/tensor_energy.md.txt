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
tables once into `parameters.bin` (with transparent fallback reading of legacy
`parameters.pt`), shards per-structure `.bin` plans into `records/00..ff/`,
indexes large datasets (`> 4,096` structures) in a read-only `rows.sqlite`
database, retains hot plans in a byte-bounded device LRU cache
(`max_cached_gpu_bytes`), and prefetches upcoming batches asynchronously.

Prepared `.bin` plans and sealed `EnergyTensorStore` archives are
**100% framework-neutral**: one archive prepared in PyTorch (`tmol`) or
Torch-free JAX (`tmol_jax`) can be opened, scored, and differentiated directly
in either backend.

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

For multi-node cluster jobs, pass `shard_index=i, shard_count=N, seal=False` to
`from_files` / `from_poses` (or use `EnergyTensorStore.writer(...)` directly),
then call `EnergyTensorStore.seal("energy_dataset")` once.

### 2. Stream, prefetch, and differentiate batches in training

```python
from tmol.score import EnergyTensorStore

with EnergyTensorStore(
    "energy_dataset",
    max_cached_gpu_bytes=512 * 2**20,
    prefetch_workers=4,
    cuda_streams=4,
    device="cuda",
) as store:
    for batch in store.prefetch_loader(dataloader):  # auto-detects keys / ids
        energies = store(batch["ids"], batch["heavy_coords"], seed=42)
        loss = model_loss + 1e-4 * energies.mean()
        loss.backward()
```

## Single-structure workflow (`EnergyTensorPlan`)

For single-structure optimization or bespoke loops without a dataset store:

```python
import torch
import tmol
from tmol.score import EnergyTensorPlan

# Offline once (self-contained .bin; pass ScoringTensorParameters to share tables)
EnergyTensorPlan.from_file("1ubq.pdb", device="cuda").save("1ubq.bin")

# Online scoring + gradient (or call EnergyTensorPlan.from_file(...).bind() in memory)
scorer = EnergyTensorPlan.load("1ubq.bin", device="cuda")
pose = tmol.pose_stack_from_file(
    "1ubq.pdb", optimize_hydrogens=False, device=torch.device("cuda")
)
heavy = scorer.heavy_coords(pose).clone().requires_grad_(True)  # [scorer.n_heavy, 3]
scorer(heavy, seed=42).backward()
```

## Artifact contract

Tensor plans and stores are version-bound runtime caches (`weights_only`-safe
aligned tensor blobs verified by SHA-256 and TMol runtime digest), not a
cross-version chemical interchange format. Regenerate the store whenever
upgrading TMol or changing force-field parameters.
