# Precompiling fixed-topology energy plans for training

When training or sampling generative models against TMol `beta2016` energies,
constructing `PoseStack` objects, resolving residue/force-field tables, and
rendering scorers inside every training step dominates runtime and GPU memory.
`EnergyTensorPlan` and `ScoringTensorParameters` move all topology-only
preparation offline into compact, version-bound `zstandard` tensor records
while still running leaf/virtual-site completion, seeded `OptH` hydrogen
optimization, `float64` whole-pose scoring, and exact fixed-H heavy-atom
gradients on live model coordinates at every step.

## Minimal offline-to-training workflow

### 1. Preprocess structures once offline

Global force-field tables and canonical biopolymer/metal `PackedBlockTypes`
residue tables are deduplicated once into `parameters.pt` (~60 MiB), keeping
per-structure `.bin` records compact (~66 KiB compressed for canonical poses;
custom-ligand residue tables remain local to their `.bin` record):

```python
import json
from pathlib import Path
import tmol

out = Path("prepared_energy")
(out / "records").mkdir(parents=True, exist_ok=True)

runtime_id = tmol.tensor_runtime_id()
params = tmol.ScoringTensorParameters(runtime_id)

manifest = {"runtime_id": runtime_id, "records": {}}
for pdb_path in [Path("structure_0.pdb"), Path("structure_1.pdb")]:
    pose = tmol.pose_stack_from_file(
        pdb_path,
        optimize_hydrogens=False,
        device="cuda",
    )
    plan = tmol.EnergyTensorPlan.from_pose(pose, parameters=params)
    manifest["records"][pdb_path.stem] = plan.save(
        out / "records" / f"{pdb_path.stem}.bin"
    )

params.save(out / "parameters.pt")
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
```

### 2. Score and differentiate predicted heavy coordinates in training

Load `parameters.pt` once per GPU process, stage each batch's topology `.bin`
plans, and call `bound.score(predicted_heavy_coords, seed=...)`:

```python
import json
from pathlib import Path
import torch
import tmol

out = Path("prepared_energy")
manifest = json.loads((out / "manifest.json").read_text())
runtime_id = tmol.tensor_runtime_id()

# Load shared force-field and canonical residue tables once per GPU
params = tmol.ScoringTensorParameters.load(
    out / "parameters.pt", runtime_id, device="cuda"
)

spec = manifest["records"]["structure_0"]
bound = tmol.EnergyTensorPlan.load(
    out / "records", spec, runtime_id, device="cuda"
).bind(params)

# predicted_heavy_coords: [n_heavy, 3] float32 or float64 tensor with requires_grad=True
energy = bound.score(predicted_heavy_coords, seed=42)
energy.sum().backward()
```

## Multi-head scoring and async side-stream prefetching

- **Independent scoring heads (`bound.fork()`):** When scoring multiple
  coordinate predictions for the same topology in one backward pass (for
  example intermediate and final decoder layers), call `head_b = bound.fork()`
  so immutable topology/parameter tensors are shared while mutable autograd
  scoring buffers remain isolated per head.
- **Background CPU decode + side CUDA stream DMA:** Decode `.bin` records on
  background CPU threads into page-locked host memory with
  `parsed = tmol.EnergyTensorPlan.load_host(records_dir, spec, runtime_id, pin_memory=True)`,
  then transfer asynchronously on a dedicated `torch.cuda.Stream` with
  `plan = tmol.EnergyTensorPlan.from_host(parsed, runtime_id, non_blocking=True, device=device)`
  while the current training step executes on the default stream.

## Artifact contract

Tensor records are version-bound runtime caches (`weights_only`-safe aligned
tensor blobs verified by SHA-256 and `runtime_id`), not a cross-version
chemical interchange format. Regenerate `parameters.pt` and `.bin` records
whenever upgrading TMol or changing force-field parameters.
