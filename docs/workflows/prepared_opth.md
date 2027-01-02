# Reusing OptH preparation

`PreparedOptHTask` prepares the topology-only parts of hydrogen packing once.
Use it when scoring changing coordinates on one fixed pose topology. Both
PyTorch and JAX support `flip_NHQ=True` (the default) and `flip_NHQ=False`.

## PyTorch

```python
import torch
import tmol
from tmol import (
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    pack_rotamers,
)
from tmol.pack import PreparedOptHTask

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
pose = extended_pose_stack_from_sequences("ASL", device=device)
sfxn = beta2016_score_function(device=device)
prepared = PreparedOptHTask(pose, flip_NHQ=False)

live = pose.replace(coords=pose.coords.clone())  # supply updated coordinates here
with torch.no_grad():
    oriented = pack_rotamers(live, sfxn, prepared, seed=42)
```

Create the pose outside `torch.inference_mode()` so its topology tensors can
track edits. You can then prepare and run the task under `torch.inference_mode()`.
In-place topology edits are rejected through version checks. Editing tensor
storage through unsupported mechanisms such as `.data` is unsafe.

## JAX

```python
import jax
from tmol_jax import (
    beta2016_score_function,
    extended_pose_stack_from_sequences,
    pack_rotamers,
)
from tmol_jax.pack import PreparedOptHTask

device = jax.devices()[0]
pose = extended_pose_stack_from_sequences("ASL", device=device)
sfxn = beta2016_score_function(device=device)
prepared = PreparedOptHTask(pose, flip_NHQ=False)

live = pose.replace(coords=pose.coords.at[:, :, 0].add(0.01))
oriented = pack_rotamers(live, sfxn, prepared, seed=42)
```

Keep the topology in immutable JAX arrays. Prepare and pack eagerly, outside
`jax.jit` and `jax.grad`. For differentiable scoring of heavy-atom coordinates,
see {doc}`Fixed-topology energy batches <tensor_energy>`.

## Reuse and snapshots

The task retains its sampler, finalized task and packing annotations. It still
rebuilds conformers from the current coordinates, computes current interaction
energies and runs the ordinary annealer. It does not cache hydrogen positions,
energies, gradients, or a previous winning assignment. Score-function weights
and annotations continue through the ordinary scoring path.

The pose must keep the original topology tensor objects and their values,
packed block types, chemical database, dense or sparse bond separations,
coordinate shape and device. Changing chemistry or batching requires a new
task. A batch exceeding the existing packing chunk limit uses the ordinary
chunked fallback.

Calls sharing annotation owners must be serialized on the host. A task is
process/device local. Independent processes may own independent tasks, but they
also duplicate preparation and memory; measure the complete workload before
using workers. Merely batching formerly separate seeded calls can change CUDA
annealer random subsequences, even with the same top-level seed.

`snapshot()` exposes static state for a trusted application-managed topology
archive. Serialize it together with the original pose and chemical context to
retain shared identities, then pass the decoded state to the constructor with
that decoded pose. This is not a stable cross-version serialization format.
The application must qualify the exact TMol Python, database and native runtime,
device placement, chemistry, settings and archive integrity. Ordinary `torch.save`
of arbitrary live contexts is not supported: they can contain locks, weak
references and native scoring handles. Never load untrusted pickle archives.

Correctness qualification should compare chosen hydrogen coordinates, energies
and gradients at several changing input geometries, with baseline repeats.
CUDA reductions may differ between unchanged repeats; retain failed numerical
gates rather than silently increasing tolerance. This API does not establish
that a different hydrogen optimizer or reduced search is scientifically equivalent.

## Choosing between `PreparedOptHTask` and `EnergyTensorPlan`

| Requirement | Prefer `PreparedOptHTask` | Prefer `EnergyTensorPlan` / `EnergyTensorStore` |
| :--- | :--- | :--- |
| Input representation | Complete `PoseStack` coordinates | Heavy-atom coordinates only (rebuilds hydrogens and virtual sites) |
| Amide / His flips (`flip_NHQ=True`) | Supported | Not supported (`flip_NHQ=False` only) |
| Custom `ScoreFunction` hooks or terms | Supported | Not supported (portable registered kernels only) |
| Multi-structure GPU dataset training & disk cache | Manual per-pose management | Built-in sharded preparation, deduplicated tables, batched CUDA OptH, and async prefetch |
| Cross-frontend PyTorch / JAX reuse | Prepare a separate task and snapshot for each frontend and device | Shared binary plans and sealed stores |

See {doc}`Fixed-topology energy batches <tensor_energy>` for the precompiled
heavy-atom workflow.
