# Reusing OptH preparation

`PreparedOptHTask` prepares the topology-only parts of hydrogen packing once.
Use it when scoring changing coordinates on one immutable pose topology:

```python
import copy
import torch
from tmol import beta2016_score_function, pack_rotamers
from tmol.pack import PreparedOptHTask

score = beta2016_score_function(device=pose.device)
prepared = PreparedOptHTask(pose, flip_NHQ=False)
live = copy.copy(pose)
live.coords = new_coordinates
with torch.no_grad():
    oriented = pack_rotamers(live, score, prepared, seed=42)
```

The task retains its sampler, finalized task and packing annotations. It still
rebuilds conformers from the current coordinates, computes current interaction
energies and runs the ordinary annealer. It does not cache hydrogen positions,
energies, gradients, or a previous winning assignment. Score-function weights
and annotations continue through the ordinary scoring path.

The pose must keep the original topology tensor objects and their values,
packed block types, chemical database, bond separations, coordinate shape and
device. Replacing coordinates is supported. Changing chemistry or batching
requires a new task. In-place tensor edits are rejected through version checks;
editing tensor storage through unsupported mechanisms such as `.data` is not
supported. A batch exceeding the existing packing chunk limit uses the ordinary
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

## Application-managed packed scoring tables

An application that already owns a version-bound topology archive can also use
the experimental `tmol.score._prepared_tables` helpers to snapshot and restore
static score-function annotations. `snapshot_scoring_tables(score, pose)` records
the exact parameter database, ordered block types, term classes, options,
weights and packed annotations. `restore_scoring_tables(score, pose, snapshot)`
requires those same deserialized owners and settings before allowing a fresh
score function to reuse them. Rendering still performs pose-specific setup and
constructs an independent live scorer. A term's normal packed-cache lookup may
run during rendering; a lookup is not itself table reconstruction.

These helpers do not define a portable archive format. Prepare persistent
snapshots on CPU and serialize them together with the pose and parameter
database. The application must move packed tensors and their device-qualified
cache keys consistently, retain host residue annotations on CPU, verify the
complete archive and any external tensor blobs, and qualify energies and
gradients against fresh preparation. The internal
`restore_annotation_caches()` helper restores a decoded group of fresh caches
in one validated pass while retaining weak source keys and bounded LRU order.
Device restoration must explicitly name its destination CUDA device.

In-memory CUDA score snapshots retain producer-stream events. Those events are
process local and must not enter persistent artifacts. The application owns
snapshot/table lifetime and must serialize host calls that share annotation
owners. Immutable tensor storage may be interned across contexts if its exact
content, dtype, shape and device agree; mutable pose fields, scorer weights,
predicted coordinates and autograd graphs must remain independently owned.
