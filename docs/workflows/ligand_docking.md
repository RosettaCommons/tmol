# Ligand docking

Search for a ligand's placement in a binding site with a genetic algorithm over
its rigid-body position, its torsions, and optionally the pocket sidechains.

Docking needs a single-pose `PoseStack` holding the receptor and the ligand, the
parameter database that prepared the ligand, and the ligand's identity: a residue
name, a block index, or a boolean atom mask. The input placement only defines the
search box; the population starts from random placements inside it.

```python
import torch
import tmol
from tmol import ParameterDatabase, atom_array_from_file, pose_stack_from_atom_array
from tmol.dock import GASchedule, GridBackend, run_docking

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
complex_pose, context = pose_stack_from_atom_array(
    atom_array_from_file("complex.cif"),
    device=device,
    prepare_ligands=True,
    param_db=ParameterDatabase.get_default(),
    return_context=True,
)

backend = GridBackend.from_pose_stack(
    complex_pose, "BTN", context.parameter_database, grid_device=device
)
result = run_docking(complex_pose, backend, schedule=GASchedule(), finalize=True)
```

`result.best_pose_stack` is the top-ranked complex and `result.best_energies` its
score; `result.ranked_energies` holds scores in candidate rank order (see
[Refinement and ranking](#refinement-and-ranking) for finalized results). Build the pose
on the device the search should run on; the genetic algorithm runs there.

## Rigid placement

For a fixed conformer, use the same search that seeds the genetic algorithm.
Pass one ligand's coordinates shaped `[atom, 3]`, a callable that returns one
energy per placement and the indices of its heavy atoms. A
[grid scorer](../jax.md#rigid-receptor-grids) provides default pocket bounds.

```python
from tmol_jax.dock import LigandAligner  # or from tmol.dock for PyTorch

result = LigandAligner(n_candidates=4000).dock(
    ligand_coords, scorer, heavy_atom_indices=heavy, n_placements=10, seed=42
)
best_coords, best_energy = result.coordinates[0], result.energies[0]
```

The eager search samples rotations and translations, scores candidates in
batches, then keeps low-energy poses separated by heavy-atom RMSD. It leaves
ligand torsions and receptor coordinates fixed.

### NumPy and the native runtime

Matching builds of `tmol-core` and `tmol-native` can run the rigid search
without PyTorch or JAX. The host preparation interface is internal. Use a
single complex with a known ligand (`LG1` here) and its prepared parameters.

```python
import numpy as np
from tmol_core._native import Host
from tmol_core.database import ParameterDatabase
from tmol_core.dock import LigandAligner
from tmol_core.io._host import prepare_pose
from tmol_core.ligand import inject_params_file
from tmol_core.scoring.gridscore import GridScorer, build_grid, ligand_grid_inputs

host = Host()
db = inject_params_file(ParameterDatabase.get_default(), "ligand.tmol")
pose = prepare_pose("complex.cif", db, host)
xyz, types, charges, heavy = ligand_grid_inputs(pose, db)
grids = build_grid(pose, types, db, host=host)
scorer = GridScorer(grids, types, charges)
result = LigandAligner().dock(
    xyz.astype(np.float32), scorer, heavy, n_placements=10, seed=42
)
energies, gradients = scorer.value_and_grad(result.coordinates)
```

The four grid terms cover attraction, repulsion, solvation and electrostatics.
Large FP32 batches can use Metal on compatible Macs. Use `offload=False` for
CPU execution, or set `dtype=np.float64` and pass FP64 coordinates for double
precision on CPU. For a custom batched energy function, pass it in place of
`scorer` and supply `pocket_bounds=[[xmin, ymin, zmin], [xmax, ymax, zmax]]`.

### Screening multiple conformers

Pass coordinates shaped `[conformer, atom, 3]` in ligand-block atom order to
search across a library in NumPy, PyTorch or JAX. Supply your own conformers
or generate them from a matching MOL2 file with the same RDKit ETKDGv3 and
MMFF94 procedure used to initialize the PyTorch genetic algorithm.

```python
from tmol_core.dock_conformers import conformers_from_pose

library = conformers_from_pose(pose, "ligand.mol2", n_conformers=48)
conformers = library.coordinates_like(xyz)
result = LigandAligner(n_candidates=4000).dock(
    conformers, scorer, heavy, n_placements=10, seed=42
)
source_rows = result.conformer_indices
```

The 48 embedding attempts may yield fewer conformers after filtering and
clustering. The search cycles through them in order, splitting 4,000 placements
across the entire library. Allow at least one candidate per conformer. Each
conformer uses its own radius to fit inside the grid unless you supply shared
`pocket_bounds`. Torsions and receptor atoms stay fixed during placement.
MMFF94 filters the library. Grid scores omit ligand strain, so use exact
rescoring to include ligand-internal energy when comparing conformers.

### Sampling ligand torsions

Use `LigandTorsions` from the same module as `LigandAligner` to vary named
torsions of an unconnected ligand block. It prepares the rotation axes and
moving atoms once. Each bond must separate two intact chemical components.
Rotating a substituent next to a ring keeps the ring intact.

```python
from tmol_core.dock import LigandTorsions

rotate = LigandTorsions(pose)  # or select names=("chi1", "chi2")
deltas = rotate.sample_deltas(64, max_delta=0.5, seed=7)
result = LigandAligner(n_candidates=4000).dock(
    rotate(deltas), scorer, heavy, n_placements=10, seed=42
)
selected_deltas = deltas[result.conformer_indices]
coords = rotate(selected_deltas, placement=result)
energies, gradient = scorer.value_and_grad(coords)
angle_gradient = rotate.project_gradients(coords, gradient)
```

Here each angle varies by up to 0.5 radians in either direction. You can also
supply angles shaped `[conformer, torsion]` in `rotate.names` order, with the
reference pose's dtype and device. Zero deltas recover the input geometry.
Passing `placement=result` holds each selected orientation and ligand jump atom
fixed while you vary the angles. Torch autograd and JAX `jit` and `grad` work
through `scorer(rotate(deltas))`. The search ranks the sampled conformers
without minimizing them. Use exact rescoring to include ligand strain.

### Exact rescoring

After grid screening, rerank a short list with the full beta2016 energy of the
complex. This includes hydrogen bonds, LK-ball waters and ligand-internal terms.
Use `ExactLigandScorer` from the same module as `LigandAligner` (`tmol.dock`,
`tmol_jax.dock` or `tmol_core.dock`).

```python
from tmol_core.dock import ExactLigandScorer

exact = ExactLigandScorer(pose, db, n_placements=len(result.energies))
ranked = result.rescore(exact)
energies, ligand_gradients = exact.value_and_grad(ranked.coordinates)
```

The scorer caches the energy of interactions between fixed receptor blocks.
Reuse it for the same receptor, ligand topology and batch size. Pass coordinates
in ligand atom order with the same dtype and device as the reference pose.
For CPU inputs, automatic Metal offload counts only the moving ligand in
each complex. Set `offload=True` to request Metal on compatible Macs.
Torch autograd and JAX `jit` and `grad` work on the tensor scorer. The eager
`rescore` call keeps each original candidate index and rigid transform with its
coordinates.
The result reports total complex energies without minimization, metal bond
redetection or a binding free energy estimate.

## Scoring backends

`GridBackend` precomputes the rigid receptor's contribution on a grid around the
ligand, so each of the thousands of pose evaluations costs a cubic B-spline
interpolation per ligand atom instead of a receptor-wide pair calculation.
Hydrogen bonds and ligand-internal energies are evaluated live. LK-ball is
gridded too, as Rosetta's weighted approximation; `lk_ball_grid=False` scores it
live and exactly instead.

Grids depend on the receptor, the box, and the probe atom types, not on the
ligand. For a screen, build one set with `GridBackend.pocket_grids()` for the
union of the ligands' atom types and pass it to every `from_pose_stack()`.

`ExactBackend` scores the whole complex with beta2016 instead, so no grid
is built and no receptor interaction is approximated, at a **much higher cost
per evaluation**. Both backends support docking against a fixed receptor.
Flexible sidechain packing and `initialization="aligner"` require `GridBackend`.

```python
from tmol.dock import ExactBackend

backend = ExactBackend.from_pose_stack(
    complex_pose, "BTN", context.parameter_database
)
```

## Flexible sidechains

Pass `flexible_residues` to `GridBackend.from_pose_stack()` to let pocket
sidechains move. The search optimizes their chis alongside the ligand's degrees
of freedom, and the refinement stage repacks and minimizes them.

```python
from tmol.dock import select_pocket_residues

flexible = select_pocket_residues(complex_pose, "BTN")
backend = GridBackend.from_pose_stack(
    complex_pose,
    "BTN",
    context.parameter_database,
    flexible_residues=flexible,
    grid_device=device,
)
```

`select_pocket_residues()` fits an ellipsoid to the ligand's heavy atoms and
returns the polymer residues that face it: those whose chi1 axis points inward
and whose CB lies within a cutoff (default 4.0 A) of the ellipsoid surface. It
leaves out residues whose sidechain cannot move independently: those with no
chis, those whose sidechain closes a ring onto the backbone, and those carrying
a non-polymer covalent connection. Any sequence of block indices works in its
place.

## Controlling the search

`GASchedule` holds the search parameters. The defaults run `generations=10`
rounds over a population of `npool=800`, each round minimizing under a
repulsive-weight ramp:

```python
schedule = GASchedule(generations=20, npool=1600)
```

A larger pool and more generations find more; runtime grows with both. How much
is needed depends on the site: an enclosed pocket converges with a small
population, an open or shallow one does not. Check by docking the same complex
under several `seed` values and seeing whether they agree. Flexible chis are
repacked from a rotamer library before every minimization; `pack_outer_scale`
and `pack_inner_scale` scale how much packing each one does.

`run_docking()` takes the other search controls: `seed`, and `initialization`,
which selects the starting population. `"random"` places the ligand randomly in
the box, `"jitter"` perturbs the input placement, which makes the run a local
refinement, `"conformer"` seeds torsions from a conformer library, and
`"aligner"` places it with `ligand_aligner`.

## Refinement and ranking

Without `finalize`, the result holds the grid-ranked pool: fast, but ranked by
the search's approximate objective. With `finalize=True` the top `top_k`
candidates are rebuilt as full complexes, refined against the exact score
function, and ranked by exact complex energy.

The refinement protocol follows the backend's mode, `FLEX_REFINE` when it
declares flexible sidechains and `RIGID_REFINE` otherwise. Pass a
`RefineProtocol` to override it. `sidechains=()` holds the receptor fixed;
an explicit tuple selects the sidechains for both packing and minimization.
`space` selects Cartesian or torsion minimization; both support repacking the
selected sidechains. Atoms outside the refinement mask are restored after packing
and remain fixed. `opt_h=True` and nonzero `backbone_neighbors` are not implemented
and raise `ValueError`.

`result.finalization` carries every refined candidate: `pose_stack` holds them
all, ranked, alongside the interaction energy `dH`, the entropy estimate `TdS`,
and the `dG` estimate. The default ordering uses exact complex energy;
`finalize_ga_docking(top_pose_metric="dG")` instead orders by dG. After
`run_docking(..., finalize=True)`, `best_energies` and `ranked_energies` contain
dG values in complex-energy order, so they need not increase with rank.
`result.finalization` is `None` when finalization did not run.

## Reading the result

The docked ligand's coordinates come back in its block type's atom order, which
is the order the ligand was prepared in. A MOL2 ligand keeps the atom names its
file carries; an SDF ligand, which has none, is named by element plus the file's
1-based atom index (`O2`, `H53`). Compare against an external reference by name
rather than position.

## Examples and reference

{ref}`Docking example </tutorial/01_tmol_tutorial.ipynb#8.-advanced-topics>` · {doc}`Docking API </api/dock>` · {doc}`Ligand preparation </user_guide/ligands>`
