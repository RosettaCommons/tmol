# Minimization and FastRelax

Minimize a prepared `pose_stack` with a matching score function `sfxn`.
Cartesian minimization moves atoms; kinematic minimization changes torsions and
rigid-body degrees of freedom. FastRelax alternates packing and minimization.

On PyTorch, `run_cart_min()` and `run_kin_min()` use CUDA graphs by default
when the pose is on CUDA and the optimizer is `LBFGS_Armijo`. Pass
`cuda_graph=False` for eager execution. CPU minimization always runs eagerly.

## Cartesian minimization

Use `run_cart_min()` to optimize coordinates directly:

```python
from tmol import run_cart_min

minimized_pose_stack = run_cart_min(pose_stack, sfxn)
```

Pass a boolean `coord_mask` shaped `[pose, atom]` to restrict which atoms move.
Each `True` entry moves all three coordinates of one atom. A residue mask
used for scoring has a different shape. JAX also accepts `[pose, atom, 3]`
for selecting individual coordinates.

```python
coord_mask = torch.zeros(pose_stack.coords.shape[:-1], dtype=torch.bool, device=device)
coord_mask[:, ligand_atom_indices] = True
minimized_pose_stack = run_cart_min(pose_stack, sfxn, coord_mask=coord_mask)
```

### Check convergence

For the default L-BFGS/Armijo optimizer, `verbose=True` reports the largest
absolute gradient component over movable variables across the batch
(`max_grad`), the requested `gradtol`, and counts of converged and stalled
segments. With `fixed_iterations=True` or zero iterations, the optimizer
skips convergence checks and reports `converged=unchecked`.

A stalled segment failed to find a downhill step even after restarting
with the steepest descent direction. This can happen when a step is too
small to change the coordinates or energy at the current precision.
Other poses in the batch can still converge.

The default `gradtol=None` allows stopping on energy changes alone.
To require a small gradient, set `gradtol` in `optimizer_kwargs`.

```python
result = run_cart_min(
    pose_stack, sfxn, coord_mask=coord_mask, verbose=True,
    optimizer_kwargs={"gradtol": 1e-3, "max_iter": 500},
)
```

A run can still stall or reach its iteration limit. For an external optimizer
such as SciPy L-BFGS-B, check the stopping reason and the maximum absolute
mobile gradient separately. If a large gradient persists near a ligand
torsion, inspect the atoms defining its planes for near-collinearity and
check the [reference geometry](ligands.md#choose-a-reference-for-minimization).

## Constraints

Constraints affect optimization only when they are attached to the pose and the
score function gives the constraint term a nonzero weight. This helper returns a
new pose with harmonic coordinate restraints targeting a copy of each residue
type's declared main-chain atom coordinates:

```python
from tmol.score import create_mainchain_coordinate_constraints
from tmol import ScoreType

constrained_pose = create_mainchain_coordinate_constraints(pose_stack)
sfxn.set_weight(ScoreType.constraint, 1.0)
minimized_pose_stack = run_cart_min(constrained_pose, sfxn)
```

The helper uses a 0.5 Å harmonic standard deviation. For the standard amino-acid
types, the declared main-chain atoms are N, CA, and C. The lower-level
`ConstraintSet` and `ConstraintEnergyTerm` interfaces support harmonic and
bounded distances, coordinate restraints, harmonic angles and circular-harmonic
torsions.

Use zero-based `(pose, block, atom)` indices. The atom number is local to
its block: for example, `pose_stack.block_type(0, 3).atom_to_idx["CA"]`
selects the alpha carbon in block 3 of pose 0. For packing, each constraint
can span at most two distinct blocks. Jointly sampled blocks contribute one
entry per shared conformer. Use whole-pose scoring or minimization for a
restraint spanning three or four blocks.

If a packing task allows a change of residue type, every candidate must
keep each restrained atom at the same local index with the same name.
Otherwise, restrict that block to repacking or choose an atom shared by
all candidates.

## Missing side chains and hydrogens

`pose_stack_from_atom_array()` automatically rebuilds the missing heavy atoms
of incomplete side chains by packing them. By default it also optimizes
supported hydrogen positions and NHQ flips. Pass `optimize_hydrogens=False` to preserve
finite supplied protein hydrogens and build only missing atoms.

For standard residues and the default parameter database, TMol automatically
reuses the structure-independent construction and packing setup. If many
structures share prepared ligand definitions, explicitly reuse a
`PoseBuildContext` as described in the ligand guide.

```python
pose_stack = pose_stack_from_atom_array(
    structure,
    device=device,
    prepare_ligands=True,
)
```

Missing non-polymer atoms can be reconstructed from prepared conformers when
sufficient coordinate anchors are available. Underdetermined geometry raises
an error. These starting conformers are not recovered experimental coordinates.

## Kinematic minimization

Kinematic minimization optimizes internal degrees of freedom over a fold forest:

```python
from tmol import FoldForest, MoveMap, run_kin_min

fold_forest = FoldForest.reasonable_fold_forest(pose_stack)
move_map = MoveMap.from_pose_stack(pose_stack)
move_map.move_all_named_torsions = True
kin_minimized = run_kin_min(pose_stack, sfxn, fold_forest, move_map)
```

`CartesianMoveMap` and `MoveMap` control different spaces. A
`CartesianMoveMap` is a lightweight wrapper around a boolean atom-coordinate
mask; it is used by Cartesian FastRelax and does not describe torsions or
jumps. A `MoveMap` controls internal main-chain, side-chain, named-torsion, and
rigid-body jump DOFs for kinematic minimization. Constructing a `MoveMap` does
not enable those DOFs: set the relevant flags or per-residue masks explicitly,
as above.

Use Cartesian masks to select atoms; use a `MoveMap` to select torsions and jumps.

## Relax

`fast_relax()` combines repacking and minimization over a schedule of
score-function weights. By default it minimizes every atom coordinate:

```python
from tmol import fast_relax

relaxed_pose_stack = fast_relax(pose_stack, sfxn)
```

FastRelax uses a private copy of the score configuration for packing and
minimization. Each call starts its ramp from the supplied weights and uses
the original objective to accept poses. Overlapping calls can share
`sfxn` without seeing each other’s weight changes. To edit weights yourself,
use `sfxn.clone()` to make an independent configuration.

The `minimizer` argument chooses the minimization mode and carries its
settings. `CartesianRelaxMinimizer` minimizes atom coordinates, optionally
restricted by a `CartesianMoveMap`. `KinematicRelaxMinimizer` minimizes
torsions and jumps along a `FoldForest` (by default
`FoldForest.reasonable_fold_forest` of the pose). Without a `MoveMap` it frees
every mainchain and sidechain torsion and every jump; pass one to restrict it:

```python
from tmol import KinematicRelaxMinimizer, MoveMap

torsion_relaxed = fast_relax(pose_stack, sfxn, minimizer=KinematicRelaxMinimizer())

move_map = MoveMap.from_pose_stack(pose_stack)  # nothing moves until enabled
move_map.move_all_named_torsions = True
torsions_only = fast_relax(
    pose_stack, sfxn, minimizer=KinematicRelaxMinimizer(move_map=move_map)
)
```

Each minimizer checks its move map type: a `CartesianMoveMap` cannot be given
to the kinematic minimizer, nor a `MoveMap` to the Cartesian one. Any callable
following the `tmol.relax.RelaxMinimizer` protocol can also be passed.

Both built-in minimizers accept `max_iter` and `optimizer_kwargs` for
L-BFGS with Armijo line search. For example,
`KinematicRelaxMinimizer(max_iter=20, optimizer_kwargs={"rtol": 0.01})`
limits each minimization to 20 iterations. A schedule entry with
`min_rtol` overrides `rtol` for that stage only.

Default repacking uses the score function's parameter database, including
nucleic-acid chi sampling and joint conformers for covalently attached groups.
Free ligands retain their current conformation during packing and can move in
Cartesian minimization. Custom `task_operations` replace this sampler setup.
Supplemental Dunbrack chi products obey the sampling budget before enumeration;
required library states are retained. Frozen chi keep their input angles for
repacking, or generated ideal angles for a new chemical identity. The packer
uses `PackerPalette()` unless `packer_palette` is given.

On CUDA, both minimizers capture each stage's forward/backward scoring path as
a CUDA graph and replay it, which removes repeated kernel-launch overhead. Pass
`cuda_graph=False` to the minimizer to force eager execution. Graph replay
retains working tensors while a stage minimizes; measure memory for very large
batches. CPU execution remains eager. PyTorch minimizers also use eager
scoring for custom terms and while hooks are installed on score terms.

## Examples and reference

{ref}`Scoring and optimization tutorial </tutorial/01_tmol_tutorial.ipynb#2.-scoring-and-optimization>` · {ref}`Advanced kinematics </tutorial/01_tmol_tutorial.ipynb#7.-advanced-kinematics>` · {doc}`Optimization API </api/optimization>` · {doc}`Kinematics API </api/kinematics>`
