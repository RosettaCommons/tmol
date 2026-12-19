# Structure I/O and visualization

Read a structure, build a `PoseStack`, and write its coordinates.

## The six functions

Every file path goes through a Biotite `AtomArray`: a file is read into one and
a pose is built from it, and a pose is written by way of one.

| Function | Converts |
| --- | --- |
| `atom_array_from_file()` | PDB, CIF, MOL2 or SDF -> `AtomArray` |
| `file_from_atom_array()` | `AtomArray` -> PDB or CIF |
| `pose_stack_from_file()` | PDB, CIF, MOL2 or SDF -> `PoseStack` |
| `file_from_pose_stack()` | `PoseStack` -> PDB or CIF |
| `pose_stack_from_atom_array()` | `AtomArray` -> `PoseStack` |
| `atom_array_from_pose_stack()` | `PoseStack` -> `AtomArray` |

The format is inferred from the file extension, or else from the contents. A
source may be a path, the file's text, or a stream; pass `file_format=` to override
the inference. For differentiable model coordinates, use the Atom37 tensor
paths described in the {doc}`model input tutorial </model_inputs>`.

## Read a structure

```python
import torch

from tmol import pose_stack_from_file

device = torch.device("cuda")
pose_stack = pose_stack_from_file("input.cif", device=device)
```

`pose_stack_from_file()` reads with `atom_array_from_file()` and builds with
`pose_stack_from_atom_array()`. It takes the reader options `model` and
`assembly_id`, a half-open residue range `residue_start`/`residue_end`, and
passes any other keyword arguments to `pose_stack_from_atom_array()`.

Read the `AtomArray` yourself when you want to inspect or edit it first:

```python
from tmol import ParameterDatabase, atom_array_from_file, pose_stack_from_atom_array

structure = atom_array_from_file("input.cif")

pose_stack, context = pose_stack_from_atom_array(
    structure,
    device=device,
    param_db=ParameterDatabase.get_default(),
    prepare_ligands=True,
    return_context=True,
)
```

Reading preserves supplied names, coordinates, hydrogens and covalent bonds;
declared unresolved heavy atoms carry NaN coordinates. The context contains the
parameter database, canonical ordering, and packed block types. Reuse it for
structures with compatible chemistry.

Set `prepare_ligands=False` when all required nonstandard chemistry has already
been registered. By default, pose construction packs hydrogens with OptH; pass
`optimize_hydrogens=False` to keep finite input hydrogen coordinates instead. See
{doc}`Terminology and modeling choices </terminology>` for how preparation
changes atoms.

When missing heavy atoms require sidechain packing, the whole affected
sidechain follows the selected rotamer, including any supplied sidechain atoms.
Atom37 constructors reject this nondifferentiable rebuild by default; explicitly
set `backprop_compatible_rebuild=False` to allow it. Terminal-chi oxygens with
observed siblings can instead be rebuilt differentiably without packing.

Missing hydrogens already declared by a three-atom, connection-free molecular
type (for example water or nitroxyl) are rebuilt from its live observed anchors
and surrounding coordinates when no internal-coordinate frame is available.
Supplied coordinates remain unchanged. This reconstructs the selected chemical
type; it does not add hydrogens to a different graph or infer protonation.
An unanchored component remains unresolved and normal missing-atom checks apply.

### Unrecognized residues

Across both PyTorch and JAX public structure readers (`pose_stack_from_file()`,
`pose_stack_from_atom_array()`, `io.canonical_form_from_biotite()`, and the JAX
PDB/Biotite canonical helpers), water (`HOH`, `WAT`, `DOD`) is omitted silently
and any other residue code absent from the active `CanonicalOrdering` is
governed by `unknown_residues`:

- `unknown_residues="drop"` (default): omit unrecognized residues, emit a
  `UserWarning` listing every omitted residue code and location
  (`<name> (<chain>:<res_id><ins_code>)`), and log `Unrecognized 3lc <NAME>
  (omitted ...)`. Raise `ValueError` if no supported residues remain or if
  dropping a residue would break a declared covalent bond to a retained residue.
- `unknown_residues="raise"`: raise `ValueError` naming every unrecognized
  residue and location instead of omitting them.

To retain ligands or noncanonical residues, pass `prepare_ligands=True` or
supply their parameters via `ligand_params_files=`, `param_db=`, `context=`, or
an extended `canonical_ordering=`. Callers that previously relied on silent
filtering can keep the default (`unknown_residues="drop"`), inspect the warning
or log to see which residues were omitted, or migrate to
`unknown_residues="raise"` (or `prepare_ligands=True`) for strict validation.

### Explicit polymer gaps

Pass `res_not_connected` to `pose_stack_from_file` or
`pose_stack_from_atom_array` to override the inferred gap flags. Use a
boolean array on the pose device with shape `[poses, residues, 2]`. The last
axis selects the lower and upper polymer connections. For a gap between
residues `i` and `i + 1` in a forward chain, set `mask[p, i, 1]` and
`mask[p, i + 1, 0]` to true for pose `p`. Other bonds, such as side-chain
crosslinks, stay intact.

### Reuse prepared ligand parameters

Pass `ligand_params_output="prepared.tmol"` with `prepare_ligands=True` to
save the parameter bundle through the same normalization path used to build
the context. This option is available on `pose_stack_from_atom_array()` and
`tmol.io.build_context_from_atom_array()`. A later construction can load it with
`ligand_params_files=["prepared.tmol"]`. Keep the input chemistry, preparation
options, seed, and TMol database version consistent between preparation and
reuse; a parameter bundle does not certify a changed molecular graph.

## Inspect the built structure

Convert the pose back to an `AtomArray` for selections, metadata inspection, or
file output:

```python
import numpy

from tmol import atom_array_from_pose_stack, selection_gallery

built = atom_array_from_pose_stack(pose_stack)
selection_gallery(
    built,
    {
        "whole structure": numpy.ones(built.array_length(), dtype=bool),
        "chain A": built.chain_id == "A",
    },
)
```

`selection_gallery()` displays the built structure in a notebook. For automated
checks, inspect its `AtomArray`, context, block types, and connectivity.

## Write

```python
from tmol import file_from_atom_array, file_from_pose_stack

file_from_pose_stack(pose_stack, "output.cif")
pdb_text = file_from_pose_stack(pose_stack, file_format="pdb")
file_from_atom_array(built, "built.pdb")
```

The format is inferred from the path's extension. Without a path, the text is
returned and `file_format=` is required. A CIF carries its own component chemistry,
including that of generated ligands. A PDB round trip is not lossless for every
ligand bond, noncanonical residue, or preparation decision.

## Before scoring

Before scoring or refinement, verify:

1. the intended model and chains were selected;
2. internal gaps remain disconnected rather than becoming false termini;
3. nonstandard residues have authoritative chemistry and bonds;
4. histidine, disulfide, terminus, and missing-atom choices are expected;
5. the pose, score function, and packed types use the same device; and
6. a scorer is rerendered after any change to atom or block layout.

## Examples and reference

{ref}`Structure I/O tutorial </tutorial/01_tmol_tutorial.ipynb#1.-basics>` · {doc}`I/O API </api/io>` · {doc}`Ligand preparation </user_guide/ligands>`
