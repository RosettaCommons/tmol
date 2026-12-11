# Model and structure integrations

Construct a `PoseStack` from structure files, Biotite arrays, or model
coordinate tensors. Use the tensor interfaces when gradients must reach model outputs.

## Structure files and annotated arrays

AtomWorks handles PDB, CIF, compressed CIF and binary CIF parsing. The shared
constructor retains chemical identity and declared bonds, including unresolved
atoms at NaN:

```python
import torch
import tmol

from tmol import pose_stack_from_file, beta2016_score_function

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
pose_stack, context = pose_stack_from_file(
    "complex.cif",
    device=device,
    prepare_ligands=True,
    return_context=True,
)
sfxn = beta2016_score_function(device=device, param_db=context.parameter_database)
```

Use `atom_array_from_file()` to inspect or select the parsed topology before
passing it to `pose_stack_from_atom_array()`. An existing AtomWorks or Biotite
array uses that same constructor. Preserve its bond table and chemical
annotations when selecting atoms.

Parsing marks unresolved atoms; TMol reconstructs supported missing coordinates
from chemical construction frames. An unresolved backbone or an underdetermined
ligand requires an explicit input policy or additional geometry. The score
function must use the pose's device and prepared parameter database. See
{ref}`Ligands and NCAAs </tutorial/01_tmol_tutorial.ipynb#4.-ligands-and-ncaas>` for
preparation, strict errors and reusable parameter bundles.

## Direct prediction tensors

Prediction tensors go through `tmol.io.pose_stack_from_atom37()`. Build the
predictor's slot layout once with `tmol.io.atom37_slot_map_for_ordering()`,
naming the atom that occupies each slot of each residue type; this works for
AtomWorks' `UNIFIED_ATOM37_ENCODING`, atom14, or any other named layout.
Coordinates have shape `[batch, residues, slots, 3]`; residue-type indices and
chain IDs have shape `[batch, residues]`. Residue-type indices refer to the
canonical ordering of the context from `tmol.io.build_context_from_atom_array()`,
so translate the predictor's token IDs into that ordering first. Tensor shape
alone does not identify an encoding.

The
{download}`executable model-input tutorial <../model_input_example.ipynb>`
implements OpenFold and RoseTTAFold2 examples. It shows final-recycle selection, explicit masks, batched scoring and gradients,
and both preservation and rebuilding of RF2's supplied hydrogen slots. Those
model-specific mappings belong in the caller; TMol has no separate OpenFold or
RF2 constructor.

Keep coordinate mapping in Torch to preserve gradients to prediction tensors.
When inference globally disables gradients, use `torch.enable_grad()` around
construction and scoring. Differentiate the score through `pose_stack.coords`
without detaching it. Cache the named-layout mapping for repeated predictions;
use the prepared topology path below for repeated Atom37 guidance or search.

### Equivalent methyl labels in VAL and LEU predictions

A named slot layout identifies atoms; it does not resolve a predictor's
interchangeable atom labels. A model trained with permutation-invariant
reconstruction can exchange the two equivalent methyl groups of ordinary VAL
or LEU while preserving the same unlabeled heavy-atom geometry. TMol's residue
templates use specific names for torsions and hydrogen construction frames:

| Residue | Equivalent methyl names | Named template dependencies |
| --- | --- | --- |
| VAL | `CG1`, `CG2` | `chi1` uses `CG1`; the `HB` construction frame uses `CG2` |
| LEU | `CD1`, `CD2` | `chi2` uses `CD1`; the `HG` construction frame uses `CD2` |

TMol automatically normalizes these equivalent labels to the selected native
template convention **before building missing hydrogens**. This applies to
AtomArray/file inputs, tensor-only Atom37 inputs, and prepared builders on every
replay. Supplied methyl hydrogens and per-atom occupancy/B-factor values move
with their parent methyl. The input tensors and arrays are unchanged.

TMol compares `(CB, CA, CG1, CG2)` for VAL and `(CG, CB, CD1, CD2)` for LEU
with ideal template coordinates indexed by **icoor name**. The orientation
decision uses detached float64 coordinates; a gather on the live tensor routes
gradients back to the original model slots. Returned source atom mappings and
post-OptH coordinate restoration include the permutation. Prepared builders
cache only topology: the naming decision is recalculated for each frame.

Only equivalent native methyl neighborhoods qualify. Different atom types,
connectivity, charge/H states, or isotope labels exclude a branch. Tensor-only
inputs take their chemistry from the selected residue types; represent modified
chemistry explicitly rather than labelling it as ordinary VAL/LEU. Missing
branch-defining atoms retain the usual missing-atom behavior. Other residue
symmetries and backbone stereochemistry are unchanged.

Distorted but numerically resolved predictions remain admissible: there is no
`0.05` geometry-quality cutoff for inputs. Nonfinite/coincident defining atoms
or orientation unresolved within `64 * float64 epsilon` raise `ValueError`.
The native ideal template has a separate sanity check.

Integrations that bind a packed pose directly, bypassing pose construction,
can use the same public implementation: `build_methyl_branch_plan()` qualifies
native/source graphs, `prepare_methyl_branch_indices()` caches topology-only
indices, and `normalize_methyl_branches()` returns live heavy coordinates and a
destination-to-source row permutation. Apply that result to both hydrogen
completion and live-heavy restoration. `METHYL_NAMING_PROTOCOL` identifies the
numerical policy; cache qualification must also bind the installed TMol sources.

## One tensor path for any chemistry

When the residue types are already resolved, pose construction needs no
structure object at all. `pose_stack_from_atom37()` takes tensors the whole
way, for canonical and noncanonical chemistry alike:

```python
from tmol.io import atom37_slot_map_for_ordering, pose_stack_from_atom37

slot_map = atom37_slot_map_for_ordering(
    context.canonical_ordering, atom_names_by_slot, device=device
)
pose_stack = pose_stack_from_atom37(
    atom37_coords,       # [pose, token, slot, xyz], autograd-tracked
    res_types,           # [pose, token] into context.canonical_ordering
    chain_id,            # [pose, token]
    context,
    slot_map=slot_map,
    covalent_bonds=covalent_bonds,   # [n, 5]: pose, res1, atom1, res2, atom2
)
```

Residue identity comes from `res_types`, and any covalent chemistry the polymer
connections do not already describe comes from `covalent_bonds`, so glycans,
ligands and conjugated residues need no `AtomArray`. `slot_map` is built once
per (ordering, layout) pair from the residue-type table; omit it to use the
standard Atom37 layout, which covers the canonical amino acids.

The `AtomArray` entry points below remain the way to *derive* these tensors
when chemistry has to be read from a structure. Both routes build the pose with
the same internal constructor.

## Differentiable AtomWorks Atom37 coordinates

For a model that predicts AtomWorks unified Atom37 coordinates, keep chemical
identity and connectivity in its Biotite `AtomArray` and route only coordinates
from the model tensor. Annotate each supported atom with its model `token_id`
and `atom37_slot`, build the chemistry context once, and reuse it across model
steps:

```python
import torch

from tmol.io import (
    build_context_from_atom_array,
    prepare_atom37_pose_builder,
)
from tmol import beta2016_score_function

# atom_array is the AtomWorks-produced topology. atom37_slots is a per-atom
# integer array from the same unified encoding; use -1 for an unmapped atom.
atom_array.set_annotation("atom37_slot", atom37_slots)

context = build_context_from_atom_array(
    atom_array,
    device=atom37_coords.device,
    prepare_ligands=True,
)
pose_builder = prepare_atom37_pose_builder(atom_array, context)

# One call accepts one sample or a same-topology batch. The builder can be
# reused at every diffusion, guidance, or search step.
pose_stack = pose_builder(atom37_coords)  # [sample, token, 37, xyz], float32
sfxn = beta2016_score_function(
    device=pose_stack.device,
    param_db=context.parameter_database,
)
scorer = sfxn.render_whole_pose_scoring_module(pose_stack)
score = scorer(pose_stack.coords).sum()
score.backward()
```

A single call handles one sample or a whole same-topology batch. For repeated
diffusion or search,
reuse both `pose_builder` and the scoring module for every compatible topology
and batch shape. By default (`optimize_hydrogens=True`) the builder keeps finite supplied
hydrogens where they are, builds missing atoms, and optimizes the placement of
the hydrogens it built; ASN/GLN/HIS are never flipped. `optimize_hydrogens=False` keeps
input hydrogens at their input positions and builds missing ones from ideal
geometry. For one-off conversion,
`pose_stack_from_atom37_and_topology(atom37_coords, atom_array, context)` remains
available.

Missing GLN/GLU OE1 and ASN/ASP OD1 can be rebuilt differentiably when their
terminal sibling atom is observed. Missing atoms that require sidechain packing
raise by default. With `backprop_compatible_rebuild=False`, packing rebuilds
the whole affected sidechain: its observed atoms move with the chosen rotamer
and lose their input-coordinate gradients, while the input backbone is retained.

A single `AtomArray` may provide topology for a batch of coordinate tensors. An
`AtomArrayStack` must either have the same number of models as the tensor batch
or one model that can be broadcast. Finite mapped tensor coordinates replace
the reference coordinates; unmapped slots (`-1`) retain their reference
coordinates. An all-NaN mapped triplet requests reconstruction; partially
non-finite triplets are rejected. TMol-generated atoms, such
as hydrogens, are left in their built or optimized positions. Gradients from
TMol coordinates route back to the mapped Atom37 entries even when hydrogen
optimization is enabled. Missing, out-of-range, or ambiguous routing annotations
raise `Atom37MappingError`, so callers can handle mapping failures without
catching unrelated pose-construction errors.

The context defines supported chemistry: canonical proteins, nucleic acids,
prepared noncanonical polymers, ligands, glycans and fragmented covalent groups
all use this interface. Metal parameterization remains separate. The adapter
has no residue or element allowlist; strict preparation reports chemistry that
the context cannot represent. A prepared builder owns mutable caches: use one
per calling thread, and rebuild it when chemical identity or connectivity changes.

## Examples and reference

{doc}`Model inputs </model_inputs>` · {doc}`I/O API </api/io>` · {doc}`Ligand preparation </user_guide/ligands>`
