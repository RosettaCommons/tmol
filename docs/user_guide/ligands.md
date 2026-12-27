# Ligand Preparation

Prepare ligand parameters, reuse them across structures, and calculate interaction scores.

Preparation produces protonated coordinates, MMFF94 charges, TMol atom types,
and Cartesian bonded parameters in a new `ParameterDatabase`. The resulting
types support scoring and minimization.

<span id="chemistry-classes"></span>

## Supported chemistry

TMol does not model open-shell ligands. For example, preparing neutral nitric
oxide (CCD `NO`) raises a ligand preparation error. Adding a hydrogen would
produce nitroxyl (`HNO`), a different molecule.

`prepare_ligands=True` also handles nonstandard polymers and covalent groups.
Backbone type is inferred from connectivity. The following fixtures use this
same preparation path:

| Class | Example fixture |
| --- | --- |
| Modified alpha-amino acid (PTM) | `ncaa_fixtures/collagen_hyp_1bkv.cif` (4-hydroxyproline), `ncaa_fixtures/phosphopeptide_5ema.cif` (phosphoserine) |
| N-substituted backbone | `ncaa_fixtures/nmethyl_peptide_6mvz.cif` |
| Beta and gamma backbones | `ncaa_fixtures/beta_peptide_3c3g.cif`, `ncaa_fixtures/gamma_peptide_1gac.cif` |
| D-amino acid | `ncaa_fixtures/6dmz_mod_d.cif` (with its L mirror, `6dmz_mod_l.cif`) |
| Terminal caps | `ncaa_fixtures/capped_peptide_ace_nme.cif`, `capped_peptide_ace_nh2.cif` |
| Chromophore / macrocycle | `ncaa_fixtures/chromophore_nrq_3svu.cif` |
| Modified DNA | `ncaa_fixtures/na_dna_5mc_1d17.cif` (5-methylcytosine), `na_dna_8og_183d.cif` (8-oxoguanine), `na_dna_ttd_1ttd.cif` (thymine dimer) |
| Modified RNA | `ncaa_fixtures/na_rna_psu_1bzt.cif` (pseudouridine), `na_rna_2ome_310d.cif` (2'-O-methyl) |
| N- and O-glycans | `covalent_fixtures/nglycan_tree_1ax2.cif`, `covalent_fixtures/oglycan_sia_1g1s.cif` |
| Covalent conjugate | `covalent_fixtures/lys_biotin_1bdo.cif` (biotinylated lysine) |
| Covalent inhibitor | `covalent_fixtures/peptide_inhibitor_7zv5.cif` |

These fixtures are available under `tmol/tests/data` in a source checkout or
source distribution; release wheels omit tests and fixtures. For example, load
your own mmCIF containing a nonstandard polymer:

```python
import torch
from tmol import atom_array_from_file, pose_stack_from_atom_array

array = atom_array_from_file("modified_polymer.cif")
pose, context = pose_stack_from_atom_array(
    array, device=torch.device("cpu"), prepare_ligands=True,
    ligand_seed=17, packer_seed=19,
    ligand_params_output="modified.tmol", return_context=True,
)
```

`context.parameter_database` carries the generated chemistry. On a later
run, replace `ligand_params_output` with `ligand_params_files=["modified.tmol"]`
to reuse the saved parameters. Reuse the context across structures that share
the same components; see [Reuse a prepared context](#reuse-a-prepared-context).

For a covalent attachment, the `gen_torsions` term scores torsions with three atoms
in the residue and one in its partner when a generic parameter matches
and no backbone, Dunbrack, or nucleic acid torsion already scores that
rotation. For example, in glycosylated Asn the CG–ND2 bond has amide
resonance. Preparation uses the aromatic bond class for torsion lookup,
so the potential favors a planar amide.

Older `.tmol` files can store this bond as `SINGLE`. TMol warns when it
recognizes an affected attachment and preserves the stored parameters.
To update them, prepare the original structure again without passing the
old file in `params_files`, then save the new parameters.

A prepared polymer residue records which backbone it was recognized as in
`properties.polymer.backbone_type`: `alpha_aa`, `nonstandard_aa`, `dna`, `rna`,
or `nonstandard_na`. That value selects the terminus patches and the torsion
terms the residue is scored with, so it is the first thing to check when a
residue is not treated the way you expect.

<span id="entry-points"></span>

## Preparation functions

There are three single-ligand entry points:

```python
from tmol.ligand import (
    prepare_ligand_from_cif,
    prepare_ligand_from_mol2,
    prepare_ligand_from_smiles,
)

param_db, canonical_ordering = prepare_ligand_from_mol2("ligand.mol2")
param_db, canonical_ordering = prepare_ligand_from_cif("ligand.cif")
param_db, canonical_ordering = prepare_ligand_from_smiles("c1ccccc1C(=O)O", res_name="L_1")
```

Each returns a new `(ParameterDatabase, CanonicalOrdering)`. The input database
is not mutated.

MOL2 and CIF input use their bond tables to derive chemistry; source heavy-atom
names are retained. CIF and SMILES preparation apply pH-dependent protonation
(default pH 7.4) and generate conformers. TMol applies generated charges by
atom index, using MMFF94 and warning when it falls back to EEM.

For both `prepare_ligand_from_mol2()` and `write_params_from_mol2()`,
`mode` selects the protonation state and partial charges.

- `mode="auto"` (default): preserve complete inputs with explicit hydrogens
  and finite partial charges from a supported charge model. The total must
  match the formal charge or zero (for neutralized models) within 0.001.
  Otherwise TMol regenerates the charges and protonation state.
- `mode="keep"`: require prepared input and preserve its protonation and charges.
- `mode="regenerate"`: always run pH-dependent preparation, including for
  neutralized phosphate inputs with explicit hydrogens and valid partial charges.

Check that the supplied protonation state matches your target pH. The MOL2
charge model alone cannot establish it.

### Choose a reference for minimization

`geometry` independently selects the reference for equilibrium bond lengths,
angles and internal coordinates.

- `geometry="optimize"` (default) relaxes a copy of the supplied or generated
  conformer with MMFF94 or UFF. This avoids treating a stretched bond as its
  own target. UFF holds five-coordinate centers and their bonded neighbors
  fixed to preserve trigonal-bipyramidal geometry.
- `geometry="keep"` uses the supplied coordinates. Choose this for a trusted
  reference. If protonation changes which hydrogens are present, TMol rebuilds
  them on the input heavy atoms.

For example, to keep the supplied charges while relaxing the reference, use
`mode="keep"` with the default `geometry="optimize"`. To keep the input
coordinates while assigning new charges at the requested pH, use
`mode="regenerate", geometry="keep"`.

To preserve both, prepare a trusted reference once and load each starting pose
with the same residue name, atom names and chemistry. Use `tmol_jax` in place
of `tmol` for JAX.

```python
from tmol import pose_stack_from_file
from tmol.ligand import prepare_ligand_from_mol2

param_db, _ = prepare_ligand_from_mol2(
    "reference.mol2", res_name="L_1", mode="keep", geometry="keep"
)
pose = pose_stack_from_file("start.pdb", param_db=param_db)
```

Preparation and parameter export require finite ligand reference coordinates,
covalent bond lengths within 50% of the sum of the two covalent radii, and
bond angles of at least 40°. These checks catch gross errors. Always verify
the bond table after editing connectivity. The starting pose can be distorted
and is unaffected by reference optimization.

<span id="loading-complexes"></span>

## Load a complex

For full protein-ligand structures, load with Biotite and let
`pose_stack_from_atom_array()` prepare every non-standard residue:

```python
import torch
import tmol

from tmol import ParameterDatabase, atom_array_from_file, pose_stack_from_atom_array

device = torch.device("cuda" if tmol.has_cuda() and torch.cuda.is_available() else "cpu")
structure = atom_array_from_file("complex.cif")

pose_stack, context = pose_stack_from_atom_array(
    structure,
    device=device,
    prepare_ligands=True,
    param_db=ParameterDatabase.get_default(),
    return_context=True,
)
```

Known residues need only residue names, atom names, and coordinates. For example,
prepare a ligand from MOL2 once, then load coordinate-only PDB or CIF complexes:

```python
from tmol import pose_stack_from_file
from tmol.ligand import write_params_from_mol2

write_params_from_mol2(
    "ligand.mol2", "ligand.tmol", res_name="L_1", mode="auto"
)
pose_stack, context = pose_stack_from_file(
    "complex.pdb", device=device,
    ligand_params_files=["ligand.tmol"],
    return_context=True,
)
```

Use the complex's ligand residue name and matching atom names. Alternatively,
pass the database returned by `prepare_ligand_from_mol2()` as `param_db=`.
Neither route regenerates known ligand parameters.

For mixtures of known and unknown components, add `prepare_ligands=True`: saved
parameters are reused, and only unknown chemistry enters preparation. Unknown
residues need chemical bond orders from the input or CCD; otherwise the error
names the residue that needs more information. PDB `CONECT` records alone do not
provide those orders.

Name a custom ligand with a code containing `_` (TMol generates `L_1`, `L_2`, ...):
no CCD entry has one. A PDB or CIF residue whose atoms or bonds contradict the CCD
entry of its name (PDBbind names ligands `MOL` or `ACT`) is read as its own component.

<span id="reuse-prepared-context"></span>

## Reuse a prepared context

When scoring many structures that contain the same ligand definitions, build
the structure-independent context once:

```python
from tmol.io import build_context_from_atom_array
from tmol import pose_stack_from_atom_array

context = build_context_from_atom_array(struct0, device=device, prepare_ligands=True)
for structure in structures:
    pose_stack = pose_stack_from_atom_array(structure, device=device, context=context)
```

This skips rebuilding the parameter database, canonical ordering, residue type
set, and packed block types for every structure.

<span id="persist-prepared-ligands"></span>

## Save prepared ligands

For manual edits or cold reuse, write `.tmol` params and load them later:

```python
from tmol import ParameterDatabase
from tmol.ligand import prepare_ligands

param_db, canonical_ordering = prepare_ligands(
    atom_array,
    ph=7.4,
    params_output="my_ligands.tmol",
)

param_db, canonical_ordering = prepare_ligands(
    atom_array,
    param_db=ParameterDatabase.get_default(),
    params_files=["my_ligands.tmol"],
)
```

If you already have a `LigandPreparation` or a list of them, pass it to
{func}`tmol.ligand.write_params_file` to write the same format.

To load the saved parameters when building a pose:

```python
pose_stack, context = pose_stack_from_atom_array(
    structure,
    device=device,
    prepare_ligands=True,
    ligand_params_files=["my_ligands.tmol"],
    return_context=True,
)
```

<span id="smiles-to-params-cli"></span>

## Prepare from SMILES

From the root of a TMol checkout, this example writes `ethanol.tmol`:

```bash
python scripts/ligand_prep/smiles_to_params.py 'CCO' ethanol --seed 17
```

The first argument is the SMILES string. The second is the output path
without the `.tmol` extension. The default residue name is `L_1`. Use
`--res-name` to match your structure and `--seed` for a reproducible conformer.
Use `--ph` to set the target pH or `--no-protonate` to keep the input state.

For SMILES, `properties.protonation.pH` records the requested pH, even when
skipped. The `method` field records whether TMol called `dimorphite` or kept
the `input` state. Older files can omit this field. The `protonation_state`
label groups residues for packing. Use the atom charges for net charge.

`.tmol` is TMol's YAML parameter format. Its optional `chemical`, `elec`, and
`cartbonded` sections must be mappings or `null`; omitted and `null` sections
mean no entries. Record sections such as `chemical.residues` and
`elec.atom_charge_parameters` must be lists of mappings or `null`. Malformed
values such as `elec: false` raise an error rather than discarding that section.

## Interaction scores

Use the ligand-aware score function with an explicit ligand block mask:

```python
from tmol.ops import calculate_block_pair_ddg

interaction = calculate_block_pair_ddg(
    pose_stack,
    ligand_mask,
    sfxn=sfxn,
    minimize=False,
    pack=False,
    param_db=context.parameter_database,
)
```

With both flags disabled, the helper returns a fixed-coordinate, weighted
cross-mask block-pair interaction score. `minimize` defaults to `True`;
`pack=True` additionally invokes
local repacking. Set those options only when the resulting refined structure is
part of the intended scoring convention.

## Troubleshooting

`prepare_ligands=True` is strict by default. An unpreparable ligand raises
`LigandPreparationError` rather than silently disappearing. Pass
`strict_ligands=False` only when dropping unprepared ligands is acceptable.

If pose construction warns about omitted unrecognized residues or logs
`Unrecognized 3lc <NAME> (omitted ...)`, the residue code was not in the active
`CanonicalOrdering` and was dropped under the default `unknown_residues="drop"`
policy. Usually this means the ligand was not prepared (`prepare_ligands=False`)
or was skipped under lenient preparation (`strict_ligands=False`). Pass
`prepare_ligands=True` (or supply parameters via `ligand_params_files=` /
`param_db=`) to retain it, or pass `unknown_residues="raise"` to reject
unrecognized residues with a `ValueError`.

If a ligand appears to score as zero, make sure the score function was built
from the ligand-extended database:

```python
sfxn = beta2016_score_function(device=device, param_db=context.parameter_database)
```

## Public API

Import supported ligand-preparation functions from `tmol.ligand`. Files whose
names begin with an underscore are implementation details and may change
without a compatibility alias. The {doc}`ligand API reference </api/ligand>`
lists the currently supported exports.

## Examples and reference

{ref}`Ligand tutorial </tutorial/01_tmol_tutorial.ipynb#4.-ligands-and-ncaas>` · {doc}`Ligand API </api/ligand>` · {doc}`Scoring </user_guide/scoring>` · {doc}`Ligand docking </workflows/ligand_docking>`

### Hypervalent phosphorus

AtomWorks 3.1.2 is the minimum supported release. TMol preserves declared
trigonal-bipyramidal phosphorus stereochemistry during conformer generation and
hydrogen rebuilding. When AtomWorks assigns one missing P–H and four observed
single bonds determine its direction, TMol completes that hydrogen at 1.42 Å
without moving the supplied atoms. Distorted finite shells are accepted so
minimization can improve their geometry. Coincident, non-finite or directionally
ambiguous neighbors raise an error. This compatibility path does not infer hydrogen counts or
change phosphorus bond orders, and needs no unreleased AtomWorks installation.

### Metal-bound ligand charges

Removing a donor proton changes the residue's net charge by −1, including when
partial charges were supplied by the caller. TMol transfers the departing
hydrogen's charge offset to its donor and preserves the other supplied offsets.
Multiple deprotonated donors use charges for their combined molecular state;
individual donor patches are not independent charge tables that can be overlaid.

Charge differences use MMFF94 when both states conserve their formal charges.
Otherwise TMol reports use of its existing EEM model for both states, evaluated on
the same reference geometry. It validates finite charges and the net charge
change. Reference chemistry is part of scoring-cache identity, and joint states
are calculated only when requested rather than enumerating all donor subsets.
Complete caller-supplied charges for the exact compound variant take precedence.
If individual donor charge tables were customized, supply the complete compound
variant explicitly so their intended combined charges are unambiguous.
