# Ligand Preparation

Prepare ligand parameters, reuse them across structures, and calculate interaction scores.

Preparation produces protonated coordinates, MMFF94 charges, TMol atom types,
and Cartesian bonded parameters in a new `ParameterDatabase`. The resulting
types support scoring and minimization.

<span id="chemistry-classes"></span>

## Supported chemistry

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
    array, device=torch.device("cuda"), prepare_ligands=True, return_context=True
)
```

`context.parameter_database` carries the generated chemistry, and
{func}`tmol.ligand.write_params_file` persists it as `.tmol` so a later run reads
it back instead of regenerating. Reuse the context across structures that share
the same components; see [Reuse a prepared context](#reuse-a-prepared-context).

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

param_db, co = prepare_ligand_from_mol2("ligand.mol2")
param_db, co = prepare_ligand_from_cif("ligand.cif")
param_db, co = prepare_ligand_from_smiles("c1ccccc1C(=O)O", res_name="L_1")
```

Each returns a new `(ParameterDatabase, CanonicalOrdering)`. The input database
is not mutated.

MOL2 and CIF input use their bond tables to derive chemistry; source heavy-atom
names are retained. CIF and SMILES preparation apply pH-dependent protonation
(default pH 7.4), generate conformers and calculate MMFF94 charges.

MOL2 preparation and `write_params_from_mol2()` share three modes:

- `mode="auto"` (default): preserve complete inputs with supported, finite,
  charge-conserving partial charges; otherwise run the preparation pipeline.
- `mode="keep"`: require prepared input and preserve its protonation and charges.
- `mode="regenerate"`: always run pH-dependent preparation, including for
  neutralized phosphate inputs with explicit hydrogens and valid partial charges.

A MOL2 charge-model label alone does not establish the intended protonation pH.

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

param_db, co = prepare_ligands(
    atom_array,
    ph=7.4,
    params_output="my_ligands.tmol",
)

param_db, co = prepare_ligands(
    atom_array,
    param_db=ParameterDatabase.get_default(),
    params_files=["my_ligands.tmol"],
)
```

The same prepared files can be passed through IO:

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

The ligand-prep script writes a TMol `.tmol` parameter bundle:

```bash
python scripts/ligand_prep/smiles_to_params.py "<SMILES>" <out_prefix> \
    --res-name L_1 --ph 7.4
```

Useful flags include `--no-protonate`, `--heavy-chi-samples`, and
`--seed` for a reproducible conformer.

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

Each failed residue is described by a `tmol.ligand.LigandPreparationFailure`.
It records:

- The residue name, the stage that failed (`"unsupported"`, `"preparation"`,
  `"connection"`, `"fragment"`, `"database"` or `"params"`, for params files
  that disagree about the residue), and for preparation failures the step that
  raised, such as `"smiles"`, `"conformer"` or `"atom_typing"`.
- A message, the declared component type and the underlying exception.
- The residue's chemistry as preparation saw it: SMILES, formula, atom count,
  formal charges and net charge.
- Its covalent bonds to other residues and its metal-coordinating atoms.
- Whether the input or the Chemical Component Dictionary defines the
  component, and whether the input gives bond orders.

Strict loads put these in the error's `failures`:

```python
from tmol.ligand import LigandPreparationError

try:
    pose_stack, context = pose_stack_from_file(
        "complex.cif", prepare_ligands=True, return_context=True
    )
except LigandPreparationError as error:
    for failure in error.failures:
        print(failure.res_name, failure.stage, failure.message)
    raise
```

Every failure, in strict and lenient loads alike, is also logged at DEBUG on
the `tmol.ligand.failures` logger (`tmol.ligand.FAILURE_LOGGER_NAME`), with the
same object as the log record's `ligand_failure` attribute. That logger is
silent until its own level is set to DEBUG, so this changes nothing users see; a
DEBUG level inherited from the root logger does not enable it. A handler that
raises is reported once as a warning and otherwise ignored, so the load still
skips or raises as it would have. To collect failures in the background, enable
only that logger and keep its records out of other output:

```python
import logging

from tmol.ligand import FAILURE_LOGGER_NAME


class LigandFailureHandler(logging.Handler):
    def emit(self, record):
        failure = record.ligand_failure
        print(failure.res_name, failure.stage, failure.step, failure.smiles)


failure_logger = logging.getLogger(FAILURE_LOGGER_NAME)
failure_logger.setLevel(logging.DEBUG)
failure_logger.propagate = False  # keep failure records off the console
failure_logger.addHandler(LigandFailureHandler())
```

If pose construction says `Unrecognized 3lc <NAME>`, the residue code was not in
the active `CanonicalOrdering`. Usually this means the ligand was not prepared
or was skipped under lenient preparation.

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
