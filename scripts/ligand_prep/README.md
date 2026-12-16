# Small-molecule ligand prep

`smiles_to_params.py` turns a SMILES string into a
tmol `.tmol` params file, driving tmol's ligand pipeline (`tmol/ligand/`).

The standard tmol installation includes all ligand-preparation dependencies.

### Python API (preferred)

```python
from tmol.ligand import (
    prepare_ligand_from_smiles,   # SMILES -> (ParameterDatabase, CanonicalOrdering)
    prepare_ligand_from_mol2,     # mol2   -> (ParameterDatabase, CanonicalOrdering)
    write_params_from_mol2,       # mol2   -> tmol .tmol params file
)
```

### CLI driver

```bash
python scripts/ligand_prep/smiles_to_params.py "<SMILES>" <out_prefix> \
    [--res-name L_1] [--ph 7.4] [--no-protonate] \
    [--heavy-chi-samples] [--seed N]
# writes <out_prefix>.tmol
```

The SMILES path runs the canonical protocol end to end: normalize bare `[O]`
→ `[O-]`, Dimorphite-DL protonate at the given pH, RDKit 3D + MMFF94 mol2,
then read that mol2 verbatim. Pass
`--seed` to fix the conformer, or `--no-protonate` to pin an
already-protonated SMILES.

The [DUD scoring checks](../../tests/scientific/ligand/test_dud_ligands.py)
and [SMILES checks](../../tmol/tests/ligand/test_smiles_semantic.py)
compare against RosettaVS references under `tmol/tests/data/`.
