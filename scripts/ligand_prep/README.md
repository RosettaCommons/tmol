# Small-molecule ligand preparation

The standard TMol installation includes the ligand preparation dependencies.
See the [ligand guide](../../docs/user_guide/ligands.md) for the Python API.

To write `ethanol.tmol`, run this command from the repository root:

```bash
python scripts/ligand_prep/smiles_to_params.py 'CCO' ethanol --seed 17
```

Replace `CCO` with your SMILES and `ethanol` with the output path without
the `.tmol` extension. Set `--res-name` to match your structure (default
`L_1`). Use `--ph` to set the target pH (default 7.4), or
`--no-protonate` for an already protonated input. See `--help` for all options.

The [DUD scoring checks](../../tests/scientific/ligand/test_dud_ligands.py)
and [SMILES checks](../../tests/scientific/ligand/test_smiles_semantic.py)
compare against RosettaVS references under `tmol/tests/data/`.
