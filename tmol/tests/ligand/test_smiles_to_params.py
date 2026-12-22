import sys

from scripts.ligand_prep.smiles_to_params import main
from tmol.ligand import load_params_file


def test_smiles_to_params_writes_readable_file(tmp_path, monkeypatch):
    prefix = tmp_path / "ethanol"
    args = ["CCO", str(prefix), "--res-name", "ETL", "--seed", "17"]
    monkeypatch.setattr(sys, "argv", ["smiles_to_params.py", *args])
    main()

    (prep,) = load_params_file(tmp_path / "ethanol.tmol")
    assert prep.residue_type.name == "ETL"
    assert len(prep.residue_type.atoms) == 9
