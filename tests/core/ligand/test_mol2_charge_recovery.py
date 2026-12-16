import pytest

from tests.data import DATA
from tmol_core.ligand._detect import _nonstandard_residue_info_from_mol2_block


@pytest.mark.parametrize(
    "unusable", ["untrusted", "fractional", "nonfinite", "incomplete", "conflicting"]
)
def test_missing_charge_is_not_guessed_without_consistent_constraints(unusable):
    text = (DATA / "sweep_regressions/aromatic_charge_3djf.mol2").read_text()
    if unusable == "untrusted":
        text = text.replace("USER_CHARGES", "GASTEIGER")
    elif unusable == "conflicting":
        # All stated neutral atoms contradict this ligand's prepared +1 total.
        count = len(text.split("@<TRIPOS>ATOM\n")[1].split("@<TRIPOS>")[0].splitlines())
        text += "@<TRIPOS>UNITY_ATOM_ATTR\n" + "".join(
            f"{i + 1} 1\ncharge 0\n" for i in range(count)
        )
    else:
        lines = text.splitlines()
        index = lines.index("@<TRIPOS>ATOM") + 1
        fields = lines[index].split()
        if unusable == "incomplete":
            fields.pop()
        else:
            fields[-1] = (
                "nan" if unusable == "nonfinite" else str(float(fields[-1]) + 0.25)
            )
        lines[index] = " ".join(fields)
        text = "\n".join(lines) + "\n"
    with pytest.raises(ValueError, match="sanitizable chemical graph"):
        _nonstandard_residue_info_from_mol2_block(text)


def test_mmff_rejects_incorrect_formal_charge():
    from rdkit import Chem
    from tmol_core.ligand._rdkit_backend import mmff94_charges

    # RDKit MMFF gives this dianion total charge -1. It must trigger the existing
    # EEM fallback, not silently charge a doubly deprotonated molecule as -1.
    mol = Chem.AddHs(Chem.MolFromSmiles("[S-]C[S-]"))
    assert Chem.GetFormalCharge(mol) == -2
    assert mmff94_charges(mol) is None
