"""Unknown-residue handling at the public structure readers."""

from functools import partial
import warnings

import biotite.structure as struc
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.io.atom37 import atomized_atom37
from tests.scientific.pose import block_type_names

_PDB = data_path("pdb", "byo_sam.pdb")
_PROTEIN = ["MET:nterm", "GLU", "THR:cterm"]
_COMPLETE = [*_PROTEIN, "BYO", "SAM"]
_OMITTED = r"BYO \(B:401\).*SAM \(B:402\)"


@pytest.fixture
def atoms(api):
    return api.atom_array_from_file(_PDB)


def _residue_shape(canonical):
    types = (
        canonical["res_types"] if isinstance(canonical, dict) else canonical.res_types
    )
    return types.shape


@pytest.mark.parametrize(
    "reader",
    [
        "pose_stack_from_file",
        "pose_stack_from_atom_array",
        "canonical_form_from_biotite",
        pytest.param("pose_stack_from_pdb", marks=pytest.mark.jax_only),
        pytest.param("canonical_form_from_pdb", marks=pytest.mark.jax_only),
        pytest.param("pose_stack_from_biotite", marks=pytest.mark.jax_only),
    ],
)
def test_unknown_residue_policy(reader, api, device, atoms, caplog):
    if reader == "pose_stack_from_file":
        read = partial(
            api.pose_stack_from_file, _PDB, device=device, optimize_hydrogens=False
        )
    elif reader == "pose_stack_from_atom_array":
        read = partial(
            api.pose_stack_from_atom_array,
            atoms,
            device=device,
            optimize_hydrogens=False,
        )
    elif reader == "canonical_form_from_biotite":
        read = partial(api.io.canonical_form_from_biotite, atoms)
    elif reader == "pose_stack_from_pdb":
        read = partial(api.pose_stack_from_pdb, _PDB)
    elif reader == "canonical_form_from_pdb":
        read = partial(api.io.canonical_form_from_pdb, _PDB)
    else:
        read = partial(api.io.pose_stack_from_biotite, atoms)

    with pytest.warns(UserWarning, match=_OMITTED) as caught:
        result = read()
    assert sum("Omitting unrecognized residues" in str(w.message) for w in caught) == 1
    assert "Unrecognized 3lc BYO (omitted B:401)" in caplog.messages
    assert "Unrecognized 3lc SAM (omitted B:402)" in caplog.messages
    if reader.startswith("canonical_form"):
        assert _residue_shape(result) == (1, 3)
    else:
        assert block_type_names(result) == _PROTEIN

    with pytest.raises(ValueError, match=_OMITTED):
        read(unknown_residues="raise")


def test_prepared_ligands_are_recognized(api, device, atoms, caplog, backend):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "Omitting unrecognized residues")
        pose, context = api.pose_stack_from_file(
            _PDB,
            device=device,
            prepare_ligands=True,
            return_context=True,
            optimize_hydrogens=False,
            unknown_residues="raise",
        )
        reused = api.pose_stack_from_atom_array(
            atoms,
            context=context,
            device=device,
            optimize_hydrogens=False,
            unknown_residues="raise",
        )
        options = dict(
            canonical_ordering=context.canonical_ordering, unknown_residues="raise"
        )
        assert block_type_names(pose) == block_type_names(reused) == _COMPLETE
        assert _residue_shape(api.io.canonical_form_from_biotite(atoms, **options)) == (
            1,
            5,
        )
        if backend.framework == "jax":
            assert _residue_shape(api.io.canonical_form_from_pdb(_PDB, **options)) == (
                1,
                5,
            )
            pdb = api.file_from_pose_stack(pose, file_format="pdb")
            complete = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
            options["packed_block_types"] = context.packed_block_types
            assert (
                block_type_names(api.pose_stack_from_pdb(pdb, **options)) == _COMPLETE
            )
            assert (
                block_type_names(api.io.pose_stack_from_biotite(complete, **options))
                == _COMPLETE
            )
    assert not any("Unrecognized 3lc" in msg for msg in caplog.messages)


def test_prepared_atom37_checks_residues_at_setup(api, device, atoms):
    topology, _ = atomized_atom37(atoms)
    context = api.io.build_context_from_atom_array(topology, device=device)
    with pytest.raises(ValueError, match=_OMITTED):
        api.io.prepare_atom37_pose_builder(topology, context, unknown_residues="raise")
    with pytest.warns(UserWarning, match=_OMITTED):
        api.io.prepare_atom37_pose_builder(topology, context)


def test_canonical_reader_rejects_dangling_bond_in_stack(api, atoms):
    """A missing crosslink partner cannot be treated as a polymer gap."""
    met = np.flatnonzero((atoms.res_name == "MET") & (atoms.atom_name == "SD"))[0]
    byo = np.flatnonzero(atoms.res_name == "BYO")[0]
    atoms.bonds = struc.BondList(atoms.array_length())
    atoms.bonds.add_bond(met, byo, struc.BondType.SINGLE)
    stack = struc.stack([atoms, atoms])
    with pytest.warns(UserWarning, match=_OMITTED) as caught:
        with pytest.raises(
            ValueError, match=r"covalent partner:.*MET B:1/SD.*BYO B:401/N1"
        ):
            api.io.canonical_form_from_biotite(stack)
    assert len(caught) == 1


def test_solvent_is_silent_even_in_strict_mode(api, device):
    protein = "".join(
        line for line in _PDB.read_text().splitlines(True) if line.startswith("ATOM")
    )
    water = (
        "HETATM 7001  O   HOH B 501       0.000   0.000   0.000  1.00 20.00           O\n"
        "HETATM 7002  O   WAT B 502       3.000   0.000   0.000  1.00 20.00           O\n"
        "HETATM 7003  O   DOD B 503       6.000   0.000   0.000  1.00 20.00           O\n"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "Omitting unrecognized residues")
        pose = api.pose_stack_from_file(
            protein + water,
            file_format="pdb",
            device=device,
            optimize_hydrogens=False,
            unknown_residues="raise",
        )
    assert block_type_names(pose) == _PROTEIN


def test_invalid_policy_and_no_supported_residues(api, device):
    read = partial(api.pose_stack_from_file, device=device, optimize_hydrogens=False)
    with pytest.raises(ValueError, match="unknown_residues must be one of"):
        read(_PDB, unknown_residues="ignore")
    unknown = "".join(
        line for line in _PDB.read_text().splitlines(True) if line.startswith("HETATM")
    )
    with pytest.warns(UserWarning, match=_OMITTED):
        with pytest.raises(ValueError, match="No supported residues remain"):
            read(unknown, file_format="pdb")
