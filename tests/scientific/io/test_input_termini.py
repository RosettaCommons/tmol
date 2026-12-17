"""Supplied terminal atoms and names survive pose construction."""

import numpy as np
import pytest

from tmol_core.io import atom_array_from_file
from tmol_core.io.input_termini import EXPLICIT_TERMINI, _with_stated_termini
from tests.data import data_path
from .hydrogens import hydrogens_on


@pytest.mark.parametrize(
    "source,chain,residue",
    [
        ("2f9b", "L", 142),
        ("2f9b", "T", 109),
        ("2f9b", "T", 155),
        ("2f9b", "T", 205),
        ("5myx", "B", 217),
        ("3t0x", "A", 107),
        ("3t0x", "B", 106),
    ],
)
@pytest.mark.parametrize("rename_hydrogen", [False, True])
def test_declared_aldehyde_does_not_become_a_carboxylate(
    api, source, chain, residue, rename_hydrogen, device
):
    """PDBbind explicitly caps these carbonyls with C-H, not carboxylate OXT."""
    from biotite.structure.io.pdb import PDBFile

    path = data_path("sweep_regressions", f"terminal_aldehyde_{source}.pdb")
    structure = PDBFile.read(path).get_structure(model=1, include_bonds=True)
    structure = structure[(structure.chain_id == chain) & (structure.res_id == residue)]
    hydrogen = np.flatnonzero(structure.atom_name == "HXT")[0]
    carbon = np.flatnonzero(structure.atom_name == "C")[0]
    assert structure.bonds.get_bonds(int(hydrogen))[0].tolist() == [carbon]
    assert np.linalg.norm(structure.coord[carbon] - structure.coord[hydrogen]) == (
        pytest.approx(1.09, abs=0.002)
    )
    assert "OXT" not in structure.atom_name
    if rename_hydrogen:
        structure.atom_name[hydrogen] = "Hcarbon"
    original = structure.copy()
    with pytest.raises(
        ValueError,
        match=rf"Unsupported terminal hydrogen count at {chain}:{residue}:\w+/C: "
        "supplied 1, database forms support at most 0",
    ):
        api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=False
        )
    np.testing.assert_array_equal(structure.coord, original.coord)
    np.testing.assert_array_equal(structure.atom_name, original.atom_name)
    np.testing.assert_array_equal(structure.bonds.as_array(), original.bonds.as_array())


@pytest.mark.parametrize("bondless_consecutive", [False, True])
def test_supplied_neutral_terminus_breaks_a_short_gap(
    default_database, api, backend, device, bondless_consecutive
):
    structure = atom_array_from_file(
        data_path("sweep_regressions", "stated_terminus_5lh4.pdb")
    )
    terminal_residue = 132
    if bondless_consecutive:
        structure.bonds = None
        terminal_residue = 131
        structure.res_id[structure.res_id == 132] = terminal_residue
    original = structure.copy()
    pose = api.pose_stack_from_atom_array(
        structure, device=device, optimize_hydrogens=False
    )
    assert hydrogens_on(pose, "A", terminal_residue)[2]["N"] == 2
    assert (pose.inter_residue_connections[0, 0, :, 0] < 0).all()
    assert (pose.inter_residue_connections[0, 1, :, 0] < 0).all()
    block_type = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 1])
    ]
    offset = int(pose.block_coord_offset[0, 1])
    supplied = structure[
        (structure.res_id == terminal_residue) & np.isfinite(structure.coord).all(-1)
    ]
    actual = pose.coords[
        0, [offset + block_type.atom_to_idx[n] for n in supplied.atom_name]
    ]
    np.testing.assert_allclose(backend.numpy(actual), supplied.coord, atol=1e-5)
    np.testing.assert_array_equal(structure.coord, original.coord)
    if original.bonds is None:
        assert structure.bonds is None
    else:
        np.testing.assert_array_equal(
            structure.bonds.as_array(), original.bonds.as_array()
        )
    backend.assert_ligand_minimizes(pose, default_database)


@pytest.mark.parametrize("fixture,residue", [("2gyi", 65), ("1hdq", 274)])
def test_pdb_reader_preserves_supplied_short_gap_termini(
    default_database, api, backend, device, fixture, residue
):
    structure = atom_array_from_file(
        data_path("sweep_regressions", f"supplied_terminus_{fixture}.pdb")
    )
    terminal = structure[
        (structure.res_id == residue) & np.isfinite(structure.coord).all(-1)
    ]
    assert {"H1", "H2"} <= set(terminal.atom_name)
    # The preceding residue is an unsupported aldehyde. Parsing preserves
    # both sides of the gap; score the supported neutral amine independently.
    bonds = structure.bonds.as_array()
    assert (structure.res_id[bonds[:, 0]] == structure.res_id[bonds[:, 1]]).all()
    with pytest.raises(ValueError, match="Unsupported terminal hydrogen count"):
        api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=False
        )
    pose = api.pose_stack_from_atom_array(
        terminal, device=device, optimize_hydrogens=False
    )
    assert hydrogens_on(pose, "A", residue)[2]["N"] == 2
    assert (pose.inter_residue_connections[0, :, :, 0] < 0).all()
    block_type = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 0])
    ]
    offset = int(pose.block_coord_offset[0, 0])
    actual = pose.coords[
        0, [offset + block_type.atom_to_idx[n] for n in terminal.atom_name]
    ]
    np.testing.assert_allclose(backend.numpy(actual), terminal.coord, atol=1e-5)
    backend.assert_ligand_minimizes(pose, default_database)


def test_generated_polymer_terminal_names_respect_supplied_parents(
    api, backend, device
):
    structure = atom_array_from_file(
        data_path("sweep_regressions", "terminal_name_collision_1a8i.pdb")
    )
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        ligand_seed=0,
        return_context=True,
    )
    assert hydrogens_on(pose, "A", 680)[2]["O3"] == 1
    assert hydrogens_on(pose, "A", 680)[2]["N"] == 1
    assert (pose.inter_residue_connections[0, 1, :2, 0] >= 0).all()
    actual = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
    for mode in ("given", "partial", "absent"):
        original = structure.copy()
        h = int(
            np.flatnonzero((original.res_id == 680) & (original.atom_name == "H3"))[0]
        )
        o = int(
            np.flatnonzero((original.res_id == 680) & (original.atom_name == "O3"))[0]
        )
        if mode == "partial":
            original.bonds.remove_bond(h, o)
        elif mode == "absent":
            original.bonds = None
        marked = _with_stated_termini(
            original, context.parameter_database.chemical, context.canonical_ordering
        )
        if EXPLICIT_TERMINI in marked.get_annotation_categories():
            assert not marked.get_annotation(EXPLICIT_TERMINI)[
                marked.res_id == 680
            ].any()
        assert marked.bonds.get_bonds(h)[0].tolist() == [o]
        np.testing.assert_array_equal(marked.coord, original.coord)
    # Known generated names can explicitly retain the supplied O3-H coordinate.
    named = structure.copy()
    o3_h = (named.res_id == 680) & (named.atom_name == "H3")
    named.atom_name[o3_h] = "HO3"
    retained = api.pose_stack_from_atom_array(
        named,
        device=device,
        context=context,
        optimize_hydrogens=False,
        ligand_hydrogens="input",
    )
    retained_atoms = api.atom_array_from_pose_stack(
        retained, context.canonical_ordering
    )
    actual_h = retained_atoms[
        (retained_atoms.res_id == 680) & (retained_atoms.atom_name == "HO3")
    ]
    np.testing.assert_allclose(actual_h.coord, named.coord[o3_h], atol=1e-5)
    for residue in (679, 680, 681):
        source = structure[(structure.res_id == residue) & (structure.element != "H")]
        dest = actual[actual.res_id == residue]
        by_name = dict(zip(dest.atom_name, dest.coord))
        np.testing.assert_allclose(
            [by_name[n] for n in source.atom_name], source.coord, atol=1e-5
        )
    backend.assert_ligand_minimizes(pose, context.parameter_database)


def test_pocket_terminal_oxygen_survives_unrelated_hydrogen_name(api, backend, device):
    structure = atom_array_from_file(
        data_path("sweep_regressions", "terminal_pocket_2jdm.pdb")
    )
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        ligand_seed=0,
        return_context=True,
    )
    block_type = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 0])
    ]
    assert "OXT" in block_type.atom_to_idx
    assert not {"up", "down"} & {c.name for c in block_type.connections}
    source = structure[
        (structure.res_name == "GLY")
        & (structure.res_id == structure.res_id[0])
        & (structure.element != "H")
    ]
    assert len(source) == 5
    offset = int(pose.block_coord_offset[0, 0])
    actual = pose.coords[
        0, [offset + block_type.atom_to_idx[n] for n in source.atom_name]
    ]
    np.testing.assert_allclose(backend.numpy(actual), source.coord, atol=1e-5)
    # The cropped pocket's default amino-terminus convention is unchanged.
    assert (
        hydrogens_on(
            pose,
            str(pose.pdb_info.chain_labels[0, 0]),
            int(pose.pdb_info.residue_labels[0, 0]),
        )[2]["N"]
        == 3
    )
    backend.assert_ligand_minimizes(pose, context.parameter_database)


@pytest.mark.parametrize("cap", ["nh2", "nme"])
def test_capped_peptide_builds_bonds_scores_and_gradients(cap, api, backend, device):
    xp = backend.xp
    pose, context = api.pose_stack_from_file(
        data_path("ncaa_fixtures") / f"capped_peptide_ace_{cap}.cif",
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        return_context=True,
    )
    types = [
        pose.packed_block_types.active_block_types[int(i)]
        for i in pose.block_type_ind[0]
    ]
    assert [t.name for t in types] == ["ACE", "ALA", cap.upper()]
    assert types[0].down_connection_ind == -1
    assert types[2].up_connection_ind == -1
    for left in range(2):
        right = left + 1
        up, down = types[left].up_connection_ind, types[right].down_connection_ind
        assert pose.inter_residue_connections[0, left, up].tolist() == [right, down]
        assert pose.inter_residue_connections[0, right, down].tolist() == [left, up]
    assert "OXT" not in types[1].atom_to_idx

    def xyz(block, name):
        index = int(pose.block_coord_offset[0, block]) + types[block].atom_to_idx[name]
        return pose.coords[0, index]

    elements = {
        a.name: a.element for a in context.parameter_database.chemical.atom_types
    }
    element = {a.name: elements[a.atom_type] for a in types[2].atoms}
    neighbors = {b for a, b, *_ in types[2].bonds if a == "N"}
    neighbors.update(a for a, b, *_ in types[2].bonds if b == "N")
    hydrogens = sorted(n for n in neighbors if element[n] == "H")
    carbons = sorted(n for n in neighbors if element[n] == "C")
    assert len(hydrogens) == (2 if cap == "nh2" else 1)
    nitrogen, carbon = xyz(2, "N"), xyz(1, "C")
    third = xyz(2, carbons[0]) if carbons else xyz(1, "CA")
    normal = xp.linalg.cross(carbon - nitrogen, third - nitrogen)
    normal = normal / xp.linalg.norm(normal)
    for hydrogen in hydrogens:
        vector = xyz(2, hydrogen) - nitrogen
        assert 0.95 < float(xp.linalg.norm(vector)) < 1.1
        assert abs(float(vector.dot(normal))) < 0.02
    score = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    values, grad = backend.score_and_grad(pose, score)
    assert np.isfinite(values).all()
    assert np.isfinite(grad).all()
