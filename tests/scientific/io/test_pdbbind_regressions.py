"""PDBbind preparation, chain breaks and explicit terminal chemistry."""

from tests.data import data_path, unpack_pdbbind
from tmol_core.io import atom_array_from_file
from tmol_core.ligand._detect import _nonstandard_residue_info_from_file


def test_sdf_ligand_writes_params_like_its_mol2(tmp_path, api):
    """Parameters are written from 3GE7's SDF as from its MOL2: one residue with
    the MOL2's heavy atoms and net charge."""

    infos = []
    for ext in ("mol2", "sdf"):
        path = unpack_pdbbind(tmp_path, f"cyclic_acylguanidinium_3ge7.{ext}.zst")
        output = tmp_path / f"{ext}.tmol"
        api.ligand.write_params_from_mol2(path, output, res_name="AFQ")
        infos.append(_nonstandard_residue_info_from_file(path, res_name="AFQ"))
        assert "AFQ" in output.read_text()
    mol2, sdf = (info.atom_array for info in infos)
    assert sorted(sdf.element[sdf.element != "H"]) == sorted(
        mol2.element[mol2.element != "H"]
    )
    assert int(sdf.charge.sum()) == int(mol2.charge.sum())


def test_pdb_charge_column_states_an_ion_charge(build_pose):
    """PoseBusters' 6TW5 writes its chloride as Cl1- in the PDB charge column, so
    the lone ion is prepared as the anion the file states."""
    ion = atom_array_from_file(
        data_path("pdbbind_regressions", "chloride_charge_column_6tw5.pdb.zst")
    )
    pose = build_pose(ion, prepare_ligands=True)
    assert int((pose.block_type_ind >= 0).sum()) == 1


def test_heavy_atom_sdf_ligands_are_prepared(tmp_path, build_pose):
    """PoseBusters SDFs have no hydrogens: their Kekule bonds say which ring N
    carries one (6T88 imidazole), and the aromatic bonds AtomWorks' protonation
    returns keep their atoms aromatic (6TW5 indazole)."""
    for name in (
        "heavy_atom_imidazole_6t88.sdf.zst",
        "heavy_atom_indazole_6tw5.sdf.zst",
    ):
        ligand = atom_array_from_file(unpack_pdbbind(tmp_path, name))
        pose = build_pose(ligand, prepare_ligands=True)
        assert int((pose.block_type_ind >= 0).sum()) == 1


def test_a_capped_chain_break_is_a_terminus(build_pose):
    """PrepWizard caps 1ERR's break after A 380 with H1 and H2 on ALA 382, which
    no mid-chain ALA holds, so ALA 382 is an N-terminus."""
    protein = atom_array_from_file(
        data_path("pdbbind_regressions", "capped_break_1err.pdb.zst")
    )
    pose = build_pose(protein)
    bts = pose.packed_block_types.active_block_types
    labels = pose.pdb_info.residue_labels[0].tolist()
    block = int(pose.block_type_ind[0, labels.index(382)])
    # The deposited neutral N has H1/H2: selecting charged ALA:nterm would
    # invent a third hydrogen. Preserve the supplied terminal chemistry.
    assert bts[block].name == "ALA:nterm_neutral"
    assert "H3" not in bts[block].atom_to_idx


def _bonded(pose, first, second):
    labels = pose.pdb_info.residue_labels[0].tolist()
    partners = pose.inter_residue_connections[0, labels.index(first), :, 0]
    return labels.index(second) in partners.tolist()


def test_pocket_is_one_chain_broken_at_its_gaps(build_pose):
    """A pocket PDB with a blank chain ID reads as one chain, and GLY 119 and
    TYR 121, 3 A apart across the missing residue 120, are not bonded."""
    pocket = atom_array_from_file(
        data_path("pdbbind_regressions", "pocket_1gpk.pdb.zst")
    )
    assert set(pocket.chain_id) == {"A"}
    pose = build_pose(pocket)
    assert _bonded(pose, 118, 119) and not _bonded(pose, 119, 121)


def test_numbered_bond_across_a_gap_is_not_kept(build_pose):
    """Residues numbered 37 and 38 but 5.6 A apart are bonded only when asked."""
    structure = atom_array_from_file(
        data_path("pdbbind_regressions", "numbered_gap_3kgp.pdb.zst")
    )
    for threshold, bonded in ((2.4, False), (0.0, True)):
        pose = build_pose(structure, missing_density_distance_threshold=threshold)
        assert _bonded(pose, 37, 38) == bonded
