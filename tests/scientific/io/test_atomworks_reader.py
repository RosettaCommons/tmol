"""Exercise shared parsing through chemical preparation and minimization."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.core.io.atomworks import write_halogen_cif
from tests.data import DATA, read_text
from tests.scientific.execution import score_and_minimize
from tests.scientific.ligand.preparation import residue_charges
from tests.scientific.pose import (
    assert_all_source_connections,
    block_type_names,
    real_coords,
)
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import LigandPreparationError
from tmol_core.runtime import to_numpy

pytest.importorskip("atomworks")


def _assert_finite_score(backend, pose, database=None):
    sfxn = backend.api().beta2016_score_function(device=pose.device, param_db=database)
    energy, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(energy).all()
    assert np.isfinite(grad).all()


def test_file_hydrogen_policy_through_scoring(tmp_path, ubq_pdb, api, backend, device):
    from biotite.structure.io import pdbx

    source = api.atom_array_from_pose_stack(
        api.pose_stack_from_file(
            ubq_pdb,
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
    )
    index = np.flatnonzero((source.res_name == "ALA") & (source.element == "H"))[0]
    source.coord[index] += [0.2, 0.1, -0.1]
    file = pdbx.CIFFile()
    pdbx.set_structure(file, source)
    path = tmp_path / "hydrogens.cif"
    file.write(path)
    array = atom_array_from_file(path)
    pose = api.pose_stack_from_file(path, device=device, optimize_hydrogens=False)
    for result in (array, api.atom_array_from_pose_stack(pose)):
        selected = (
            (result.res_id == source.res_id[index])
            & (result.atom_name == source.atom_name[index])
            & (result.chain_id == source.chain_id[index])
        )
        np.testing.assert_allclose(
            result.coord[selected], source.coord[index][None], atol=0.001
        )
    _assert_finite_score(backend, pose)


@pytest.mark.parametrize(
    "source_charge,should_fail", [("0", True), ("-1", False), ("?", False)]
)
def test_isolated_halogen_charge_provenance(
    tmp_path, api, device, source_charge: str, should_fail: bool
) -> None:
    """Reject authored neutral halogen without overriding source or CCD charge."""
    path = write_halogen_cif(tmp_path, source_charge)
    source = atom_array_from_file(path)
    assert source.entity_id.tolist() == ["1"]
    assert source.tmol_polymer_entity.tolist() == [False]
    expected_charge = 0 if source_charge == "0" else -1
    assert source.charge.tolist() == [expected_charge]
    assert source.tmol_source_formal_charge.tolist() == [source_charge]
    before = {
        name: source.get_annotation(name).copy()
        for name in source.get_annotation_categories()
    }
    bonds_before = source.bonds.as_array().copy()

    if should_fail:
        with pytest.raises(
            LigandPreparationError,
            match=(
                r"QHX: source explicitly declares formal charge 0.*"
                r"CCD component definition declares -1.*HCl-like.*"
                r"Correct the source.*params_files.*strict_ligands=False"
            ),
        ):
            api.pose_stack_from_atom_array(
                source,
                device=device,
                prepare_ligands=True,
                ligand_seed=17,
                optimize_hydrogens=False,
            )
    else:
        pose, context = api.pose_stack_from_atom_array(
            source,
            device=device,
            prepare_ligands=True,
            ligand_seed=17,
            optimize_hydrogens=False,
            return_context=True,
        )
        block_type = pose.block_type(0, 0)
        assert set(block_type.atom_to_idx) == {"X1"}
        assert sum(
            residue_charges(context.parameter_database, block_type).values()
        ) == (pytest.approx(-1, abs=1e-3))
        assert np.isfinite(real_coords(pose)).all()

    assert source.get_annotation_categories() == list(before)
    for name, values in before.items():
        np.testing.assert_array_equal(source.get_annotation(name), values)
    np.testing.assert_array_equal(source.bonds.as_array(), bonds_before)


@pytest.mark.parametrize(
    "fixture,atom",
    [
        ("bonded_bromide_1mhk", ("BR", "BR")),
        ("unsigned_carboxylate_charge_3zlp", ("GLU", "OE1")),
        ("oxygen_charge_seven_7tjm", ("GLU", "OE2")),
    ],
)
def test_deposited_charge_its_bonded_atom_cannot_carry_is_ignored(
    fixture, atom, api, device
):
    """1MHK states a bromide's -1 on a Br bonded to a uridine C5, 3ZLP a
    carboxylate's -1 as +1 and 7TJM +7 on a carboxylate O; the pH decides them."""
    path = DATA / "sweep_regressions" / f"{fixture}.cif.zst"
    array = atom_array_from_file(path)
    site = (array.res_name == atom[0]) & (array.atom_name == atom[1])

    assert array.charge[site].tolist() == [0]
    assert array.tmol_formal_charge_specified[site].tolist() == [False]
    pose = api.pose_stack_from_file(
        path, device=device, prepare_ligands=True, optimize_hydrogens=False
    )
    assert np.isfinite(to_numpy(pose.coords)).all()


def test_declared_disulfides_sharing_a_sulfur_keep_the_nearest(api, device, recwarn):
    """6CNB declares CYS L:51 in disulfides to L:34 (2.90 A) and L:48 (2.48 A)."""
    path = DATA / "sweep_regressions" / "shared_disulfide_sulfur_6cnb.cif.zst"
    array = atom_array_from_file(path)
    sulfur = np.flatnonzero(array.atom_name == "SG")
    pairs = {
        tuple(sorted(int(array.res_id[a]) for a in bond[:2]))
        for bond in array.bonds.as_array()
        if bond[0] in sulfur and bond[1] in sulfur
    }

    assert pairs == {(48, 51)}
    assert any("L:34-L:51" in str(w.message) for w in recwarn)
    pose = api.pose_stack_from_file(path, device=device, optimize_hydrogens=False)
    assert np.isfinite(to_numpy(pose.coords)).all()


@pytest.mark.parametrize(
    "fixture, names, kept, dropped",
    [
        ("ion_alternates_8a7k", ["MN", "MG"], {501, 502, 503}, {504, 505, 506}),
        ("ion_alternates_3f7l", ["CU", "CU1"], {201}, {202}),
        ("glycerol_alternates_1p4k", ["GOL"], {296}, {297}),
    ],
)
def test_residues_occupying_one_site_keep_one(
    fixture, names, kept, dropped, api, device
):
    """8A7K models Mn and Mg at half occupancy on each site, and 1P4K two
    half-occupied GOL its struct_conn bonds to each other, without altloc ids;
    3F7L writes the conformers of a Cu (0.8 and 0.2) in two chains."""
    path = DATA / "sweep_regressions" / f"{fixture}.cif.zst"
    with pytest.warns(UserWarning, match="one residue per site"):
        array = atom_array_from_file(path)
    read = set(array.res_id[np.isin(array.res_name, names)].tolist())

    assert kept <= read and not dropped & read
    pose = api.pose_stack_from_file(
        path, device=device, prepare_ligands=True, optimize_hydrogens=False
    )
    assert np.isfinite(to_numpy(pose.coords)).all()


def test_alternate_chains_load_by_assembly(api, device):
    path = DATA / "sweep_regressions" / "alternate_polymer_chains_1gtv.cif.zst"
    array = atom_array_from_file(path)
    assert set(array.chain_id[array.is_polymer]) == {"A", "B"}
    for assembly_id in ("1", "2"):
        pose, context = api.pose_stack_from_file(
            path,
            device=device,
            assembly_id=assembly_id,
            prepare_ligands=True,
            optimize_hydrogens=False,
            return_context=True,
        )
        score_and_minimize(pose, context)


def test_label_chains_sharing_an_author_site_keep_one_residue(backend, api, device):
    path = DATA / "sweep_regressions" / "shared_author_site_3bln.cif.zst"
    with pytest.warns(UserWarning, match="one residue per site"):
        array = atom_array_from_file(path)
    site = (array.chain_id == "A") & (array.res_id == 147)
    assert set(array.res_name[site]) == {"MPD"}
    assert len(set(array.atom_name[site])) == site.sum() == 8
    assert set(array.res_id[array.res_name == "MRD"]) == {145, 146}

    pose, context = api.pose_stack_from_file(
        path,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )
    assert np.isfinite(to_numpy(pose.coords)).all()
    _assert_finite_score(backend, pose, context.parameter_database)


def _source_coords(pose, xyz, block, names):
    atom_ids = pose.block_type(0, block).atom_to_idx
    indices = [atom_ids[name] for name in names]
    return xyz[int(pose.block_coord_offset[0, block]) + np.asarray(indices)]


@pytest.mark.parametrize(
    "fixture",
    [
        "ncaa_fixtures/capped_peptide_ace_nh2.cif",
        "ncaa_fixtures/beta_peptide_3c3g.cif",
        "ncaa_fixtures/na_dna_8og_183d.cif",
        "ncaa_fixtures/na_dna_5mc_1d17.cif",
        "ncaa_fixtures/na_rna_2ome_310d.cif",
        "ncaa_fixtures/na_dna_ttd_1ttd.cif",
        "atomworks_regressions/hydrolase_intermediate_1tqh.cif.zst",
        "atomworks_regressions/phosphate_charge_4js1.cif.zst",
        "atomworks_regressions/chloride_complex_4hbt.cif.zst",
        "atomworks_regressions/triphosphate_rna_4gxy.cif",
        "atomworks_regressions/unresolved_modified_polymer_1xj9.cif.zst",
        "atomworks_regressions/missing_phosphate_rna_5w1i.cif",
    ],
)
def test_shared_parser_builds_and_scores_general_chemistry(fixture, api, device):
    pose, context = api.pose_stack_from_file(
        DATA / fixture,
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        return_context=True,
    )
    xyz = to_numpy(pose.coords[0])
    array = atom_array_from_file(DATA / fixture)
    array = array[array.res_name != "HOH"]
    if "1tqh" in fixture or "4hbt" in fixture:
        residues = list(struc.residue_iter(array))
        unresolved = np.array([not np.isfinite(r.coord).any() for r in residues])
        # No wholly unresolved residues may be dropped from these structures.
        assert not unresolved.any()
    if "1xj9" in fixture:
        from collections import Counter

        residues = list(struc.residue_iter(array))
        excluded = [
            r.res_name[0] == "LYS" or not np.isfinite(r.coord).any() for r in residues
        ]
        expected = {"LYS": 2}
        assert (
            Counter(r.res_name[0] for r, skip in zip(residues, excluded) if skip)
            == expected
        )
        keep = np.repeat(np.logical_not(excluded), [len(r) for r in residues])
        # Only the two isolated lysine nitrogens have observed coordinates.
        assert np.isfinite(array.coord[~keep]).all(-1).sum() == 2
        array = array[keep]
        assert len(list(struc.residue_iter(array))) == 16
    if "5w1i" in fixture:
        residues = list(struc.residue_iter(array))
        assert [r.res_name[0] for r in residues] == ["A", "G", "C", "C"]
        assert not np.isfinite(residues[1].coord[residues[1].atom_name == "O3'"]).any()
        # The backbone-incomplete G is excluded; C retains its phosphate
        # across that gap and builds it from its own resolved sugar frame.
        array = array[np.repeat([True, False, True, True], list(map(len, residues)))]
        cytidine = residues[2]
        # The author reader can also retain the template's unresolved
        # leaving oxygen; it is not part of an internal nucleotide type.
        leaving = cytidine.atom_name == "OP3"
        assert not np.isfinite(cytidine.coord[leaving]).any()
        cytidine = cytidine[~leaving]
        missing = ~np.isfinite(cytidine.coord).all(-1)
        assert set(cytidine.atom_name[missing]) == {"P", "OP1", "OP2"}
        actual = _source_coords(pose, xyz, 1, cytidine.atom_name)
        np.testing.assert_array_equal(actual[~missing], cytidine.coord[~missing])
        assert np.isfinite(actual[missing]).all()
    assert_all_source_connections(pose, array)
    if "/na_" in fixture:
        # Capping must displace only terminal oxygen, preserving both retained
        # phosphate oxygens and their supplied coordinates in the final pose.
        for i, residue in enumerate(struc.residue_iter(array)):
            bt = pose.block_type(0, i)
            offset = int(pose.block_coord_offset[0, i])
            for name in ("OP1", "OP2"):
                observed = residue[
                    (residue.atom_name == name) & np.isfinite(residue.coord).all(-1)
                ]
                if len(observed):
                    assert name in bt.atom_to_idx
                    np.testing.assert_allclose(
                        xyz[offset + bt.atom_to_idx[name]],
                        observed.coord[0],
                        atol=1e-6,
                    )
        if "8og" in fixture:
            nucleotide = array[array.res_name == "8OG"]
            assert "OP2" in nucleotide.atom_name and "OP3" not in nucleotide.atom_name
    if "1tqh" in fixture:
        # The observed tetrahedral intermediate has four single bonds at CAI:
        # restoring the free component's carbonyl would overfill that carbon.
        ligand = array.res_name == "4PA"
        carbon = int(np.flatnonzero(ligand & (array.atom_name == "CAI"))[0])
        oxygen = int(np.flatnonzero(ligand & (array.atom_name == "OAD"))[0])
        neighbors, orders = array.bonds.get_bonds(carbon)
        assert len(neighbors) == 4 and np.all(orders == struc.BondType.SINGLE)
        assert oxygen in neighbors and array.charge[oxygen] == -1
        assert (
            np.count_nonzero(
                (array.res_name[neighbors] == "SER")
                & (array.atom_name[neighbors] == "OG")
            )
            == 1
        )
        for bi, residue in enumerate(struc.residue_iter(array)):
            if residue.res_name[0] == "4PA":
                bt = pose.block_type(0, bi)
                assert "conj_CAI" in bt.connection_to_cidx
                np.testing.assert_array_equal(
                    _source_coords(pose, xyz, bi, residue.atom_name), residue.coord
                )
    if "4js1" in fixture or "4hbt" in fixture:
        # The input phosphate carries -3. Its prepared form at pH 7.4 is HPO4(2-).
        ion, names, charge = (
            ("PO4", {"P", "O1", "O2", "O3", "O4", "HO2"}, -3)
            if "4js1" in fixture
            else ("CL", {"CL"}, -1)
        )
        for bi, residue in enumerate(struc.residue_iter(array)):
            if residue.res_name[0] != ion:
                continue
            bt = pose.block_type(0, bi)
            assert set(bt.atom_to_idx) == names
            if ion == "PO4":
                from rdkit import Chem

                generated_smiles = api.ligand.ligand_smiles_from_atom_array(
                    residue, res_name=ion
                )
                generated = Chem.MolFromSmiles(generated_smiles)
                assert generated_smiles == "O=P([O-])([O-])[O-]"
                assert Chem.GetFormalCharge(generated) == charge
            else:
                assert residue.charge.tolist() == [charge]
                assert residue.tmol_formal_charge_specified.tolist() == [True]
            assert np.isfinite(
                list(residue_charges(context.parameter_database, bt).values())
            ).all()
            np.testing.assert_array_equal(
                _source_coords(pose, xyz, bi, residue.atom_name), residue.coord
            )
    if "4gxy" in fixture:
        nucleotide = next(struc.residue_iter(array))
        bt = pose.block_type(0, 0)
        assert bt.base_name == "GTP"
        assert {connection.name for connection in bt.connections} == {"up"}
        aliases = {alias.alt_name: alias.name for alias in bt.atom_aliases}
        elements = {
            at.name: at.element for at in context.parameter_database.chemical.atom_types
        }
        assert sum(elements[atom.atom_type] == "P" for atom in bt.atoms) == 3
        missing = ~np.isfinite(nucleotide.coord).all(-1)
        assert set(nucleotide.atom_name[missing]) == {"PG", "O1G", "O2G", "O3G"}
        names = [aliases.get(name, name) for name in nucleotide.atom_name]
        actual = _source_coords(pose, xyz, 0, names)
        np.testing.assert_array_equal(actual[~missing], nucleotide.coord[~missing])
        assert np.isfinite(actual[missing]).all()
    score_and_minimize(pose, context, max_iter=100)


def test_pdb_modified_polymer_preserves_chain_and_scores(tmp_path, api, device):
    from biotite.structure.io import pdb

    source = atom_array_from_file(DATA / "ncaa_fixtures/phosphopeptide_5ema.cif")
    source = source[
        np.isfinite(source.coord).all(-1) & ~np.isin(source.element, ["H", "D"])
    ]
    file = pdb.PDBFile()
    file.set_structure(source)
    path = tmp_path / "phosphopeptide.pdb"
    file.write(path)
    observed = file.get_structure(model=1)
    array = atom_array_from_file(path)
    np.testing.assert_array_equal(array.coord, observed.coord)
    assert array.bonds is not None  # Preserve any authored CONECT records.
    assert set(array.chain_id) == set(source.chain_id)
    assert np.all(array.tmol_polymer_entity)
    assert set(array.res_name) == set(source.res_name)
    pose, context = api.pose_stack_from_file(
        path,
        device=device,
        prepare_ligands=True,
        return_context=True,
        ligand_seed=17,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
        ligand_hydrogens="input",
    )
    charges = context.parameter_database.scoring.elec.atom_charge_parameters
    # Database partial charges are rounded; their sum retains phosphate's -2 state.
    assert sum(row.charge for row in charges if row.res == "SEP") == pytest.approx(
        -2, abs=1e-3
    )
    assert_all_source_connections(pose, array)
    xyz = to_numpy(pose.coords[0])
    for residue in struc.residue_iter(observed):
        block = np.flatnonzero(pose.pdb_info.residue_labels[0] == residue.res_id[0])[0]
        np.testing.assert_array_equal(
            _source_coords(pose, xyz, block, residue.atom_name), residue.coord
        )
    score_and_minimize(pose, context, max_iter=20)


def test_known_and_unknown_chemistry_share_file_contract(
    tmp_path, monkeypatch, api, device
):
    """MOL2 preparation makes atom-only PDB/CIF sufficient for scoring."""
    from biotite.structure.io import pdb, pdbx
    from tmol_core.ligand import _preparation as preparation

    mol2 = DATA / "protein_ligand_test/ace.lig.mol2"
    source = api.ligand.nonstandard_residue_info_from_mol2(
        mol2, res_name="ZZQ"
    ).atom_array
    params_path = tmp_path / "ligand.tmol"
    param_db, _ = api.ligand.prepare_ligand_from_mol2(mol2, res_name="ZZQ", seed=17)
    api.ligand.write_params_from_mol2(mol2, params_path, res_name="ZZQ", seed=17)
    declared_bonds = source.bonds
    source.bonds = None

    def unexpected(*args, **kwargs):
        raise AssertionError("Known chemistry must not regenerate")

    for extension in ("pdb", "cif"):
        file = pdb.PDBFile() if extension == "pdb" else pdbx.CIFFile()
        if extension == "pdb":
            file.set_structure(source)
        else:
            pdbx.set_structure(file, source)
            for category in list(file.block):
                if category != "atom_site":
                    del file.block[category]
        path = tmp_path / f"coordinates.{extension}"
        file.write(path)
        if extension == "pdb":
            connected = source.copy()
            connected.bonds = declared_bonds
            file.set_structure(connected)
            connected_path = tmp_path / "connectivity.pdb"
            file.write(connected_path)
            untyped = atom_array_from_file(connected_path)
            assert untyped.bonds.get_bond_count() > 0
            assert np.all(untyped.bonds.as_array()[:, 2] == 0)
            with pytest.raises(
                LigandPreparationError, match="ZZQ.*chemical bond orders"
            ):
                api.pose_stack_from_atom_array(
                    untyped,
                    device=device,
                    prepare_ligands=True,
                    optimize_hydrogens=False,
                )
        with monkeypatch.context() as patch:
            patch.setattr(preparation, "_prepare_ligand_via_smiles", unexpected)
            array = atom_array_from_file(path)
            np.testing.assert_allclose(array.coord, source.coord, atol=0.001)
            assert list(array.atom_name) == list(source.atom_name)
            pose, context = api.pose_stack_from_file(
                path,
                device=device,
                prepare_ligands=True,
                param_db=param_db,
                optimize_hydrogens=False,
                return_context=True,
            )
            score_and_minimize(pose, context, max_iter=10)
            reloaded, reloaded_context = api.pose_stack_from_file(
                path,
                device=device,
                ligand_params_files=[str(params_path)],
                optimize_hydrogens=False,
                return_context=True,
            )
            score_and_minimize(reloaded, reloaded_context, max_iter=1)
        with pytest.raises(LigandPreparationError, match="ZZQ.*chemical bond orders"):
            api.pose_stack_from_atom_array(
                array,
                device=device,
                prepare_ligands=True,
                optimize_hydrogens=False,
            )


def test_pdb_link_records_reach_the_pose(tmp_path, api, device):
    """A PDB's LINK records are bonds, and its HETATM residues keep their numbers.

    1HZY cropped around the two Zn of chain A, with LINK and no CONECT records; its
    HETATM records list ZN 401 and 402 before FMT 369, which carbamylates LYS 169.
    """
    import re

    fixture = DATA / "sweep_regressions" / "zn_link_records_1hzy.pdb.zst"
    coordination, single = struc.BondType.COORDINATION, struc.BondType.SINGLE
    links = {
        ("HIS55.NE2", "ZN401.ZN"): coordination,
        ("HIS57.NE2", "ZN401.ZN"): coordination,
        ("ASP301.OD2", "ZN401.ZN"): coordination,
        ("HIS201.ND1", "ZN402.ZN"): coordination,
        ("HIS230.NE2", "ZN402.ZN"): coordination,
        ("FMT369.O1", "ZN401.ZN"): coordination,
        ("FMT369.O2", "ZN402.ZN"): coordination,
        ("LYS169.NZ", "FMT369.C"): single,
        ("HOH876.O", "ZN401.ZN"): coordination,
        ("HOH876.O", "ZN402.ZN"): coordination,
        ("HOH897.O", "ZN402.ZN"): coordination,
    }

    def read_links(path):
        array = atom_array_from_file(path)
        label = [
            f"{r}{i}.{a}"
            for r, i, a in zip(array.res_name, array.res_id, array.atom_name)
        ]
        residue = struc.get_all_residue_positions(array)
        found = {
            frozenset((label[i], label[j])): struc.BondType(t)
            for i, j, t in array.bonds.as_array()
            if residue[i] != residue[j]
        }
        return array, found

    array, found = read_links(fixture)
    assert found == {frozenset(pair): kind for pair, kind in links.items()}
    hetero = array[array.hetero]
    assert (np.diff(hetero.res_id) >= 0).all()
    assert [
        (int(i), str(n)) for i, n in zip(*struc.get_residues(hetero), strict=True)
    ] == [
        (369, "FMT"),
        (401, "ZN"),
        (402, "ZN"),
        (408, "EDO"),
        (425, "EDO"),
        (876, "HOH"),
        (897, "HOH"),
    ]

    # A LINK longer than a covalent bond, or to a symmetry mate, is no bond.
    text = read_text(fixture)
    hydrogen_bond = (
        "LINK         OD1 ASP A 301                 O   HOH A 876     1555   1555  2.60"
    )
    symmetry_mate = (
        "LINK         OD1 ASP A 301                ZN    ZN A 402     1555   2555  2.30"
    )
    extra = tmp_path / "extra_links.pdb"
    extra.write_text(text.replace("LINK", f"{hydrogen_bond}\n{symmetry_mate}\nLINK", 1))
    assert read_links(extra)[1] == found

    pose = api.pose_stack_from_file(
        fixture,
        device=device,
        prepare_ligands=True,
        ligand_seed=17,
        optimize_hydrogens=False,
    )
    labels = pose.pdb_info.residue_labels[0]
    joined = set()
    types = pose.packed_block_types.active_block_types
    connections = to_numpy(pose.inter_residue_connections[0])
    for block, index in enumerate(pose.block_type_ind[0].tolist()):
        block_type = types[index]
        backbone = {block_type.up_connection_ind, block_type.down_connection_ind}
        for connection in range(len(block_type.connections)):
            other = connections[block, connection, 0]
            if connection not in backbone and other >= 0:
                joined.add(frozenset((int(labels[block]), int(labels[other]))))
    # The pose drops the waters; every other link joins two blocks.
    assert joined == {
        frozenset(int(re.search(r"\d+", atom)[0]) for atom in pair)
        for pair in links
        if not pair[0].startswith("HOH")
    }


@pytest.mark.parametrize(
    "fixture, res_ids, names",
    [
        # heme (altloc A) and Zn-porphyrin (B) as two residues on CYS A:14 and A:17
        ("heme_alternates_1i54", [1104, 1105], {"HEC"}),
        # KGQ A:201 (altloc A) over A:202 (altloc B)
        ("kgq_alternates_4m8y", [201, 202], {"KGQ"}),
    ],
)
def test_pdb_keeps_one_alternate_per_linked_group(fixture, res_ids, names, api, device):
    """Alternates written as separate residues are read as one: no heavy atoms of
    two residues overlap."""
    from scipy.spatial import cKDTree

    path = DATA / "sweep_regressions" / f"{fixture}.pdb.zst"
    array = atom_array_from_file(path)
    assert set(array.res_name[np.isin(array.res_id, res_ids)]) == names
    heavy = ~np.isin(np.char.upper(array.element.astype(str)), ("H", "D"))
    heavy = array[heavy & np.isfinite(array.coord).all(-1)]
    residue = struc.get_all_residue_positions(heavy)
    pairs = cKDTree(heavy.coord).query_pairs(1.2, output_type="ndarray")
    assert (residue[pairs[:, 0]] == residue[pairs[:, 1]]).all()
    pose = api.pose_stack_from_file(
        path,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    assert np.isfinite(to_numpy(pose.coords)).all()


def test_coordinate_only_pdb_keeps_its_caps_in_the_chain(api, device):
    """1COI with its coordinates only, no LINK or CONECT records: the HETATM caps
    ACE A:0 and NH2 A:30 bond to GLU A:1 N and GLY A:29 C, so they stay in chain A."""

    fixture = DATA / "sweep_regressions" / "capped_peptide_1coi.pdb.zst"
    pose = api.pose_stack_from_file(
        fixture,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    names = [name for name in block_type_names(pose) if name is not None]
    assert names[:2] == ["ACE", "GLU"]
    assert names[-3:] == ["GLY", "NH2", "SO4"]
