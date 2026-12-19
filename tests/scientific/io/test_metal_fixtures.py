"""Metal coordination on real structures, checked against expected.yaml."""

import biotite.structure as struc
from biotite.structure.io import pdbx
import numpy
import pytest
from tmol_core.io import atom_array_from_file
from tmol_core.chemical import _site_connections
from tmol_core.kinematics.fold_forest import EdgeType, FoldForest
from tests.data import data_path
from tests.scientific.pose import block_type_names
from .metal_fixtures import (
    EXPECTED,
    EXPECTED_ZINC_DONORS,
    FIXTURE_DIR,
    labeled_metal_bonds,
    metal_bonds,
    residue_index,
    residue_key,
    zinc_with_declared_bonds,
)


@pytest.mark.parametrize("charge, name", [(2, "FE2"), (3, "FE")])
def test_chelated_iron_keeps_its_stated_oxidation_state(api, device, charge, name):
    structure = atom_array_from_file(FIXTURE_DIR / "heme_myoglobin_5yce.cif.zst")
    iron = numpy.char.upper(structure.element.astype(str)) == "FE"
    assert iron.sum() == 1
    structure.charge[iron] = charge
    pose = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    used = [
        pose.packed_block_types.active_block_types[i]
        for i in set(pose.block_type_ind64[0].tolist())
        if i >= 0
    ]
    ions = [bt.io_equiv_class for bt in used if bt.io_equiv_class in ("FE", "FE2")]
    assert ions == [name]


def test_a_ligand_named_with_a_colon_coordinates_and_keeps_its_name(api, device):
    # the reader names an unnamed ligand like L:0; ':' also separates patch names
    structure = atom_array_from_file(FIXTURE_DIR / "heme_myoglobin_5yce.cif.zst")
    structure.res_name[structure.res_name == "HEM"] = "L:0"
    pose = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    types = pose.packed_block_types.active_block_types
    heme = [types[i].name3 for i in pose.block_type_ind64[0].tolist()].index("L:0")
    donors = {atom for d, atom in metal_bonds(pose).values() if d == heme}
    assert donors == {"NA", "NB", "NC", "ND"}
    assert "L:0" in set(api.atom_array_from_pose_stack(pose).res_name)


@pytest.mark.parametrize("stem", EXPECTED)
def test_metal_geometry_selects_the_block_type(metal_fixture, stem):
    pose_stack, _ = metal_fixture(stem)
    spec = EXPECTED[stem]
    names = {}
    for res, bt_index in enumerate(pose_stack.block_type_ind[0].tolist()):
        if bt_index >= 0:
            bt = pose_stack.packed_block_types.active_block_types[bt_index]
            names[residue_key(pose_stack, 0, res)] = bt.name
    for metal in spec["metals"]:
        expected = metal.get("block_type")
        if expected is None:
            expected = f"{metal['comp']}_{metal['geometry'] or 'irregular'}"
        assert names[(metal["chain"], metal["res"])] == expected


@pytest.mark.parametrize("stem", EXPECTED)
def test_detected_donors_match_expected(metal_fixture, stem):
    pose_stack, (co, res_types, assignments) = metal_fixture(stem)
    spec = EXPECTED[stem]
    found = {}
    for (pose, res), got in assignments:
        donors = set()
        for other, atom in got.donor_atoms:
            name3 = co.restype_io_equiv_classes[int(res_types[pose, other])]
            atom_name = co.restypes_ordered_atom_names[name3][atom]
            donors.add((*residue_key(pose_stack, pose, other), atom_name))
        found[residue_key(pose_stack, pose, res)] = (donors, got)

    for metal in spec["metals"]:
        key = (metal["chain"], metal["res"])
        donors, got = found[key]
        expected = {
            (d["chain"], d["res"], d["atom"])
            for d in spec["donors"][f"{metal['chain']}/{metal['comp']}/{metal['res']}"]
        }
        assert donors == expected, key
        if "n_open_sites" in metal:
            assert got.n_open_sites == metal["n_open_sites"], key


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_donor_is_built_in_a_form_that_can_donate(
    metal_fixture, stem, default_database
):
    # a histidine coordinating through NE2 must be HIS_D, a cysteine CYS_DEP
    pose_stack, (co, res_types, assignments) = metal_fixture(stem)
    donor_type = {
        at.name for at in default_database.chemical.atom_types if at.is_metal_donor
    }
    for (pose, _), got in assignments:
        for other, atom in got.donor_atoms:
            name3 = co.restype_io_equiv_classes[int(res_types[pose, other])]
            atom_name = co.restypes_ordered_atom_names[name3][atom]
            bt_index = int(pose_stack.block_type_ind[pose, other])
            bt = pose_stack.packed_block_types.active_block_types[bt_index]
            atom_type = {a.name: a.atom_type for a in bt.atoms}[atom_name]
            assert atom_type in donor_type, (bt.name, atom_name)


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_atom_is_built(backend, metal_fixture, stem):
    # site virtuals have no frame of their own; they must still be placed
    pose_stack, _ = metal_fixture(stem)
    assert numpy.isfinite(backend.numpy(pose_stack.coords)).all()


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_donor_is_connected_to_its_metal(metal_fixture, stem):
    pose_stack, (co, res_types, assignments) = metal_fixture(stem)
    pbt = pose_stack.packed_block_types
    irc = pose_stack.inter_residue_connections64
    for (pose, metal), got in assignments:
        metal_bt = pbt.active_block_types[int(pose_stack.block_type_ind[pose, metal])]
        partners = set()
        for name in _site_connections(metal_bt):
            res, conn = irc[pose, metal, metal_bt.connection_to_cidx[name]].tolist()
            if res >= 0:
                bt = pbt.active_block_types[int(pose_stack.block_type_ind[pose, res])]
                partners.add((res, bt.connections[conn].atom))
        expected = set()
        for res, atom in got.donor_atoms:
            name3 = co.restype_io_equiv_classes[int(res_types[pose, res])]
            expected.add((res, co.restypes_ordered_atom_names[name3][atom]))
        assert partners == expected, metal_bt.name


@pytest.mark.parametrize("stem", EXPECTED)
def test_metal_is_reached_by_a_jump(metal_fixture, stem):
    # metal bonds close on the tree instead of building it, so the ion keeps
    #    its rigid-body freedom
    pose_stack, (_, _, assignments) = metal_fixture(stem)
    ff = FoldForest.reasonable_fold_forest(pose_stack)
    edges = ff.edges[0, : ff.n_edges[0]].tolist()
    jumps = {int(EdgeType.jump), int(EdgeType.root_jump)}
    for (_, metal), _ in assignments:
        into = [e[0] for e in edges if e[2] == metal]
        assert len(into) == 1 and into[0] in jumps


def test_a_stated_thiol_hydrogen_keeps_the_cysteine_off_the_metal(api, device):
    structure = atom_array_from_file(FIXTURE_DIR / "fe_rubredoxin_30oh.cif.zst")
    structure = structure[structure.element != "H"]
    residue = (structure.res_id == 6) & (structure.chain_id == "A")
    sg, cb, ca = (
        int(numpy.flatnonzero(residue & (structure.atom_name == n))[0])
        for n in ("SG", "CB", "CA")
    )
    bond = structure.coord[sg] - structure.coord[cb]
    side = numpy.cross(bond, structure.coord[ca] - structure.coord[cb])
    direction = -0.33 * bond / numpy.linalg.norm(bond)
    direction += 0.94 * side / numpy.linalg.norm(side)
    hg = structure[[sg]]
    hg.atom_name[:], hg.element[:] = "HG", "H"
    hg.coord = structure.coord[[sg]] + 1.34 * direction / numpy.linalg.norm(direction)
    bonds = structure.bonds.as_array()
    bonds[:, :2] += bonds[:, :2] > sg
    structure.bonds = None
    with_hg = struc.concatenate([structure[: sg + 1], hg, structure[sg + 1 :]])
    with_hg.bonds = struc.BondList(
        len(with_hg), numpy.r_[bonds, [[sg, sg + 1, int(struc.BondType.SINGLE)]]]
    )

    pose_stack = api.pose_stack_from_atom_array(
        with_hg, device=device, optimize_hydrogens=False
    )
    cys = residue_index(pose_stack, "A", 6)
    names = block_type_names(pose_stack)
    assert names[cys] == "CYS"
    assert all(d != cys for d, _ in metal_bonds(pose_stack).values())
    others = [residue_index(pose_stack, "A", r) for r in (9, 39, 42)]
    assert all(names[r].startswith("CYS_DEP") for r in others)


def test_exported_structure_rebuilds_the_same_coordination(
    api, device, metal_fixture, tmp_path
):
    pose_stack, (co, _, _) = metal_fixture("zn_tetrahedral_3ks3")
    structure = api.atom_array_from_pose_stack(pose_stack, co)
    assert list(structure.atom_name[structure.res_name == "ZN"]) == ["ZN"]
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, structure)
    cif.write(str(tmp_path / "out.cif"))
    rebuilt = api.pose_stack_from_atom_array(
        atom_array_from_file(str(tmp_path / "out.cif")),
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    assert labeled_metal_bonds(rebuilt) == labeled_metal_bonds(pose_stack)

    with_virtuals = api.atom_array_from_pose_stack(
        pose_stack, co, include_virtual_atoms=True
    )
    zinc = with_virtuals.atom_name[with_virtuals.res_name == "ZN"]
    assert list(zinc) == ["ZN", "V1", "V2", "V3", "V4"]


@pytest.mark.parametrize(
    "stem, metal, donor",
    [
        # OXT is created by the C-terminus patch
        ("zn_cterm_oxt_1yjo", ("A", 7), (("A", 6), "OXT")),
        # O3' is anchored by the 3' terminus patch
        ("mg_three_prime_2g8f", ("A", 301), (("B", 6), "O3'")),
    ],
)
def test_terminus_patched_atom_coordinates_a_metal(metal_fixture, stem, metal, donor):
    pose_stack, _ = metal_fixture(stem)
    assert (metal, *donor) in labeled_metal_bonds(pose_stack)


def test_declared_bond_beyond_cutoff_is_kept(api, device, metal_fixture):
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    structure, zinc = zinc_with_declared_bonds([], struc.BondType.ANY)
    # the nearest backbone carbonyl, well past the detection cutoff
    carbonyl = numpy.flatnonzero(
        (structure.atom_name == "O") & (structure.res_name != "HOH")
    )
    dist = numpy.linalg.norm(structure.coord[carbonyl] - structure.coord[zinc], axis=1)
    far = carbonyl[dist > 3.0][numpy.argmin(dist[dist > 3.0])]
    far_donor = (int(structure.res_id[far]), str(structure.res_name[far]), "O")
    structure, _ = zinc_with_declared_bonds([far_donor], struc.BondType.ANY)

    rebuilt = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    bonds = labeled_metal_bonds(rebuilt)
    assert (("A", 262), ("A", far_donor[0]), "O") in bonds
    assert labeled_metal_bonds(pose_stack) <= bonds


def test_a_declared_bond_to_a_hydroxide_ligand_is_kept(api, device):
    structure = struc.AtomArray(3)
    structure.atom_name = ["ZN", "O", "H"]
    structure.element = ["ZN", "O", "H"]
    structure.res_name = ["ZN", "HXO", "HXO"]
    structure.res_id = [1, 2, 2]
    structure.chain_id[:] = "A"
    structure.hetero[:] = True
    structure.coord = numpy.array(
        [[0.0, 0.0, 0.0], [1.98, 0.0, 0.0], [2.3, 0.91, 0.0]], dtype=numpy.float32
    )
    structure.set_annotation("charge", numpy.array([2, -1, 0]))
    structure.bonds = struc.BondList(3, numpy.array([(0, 1, 1), (1, 2, 1)]))

    pose_stack = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        find_additional_metal_coordination=False,
        optimize_hydrogens=False,
    )
    assert labeled_metal_bonds(pose_stack) == {(("A", 1), ("A", 2), "O")}


def test_only_declared_bonds_without_detection(api, device):
    structure, _ = zinc_with_declared_bonds(
        EXPECTED_ZINC_DONORS[:2], struc.BondType.ANY
    )
    rebuilt = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        find_additional_metal_coordination=False,
        optimize_hydrogens=False,
    )
    donors = {(donor[1], atom) for _, donor, atom in labeled_metal_bonds(rebuilt)}
    assert donors == {(res, atom) for res, _, atom in EXPECTED_ZINC_DONORS[:2]}


def test_a_donor_whose_given_state_cannot_coordinate_is_left_uncoordinated(
    api, device, caplog
):
    # 6yv5: Na binds SER 24 O (conformer A) and OG (conformer B) and TYR 45 OH;
    #    the reader keeps conformer A, whose OG is 3.75 A away, so only O is
    #    bound. AtomWorks keeps TYR 45 neutral; only its phenolate can donate,
    #    so that bond is dropped
    structure = atom_array_from_file(
        data_path("sweep_regressions", "metal_tyr_6yv5.cif.zst")
    )
    with caplog.at_level("WARNING"):
        pose_stack = api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=False
        )
    types = pose_stack.packed_block_types.active_block_types
    assert [types[i].name for i in pose_stack.block_type_ind64[0]] == [
        "SER:nterm:metal_O",
        "TYR:cterm",
        "NA_irregular",
    ]
    assert labeled_metal_bonds(pose_stack) == {(("A", 301), ("A", 24), "O")}
    assert "cannot coordinate a metal at ['OH']" in caplog.text


@pytest.mark.parametrize("stem", ["sf4_ferredoxin_2fdn", "sf4_ferredoxin_1fdn"])
def test_cluster_sites_face_their_donors_in_either_naming(
    metal_fixture, stem, default_database
):
    # 2FDN names its cubane atoms in the mirror sense of the SF4 template,
    #    1FDN in the same sense; every free site must face its own cysteine
    from tests.scientific.score.metal_oracle import restraints
    from tmol_core.runtime import to_numpy

    pose_stack, _ = metal_fixture(stem)
    site_rows, _, fan_rows, fan_params = restraints(default_database, pose_stack)
    xyz = to_numpy(pose_stack.coords[0], numpy.float64)
    offset = to_numpy(pose_stack.block_coord_offset[0])

    def at(block, atom):
        return xyz[offset[block] + atom]

    assert len(site_rows) == 8
    for _, metal_block, metal, virt, donor_block, donor in site_rows:
        m = at(metal_block, metal)
        ray = at(metal_block, virt) - m
        ray = ray / numpy.linalg.norm(ray)
        delta = at(donor_block, donor) - m
        assert numpy.linalg.norm(delta - (delta @ ray) * ray) < 1.0
    for (_, block, a, b), (l0, _) in zip(fan_rows, fan_params):
        assert abs(numpy.linalg.norm(at(block, a) - at(block, b)) - l0) < 0.3


def test_written_pdb_has_no_virtual_atoms(backend, metal_fixture, tmp_path):
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    path = tmp_path / "out.pdb"
    if backend.framework == "torch":
        from tmol.io._write_pose_stack_pdb import _write_pose_stack_pdb as write
    else:
        write = backend.api().io.write_pose_stack_pdb
    write(pose_stack, str(path))
    zinc = [
        line[12:16].strip()
        for line in path.read_text().splitlines()
        if line[17:20].strip() == "ZN"
    ]
    assert zinc == ["ZN"]


def test_donor_forms_accumulate_and_stack(api, device):
    """Metal donor forms monotonically extend the default palette and stack."""

    def build(stem):
        structure = atom_array_from_file(FIXTURE_DIR / f"{stem}.cif.zst")
        return api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=False
        )

    zinc = build("zn_tetrahedral_3ks3")
    iron = build("fe_rubredoxin_30oh")
    first, grown = zinc.packed_block_types, iron.packed_block_types
    n = len(first.chem_db.residues)
    assert n <= len(grown.chem_db.residues)
    assert all(
        a is b for a, b in zip(grown.chem_db.residues[:n], first.chem_db.residues)
    )

    # A structure needing nothing new reuses the newest packed set as is.
    assert build("zn_tetrahedral_3ks3").packed_block_types is grown

    stacked = api.PoseStackBuilder.from_poses([zinc, iron], device=device)
    assert stacked.packed_block_types is grown
    assert block_type_names(stacked)[: zinc.max_n_blocks] == block_type_names(zinc)


@pytest.mark.parametrize(
    "bond_type",
    [struc.BondType.ANY, struc.BondType.COORDINATION],
    ids=["pdb_conect", "cif_metalc"],
)
def test_declared_metal_bonds_are_coordination(api, device, metal_fixture, bond_type):
    """Declared PDB CONECT and CIF metalc bonds become metal coordination links."""
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    structure, _ = zinc_with_declared_bonds(EXPECTED_ZINC_DONORS, bond_type)
    rebuilt = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    assert labeled_metal_bonds(rebuilt) == labeled_metal_bonds(pose_stack)
