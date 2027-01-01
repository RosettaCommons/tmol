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


def _load(stem):
    return atom_array_from_file(FIXTURE_DIR / f"{stem}.cif.zst")


def _pose(api, structure, device, *, prepare=True, **kwargs):
    if prepare:
        kwargs["prepare_ligands"] = True
    return api.pose_stack_from_atom_array(
        structure, device=device, optimize_hydrogens=False, **kwargs
    )


def _donors(co, res_types, pose, got):
    for res, atom in got.donor_atoms:
        name3 = co.restype_io_equiv_classes[int(res_types[pose, res])]
        yield res, co.restypes_ordered_atom_names[name3][atom]


@pytest.mark.parametrize("charge, name", [(2, "FE2"), (3, "FE")])
def test_chelated_iron_keeps_its_stated_oxidation_state(api, device, charge, name):
    s = _load("heme_myoglobin_5yce")
    iron = numpy.char.upper(s.element.astype(str)) == "FE"
    assert iron.sum() == 1
    s.charge[iron] = charge
    pose = _pose(api, s, device)
    bts = pose.packed_block_types.active_block_types
    used = [bts[i] for i in set(pose.block_type_ind64[0].tolist()) if i >= 0]
    assert [bt.io_equiv_class for bt in used if bt.io_equiv_class in ("FE", "FE2")] == [
        name
    ]


def test_a_ligand_named_with_a_colon_coordinates_and_keeps_its_name(api, device):
    # the reader names an unnamed ligand like L:0; ':' also separates patch names
    s = _load("heme_myoglobin_5yce")
    s.res_name[s.res_name == "HEM"] = "L:0"
    pose = _pose(api, s, device)
    bts = pose.packed_block_types.active_block_types
    heme = [bts[i].name3 for i in pose.block_type_ind64[0].tolist()].index("L:0")
    assert {a for d, a in metal_bonds(pose).values() if d == heme} == {
        "NA",
        "NB",
        "NC",
        "ND",
    }
    assert "L:0" in set(api.atom_array_from_pose_stack(pose).res_name)


@pytest.mark.parametrize("stem", EXPECTED)
def test_metal_geometry_selects_the_block_type(metal_fixture, stem):
    pose, _ = metal_fixture(stem)
    bts = pose.packed_block_types.active_block_types
    names = {
        residue_key(pose, 0, r): bts[i].name
        for r, i in enumerate(pose.block_type_ind[0].tolist())
        if i >= 0
    }
    for m in EXPECTED[stem]["metals"]:
        exp = m.get("block_type")
        if exp is None:
            exp = f"{m['comp']}_{m['geometry'] or 'irregular'}"
        assert names[(m["chain"], m["res"])] == exp


@pytest.mark.parametrize("stem", EXPECTED)
def test_detected_donors_match_expected(metal_fixture, stem):
    pose, (co, res_types, assignments) = metal_fixture(stem)
    spec = EXPECTED[stem]
    found = {residue_key(pose, p, r): (p, g) for (p, r), g in assignments}
    for m in spec["metals"]:
        key = (m["chain"], m["res"])
        p, got = found[key]
        donors = {
            (*residue_key(pose, p, o), a) for o, a in _donors(co, res_types, p, got)
        }
        exp = spec["donors"][f"{m['chain']}/{m['comp']}/{m['res']}"]
        assert donors == {(d["chain"], d["res"], d["atom"]) for d in exp}, key
        if "n_open_sites" in m:
            assert got.n_open_sites == m["n_open_sites"], key


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_donor_is_built_in_a_form_that_can_donate(
    metal_fixture, stem, default_database
):
    # a histidine coordinating through NE2 must be HIS_D, a cysteine CYS_DEP
    pose, (co, res_types, assignments) = metal_fixture(stem)
    donor_type = {
        a.name for a in default_database.chemical.atom_types if a.is_metal_donor
    }
    bts = pose.packed_block_types.active_block_types
    for (p, _), got in assignments:
        for res, atom_name in _donors(co, res_types, p, got):
            bt = bts[int(pose.block_type_ind[p, res])]
            assert {a.name: a.atom_type for a in bt.atoms}[atom_name] in donor_type, (
                bt.name,
                atom_name,
            )


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_atom_is_built(backend, metal_fixture, stem):
    # site virtuals have no frame of their own; they must still be placed
    pose, _ = metal_fixture(stem)
    assert numpy.isfinite(backend.numpy(pose.coords)).all()


@pytest.mark.parametrize("stem", EXPECTED)
def test_every_donor_is_connected_to_its_metal(metal_fixture, stem):
    pose, (co, res_types, assignments) = metal_fixture(stem)
    bts, irc = (
        pose.packed_block_types.active_block_types,
        pose.inter_residue_connections64,
    )
    for (p, metal), got in assignments:
        bti = pose.block_type_ind[p]
        mbt = bts[int(bti[metal])]
        partners = set()
        for name in _site_connections(mbt):
            r, c = irc[p, metal, mbt.connection_to_cidx[name]].tolist()
            if r >= 0:
                partners.add((r, bts[int(bti[r])].connections[c].atom))
        assert partners == set(_donors(co, res_types, p, got)), mbt.name


@pytest.mark.parametrize("stem", EXPECTED)
def test_metal_is_reached_by_a_jump(metal_fixture, stem):
    # metal bonds close on the tree instead of building it, keeping rigid-body freedom
    pose, (_, _, assignments) = metal_fixture(stem)
    ff = FoldForest.reasonable_fold_forest(pose)
    edges = ff.edges[0, : ff.n_edges[0]].tolist()
    jumps = {int(EdgeType.jump), int(EdgeType.root_jump)}
    for (_, metal), _ in assignments:
        into = [e[0] for e in edges if e[2] == metal]
        assert len(into) == 1 and into[0] in jumps


def test_a_stated_thiol_hydrogen_keeps_the_cysteine_off_the_metal(api, device):
    s = _load("fe_rubredoxin_30oh")
    s = s[s.element != "H"]
    res = (s.res_id == 6) & (s.chain_id == "A")
    sg, cb, ca = (
        int(numpy.flatnonzero(res & (s.atom_name == n))[0]) for n in ("SG", "CB", "CA")
    )
    nrm = numpy.linalg.norm
    bond = s.coord[sg] - s.coord[cb]
    side = numpy.cross(bond, s.coord[ca] - s.coord[cb])
    direction = -0.33 * bond / nrm(bond) + 0.94 * side / nrm(side)
    hg = s[[sg]]
    hg.atom_name[:], hg.element[:] = "HG", "H"
    hg.coord = s.coord[[sg]] + 1.34 * direction / nrm(direction)
    bonds = s.bonds.as_array()
    bonds[:, :2] += bonds[:, :2] > sg
    s.bonds = None
    with_hg = struc.concatenate([s[: sg + 1], hg, s[sg + 1 :]])
    with_hg.bonds = struc.BondList(
        len(with_hg), numpy.r_[bonds, [[sg, sg + 1, int(struc.BondType.SINGLE)]]]
    )
    pose = _pose(api, with_hg, device, prepare=False)
    cys, names = residue_index(pose, "A", 6), block_type_names(pose)
    assert names[cys] == "CYS" and all(d != cys for d, _ in metal_bonds(pose).values())
    assert all(
        names[residue_index(pose, "A", r)].startswith("CYS_DEP") for r in (9, 39, 42)
    )


def test_exported_structure_rebuilds_the_same_coordination(
    api, device, metal_fixture, tmp_path
):
    pose, (co, _, _) = metal_fixture("zn_tetrahedral_3ks3")
    s = api.atom_array_from_pose_stack(pose, co)
    assert list(s.atom_name[s.res_name == "ZN"]) == ["ZN"]
    cif = pdbx.CIFFile()
    pdbx.set_structure(cif, s)
    out = str(tmp_path / "out.cif")
    cif.write(out)
    assert labeled_metal_bonds(_pose(api, atom_array_from_file(out), device)) == (
        labeled_metal_bonds(pose)
    )
    wv = api.atom_array_from_pose_stack(pose, co, include_virtual_atoms=True)
    assert list(wv.atom_name[wv.res_name == "ZN"]) == ["ZN", "V1", "V2", "V3", "V4"]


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
    pose, _ = metal_fixture(stem)
    assert (metal, *donor) in labeled_metal_bonds(pose)


def test_declared_bond_beyond_cutoff_is_kept(api, device, metal_fixture):
    pose, _ = metal_fixture("zn_tetrahedral_3ks3")
    s, zinc = zinc_with_declared_bonds([], struc.BondType.ANY)
    # the nearest backbone carbonyl, well past the detection cutoff
    carb = numpy.flatnonzero((s.atom_name == "O") & (s.res_name != "HOH"))
    dist = numpy.linalg.norm(s.coord[carb] - s.coord[zinc], axis=1)
    far = carb[dist > 3.0][numpy.argmin(dist[dist > 3.0])]
    far_donor = (int(s.res_id[far]), str(s.res_name[far]), "O")
    s, _ = zinc_with_declared_bonds([far_donor], struc.BondType.ANY)
    bonds = labeled_metal_bonds(_pose(api, s, device))
    assert (("A", 262), ("A", far_donor[0]), "O") in bonds
    assert labeled_metal_bonds(pose) <= bonds


def test_a_declared_bond_to_a_hydroxide_ligand_is_kept(api, device):
    s = struc.AtomArray(3)
    s.atom_name, s.element = ["ZN", "O", "H"], ["ZN", "O", "H"]
    s.res_name, s.res_id = ["ZN", "HXO", "HXO"], [1, 2, 2]
    s.chain_id[:], s.hetero[:] = "A", True
    s.coord = numpy.array([[0, 0, 0], [1.98, 0, 0], [2.3, 0.91, 0]], numpy.float32)
    s.set_annotation("charge", numpy.array([2, -1, 0]))
    s.bonds = struc.BondList(3, numpy.array([(0, 1, 1), (1, 2, 1)]))
    pose = _pose(
        api, s, device, ligand_seed=0, find_additional_metal_coordination=False
    )
    assert labeled_metal_bonds(pose) == {(("A", 1), ("A", 2), "O")}


def test_only_declared_bonds_without_detection(api, device):
    s, _ = zinc_with_declared_bonds(EXPECTED_ZINC_DONORS[:2], struc.BondType.ANY)
    rebuilt = _pose(api, s, device, find_additional_metal_coordination=False)
    donors = {(d[1], a) for _, d, a in labeled_metal_bonds(rebuilt)}
    assert donors == {(r, a) for r, _, a in EXPECTED_ZINC_DONORS[:2]}


def test_a_donor_whose_given_state_cannot_coordinate_is_left_uncoordinated(
    api, device, caplog
):
    # 6yv5: conformer A SER 24 OG is 3.75 A away and neutral TYR 45 OH cannot donate
    s = atom_array_from_file(data_path("sweep_regressions", "metal_tyr_6yv5.cif.zst"))
    with caplog.at_level("WARNING"):
        pose = _pose(api, s, device, prepare=False)
    types = pose.packed_block_types.active_block_types
    assert [types[i].name for i in pose.block_type_ind64[0]] == [
        "SER:nterm:metal_O",
        "TYR:cterm",
        "NA_irregular",
    ]
    assert labeled_metal_bonds(pose) == {(("A", 301), ("A", 24), "O")}
    assert "cannot coordinate a metal at ['OH']" in caplog.text


@pytest.mark.parametrize("stem", ["sf4_ferredoxin_2fdn", "sf4_ferredoxin_1fdn"])
def test_cluster_sites_face_their_donors_in_either_naming(
    metal_fixture, stem, default_database
):
    # 2FDN mirrors the SF4 template while 1FDN matches it; every site faces its Cys
    from tests.scientific.score.metal_oracle import restraints
    from tmol_core.runtime import to_numpy

    pose, _ = metal_fixture(stem)
    site_rows, _, fan_rows, fan_params = restraints(default_database, pose)
    xyz = to_numpy(pose.coords[0], numpy.float64)
    off, nrm = to_numpy(pose.block_coord_offset[0]), numpy.linalg.norm
    assert len(site_rows) == 8
    for _, mb, mi, vi, db, di in site_rows:
        m = xyz[off[mb] + mi]
        ray = xyz[off[mb] + vi] - m
        ray = ray / nrm(ray)
        delta = xyz[off[db] + di] - m
        assert nrm(delta - (delta @ ray) * ray) < 1.0
    for (_, b, x, y), (l0, _) in zip(fan_rows, fan_params):
        assert abs(nrm(xyz[off[b] + x] - xyz[off[b] + y]) - l0) < 0.3


def test_written_pdb_has_no_virtual_atoms(backend, metal_fixture, tmp_path):
    pose, _ = metal_fixture("zn_tetrahedral_3ks3")
    path = tmp_path / "out.pdb"
    if backend.framework == "torch":
        from tmol.io._canonical import _write_pose_stack_pdb as write
    else:
        write = backend.api().io.write_pose_stack_pdb
    write(pose, str(path))
    lines = path.read_text().splitlines()
    assert [ln[12:16].strip() for ln in lines if ln[17:20].strip() == "ZN"] == ["ZN"]


def test_donor_forms_accumulate_and_stack(api, device):
    """Metal donor forms monotonically extend the default palette and stack."""

    def build(stem):
        return _pose(api, _load(stem), device, prepare=False)

    zinc, iron = build("zn_tetrahedral_3ks3"), build("fe_rubredoxin_30oh")
    first, grown = zinc.packed_block_types, iron.packed_block_types
    f_res, g_res = first.chem_db.residues, grown.chem_db.residues
    assert len(f_res) <= len(g_res)
    assert all(a is b for a, b in zip(g_res[: len(f_res)], f_res))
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
    pose, _ = metal_fixture("zn_tetrahedral_3ks3")
    s, _ = zinc_with_declared_bonds(EXPECTED_ZINC_DONORS, bond_type)
    assert labeled_metal_bonds(_pose(api, s, device)) == labeled_metal_bonds(pose)
