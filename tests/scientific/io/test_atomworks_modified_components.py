"""Modified components from AtomWorks structures, with metals removed."""

from collections import Counter

import biotite.structure as struc
import numpy as np

from tests.core.io.atomworks import assert_metal_bonds_are_coordination, hydrogens_on
from tests.data import data_path
from tests.scientific.execution import score_and_minimize
from tests.scientific.pose import assert_all_source_connections, block_type_names
from tmol_core.io import atom_array_from_file
from tmol_core.ligand._detect import _chem_comp_types_from_cif
from tmol_core.runtime import to_numpy

DATA = data_path("atomworks_regressions")
_CLOSE = dict(rtol=1.3e-6, atol=1e-5, equal_nan=False, strict=True)


def _strip_metals_and_waters(array, elements, *, check_coord=False):
    metal = np.isin(np.char.upper(array.element), elements)
    if check_coord:
        assert_metal_bonds_are_coordination(array, metal)
    return array[~metal & (array.res_name != "HOH")]


def _active_blocks(pose):
    types = pose.packed_block_types.active_block_types
    return [
        (i, types[int(t)])
        for i, t in enumerate(pose.block_type_ind[0].tolist())
        if t >= 0
    ]


def _assert_source_coords(pose, bi, bt, source, aliases):
    info = pose.pdb_info
    residue = source[
        (source.chain_id == info.chain_labels[0, bi])
        & (source.res_id == int(info.residue_labels[0, bi]))
        & (source.ins_code == info.residue_insertion_codes[0, bi])
        & np.isfinite(source.coord).all(-1)
        & ~np.isin(source.element, ("H", "D"))
    ]
    assert len(residue) > 0
    offset = int(pose.block_coord_offset[0, bi])
    indices = [
        offset + bt.atom_to_idx[aliases.get(str(n), str(n))] for n in residue.atom_name
    ]
    np.testing.assert_array_equal(to_numpy(pose.coords[0])[indices], residue.coord)


def test_free_and_attached_solutes_keep_distinct_chemistry(
    backend, build_context, build_pose
):
    array = _strip_metals_and_waters(
        atom_array_from_file(DATA / "free_and_attached_solutes_5xag.cif.zst"),
        ("MG", "CA"),
    )
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    types = pose.packed_block_types.active_block_types
    charges = backend.charge_lookup(context.parameter_database.scoring.elec)
    attached = {}
    for name, port in (("GOL", "conj_O3"), ("IMD", "conj_N3")):
        blocks = [(i, bt) for i, bt in _active_blocks(pose) if bt.base_name == name]
        assert len(blocks) == int(
            (array.res_name[struc.get_residue_starts(array)] == name).sum()
        )
        assert all(not bt.properties.polymer.is_polymer for _, bt in blocks)
        ((block, bt),) = [(i, bt) for i, bt in blocks if bt.name != name]
        assert bt.name == f"{name}:{port}"
        base = next(t for t in types if t.name == name)
        np.testing.assert_allclose(charges(bt).sum(), charges(base).sum(), atol=1e-6)
        attached[name] = (
            block,
            next(i for i, conn in enumerate(bt.connections) if conn.name == port),
        )
    block, port = attached["GOL"]
    assert (
        tuple(pose.inter_residue_connections[0, block, port].tolist())
        == attached["IMD"]
    )
    (rec,) = [
        r
        for r in context.parameter_database.scoring.cartbonded.connection_params
        if {r.block_type1, r.block_type2} == {"GOL:conj_O3", "IMD:conj_N3"}
    ]
    assert all(p.K == 300 for p in rec.length_parameters)
    assert all(p.K == 80 for p in rec.angle_parameters)
    score_and_minimize(pose, context)

    # A context prepared with attached copies must not change the free molecules.
    solutes = array[np.isin(array.res_name, ("GOL", "IMD"))]
    residues = struc.get_residue_positions(solutes, np.arange(len(solutes)))
    bonds = solutes.bonds.as_array()[:, :2]
    linked = residues[bonds[residues[bonds[:, 0]] != residues[bonds[:, 1]]]].flatten()
    free = solutes[~np.isin(residues, linked)]
    assert len(free) > 0
    reused = build_pose(free, context=context)
    fresh, fresh_ctx = build_pose(
        free, prepare_ligands=True, ligand_seed=20260909, return_context=True
    )
    np.testing.assert_allclose(
        to_numpy(reused.coords), to_numpy(fresh.coords), **_CLOSE
    )
    reused_score, _ = score_and_minimize(reused, context)
    fresh_score, _ = score_and_minimize(fresh, fresh_ctx)
    np.testing.assert_allclose(to_numpy(reused_score), to_numpy(fresh_score), **_CLOSE)


def test_plp_aldimine_keeps_its_double_bond_through_packing(build_context, build_pose):
    """5T4J's PLP C4A=N ABU external aldimine is a conjugate, not a peptide bond."""
    array = atom_array_from_file(DATA / "plp_cap_5t4j.cif.zst")
    array = array[array.res_name != "HOH"]
    (c4a,) = np.flatnonzero((array.res_name == "PLP") & (array.atom_name == "C4A"))
    partners, orders = array.bonds.get_bonds(int(c4a))
    assert [
        (str(array.res_name[j]), str(array.atom_name[j]), int(o))
        for j, o in zip(partners, orders)
        if array.res_name[j] != "PLP"
    ] == [("ABU", "N", int(struc.BondType.DOUBLE))]
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    assert np.isnan(array.coord).any()
    pose = build_pose(array, context=context)
    assert block_type_names(pose).count("HIS:cterm") == 1
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    resolved = np.array(
        [np.isfinite(array.coord[a:b]).any() for a, b in zip(starts[:-1], starts[1:])]
    )
    assert int((~resolved).sum()) == 0
    assert_all_source_connections(pose, array[np.repeat(resolved, np.diff(starts))])
    blocks = {
        bt.name: (i, bt)
        for i, bt in _active_blocks(pose)
        if bt.base_name in ("PLP", "ABU")
    }
    assert set(blocks) == {"PLP:conj_C4A", "ABU:conj_N"}
    (plp_i, plp), (abu_i, abu) = blocks["PLP:conj_C4A"], blocks["ABU:conj_N"]
    assert (
        not plp.properties.polymer.is_polymer and not abu.properties.polymer.is_polymer
    )
    assert len(hydrogens_on(plp, "C4A")) == 1 and hydrogens_on(abu, "N") == []
    assert tuple(
        pose.inter_residue_connections[
            0, plp_i, plp.connection_to_cidx["conj_C4A"]
        ].tolist()
    ) == (abu_i, abu.connection_to_cidx["conj_N"])
    (rec,) = [
        r
        for r in context.parameter_database.scoring.cartbonded.connection_params
        if {r.block_type1, r.block_type2} == {"PLP:conj_C4A", "ABU:conj_N"}
    ]
    (length,) = rec.length_parameters
    assert 1.25 < length.x0 < 1.33
    score_and_minimize(pose, context)


def test_chromophore_with_one_terminal_patch_constructs_and_minimizes(
    build_context, build_pose
):
    c_arr = atom_array_from_file(DATA / "chromophore_3nez.cif.zst")
    c_arr = c_arr[c_arr.res_name != "HOH"]
    c_ctx = build_context(c_arr, prepare_ligands=True, ligand_seed=20260909)
    assert c_ctx.canonical_ordering.restypes_default_termini_mapping["NRQ"] == (
        None,
        "cterm",
    )
    c_pose = build_pose(c_arr, context=c_ctx)
    chroms = [(i, bt) for i, bt in _active_blocks(c_pose) if bt.base_name == "NRQ"]
    assert (
        len(chroms)
        == int((c_arr.res_name[struc.get_residue_starts(c_arr)] == "NRQ").sum())
        == 4
    )
    for block, restype in chroms:
        for port in (restype.down_connection_ind, restype.up_connection_ind):
            assert (
                port >= 0 and c_pose.inter_residue_connections[0, block, port, 0] >= 0
            )
    score_and_minimize(c_pose, c_ctx)


def test_internal_representative_keeps_terminal_oxygen_names(build_context, build_pose):
    raw = atom_array_from_file(DATA / "modified_components_6q9t.cif")
    array = _strip_metals_and_waters(raw, ("ZN", "NA", "MG", "CA"), check_coord=True)
    supplied = array.coord.copy()
    bounds = struc.get_residue_starts(array, add_exclusive_stop=True)
    reverse = array[
        np.concatenate([np.arange(a, b) for a, b in zip(bounds[-2::-1], bounds[:0:-1])])
    ]
    definitions, parameters = [], []
    for source in (array, reverse):
        prep_src = (
            source[~((source.res_name == "QUK") & (source.atom_name == "OXT"))]
            if source is array
            else source
        )
        ctx = build_context(prep_src, prepare_ligands=True, ligand_seed=20260909)
        pose = build_pose(source, context=ctx)
        terminal = next(
            r for r in ctx.restype_set.residue_types if r.name == "QUK:cterm"
        )
        assert {"O", "OXT"} <= set(terminal.atom_to_idx)
        assert "O1" not in terminal.atom_to_idx
        definitions.append(terminal)
        db = ctx.parameter_database
        parameters.append(
            (
                {r.name: r for r in db.chemical.residues if r.base_name == "QUK"},
                {
                    k: v
                    for k, v in db.scoring.cartbonded.residue_params.items()
                    if k.split(":")[0] == "QUK"
                },
                {
                    (r.res, r.atom): r.charge
                    for r in db.scoring.elec.atom_charge_parameters
                    if r.res.split(":")[0] == "QUK"
                },
            )
        )
        copies = []
        for bi, bt in _active_blocks(pose):
            if bt.base_name == "QUK":
                copies.append(bt.name)
                _assert_source_coords(pose, bi, bt, source, {})
        assert sorted(copies) == ["QUK", "QUK:cterm"]
        score_and_minimize(pose, ctx, max_iter=100)
    for attr in ("atoms", "bonds", "icoors"):
        assert getattr(definitions[0], attr) == getattr(definitions[1], attr)
    assert parameters[0] == parameters[1]
    np.testing.assert_array_equal(array.coord, supplied)


def test_aromatic_acyl_cap_keeps_every_heavy_atom_in_its_tree(build_context):
    path = DATA / "modified_components_6q9t.cif"
    raw = atom_array_from_file(path)
    indices = struc.get_residue_positions(raw, np.arange(len(raw)))
    selected = set(indices[raw.res_name == "4SO"])
    bonds = raw.bonds.as_array()
    linked = bonds[np.isin(indices[bonds[:, :2]], list(selected)).any(axis=1), :2]
    selected.update(indices[linked].flatten())
    sub = raw[np.isin(indices, list(selected))]
    assert set(sub.res_name) == {"4SO", "A1IJ4"}
    cap_ctx = build_context(
        sub,
        prepare_ligands=True,
        ligand_seed=20260909,
        chem_comp_types=_chem_comp_types_from_cif(path),
    )
    res4so = next(r for r in cap_ctx.restype_set.residue_types if r.name == "4SO")
    observed = set(sub.atom_name[sub.res_name == "4SO"])
    assert observed <= set(res4so.atom_to_idx)
    assert observed <= {ic.name for ic in res4so.icoors}
    assert np.isfinite(res4so.compute_ideal_coords()).all()


def test_modified_nucleotide_aliases_construct_score_and_minimize(
    build_context, build_pose
):
    array = _strip_metals_and_waters(
        atom_array_from_file(DATA / "modified_nucleotide_aliases_1d9d.cif.zst"),
        ("ZN", "MG"),
        check_coord=True,
    )
    supplied, names = array.coord.copy(), array.atom_name.copy()
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    copies = []
    for bi, bt in _active_blocks(pose):
        if bt.base_name not in {"U31", "C31"}:
            continue
        copies.append(bt.base_name)
        aliases = {a.alt_name: a.name for a in bt.atom_aliases}
        assert aliases["O1P"] == "OP2" and aliases["O2P"] == "OP1"
        assert not {"O1P", "O2P"} & set(bt.atom_to_idx)
        assert {b if a == "P" else a for a, b, *_ in bt.bonds if "P" in (a, b)} == {
            "OP1",
            "OP2",
            "O5'",
        }
        _assert_source_coords(pose, bi, bt, array, aliases)
    expected = array.res_name[struc.get_residue_starts(array)]
    assert Counter(copies) == Counter(n for n in expected if n in {"U31", "C31"})
    assert set(copies) == {"U31", "C31"}
    score_and_minimize(pose, context, max_iter=100)
    np.testing.assert_array_equal(array.coord, supplied)
    np.testing.assert_array_equal(array.atom_name, names)


def test_missing_ligand_carbon_reconstructs_deterministically_with_chirality(
    api, device, build_context, build_pose
):
    """5HS6 J3Z missing C6 reconstructs identically across atom/bond order and keeps chirality."""
    from atomworks.io.tools.rdkit import atom_array_to_rdkit
    from rdkit import Chem

    path = DATA / "missing_ligand_carbon_5hs6.cif.zst"
    raw = atom_array_from_file(path)
    array = _strip_metals_and_waters(raw, ("NA",))
    ligand = array[array.res_name == "J3Z"]
    assert int((ligand.atom_name == "C6").sum()) == 1
    assert np.isnan(ligand.coord[ligand.atom_name == "C6"]).all()

    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    block, residue = next((i, bt) for i, bt in _active_blocks(pose) if bt.name == "J3Z")
    offset = int(to_numpy(pose.block_coord_offset)[0, block])
    observed = np.isfinite(ligand.coord).all(axis=-1)
    indices = [residue.atom_to_idx[name] for name in ligand.atom_name[observed]]
    score_and_minimize(pose, context)

    other = raw[raw.res_name == "J3Z"]
    fresh = []
    for order in (slice(None), slice(None, None, -1)):
        reordered = other[order]
        reordered.bonds = struc.BondList(
            len(reordered), other[order].bonds.as_array()[order]
        )
        fresh.append(
            api.pose_stack_from_atom_array(
                reordered,
                device=device,
                prepare_ligands=True,
                ligand_seed=20260909,
                optimize_hydrogens=False,
            )
        )
    assert np.isfinite(to_numpy(fresh[0].coords)[to_numpy(fresh[0].real_atoms)]).all()
    np.testing.assert_allclose(
        to_numpy(fresh[1].coords), to_numpy(fresh[0].coords), rtol=0, atol=0
    )

    pose_lig_coords = to_numpy(pose.coords)[0, offset : offset + residue.n_atoms]
    np.testing.assert_allclose(
        pose_lig_coords[indices], ligand.coord[observed], rtol=0, atol=0
    )
    h_types = {
        t.name
        for t in context.parameter_database.chemical.atom_types
        if t.element == "H"
    }
    heavy = [j for j, a in enumerate(residue.atoms) if a.atom_type not in h_types]
    np.testing.assert_allclose(
        to_numpy(fresh[1].coords)[0, heavy], pose_lig_coords[heavy], rtol=0, atol=0
    )

    complete = ligand.copy()
    complete.coord = pose_lig_coords[
        [residue.atom_to_idx[name] for name in ligand.atom_name]
    ]
    assert {
        complete.atom_name[i]: code
        for i, code in Chem.FindMolChiralCenters(atom_array_to_rdkit(complete))
    } == {"C2": "S", "C5": "S", "C10": "S", "C12": "R"}
