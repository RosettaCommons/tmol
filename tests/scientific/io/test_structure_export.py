"""Reconstruct poses from exported atoms with and without a build context."""

import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.pose import block_type_names
from tmol_core.io import atom_array_from_file, file_from_atom_array
from tmol_core.io.chain_deduction import chain_indices_for_pose
from tmol_core.io.structure_context import RESIDUE_ANNOTATIONS
from tmol_core.runtime import to_numpy


def _export(api, build_pose, path):
    structure = atom_array_from_file(data_path(*path))
    pose, context = build_pose(
        structure[structure.res_name != "HOH"],
        prepare_ligands=True,
        return_context=True,
    )
    atoms = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
    return pose, context, atoms


def _assert_same_connections(rebuilt, original):
    np.testing.assert_array_equal(
        to_numpy(rebuilt.inter_residue_connections64),
        to_numpy(original.inter_residue_connections64),
        strict=True,
    )


@pytest.mark.parametrize(
    "path",
    [
        ("metal_fixtures", "zn_tetrahedral_3ks3.cif.zst"),
        ("atomworks_regressions", "plp_enzyme_7mkv.cif"),
        ("atomworks_regressions", "isopeptide_2rm9.cif.zst"),
        ("atomworks_regressions", "repeated_glycans_6mub.cif.zst"),
    ],
    ids=lambda p: p[1].split(".")[0],
)
def test_export_rebuilds_the_pose_exactly(api, build_pose, path):
    """An exported structure carries every bond its pose needs to be rebuilt."""
    pose, context, exported = _export(api, build_pose, path)
    rebuilt = build_pose(exported, context=context)
    np.testing.assert_array_equal(
        to_numpy(rebuilt.block_type_ind64), to_numpy(pose.block_type_ind64), strict=True
    )
    _assert_same_connections(rebuilt, pose)
    np.testing.assert_allclose(
        to_numpy(rebuilt.coords),
        to_numpy(pose.coords),
        rtol=1.3e-6,
        atol=1e-5,
        equal_nan=True,
        strict=True,
    )


ANNOTATED_INPUTS = pytest.mark.parametrize(
    "path",
    [("cif", "1BL8.cif"), ("cif", "155c__1__1.A__1.B.cif")],
    ids=["1bl8_ions", "155c_heme"],
)


def _residue_key(array, i):
    return (array.chain_id[i], array.res_id[i], array.ins_code[i])


@ANNOTATED_INPUTS
def test_export_keeps_the_input_residue_annotations(api, build_pose, device, path):
    """Exported atoms carry their input residue's annotations through batching."""
    structure = atom_array_from_file(data_path(*path))
    pose, context = build_pose(structure, prepare_ligands=True, return_context=True)
    batch = api.PoseStackBuilder.from_poses([pose, pose], device=device)
    exported = api.atom_array_from_pose_stack(batch, context.canonical_ordering)

    expected = {
        _residue_key(structure, i): tuple(
            structure.get_annotation(name)[i] for name in RESIDUE_ANNOTATIONS
        )
        for i in range(structure.array_length())
    }
    for i in range(exported.array_length()):
        assert expected[_residue_key(exported, i)] == tuple(
            exported.get_annotation(name)[i] for name in RESIDUE_ANNOTATIONS
        )
    assert exported.is_polymer.any() and not exported.is_polymer.all()
    assert (exported.hetero[~exported.is_polymer]).all()


@ANNOTATED_INPUTS
def test_export_without_is_polymer_takes_it_from_block_types(api, build_pose, path):
    """An input without is_polymer exports each atom's from its block type."""
    structure = atom_array_from_file(data_path(*path))

    # a HETATM cap bonded into its chain, such as ACE, is a polymer block type
    expected = {
        _residue_key(structure, i): structure.is_polymer[i]
        for i in range(structure.array_length())
    }
    structure.del_annotation("is_polymer")
    structure.del_annotation("chain_type")
    pose, context = build_pose(structure, prepare_ligands=True, return_context=True)
    exported = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
    assert "chain_type" not in exported.get_annotation_categories()
    for i in range(exported.array_length()):
        assert exported.is_polymer[i] == expected[_residue_key(exported, i)]
    assert exported.is_polymer.any() and not exported.is_polymer.all()


def _heavy_atom_mask(pose):
    pbt = pose.packed_block_types
    element = {at.name: at.element for at in pbt.chem_db.atom_types}
    mask = np.zeros(pose.coords.shape[:2], dtype=bool)
    types = to_numpy(pose.block_type_ind)
    offsets = to_numpy(pose.block_coord_offset)
    for p, block in zip(*np.nonzero(types >= 0)):
        bt = pbt.active_block_types[types[p, block]]
        offset = offsets[p, block]
        for i, atom in enumerate(bt.atoms):
            mask[p, offset + i] = element[atom.atom_type] not in ("H", "Vr")
    return mask


@pytest.mark.parametrize("route", ["memory", "cif"])
@pytest.mark.parametrize(
    "path",
    [
        ("atomworks_regressions", "isopeptide_2rm9.cif.zst"),
        ("atomworks_regressions", "repeated_glycans_6mub.cif.zst"),
        ("atomworks_regressions", "plp_enzyme_7mkv.cif"),
        ("atomworks_regressions", "retinyl_lysine_4xxj.cif"),
        ("metal_fixtures", "mg_rna_aptamer_7eoh.cif.zst"),
        ("metal_fixtures", "fe_rubredoxin_30oh.cif.zst"),
        ("metal_fixtures", "heme_myoglobin_5yce.cif.zst"),
        ("metal_fixtures", "sf4_ferredoxin_2fdn.cif.zst"),
        ("metal_fixtures", "sf4_ferredoxin_1fdn.cif.zst"),
        ("covalent_fixtures", "lactam_cyclic_7ag5.cif.zst"),
    ],
    ids=lambda p: p[1].split(".")[0],
)
@pytest.mark.filterwarnings("ignore:Renumbering chain")
def test_export_rebuilds_without_its_context(api, build_pose, path, route, tmp_path):
    """An exported structure alone carries the chemistry to rebuild its pose."""
    pose, _, exported = _export(api, build_pose, path)
    if route == "cif":
        exported = atom_array_from_file(
            file_from_atom_array(exported, tmp_path / "out.cif")
        )
    rebuilt = build_pose(exported, prepare_ligands=True)
    assert block_type_names(rebuilt) == block_type_names(pose)
    _assert_same_connections(rebuilt, pose)
    heavy = _heavy_atom_mask(pose)
    np.testing.assert_allclose(
        to_numpy(rebuilt.coords)[heavy],
        to_numpy(pose.coords)[heavy],
        rtol=1.3e-6,
        atol=1e-5,
        equal_nan=False,
        strict=True,
    )


def _atoms(pdb):
    return sum(line.startswith("ATOM  ") for line in pdb.splitlines())


def test_atom_records_from_pose_stack_1(ubq_pdb, backend):
    from tests.scientific.score import pdb_pose

    pose = pdb_pose(backend, ubq_pdb)
    assert _atoms(backend.pdb_text(pose)) == _atoms(ubq_pdb)


def test_atom_records_from_pose_stack_2(ubq_pdb, api, device, backend):
    poses = [
        api.pose_stack_from_file(
            ubq_pdb,
            device=device,
            residue_end=end,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        for end in (5, 7)
    ]
    pdb = backend.pdb_text(api.PoseStackBuilder.from_poses(poses, device=device))
    assert _atoms(pdb) == 220
    if backend.framework == "torch":
        assert pdb.startswith("MODEL 1\n")
        assert len(pdb) == 14778
    else:
        assert pdb.startswith("MODEL        1\n")
        # The JAX writer includes element columns and padded model numbers.
        assert len(pdb) == 17436


def test_atom_records_for_multi_chain_pdb(pertuzumab_pdb, backend):
    pose = backend.canonical_pdb_pose(pertuzumab_pdb)
    assert _atoms(backend.pdb_text(pose)) > _atoms(pertuzumab_pdb)


def test_deduce_chains_for_monomer(ubiquitin):
    np.testing.assert_equal(
        np.zeros((1, 5), np.int32), chain_indices_for_pose(ubiquitin(5))
    )


@pytest.mark.parametrize("copies", [1, 2], ids=["two", "four"])
def test_deduce_chains_monomers(ubiquitin, api, device, copies):
    poses = api.PoseStackBuilder.from_poses(
        [ubiquitin(5), ubiquitin(7)] * copies, device=device
    )
    expected = np.array(
        [[0, 0, 0, 0, 0, -1, -1], [0, 0, 0, 0, 0, 0, 0]] * copies, np.int32
    )
    np.testing.assert_equal(expected, chain_indices_for_pose(poses))


def test_deduce_chains_dslf_dimer(pertuzumab_pdb, backend):
    # The inter-chain disulfide must not join the two polymer chains.
    pose = backend.canonical_pdb_pose(pertuzumab_pdb)
    expected = np.zeros((1, pose.max_n_blocks), np.int32)
    expected[0, 214:] = 1
    np.testing.assert_equal(expected, chain_indices_for_pose(pose))
