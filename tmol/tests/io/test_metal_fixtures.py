"""Torch-specific pose editing, round trips and metal restraint checks."""

import biotite.structure as struc
import pytest
import torch

from tmol.io._metal_coordination import (
    _add_metal_coordination,
    _remove_metal_coordination,
)
from tmol import atom_array_from_file, pose_stack_from_atom_array, PoseStackBuilder
from tmol.io._pose_stack_deconstruction import _canonical_form_from_pose_stack
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.io._write_pose_stack_pdb import _write_pose_stack_pdb
from tests.scientific.io.metal_fixtures import (
    EXPECTED,
    EXPECTED_ZINC_DONORS,
    FIXTURE_DIR,
    block_type_names,
    build_metal_fixture,
    labeled_metal_bonds,
    metal_bonds,
    residue_index,
    zinc_with_declared_bonds,
)


@pytest.fixture(scope="module")
def built():
    from tmol_core.backend import get_backend

    return build_metal_fixture(get_backend("torch"), torch.device("cpu"))


@pytest.mark.parametrize("stem", EXPECTED)
def test_round_trip_keeps_metal_coordination(built, stem):
    pose_stack, (co, _, _) = built(stem)
    cf = _canonical_form_from_pose_stack(co, pose_stack)
    rebuilt = _pose_stack_from_canonical_form(
        co,
        pose_stack.packed_block_types,
        *cf,
        ligand_hydrogens="input",
        find_additional_metal_coordination=False,
    )
    assert block_type_names(rebuilt) == block_type_names(pose_stack)
    assert metal_bonds(rebuilt) == metal_bonds(pose_stack)
    torch.testing.assert_close(rebuilt.coords, pose_stack.coords)


def test_remove_then_add_a_donor(built):
    pose_stack, (co, _, _) = built("zn_tetrahedral_3ks3")
    zn = residue_index(pose_stack, "A", 262)
    his = residue_index(pose_stack, "A", 119)
    bonds = metal_bonds(pose_stack)
    (site,) = [k for (m, k), d in bonds.items() if m == zn and d == (his, "ND1")]

    opened = _remove_metal_coordination(co, pose_stack, 0, zn, site)
    assert (zn, site) not in metal_bonds(opened)
    assert len(metal_bonds(opened)) == len(bonds) - 1
    his_bt = opened.packed_block_types.active_block_types[
        opened.block_type_ind64[0, his]
    ]
    assert all(c.kinematic for c in his_bt.connections), his_bt.name

    # the donor goes back to the site its virtual still points at
    closed = _add_metal_coordination(co, opened, 0, zn, his, "ND1")
    assert metal_bonds(closed) == bonds
    assert block_type_names(closed) == block_type_names(pose_stack)


def test_one_atom_bridges_two_metals(built):
    pose_stack, (co, _, _) = built("cu_zn_sod_3f7l")
    cu = residue_index(pose_stack, "A", 201)
    his118 = residue_index(pose_stack, "A", 118)
    his61 = residue_index(pose_stack, "A", 61)
    (site,) = [
        k for (m, k), d in metal_bonds(pose_stack).items() if d == (his118, "NE2")
    ]
    opened = _remove_metal_coordination(co, pose_stack, 0, cu, site)
    bridged = _add_metal_coordination(co, opened, 0, cu, his61, "ND1", site=site)

    holders = [m for (m, _), d in metal_bonds(bridged).items() if d == (his61, "ND1")]
    assert sorted(holders) == sorted([cu, residue_index(pose_stack, "A", 203)])
    bt = bridged.packed_block_types.active_block_types[
        bridged.block_type_ind64[0, his61]
    ]
    assert sum(c.atom == "ND1" and not c.kinematic for c in bt.connections) == 2


def test_donor_forms_accumulate_and_stack():
    # built from the default context, the second structure's donors extend
    #    the first's packed set rather than starting a new one
    def build(stem):
        structure = atom_array_from_file(FIXTURE_DIR / f"{stem}.cif.zst")
        return pose_stack_from_atom_array(
            structure, device=torch.device("cpu"), optimize_hydrogens=False
        )

    zinc = build("zn_tetrahedral_3ks3")
    iron = build("fe_rubredoxin_30oh")
    first, grown = zinc.packed_block_types, iron.packed_block_types
    n = len(first.chem_db.residues)
    assert n <= len(grown.chem_db.residues)
    assert all(
        a is b for a, b in zip(grown.chem_db.residues[:n], first.chem_db.residues)
    )

    # a structure needing nothing new reuses the newest packed set as is
    assert build("zn_tetrahedral_3ks3").packed_block_types is grown

    stacked = PoseStackBuilder.from_poses([zinc, iron], device=torch.device("cpu"))
    assert stacked.packed_block_types is grown
    assert block_type_names(stacked)[: zinc.max_n_blocks] == block_type_names(zinc)


@pytest.mark.parametrize("stem", ["sf4_ferredoxin_2fdn", "sf4_ferredoxin_1fdn"])
def test_cluster_sites_face_their_donors_in_either_naming(
    built, stem, default_database
):
    # 2FDN names its cubane atoms in the mirror sense of the SF4 template,
    #    1FDN in the same sense; every free site must face its own cysteine
    from tmol.tests.score.metal.metal_oracle import restraints

    pose_stack, _ = built(stem)
    site_rows, _, fan_rows, fan_params = restraints(default_database, pose_stack)
    xyz = pose_stack.coords[0].double()
    offset = pose_stack.block_coord_offset64[0]

    def at(block, atom):
        return xyz[offset[block] + atom]

    assert len(site_rows) == 8
    for _, metal_block, metal, virt, donor_block, donor in site_rows:
        m = at(metal_block, metal)
        ray = at(metal_block, virt) - m
        ray = ray / ray.norm()
        delta = at(donor_block, donor) - m
        assert float((delta - (delta @ ray) * ray).norm()) < 1.0
    for (_, block, a, b), (l0, _) in zip(fan_rows, fan_params):
        assert abs(float((at(block, a) - at(block, b)).norm()) - l0) < 0.3


def test_written_pdb_has_no_virtual_atoms(built, tmp_path):
    pose_stack, _ = built("zn_tetrahedral_3ks3")
    path = tmp_path / "out.pdb"
    _write_pose_stack_pdb(pose_stack, str(path))
    with open(path) as infile:
        zinc = [line[12:16].strip() for line in infile if line[17:20].strip() == "ZN"]
    assert zinc == ["ZN"]


@pytest.mark.parametrize(
    "bond_type",
    [struc.BondType.ANY, struc.BondType.COORDINATION],
    ids=["pdb_conect", "cif_metalc"],
)
def test_declared_metal_bonds_are_coordination(built, bond_type):
    # a PDB lists coordination in CONECT; a CIF's metalc reads as COORDINATION
    pose_stack, _ = built("zn_tetrahedral_3ks3")
    structure, _ = zinc_with_declared_bonds(EXPECTED_ZINC_DONORS, bond_type)
    rebuilt, context = pose_stack_from_atom_array(
        structure,
        device=torch.device("cpu"),
        prepare_ligands=True,
        return_context=True,
        optimize_hydrogens=False,
    )
    assert labeled_metal_bonds(rebuilt) == labeled_metal_bonds(pose_stack)
    cf = _canonical_form_from_pose_stack(context.canonical_ordering, rebuilt)
    assert cf.covalent_bonds is None
