"""Metal fixtures and shared queries for donor identities and connectivity."""

from functools import cache

import biotite.structure as struc
import numpy
import pytest
from yaml import safe_load

from tests.data import data_path
from tmol_core.io import atom_array_from_file, metal_detection

FIXTURE_DIR = data_path("metal_fixtures")
EXPECTED = safe_load((FIXTURE_DIR / "expected.yaml").read_text())["fixtures"]


def build_metal_fixture(api, device):
    """Build once per structure and record the actual detector output."""

    @cache
    def build(stem):
        find = metal_detection.find_metal_geometries

        def recording(co, chemical_db, res_types, *args, **kwargs):
            nonlocal detected
            variants, assignments = find(co, chemical_db, res_types, *args, **kwargs)
            detected = co, res_types, assignments
            return variants, assignments

        detected = None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(metal_detection, "find_metal_geometries", recording)
            pose = api.pose_stack_from_atom_array(
                atom_array_from_file(FIXTURE_DIR / f"{stem}.cif.zst"),
                device=device,
                prepare_ligands=True,
                optimize_hydrogens=False,
            )
        assert detected is not None
        return pose, detected

    return build


def residue_key(pose_stack, pose, res):
    info = pose_stack.pdb_info
    return (str(info.chain_labels[pose, res]), int(info.residue_labels[pose, res]))


def residue_index(pose_stack, chain, label):
    info = pose_stack.pdb_info
    for res in range(pose_stack.max_n_blocks):
        if (str(info.chain_labels[0, res]), int(info.residue_labels[0, res])) == (
            chain,
            label,
        ):
            return res
    raise KeyError((chain, label))


def block_type_names(pose_stack):
    bts = pose_stack.packed_block_types.active_block_types
    return [bts[i].name if i >= 0 else None for i in pose_stack.block_type_ind[0]]


def metal_bonds(pose_stack):
    """{(metal, site): (donor, donor atom)} for every filled metal site."""
    pbt = pose_stack.packed_block_types
    irc = pose_stack.inter_residue_connections64[0].tolist()
    out = {}
    for res, bt_ind in enumerate(pose_stack.block_type_ind64[0].tolist()):
        if bt_ind < 0 or not pbt.active_block_types[bt_ind].metal_sites:
            continue
        bt = pbt.active_block_types[bt_ind]
        for k, name in enumerate(bt.metal_sites[0].site_connections):
            partner, conn = irc[res][bt.connection_to_cidx[name]]
            if partner >= 0:
                other = pbt.active_block_types[pose_stack.block_type_ind64[0, partner]]
                out[(res, k)] = (partner, other.connections[conn].atom)
    return out


def labeled_metal_bonds(pose_stack):
    """Metal-donor bonds by author labels, independent of residue order."""
    return {
        (residue_key(pose_stack, 0, m), residue_key(pose_stack, 0, d), atom)
        for (m, _), (d, atom) in metal_bonds(pose_stack).items()
    }


def zinc_with_declared_bonds(donors, bond_type):
    """3KS3, with the zinc declared bonded to (res_id, res_name, atom) donors."""
    structure = atom_array_from_file(FIXTURE_DIR / "zn_tetrahedral_3ks3.cif.zst")
    (zinc,) = numpy.flatnonzero(structure.res_name == "ZN")
    # replace the file's own metalc declarations
    kept = structure.bonds.as_array()
    kept = kept[(kept[:, 0] != zinc) & (kept[:, 1] != zinc)]
    bonds = struc.BondList(structure.array_length(), kept)
    for res_id, res_name, atom_name in donors:
        (atom,) = numpy.flatnonzero(
            (structure.res_id == res_id)
            & (structure.res_name == res_name)
            & (structure.atom_name == atom_name)
            & (structure.chain_id == structure.chain_id[0])
        )
        bonds.add_bond(zinc, atom, bond_type)
    structure.bonds = bonds
    return structure, zinc


EXPECTED_ZINC_DONORS = [
    (d["res"], d["comp"], d["atom"])
    for d in EXPECTED["zn_tetrahedral_3ks3"]["donors"]["A/ZN/262"]
]
