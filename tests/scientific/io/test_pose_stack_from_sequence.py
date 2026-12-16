"""Build extended poses and inspect their named torsions."""

import numpy
import pytest

from tests.scientific.pose import block_type_names, real_coords
from tmol_core.io.extended import (
    EXTENDED_BACKBONE_TORSIONS,
    create_pose_stack_from_sequences,
)
from tmol_core.pose.query import get_named_torsions, get_torsion_names

LIGAND_SMILES = "CCO"


def assert_separated_atoms(pose):
    coords = real_coords(pose)
    assert numpy.isfinite(coords).all()
    diff = coords[:, None, :] - coords[None, :, :]
    dist = numpy.linalg.norm(diff, axis=-1)
    numpy.fill_diagonal(dist, numpy.inf)
    assert dist.min() > 0.9


def assert_backbone_is_ideal(pose_stack, pose):
    """Every polymer backbone torsion sits at its target value."""
    pbt = pose_stack.packed_block_types
    for block, bt_ind in enumerate(pose_stack.block_type_ind[pose].tolist()):
        if bt_ind == -1:
            continue
        bt = pbt.active_block_types[bt_ind]
        targets = EXTENDED_BACKBONE_TORSIONS.get(bt.properties.polymer.backbone_type)
        if targets is None:
            continue
        measured = get_named_torsions(pose_stack, pose, block)
        for name, target in targets.items():
            if name not in measured or numpy.isnan(measured[name]):
                continue
            delta = (measured[name] - target + 180.0) % 360.0 - 180.0
            assert abs(delta) < 1e-2, (bt.name, name, measured[name], target)


def test_extended_pose_stack_protein_only(api, device):
    pose_stack = api.extended_pose_stack_from_sequences("ACDEFG", device=device)

    assert pose_stack.n_poses == 1
    assert block_type_names(pose_stack) == [
        "ALA:nterm",
        "CYS",
        "ASP",
        "GLU",
        "PHE",
        "GLY:cterm",
    ]

    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)


def test_extended_pose_stack_dna_only(api, device):
    pose_stack = api.extended_pose_stack_from_sequences("acgt", device=device)

    assert block_type_names(pose_stack) == ["DA:na5prime", "DC", "DG", "DT:na3prime"]

    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)

    # the ribose keeps the C2'-endo pucker carried by the icoors
    for block in range(4):
        pucker = get_named_torsions(pose_stack, 0, block)
        assert pucker["nu0"] == pytest.approx(-20.7, abs=2.0)
        assert pucker["nu1"] == pytest.approx(34.0, abs=2.0)
        assert pucker["delta"] == pytest.approx(143.0, abs=2.0)


def test_extended_pose_stack_ligand_only(api, device):
    pose_stack = api.extended_pose_stack_from_sequences(
        f"X({LIGAND_SMILES})", device=device
    )

    assert len(block_type_names(pose_stack)) == 1
    assert_separated_atoms(pose_stack)


def test_extended_pose_stack_protein_dna_and_ligand(api, device):
    pose_stack, context = api.extended_pose_stack_from_sequences(
        f"ACD:acg:X({LIGAND_SMILES})", device=device, return_context=True
    )

    names = block_type_names(pose_stack)
    assert names[:3] == ["ALA:nterm", "CYS", "ASP:cterm"]
    assert names[3:6] == ["DA:na5prime", "DC", "DG:na3prime"]
    assert names[6] == context.ligand_names[LIGAND_SMILES]

    # protein, nucleic acid and ligand each land in their own chain
    assert sorted(set(pose_stack.chain_id[0, :7].tolist())) == [0, 1, 2]

    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)


def test_extended_pose_stack_repeated_protein(api, device):
    pose_stack = api.extended_pose_stack_from_sequences(["ACDEFG"] * 10, device=device)

    assert pose_stack.n_poses == 10
    names = block_type_names(pose_stack)
    coords = real_coords(pose_stack)
    for pose in range(1, 10):
        assert block_type_names(pose_stack, pose) == names
        numpy.testing.assert_allclose(real_coords(pose_stack, pose), coords, atol=1e-5)


def test_extended_pose_stack_device(api, backend, device):
    pose_stack = api.extended_pose_stack_from_sequences("ACD", device=device)
    assert pose_stack.coords.device == device
    assert pose_stack.coords.dtype == backend.xp.float32


def test_default_sequence_context_reuses_default_restype_set(
    device, default_restype_set
):
    _, context = create_pose_stack_from_sequences(
        "ACD", device=device, return_context=True
    )

    assert context.restype_set is default_restype_set


PROTEIN_GOLD_TORSION_NAMES = {
    "ALA:nterm": ["psi", "omega"],
    "LYS": ["phi", "psi", "omega", "chi1", "chi2", "chi3", "chi4"],
    "PRO": ["phi", "psi", "omega", "chi1", "chi2", "chi3"],
    "VAL": ["phi", "psi", "omega", "chi1"],
    "TRP:cterm": ["phi", "chi1", "chi2"],
}

DNA_GOLD_TORSION_NAMES = {
    "DA:na5prime": [
        "gamma", "delta", "epsilon", "zeta", "chi1", "nu0", "nu1", "nu4", "chi3",
    ],
    "DC": [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
        "chi1", "nu0", "nu1", "nu4",
    ],
    "DG": [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta",
        "chi1", "nu0", "nu1", "nu4",
    ],
    "DT:na3prime": [
        "alpha", "beta", "gamma", "delta", "chi1", "nu0", "nu1", "nu4", "chi4",
    ],
}  # fmt: skip

RNA_GOLD_TORSION_NAMES = {
    "RA:na5prime": [
        "gamma", "delta", "epsilon", "zeta", "chi1", "chi2",
        "nu0", "nu1", "nu4", "chi3",
    ],
    "RC": [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi1", "chi2",
        "nu0", "nu1", "nu4",
    ],
    "RG": [
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi1", "chi2",
        "nu0", "nu1", "nu4",
    ],
    "RU:na3prime": [
        "alpha", "beta", "gamma", "delta", "chi1", "chi2",
        "nu0", "nu1", "nu4", "chi4",
    ],
}  # fmt: skip


@pytest.mark.parametrize(
    "seq,gold",
    [
        ("AKPVW", PROTEIN_GOLD_TORSION_NAMES),
        ("acgt", DNA_GOLD_TORSION_NAMES),
        ("a[RA]c[RC]g[RG]u[RU]", RNA_GOLD_TORSION_NAMES),
    ],
    ids=["protein", "dna", "rna"],
)
def test_get_torsion_names(seq, gold, device):
    # names come from the block type, so the zero-coordinate builder suffices
    pose_stack = create_pose_stack_from_sequences(seq, device=device)

    got = {
        name: get_torsion_names(pose_stack, 0, block)
        for block, name in enumerate(block_type_names(pose_stack))
    }
    assert got == gold


def test_get_torsion_names_non_polymer(device):
    pose_stack = create_pose_stack_from_sequences("A[HOH]", device=device)
    assert get_torsion_names(pose_stack, 0, 0) == []


def test_get_torsion_names_rejects_absent_block(device):
    pose_stack = create_pose_stack_from_sequences(["AAA", "AA"], device=device)
    with pytest.raises(ValueError, match="not a real block"):
        get_torsion_names(pose_stack, 1, 2)
