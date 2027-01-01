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
    dist = numpy.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    numpy.fill_diagonal(dist, numpy.inf)
    assert dist.min() > 0.9


_TERMINAL_UNDEFINED_TORSIONS = {
    "alpha_aa": (frozenset({"phi"}), frozenset({"psi", "omega"})),
    "dna": (frozenset({"alpha", "beta"}), frozenset({"epsilon", "zeta"})),
    "rna": (frozenset({"alpha", "beta"}), frozenset({"epsilon", "zeta"})),
}


def assert_backbone_is_ideal(pose_stack, pose):
    """Every polymer backbone torsion sits at its target value."""
    pbt = pose_stack.packed_block_types
    bt_inds = pose_stack.block_type_ind[pose].tolist()
    chains = pose_stack.chain_id[pose].tolist()
    chain_blocks = {}
    for block, bt_ind in enumerate(bt_inds):
        if bt_ind != -1:
            chain_blocks.setdefault(chains[block], []).append(block)
    for block, bt_ind in enumerate(bt_inds):
        if bt_ind == -1:
            continue
        bt = pbt.active_block_types[bt_ind]
        btype = bt.properties.polymer.backbone_type
        targets = EXTENDED_BACKBONE_TORSIONS.get(btype)
        if targets is None:
            continue
        siblings = chain_blocks[chains[block]]
        first_undef, last_undef = _TERMINAL_UNDEFINED_TORSIONS[btype]
        undefined = (first_undef if block == siblings[0] else frozenset()) | (
            last_undef if block == siblings[-1] else frozenset()
        )
        measured = get_named_torsions(pose_stack, pose, block)
        for name, target in targets.items():
            if name in undefined:
                assert name not in measured or numpy.isnan(measured[name]), (
                    bt.name,
                    name,
                    measured.get(name),
                )
                continue
            val = measured.get(name)
            assert val is not None and numpy.isfinite(val), (bt.name, name, val)
            delta = (val - target + 180.0) % 360.0 - 180.0
            assert abs(delta) < 1e-2, (bt.name, name, val, target)


def test_extended_pose_stack_protein_only(api, device):
    pose_stack = api.extended_pose_stack_from_sequences("ACDEFG", device=device)
    assert pose_stack.n_poses == 1
    assert block_type_names(pose_stack) == (
        "ALA:nterm CYS ASP GLU PHE GLY:cterm".split()
    )
    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)


def test_extended_pose_stack_dna_only(api, device):
    pose_stack = api.extended_pose_stack_from_sequences("acgt", device=device)
    assert block_type_names(pose_stack) == ["DA:na5prime", "DC", "DG", "DT:na3prime"]
    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)
    for block in range(4):
        pucker = get_named_torsions(pose_stack, 0, block)
        for name, target in (("nu0", -20.7), ("nu1", 34.0), ("delta", 143.0)):
            assert pucker[name] == pytest.approx(target, abs=2.0)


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
    assert sorted(set(pose_stack.chain_id[0, :7].tolist())) == [0, 1, 2]
    assert_separated_atoms(pose_stack)
    assert_backbone_is_ideal(pose_stack, 0)


def test_extended_pose_stack_repeated_protein(api, device):
    pose_stack = api.extended_pose_stack_from_sequences(["ACDEFG"] * 10, device=device)
    assert pose_stack.n_poses == 10
    names, coords = block_type_names(pose_stack), real_coords(pose_stack)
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


def _na_torsions(bases, extra_chi=()):
    tail = [*extra_chi, "nu0", "nu1", "nu4"]
    mid = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi1", *tail]
    return {
        f"{bases[0]}:na5prime": [*mid[2:], "chi3"],
        bases[1]: list(mid),
        bases[2]: list(mid),
        f"{bases[3]}:na3prime": [*mid[:4], "chi1", *tail, "chi4"],
    }


PROTEIN_GOLD_TORSION_NAMES = {
    "ALA:nterm": "psi omega".split(),
    "LYS": "phi psi omega chi1 chi2 chi3 chi4".split(),
    "PRO": "phi psi omega chi1 chi2 chi3".split(),
    "VAL": "phi psi omega chi1".split(),
    "TRP:cterm": "phi chi1 chi2".split(),
}
DNA_GOLD_TORSION_NAMES = _na_torsions(("DA", "DC", "DG", "DT"))
RNA_GOLD_TORSION_NAMES = _na_torsions(("RA", "RC", "RG", "RU"), ("chi2",))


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
