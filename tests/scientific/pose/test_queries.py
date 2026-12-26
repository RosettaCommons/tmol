"""Pose selections, author residue labels and named torsions."""

from __future__ import annotations

import attr
import numpy
import pytest

from tmol_core.runtime import get_runtime, to_numpy
from tmol_core.io.extended import EXTENDED_BACKBONE_TORSIONS
from tmol_core.pose.query import (
    atom_for_residue_label,
    block_for_residue_label,
    blocks_for_residue_labels,
    constraint_atoms_for_labels,
    get_named_torsions,
    get_torsion_names,
)


def _with_inserted_residue(pose_stack, pose, block, residue_number, insertion_code):
    """Give one block a residue label shared with its predecessor, distinguished
    only by an insertion code -- mimics a real PDB's "52, 52A" numbering."""
    residue_labels = pose_stack.pdb_info.residue_labels.copy()
    residue_labels[pose, block] = residue_number
    insertion_codes = pose_stack.pdb_info.residue_insertion_codes.copy()
    insertion_codes[pose, block] = insertion_code
    pdb_info = attr.evolve(
        pose_stack.pdb_info,
        residue_labels=residue_labels,
        residue_insertion_codes=insertion_codes,
    )
    return attr.evolve(pose_stack, pdb_info=pdb_info)


def test_get_torsion_names_interior_residue_has_backbone_and_chi(api):
    """An interior protein residue reports phi, psi, omega and its chi torsions."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    # LYS is block 1: interior, has 4 chi torsions
    names = get_torsion_names(pose_stack, 0, 1)
    assert "phi" in names
    assert "psi" in names
    assert "omega" in names
    assert "chi1" in names
    assert "chi2" in names
    assert "chi3" in names
    assert "chi4" in names


def test_get_torsion_names_nterm_patch_removes_phi(api):
    """The N-terminal patch removes phi from the torsion list."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    names = get_torsion_names(pose_stack, 0, 0)  # ALA:nterm
    assert "phi" not in names
    assert "psi" in names
    assert "omega" in names


def test_get_torsion_names_cterm_patch_removes_psi_and_omega(api):
    """The C-terminal patch removes psi and omega from the torsion list."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    names = get_torsion_names(pose_stack, 0, 4)  # GLY:cterm
    assert "phi" in names
    assert "psi" not in names
    assert "omega" not in names


def test_get_torsion_names_padding_block_raises(api):
    """Requesting torsion names for a padding slot (bt_ind == -1) raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences(["AA", "A"])
    # Pose 1 has 1 real block; block index 1 is padding (bt_ind == -1)
    with pytest.raises(ValueError, match="not a real block"):
        get_torsion_names(pose_stack, 1, 1)


def test_get_torsion_names_returns_list_in_database_order(api):
    """Torsion names are returned in the same order as they appear in the block type."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    pbt = pose_stack.packed_block_types
    bt_ind = int(pose_stack.block_type_ind64[0, 1])
    bt = pbt.active_block_types[bt_ind]
    expected = [tor.name for tor in bt.torsions]
    assert get_torsion_names(pose_stack, 0, 1) == expected


def test_get_named_torsions_scalar_name_returns_float(api):
    """scalar pose, scalar block, scalar name → bare float."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    val = get_named_torsions(pose_stack, 0, 1, "chi1")
    assert isinstance(val, float)


def test_get_named_torsions_no_name_returns_dict(api):
    """scalar pose, scalar block, name=None → dict keyed by every torsion name."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    result = get_named_torsions(pose_stack, 0, 1)
    assert isinstance(result, dict)
    assert set(result.keys()) == set(get_torsion_names(pose_stack, 0, 1))


def test_get_named_torsions_list_of_names_returns_dict(api):
    """scalar pose, scalar block, list-of-names → dict with only those keys."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    result = get_named_torsions(pose_stack, 0, 1, ["phi", "psi"])
    assert isinstance(result, dict)
    assert set(result.keys()) == {"phi", "psi"}


def test_get_named_torsions_non_scalar_poses_returns_list_of_lists(api):
    """Non-scalar (list) poses argument → list[pose][block] of dicts."""
    pose_stack = api.extended_pose_stack_from_sequences(["AKLFG", "AKLFG"])
    result = get_named_torsions(pose_stack, [0, 1], [1, 1])
    assert isinstance(result, list)
    assert len(result) == pose_stack.n_poses


def test_get_named_torsions_no_args_returns_all_poses_and_blocks(api):
    """Omitting poses and blocks returns a list[pose][block] covering everything."""
    pose_stack = api.extended_pose_stack_from_sequences(["AKLFG", "AKLFG"])
    result = get_named_torsions(pose_stack)
    assert len(result) == pose_stack.n_poses
    for pose_row in result:
        assert len(pose_row) == pose_stack.max_n_blocks
        assert isinstance(pose_row[0], dict)


def test_get_named_torsions_ideal_backbone_correct(api):
    """Backbone torsions of an extended-conformation pose are at their target values."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    targets = EXTENDED_BACKBONE_TORSIONS["alpha_aa"]
    # LYS (block 1) is interior; phi, psi, and omega are all resolvable
    measured = get_named_torsions(pose_stack, 0, 1)
    for name, target in targets.items():
        if name in measured and not numpy.isnan(measured[name]):
            delta = (measured[name] - target + 180.0) % 360.0 - 180.0
            assert abs(delta) < 0.01, (
                f"backbone torsion {name!r}: measured {measured[name]:.3f}, "
                f"expected {target:.3f}"
            )


def test_get_named_torsions_degrees_default(api):
    """By default torsion values are returned in degrees."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    psi_deg = get_named_torsions(pose_stack, 0, 1, "psi")
    # Extended-conformation psi is close to 135° (protein target), well outside ±π
    assert abs(psi_deg) > numpy.pi, "expected degrees, got a value in radian range"


def test_get_named_torsions_radians_consistent_with_degrees(api):
    """degrees=False and degrees=True report the same dihedral in different units."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    deg = get_named_torsions(pose_stack, 0, 1, "psi", degrees=True)
    rad = get_named_torsions(pose_stack, 0, 1, "psi", degrees=False)
    assert deg == pytest.approx(numpy.degrees(rad), abs=1e-5)


def test_get_named_torsions_nan_for_absent_neighbor(api):
    """phi on residue 0 is nan when no N-terminal neighbor exists (termini=False)."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG", termini=False)
    # Without the N-terminal patch, phi is still defined on block 0...
    assert "phi" in get_torsion_names(pose_stack, 0, 0)
    # ...but cannot be measured because the preceding residue is absent
    val = get_named_torsions(pose_stack, 0, 0, "phi")
    assert numpy.isnan(val)


def test_get_named_torsions_dict_nan_for_absent_torsions(api):
    """In dict mode, torsions crossing absent neighbors appear as nan, not absent."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG", termini=False)
    result = get_named_torsions(pose_stack, 0, 0)
    assert "phi" in result
    assert numpy.isnan(result["phi"])


def test_get_named_torsions_padding_block_silently_skipped_when_implicit(api):
    """Padding blocks are skipped (not an error) when blocks is not explicitly given."""
    pose_stack = api.extended_pose_stack_from_sequences(["AA", "A"])
    # Pose 1 has 1 real block; asking for all blocks should skip the padding slot
    result = get_named_torsions(pose_stack, 1)
    # The padding block's slot produces an empty dict, not an error
    assert isinstance(result, list)
    # The real block has torsion entries; the padding slot dict is empty
    assert len(result[0]) == pose_stack.max_n_blocks


def test_get_named_torsions_explicit_padding_block_raises(api):
    """Explicitly requesting a padding block raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences(["AA", "A"])
    with pytest.raises(ValueError, match="not a real block"):
        get_named_torsions(pose_stack, 1, 1, "phi")


def test_get_named_torsions_unknown_torsion_name_raises(api):
    """Requesting a torsion name absent from the block type raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    # ALA:nterm has no phi (N-terminal patch removed it)
    with pytest.raises(ValueError, match="no torsion"):
        get_named_torsions(pose_stack, 0, 0, "phi")


def test_get_named_torsions_mismatched_pose_block_lengths_raises(api):
    """List poses and blocks of different lengths raise ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences(["AKLFG", "AKLFG"])
    with pytest.raises(ValueError, match="same length"):
        get_named_torsions(pose_stack, [0, 1], [1, 2, 3], "phi")


def test_get_named_torsions_paired_lists_are_not_cartesian_product(api):
    """Same-length poses and blocks lists are zipped (paired), not crossed."""
    pose_stack = api.extended_pose_stack_from_sequences(["AKLFG", "AKLFG"])
    # Paired: (pose=0, block=1) and (pose=1, block=2)
    result = get_named_torsions(pose_stack, [0, 1], [1, 2])
    # A Cartesian product would have 4 entries in the requests; a paired selection
    # has 2.  The list-of-lists result should be populated only at (0,1) and (1,2).
    assert isinstance(result, list)
    assert len(result) == pose_stack.n_poses
    # (0,1) and (1,2) are populated; cross-product positions (0,2) and (1,1) are not
    assert result[0][1]  # (pose 0, block 1) has torsion entries
    assert result[1][2]  # (pose 1, block 2) has torsion entries
    assert not result[0][2]  # (pose 0, block 2) is absent from the paired selection
    assert not result[1][1]  # (pose 1, block 1) is absent from the paired selection


def test_block_for_residue_label_finds_correct_block(api):
    """Chain + residue number (as a string) resolves to the expected block index."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    assert block_for_residue_label(pose_stack, 0, "A", "1") == 0
    assert block_for_residue_label(pose_stack, 0, "A", "2") == 1
    assert block_for_residue_label(pose_stack, 0, "A", "5") == 4


def test_block_for_residue_label_malformed_residue_id_raises(api):
    """A residue id that isn't digits-then-letters raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    with pytest.raises(ValueError, match="invalid residue id"):
        block_for_residue_label(pose_stack, 0, "A", "2-3")


def test_block_for_residue_label_no_match_raises(api):
    """An out-of-range residue number raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pose_stack, 0, "A", "9999")


def test_block_for_residue_label_wrong_chain_raises(api):
    """A chain letter that doesn't exist in the pose raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    with pytest.raises(ValueError, match="no block found"):
        block_for_residue_label(pose_stack, 0, "Z", "1")


def test_block_for_residue_label_distinguishes_insertion_codes(api):
    """A plain residue number and its inserted variant resolve to different blocks."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    pose_stack = _with_inserted_residue(pose_stack, 0, 2, 2, "A")

    plain_block = block_for_residue_label(pose_stack, 0, "A", "2")
    inserted_block = block_for_residue_label(pose_stack, 0, "A", "2A")

    assert plain_block == 1
    assert inserted_block == 2
    assert plain_block != inserted_block


def test_blocks_for_residue_labels_jax_jit_relabel_and_ml_dtypes(backend):
    """JIT invalidates on in-place PDBInfo edits and matches eager on ml_dtypes."""
    if backend.framework != "jax":
        pytest.skip("JAX-specific JIT cache and ml_dtypes checks")

    import jax
    import jax.numpy as jnp
    from tmol_core.io.extended import create_pose_stack_from_sequences

    pose_stack = create_pose_stack_from_sequences(["AC"], backend="jax")
    q = jnp.array([1], dtype=jnp.int32)
    trace_count = [0]

    @jax.jit
    def lookup(ps, rn):
        trace_count[0] += 1
        return blocks_for_residue_labels(ps, 0, "A", rn)

    assert lookup(pose_stack, q).tolist() == [0]
    assert lookup(pose_stack, q).tolist() == [0]
    assert trace_count[0] == 1

    assert lookup.lower(pose_stack, q).compile()(pose_stack, q).tolist() == [0]
    lowered = lookup.lower(pose_stack, q)
    pose_stack.pdb_info.residue_labels[0, :] = [2, 1]
    with pytest.raises((TypeError, ValueError)):
        lowered.compile()(pose_stack, q)
    traces_before = trace_count[0]
    assert lookup(pose_stack, q).tolist() == [1]
    assert lookup(pose_stack, q).tolist() == [1]
    assert trace_count[0] == traces_before + 1

    for dtype in (
        jnp.int4,
        jnp.uint4,
        jnp.float8_e4m3fn,
        jnp.float8_e5m2,
        jnp.float8_e4m3fnuz,
    ):
        qv = jnp.array([1], dtype=dtype)
        assert blocks_for_residue_labels(pose_stack, 0, "A", qv).tolist() == [1]
        assert jax.jit(lambda ps, rn: blocks_for_residue_labels(ps, 0, "A", rn))(
            pose_stack, qv
        ).tolist() == [1]

    pose_stack.pdb_info.residue_labels = numpy.array(
        [[17, 4294967297]], dtype=numpy.int64
    )
    for dtype in (jnp.int4, jnp.float8_e4m3fn):
        qv = jnp.array([1], dtype=dtype)
        assert blocks_for_residue_labels(pose_stack, 0, "A", qv).tolist() == [-1]
        assert jax.jit(lambda ps, rn: blocks_for_residue_labels(ps, 0, "A", rn))(
            pose_stack, qv
        ).tolist() == [-1]


def test_atom_for_residue_label_returns_pose_block_atom_triple(api):
    """The result is the [pose, block, atom] triple for the named atom."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    block_type = pose_stack.block_type(0, 1)  # LYS

    triple = atom_for_residue_label(pose_stack, 0, "A", "2", "CA")

    assert triple.tolist() == [0, 1, block_type.atom_to_idx["CA"]]


def test_atom_for_residue_label_tensor_properties(api):
    """The returned tensor is int32 and lives on the pose stack's device."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    triple = atom_for_residue_label(pose_stack, 0, "A", "2", "CA")
    assert triple.dtype == get_runtime().dtype("int32")
    assert triple.device == pose_stack.device


def test_atom_for_residue_label_unknown_atom_raises(api):
    """An atom name absent from the residue type raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    with pytest.raises(ValueError, match="has no atom"):
        atom_for_residue_label(pose_stack, 0, "A", "2", "ZZ")


def test_atom_for_residue_label_distinguishes_insertion_codes(api):
    """Insertion-code resolution applies to the atom lookup too."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    pose_stack = _with_inserted_residue(pose_stack, 0, 2, 2, "A")

    plain = atom_for_residue_label(pose_stack, 0, "A", "2", "CA")
    inserted = atom_for_residue_label(pose_stack, 0, "A", "2A", "CA")

    assert int(plain[1]) == 1
    assert int(inserted[1]) == 2


def test_constraint_atoms_for_labels_matches_manual_stacking(api):
    """The result stacks one atom_for_residue_label call per label, in order."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    labels = [(0, "A", "2", "CA"), (0, "A", "3", "N")]

    actual = constraint_atoms_for_labels(pose_stack, labels)
    assert actual.tolist() == [
        atom_for_residue_label(pose_stack, *label).tolist() for label in labels
    ]
    assert actual.shape == (2, 3)


@pytest.mark.parametrize("n_atoms", [1, 2, 3, 4])
def test_constraint_atoms_for_labels_accepts_one_to_four_atoms(api, n_atoms):
    """1 to 4 atom labels are all valid; the result has one row per label."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    labels = [(0, "A", str(i + 1), "CA") for i in range(n_atoms)]
    actual = constraint_atoms_for_labels(pose_stack, labels)
    assert actual.shape == (n_atoms, 3)


@pytest.mark.parametrize("n_atoms", [0, 5])
def test_constraint_atoms_for_labels_rejects_wrong_atom_count(api, n_atoms):
    """Fewer than 1 or more than 4 atom labels raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    labels = [(0, "A", "1", "CA")] * n_atoms
    with pytest.raises(ValueError, match="1 to 4 atoms"):
        constraint_atoms_for_labels(pose_stack, labels)


@pytest.mark.parametrize(
    "sequence, selection, selected",
    [
        pytest.param(
            ["AAA:KKKKK", "AA"],
            "[*,*,*]",
            [range(8), range(2)],
            id="wildcard_selects_every_real_block",
        ),
        pytest.param(
            ["AAA:KKKKK", "AA"], "[*,A,*]", [range(3), range(2)], id="single_chain"
        ),
        pytest.param("AAA:KKKKK", "[*,~A,*]", [range(3, 8)], id="negated_chain"),
        pytest.param(
            "AAA:KKK:GGG",
            "[*,AC,*]",
            [[0, 1, 2, 6, 7, 8]],
            id="multiple_chains_concatenated",
        ),
        pytest.param("AAA:KKKKK", "[*,A,2]", [[1]], id="single_residue"),
        pytest.param("AAA:KKKKK", "[*,*,2-6]", [range(1, 6)], id="residue_range"),
        pytest.param(
            "AAA:KKKKK", "[*,*,~2-6]", [[0, 6, 7]], id="negated_residue_range"
        ),
        pytest.param(["AAA", "AAA"], "[0,A,*]", [range(3), []], id="single_pose_index"),
        pytest.param(
            ["AAA", "AAA"], "[~0,A,*]", [[], range(3)], id="negated_pose_index"
        ),
        pytest.param("AAA:KKK:GGG", "[*,A,1],[*,C,9]", [[0, 8]], id="union_of_clauses"),
    ],
)
def test_select_blocks(api, device, sequence, selection, selected):
    pose = api.extended_pose_stack_from_sequences(sequence, device=device)
    mask = api.pose.select_blocks_from_pose_stack(pose, selection)
    assert mask.device == pose.device
    expected = numpy.zeros((pose.n_poses, pose.max_n_blocks), dtype=bool)
    for row, indices in zip(expected, selected, strict=True):
        row[indices] = True
    numpy.testing.assert_array_equal(to_numpy(mask), expected, strict=True)


def test_select_blocks_distinguishes_insertion_codes(api, device):
    pose = api.extended_pose_stack_from_sequences("AAA:KKKKK", device=device)
    pose = _with_inserted_residue(pose, 0, 1, 1, "A")
    for selection, index in (("[*,A,1]", 0), ("[*,A,1A]", 1)):
        mask = api.pose.select_blocks_from_pose_stack(pose, selection)
        numpy.testing.assert_array_equal(numpy.flatnonzero(to_numpy(mask)), [index])


@pytest.mark.parametrize(
    "selection, message",
    [
        pytest.param(
            "[*,A,2-3-4]", "invalid residues field", id="invalid_residue_field"
        ),
        pytest.param("[*,A]", "3 comma-separated fields", id="wrong_field_count"),
        pytest.param("A", "invalid selection string", id="malformed_bracket_structure"),
    ],
)
def test_select_blocks_raises(api, device, selection, message):
    pose = api.extended_pose_stack_from_sequences("AAA", device=device)
    with pytest.raises(ValueError, match=message):
        api.pose.select_blocks_from_pose_stack(pose, selection)


def _device_dihedrals(backend, coords):
    with backend.double_precision():
        points = backend.array(coords, numpy.float64)
        if backend.framework == "torch":
            from tmol.numeric import coord_dihedrals

            angles = coord_dihedrals(*(points[:, i] for i in range(4)))
        else:
            angles = get_runtime().coord_dihedrals(
                *(points[:, i] for i in range(4)), output_dtype=backend.xp.float32
            )
        assert angles.device == backend.device
        return to_numpy(angles)


def test_coord_dihedrals(backend):
    from tmol_core.units import _parse_angle

    coords = numpy.array(
        [
            [24.969, 13.428, 30.692],  # N
            [24.044, 12.661, 29.808],  # CA
            [22.785, 13.482, 29.543],  # C
            [21.951, 13.670, 30.431],  # O
            [23.672, 11.328, 30.466],  # CB
            [22.881, 10.326, 29.620],  # CG
            [23.691, 9.935, 28.389],  # CD1
            [22.557, 9.096, 30.459],  # CD2
            [numpy.nan, numpy.nan, numpy.nan],
        ],
    )
    atoms = [[0, 1, 2, 3], [0, 1, 4, 5], [1, 4, 5, 6], [1, 4, 5, 7], [8, 0, 1, 3]]
    degrees = [
        "-71.21515 deg",
        "-171.94319 deg",
        "60.82226 deg",
        "-177.63641 deg",
        numpy.nan,
    ]
    expected = [_parse_angle(x) for x in degrees]
    numpy.testing.assert_allclose(
        _device_dihedrals(backend, coords[atoms]), expected, atol=1e-5
    )


def test_numpy_coord_dihedrals_matches_frontend(backend):
    from tmol_core.geometry import numpy_coord_dihedrals

    coords = numpy.random.default_rng(7).normal(size=(1000, 4, 3))
    actual = numpy_coord_dihedrals(*(coords[:, i] for i in range(4)))
    numpy.testing.assert_array_equal(actual, _device_dihedrals(backend, coords))
