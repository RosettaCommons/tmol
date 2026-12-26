"""Pose selections, author residue labels and named torsions."""

from __future__ import annotations

import attr
import numpy
import pytest

from tmol_core.io.extended import EXTENDED_BACKBONE_TORSIONS
from tmol_core.pose.query import (
    atom_for_residue_label,
    block_for_residue_label,
    blocks_for_residue_labels,
    constraint_atoms_for_labels,
    get_named_torsions,
    get_torsion_names,
)
from tmol_core.runtime import get_runtime, to_numpy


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


@pytest.mark.parametrize(
    ("block", "present", "absent"),
    [
        (0, ("psi", "omega"), ("phi",)),
        (1, ("phi", "psi", "omega", "chi1", "chi2", "chi3", "chi4"), ()),
        (4, ("phi",), ("psi", "omega")),
    ],
    ids=["nterm", "interior_lys", "cterm"],
)
def test_get_torsion_names_by_position_and_database_order(api, block, present, absent):
    """Torsion names reflect terminal patches and follow database order."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    names = get_torsion_names(pose_stack, 0, block)
    for name in present:
        assert name in names
    for name in absent:
        assert name not in names
    bt = pose_stack.packed_block_types.active_block_types[
        int(pose_stack.block_type_ind64[0, block])
    ]
    assert names == [tor.name for tor in bt.torsions]


def test_get_torsion_names_padding_block_raises(api):
    """Requesting torsion names for a padding slot (bt_ind == -1) raises ValueError."""
    pose_stack = api.extended_pose_stack_from_sequences(["AA", "A"])
    with pytest.raises(ValueError, match="not a real block"):
        get_torsion_names(pose_stack, 1, 1)


def test_get_named_torsions_return_shapes_and_units(api):
    """Scalar/list/default queries return expected shapes, ideal angles, and units."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    val = get_named_torsions(pose_stack, 0, 1, "chi1")
    assert isinstance(val, float)

    full = get_named_torsions(pose_stack, 0, 1)
    assert isinstance(full, dict)
    assert set(full.keys()) == set(get_torsion_names(pose_stack, 0, 1))
    subset = get_named_torsions(pose_stack, 0, 1, ["phi", "psi"])
    assert isinstance(subset, dict) and set(subset.keys()) == {"phi", "psi"}

    targets = EXTENDED_BACKBONE_TORSIONS["alpha_aa"]
    for name, target in targets.items():
        if name in full and not numpy.isnan(full[name]):
            delta = (full[name] - target + 180.0) % 360.0 - 180.0
            assert abs(delta) < 0.01

    psi_deg = get_named_torsions(pose_stack, 0, 1, "psi", degrees=True)
    psi_default = get_named_torsions(pose_stack, 0, 1, "psi")
    psi_rad = get_named_torsions(pose_stack, 0, 1, "psi", degrees=False)
    assert psi_deg == psi_default
    assert abs(psi_deg) > numpy.pi
    assert psi_deg == pytest.approx(numpy.degrees(psi_rad), abs=1e-5)

    no_term = api.extended_pose_stack_from_sequences("AKLFG", termini=False)
    assert "phi" in get_torsion_names(no_term, 0, 0)
    assert numpy.isnan(get_named_torsions(no_term, 0, 0, "phi"))
    assert numpy.isnan(get_named_torsions(no_term, 0, 0)["phi"])


def test_get_named_torsions_batch_and_padding_behavior(api):
    """Batch queries zip paired lists, cover all slots by default, and skip implicit padding."""
    batch = api.extended_pose_stack_from_sequences(["AKLFG", "AKLFG"])
    all_res = get_named_torsions(batch)
    assert len(all_res) == batch.n_poses
    for pose_row in all_res:
        assert len(pose_row) == batch.max_n_blocks
        assert isinstance(pose_row[0], dict)

    repeated = get_named_torsions(batch, [0, 1], [1, 1])
    assert isinstance(repeated, list) and len(repeated) == batch.n_poses
    assert repeated[0][1] and repeated[1][1]
    assert not repeated[0][2] and not repeated[1][2]

    paired = get_named_torsions(batch, [0, 1], [1, 2])
    assert isinstance(paired, list) and len(paired) == batch.n_poses
    assert paired[0][1] and paired[1][2]
    assert not paired[0][2] and not paired[1][1]

    jagged = api.extended_pose_stack_from_sequences(["AA", "A"])
    implicit = get_named_torsions(jagged, 1)
    assert isinstance(implicit, list) and len(implicit[0]) == jagged.max_n_blocks


@pytest.mark.parametrize(
    ("seqs", "args", "match"),
    [
        (["AA", "A"], (1, 1, "phi"), "not a real block"),
        ("AKLFG", (0, 0, "phi"), "no torsion"),
        (["AKLFG", "AKLFG"], ([0, 1], [1, 2, 3], "phi"), "same length"),
    ],
    ids=["explicit_padding", "unknown_torsion", "mismatched_lengths"],
)
def test_get_named_torsions_errors(api, seqs, args, match):
    pose_stack = api.extended_pose_stack_from_sequences(seqs)
    with pytest.raises(ValueError, match=match):
        get_named_torsions(pose_stack, *args)


def test_block_and_atom_for_residue_label(api):
    """Chain + residue label lookups resolve blocks, insertion codes, and atom triples."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    assert block_for_residue_label(pose_stack, 0, "A", "1") == 0
    assert block_for_residue_label(pose_stack, 0, "A", "2") == 1
    assert block_for_residue_label(pose_stack, 0, "A", "5") == 4

    triple = atom_for_residue_label(pose_stack, 0, "A", "2", "CA")
    assert triple.tolist() == [0, 1, pose_stack.block_type(0, 1).atom_to_idx["CA"]]
    assert triple.dtype == get_runtime().dtype("int32")
    assert triple.device == pose_stack.device

    inserted = _with_inserted_residue(pose_stack, 0, 2, 2, "A")
    assert block_for_residue_label(inserted, 0, "A", "2") == 1
    assert block_for_residue_label(inserted, 0, "A", "2A") == 2
    assert int(atom_for_residue_label(inserted, 0, "A", "2", "CA")[1]) == 1
    assert int(atom_for_residue_label(inserted, 0, "A", "2A", "CA")[1]) == 2


@pytest.mark.parametrize(
    ("fn", "args", "match"),
    [
        (block_for_residue_label, (0, "A", "2-3"), "invalid residue id"),
        (block_for_residue_label, (0, "A", "9999"), "no block found"),
        (block_for_residue_label, (0, "Z", "1"), "no block found"),
        (atom_for_residue_label, (0, "A", "2", "ZZ"), "has no atom"),
    ],
    ids=["malformed_id", "missing_res", "wrong_chain", "unknown_atom"],
)
def test_residue_label_lookup_errors(api, fn, args, match):
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    with pytest.raises(ValueError, match=match):
        fn(pose_stack, *args)


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        (numpy.int32, [1, 3, 99], [0, 2, -1]),
        (numpy.int64, [2, 5, -1], [1, 4, -1]),
        (numpy.uint8, [1, 4, 200], [0, 3, -1]),
        (numpy.uint64, [1, 5, 2**63 + 1], [0, 4, -1]),
        (numpy.bool_, [False, True], [-1, 0]),
        (numpy.float16, [1.0, 2.5, 5.0], [0, -1, 4]),
        (numpy.float32, [-0.0, 1.0, 3.0, numpy.nan], [-1, 0, 2, -1]),
        (numpy.float64, [2.0, 4.0, numpy.inf], [1, 3, -1]),
        (numpy.complex64, [1.0 + 0j, 2.0 + 1j, 5.0 - 0.0j], [0, -1, 4]),
        (numpy.complex128, [3.0 + 0j, 3.0 + 1e-9j], [2, -1]),
    ],
)
def test_blocks_for_residue_labels_numeric_dtypes(api, dtype, values, expected):
    """Batch residue-label lookup handles signed/unsigned/bool/float/complex exactly."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    query = numpy.asarray(values, dtype=dtype)
    actual = blocks_for_residue_labels(pose_stack, 0, "A", query)
    assert to_numpy(actual).tolist() == expected
    assert to_numpy(blocks_for_residue_labels(pose_stack, 0, "Z", query)).tolist() == [
        -1
    ] * len(expected)


def test_blocks_for_residue_labels_extreme_labels_and_bad_dtypes(api):
    """Exact label matching handles negative/large/unsigned labels and rejects bad dtypes."""
    pose_stack = api.extended_pose_stack_from_sequences("AKLFG")
    signed_pose = attr.evolve(
        pose_stack,
        pdb_info=attr.evolve(
            pose_stack.pdb_info,
            residue_labels=numpy.array([[-5, 0, 1, 200, 10**16]], dtype=numpy.int64),
        ),
    )
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose, 0, "A", numpy.array([False, True], dtype=numpy.bool_)
        )
    ).tolist() == [1, 2]
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose, 0, "A", numpy.array([-5, 0, 1], dtype=numpy.int8)
        )
    ).tolist() == [0, 1, 2]
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose, 0, "A", numpy.array([0, 1, 200], dtype=numpy.uint8)
        )
    ).tolist() == [1, 2, 3]
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose, 0, "A", numpy.array([0, 200, 10**16], dtype=numpy.uint64)
        )
    ).tolist() == [1, 3, 4]
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose,
            0,
            "A",
            numpy.array([-0.0, 1.0, float(10**16)], dtype=numpy.float32),
        )
    ).tolist() == [1, 2, -1]
    assert to_numpy(
        blocks_for_residue_labels(
            signed_pose,
            0,
            "A",
            numpy.array([-0.0 + 0j, 200.0 + 0j, 1.0 + 1j], dtype=numpy.complex64),
        )
    ).tolist() == [1, 3, -1]

    unsigned_pose = attr.evolve(
        pose_stack,
        pdb_info=attr.evolve(
            pose_stack.pdb_info,
            residue_labels=numpy.array(
                [[0, 1, 10, 2**63 + 7, 2**63 + 9]], dtype=numpy.uint64
            ),
        ),
    )
    assert to_numpy(
        blocks_for_residue_labels(
            unsigned_pose, 0, "A", numpy.array([-1, 0, 10], dtype=numpy.int64)
        )
    ).tolist() == [-1, 0, 2]
    assert to_numpy(
        blocks_for_residue_labels(
            unsigned_pose,
            0,
            "A",
            numpy.array([0.0, 10.0, float(2**63 + 7)], dtype=numpy.float32),
        )
    ).tolist() == [0, 2, -1]

    with pytest.raises(TypeError, match="unsupported residue_numbers dtype"):
        blocks_for_residue_labels(signed_pose, 0, "A", numpy.array(["1"]))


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
