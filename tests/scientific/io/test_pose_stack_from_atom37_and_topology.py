"""Atom37 routing, missing coordinates and differentiable pose construction."""

import biotite.structure as struc
import biotite.structure.io
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.io.atom37 import atomized_atom37, first_residues
from tests.scientific.pose import real_coords
from tmol_core.io import atom_array_from_file
from tmol_core.io.atom37 import Atom37MappingError, validate_mainchain_coords
from tmol_core.runtime import get_runtime, to_numpy


@pytest.fixture
def residue(biotite_1ubq, api, device):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 1))
    return atoms, xyz, api.io.build_context_from_atom_array(atoms, device=device)


@pytest.fixture
def build(backend, residue, adapter):
    atoms, xyz, context = residue

    def construct(structure=atoms):
        builder = (
            backend.api().io.prepare_atom37_pose_builder(structure, context)
            if adapter == "prepared"
            else None
        )
        return backend.atom37_pose(
            backend.array(xyz.copy()), structure, context, builder=builder
        )

    return construct


def _canonical_grad(backend, atoms, xyz):
    def coordinates(x):
        fields = backend.canonical_form(atoms, atom37_coords=x)
        assert fields["atom_b_factor"].shape[0] == len(x)
        return backend.xp.nan_to_num(fields["coords"])

    return backend.scorer_value_and_grad(coordinates, backend.array(xyz))


def test_canonical_form_routes_batched_atom37_and_gradients(
    biotite_1ubq, backend, api, device
):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 2), n_poses=2)
    coords, grad = _canonical_grad(backend, atoms, xyz)
    assert coords.shape[0] == 2
    co = api.io.build_context_from_atom_array(atoms, device=device).canonical_ordering
    nitrogen = co.restypes_atom_index_mapping[atoms.res_name[0]]["N"]
    np.testing.assert_array_equal(coords[:, 0, nitrogen], xyz[:, 0, 1], strict=True)
    np.testing.assert_array_equal(grad[:, 0, 1], 1)
    assert not np.count_nonzero(grad[:, :, 0])


def test_all_nan_atom37_coordinate_is_missing_not_reference_fallback(residue, backend):
    atoms, xyz, context = residue
    oxygen = int(np.flatnonzero(atoms.atom_name == "O")[0])
    xyz[:, oxygen, 1] = np.nan
    fields = backend.canonical_form(atoms, atom37_coords=backend.array(xyz))
    co = context.canonical_ordering
    index = co.restypes_atom_index_mapping[atoms.res_name[oxygen]]["O"]
    assert np.isnan(to_numpy(fields["coords"])[0, 0, index]).all()
    _, grad = _canonical_grad(backend, atoms, xyz)
    assert not np.count_nonzero(grad[:, oxygen, 1])


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("atom37_slot", None, "atom37_slot"),
        ("atom37_slot", 37, "less than 37"),
        ("token_id", "past_end", "exceeds atom37_coords token count"),
        ("token_id", 0, "unique"),
    ],
)
def test_atom37_coordinate_mapping_validation(residue, backend, field, value, message):
    atoms, xyz, _ = residue
    if value is None:
        atoms.del_annotation(field)
    else:
        atoms.set_annotation(
            field,
            np.full(
                len(atoms), xyz.shape[1] if value == "past_end" else value, np.int64
            ),
        )
    with pytest.raises(Atom37MappingError, match=message):
        backend.canonical_form(atoms, atom37_coords=backend.array(xyz))


def test_atom37_coordinate_shape_and_pose_count_validation(residue, backend):
    atoms, xyz, _ = residue
    with pytest.raises(ValueError, match="must have shape"):
        backend.canonical_form(atoms, atom37_coords=backend.array(xyz[:, :, :36]))
    with pytest.raises(ValueError, match="has 3 poses.*has 1"):
        backend.canonical_form(
            struc.stack([atoms] * 3), atom37_coords=backend.array(xyz)
        )


def test_missing_mainchain_coords_are_reported_entry_major(backend):
    coords = np.zeros((3, 2, 4, 3), np.float32)
    entries = ((0, 1, "A:1:N"), (1, 2, "A:2:CA"))
    validate_mainchain_coords(backend.array(coords), entries)
    coords[2, 0, 1] = coords[0, 1, 2] = np.nan
    coords[2, 1, 2] = np.inf
    with pytest.raises(Atom37MappingError) as err:
        validate_mainchain_coords(backend.array(coords), entries)
    reported = str(err.value)
    assert (
        reported.index("pose=2 residue=A:1:N")
        < reported.index("pose=0 residue=A:2:CA")
        < reported.index("pose=2 residue=A:2:CA")
    )


def test_partly_absent_mainchain_triplets_are_still_missing(backend):
    coords = np.zeros((1, 1, 2, 3), np.float32)
    coords[0, 0, 0, 1] = np.nan
    with pytest.raises(Atom37MappingError, match="pose=0 residue=A:1:N"):
        validate_mainchain_coords(backend.array(coords), ((0, 0, "A:1:N"),))


def _same_coords(a, b):
    np.testing.assert_allclose(
        to_numpy(a.coords), to_numpy(b.coords), rtol=1.3e-6, atol=1e-5, equal_nan=False
    )


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
def test_atom37_mapped_coordinates_are_reference_independent(residue, build):
    atoms, _, _ = residue
    unresolved = atoms.copy()
    unresolved.coord[:] = np.nan
    expected, _ = build()
    actual, pullback = build(unresolved)
    assert actual.max_n_blocks == 1
    _same_coords(actual, expected)
    assert np.count_nonzero(pullback()) > 0


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize(
    ("triplet", "message"),
    [
        ([np.nan, 1.0, 2.0], "partial NaN"),
        ([np.inf, 1.0, 2.0], "contains infinity"),
    ],
)
def test_atom37_rejects_malformed_mapped_triplets(residue, build, triplet, message):
    _, xyz, _ = residue
    xyz[0, 0, 1] = triplet
    with pytest.raises(Atom37MappingError, match=message):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_required_mainchain_missing_from_both_sources_errors(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    nitrogen = np.flatnonzero(atoms.atom_name == "N")[0]
    if reference_missing:
        atoms.coord[nitrogen] = np.nan
    xyz[:, nitrogen, 1] = np.nan
    with pytest.raises(
        Atom37MappingError, match="Required mainchain.*Atom37/Biotite.*never fall back"
    ):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_missing_leaf_completion_is_deterministic_and_differentiable(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    oxygen = np.flatnonzero(atoms.atom_name == "O")[0]
    atoms.coord[oxygen] = np.nan if reference_missing else 100.0
    xyz[:, oxygen, 1] = np.nan
    first, pullback = build()
    second, _ = build()
    _same_coords(first, second)
    target = (
        int(first.block_coord_offset[0, 0]) + first.block_type(0, 0).atom_to_idx["O"]
    )
    rebuilt = to_numpy(first.coords)[0, target]
    assert np.isfinite(rebuilt).all()
    if not reference_missing:
        assert not np.all(rebuilt == 100)
    weights = np.zeros(first.coords.shape, np.float32)
    weights[0, target] = 1
    grad = pullback(weights)
    assert np.count_nonzero(grad) > 0
    assert np.count_nonzero(grad[:, oxygen, 1]) == 0


@pytest.mark.parametrize("filename", ["1ubq.pdb", "1bna.pdb", "3zp8.pdb"])
def test_atom37_pose_supports_protein_dna_and_rna(api, backend, device, filename):
    source = biotite.structure.io.load_structure(data_path("pdb", filename), model=1)
    assert isinstance(source, struc.AtomArray)
    atoms, xyz = atomized_atom37(first_residues(source, 2), device, n_poses=2)
    context = api.io.build_context_from_atom_array(atoms, device=device)
    pose, pullback = backend.atom37_pose(xyz, atoms, context, optimize=True)
    assert pose.n_poses == 2
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    assert np.count_nonzero(pullback()) > 0


def test_pose_stack_from_biotite_accepts_atom37_directly(
    residue, api, backend, build_pose
):
    atoms, xyz, context = residue
    pose = build_pose(atoms, context=context, atom37_coords=backend.array(xyz))
    assert pose.n_poses == 1
    assert np.isfinite(real_coords(pose)).all()

    # The input fixes placement even when the caller defaults to CUDA.
    coords = get_runtime().from_numpy(xyz, device="cpu")
    inferred = api.pose_stack_from_atom_array(
        atoms, atom37_coords=coords, optimize_hydrogens=False
    )
    assert inferred.coords.device == coords.device
    assert np.isfinite(real_coords(inferred)).all()


def test_atom37_pose_can_return_atom_mapping(residue, api, backend):
    atoms, xyz, context = residue
    pose, details = api.io.pose_stack_from_atom37_and_topology(
        backend.array(xyz),
        atoms,
        context,
        optimize_hydrogens=False,
        return_atom_mapping=True,
    )
    n_real = int(pose.real_atoms.sum())
    assert details["can_atom_mapping"].shape[0] == n_real
    assert details["ps_atom_mapping"].shape[0] == n_real


def test_atom37_gradients_survive_hydrogen_optimization(residue, backend):
    atoms, xyz, context = residue
    _, pullback = backend.atom37_pose(backend.array(xyz), atoms, context, optimize=True)
    assert np.count_nonzero(pullback()) > 0


def test_geometric_gap_drops_bond_inferred_from_consecutive_numbering(
    tmp_path, backend
):
    """Renumbering after a deletion must not reconnect the resulting geometry gap."""
    lines = []
    for line in data_path("pdb", "1ubq.pdb").read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        resnum = int(line[22:26])
        if resnum > 10 or resnum == 5:
            continue
        if resnum > 5:
            line = f"{line[:22]}{resnum - 1:4d}{line[26:]}"
        lines.append(line)
    path = tmp_path / "ubq_gap.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")

    fields = backend.canonical_form(atom_array_from_file(path))
    gaps = to_numpy(fields["res_not_connected"])
    assert gaps[0, 3, 1] and gaps[0, 4, 0]
    bonds = to_numpy(fields["covalent_bonds"])
    assert not np.any((np.sort(bonds[:, [1, 3]], axis=1) == [3, 4]).all(axis=1))


@pytest.mark.parametrize(
    "filename,closed",
    [("1ubq.pdb", False), ("1bna.pdb", False), ("3zp8.pdb", False), ("1ubq.pdb", True)],
)
def test_prepared_atom37_builder_matches_direct_pose(
    filename, closed, api, backend, device
):
    structure = first_residues(
        biotite.structure.io.load_structure(data_path("pdb", filename), model=1), 2
    )
    if closed:
        # Closing the peptide changes the terminal hydrogen complement.
        structure = structure[structure.element != "H"]
        structure.bonds = struc.BondList(structure.array_length())
        structure.bonds.add_bond(
            int(np.flatnonzero(structure.atom_name == "C")[-1]),
            int(np.flatnonzero(structure.atom_name == "N")[0]),
            struc.BondType.SINGLE,
        )
    structure, atom37 = atomized_atom37(structure, device, n_poses=2)
    context = api.io.build_context_from_atom_array(structure, device=device)
    builder = api.io.prepare_atom37_pose_builder(structure, context)
    if closed:
        bonds = backend.atom37_covalent_bonds(builder, atom37)
        assert bonds.shape == (2, 5)
        assert bonds[:, 0].tolist() == [0, 1]

    expected, _ = backend.atom37_pose(atom37, structure, context)
    actual, _ = backend.atom37_pose(atom37, structure, context, builder=builder)
    _same_coords(actual, expected)
    for name in ("block_type_ind", "inter_residue_connections"):
        np.testing.assert_array_equal(
            to_numpy(getattr(actual, name)),
            to_numpy(getattr(expected, name)),
            strict=True,
        )


@pytest.mark.parametrize(
    ("residue_start", "residue_stop", "res_name"),
    [(4, 8, "THR"), (64, 68, "HIS")],
)
def test_explicit_opth_flags_preserve_previous_results(
    biotite_1ubq, api, backend, device, residue_start, residue_stop, res_name
):
    starts = struc.get_residue_starts(biotite_1ubq, add_exclusive_stop=True)
    structure = biotite_1ubq[starts[residue_start] : starts[residue_stop]].copy()
    assert res_name in structure.res_name
    structure = structure[structure.element != "H"]
    structure, xyz = atomized_atom37(structure, device)
    context = api.io.build_context_from_atom_array(structure, device=device)
    builder = api.io.prepare_atom37_pose_builder(structure, context)
    preserved, _ = backend.atom37_pose(xyz, structure, context, builder=builder)
    expected, _ = backend.atom37_pose(xyz, structure, context, optimize=True, seed=0)
    actual, pullback = backend.atom37_pose(
        xyz, structure, context, builder=builder, optimize=True, seed=0
    )
    _same_coords(actual, expected)
    # optH turns hydroxyl hydrogens but keeps the histidine tautomer.
    for pose in (expected, preserved):
        np.testing.assert_array_equal(
            to_numpy(actual.block_type_ind), to_numpy(pose.block_type_ind)
        )
    assert not np.allclose(to_numpy(actual.coords), to_numpy(preserved.coords))
    assert np.count_nonzero(pullback()) > 0


def test_atom37_opth_does_not_flip(biotite_1ubq, backend, api, device):
    from .hydrogens import hydrogen_mask

    structure = biotite_1ubq[biotite_1ubq.element != "H"]

    def od1(pose):
        rows = []
        for b in range(pose.max_n_blocks):
            bt = pose.block_type(0, b)
            if bt.base_name == "ASN":
                rows.append(int(pose.block_coord_offset[0, b]) + bt.atom_to_idx["OD1"])
        return pose.coords[0, rows]

    # The file input flips amides. Neither Atom37 entry point should do so.
    unflipped = api.pose_stack_from_atom_array(
        structure, device=device, optimize_hydrogens=False
    )
    loaded = api.pose_stack_from_atom_array(structure, device=device, packer_seed=0)
    assert (np.linalg.norm(to_numpy(od1(loaded) - od1(unflipped)), axis=-1) > 0.5).any()

    atoms, xyz = atomized_atom37(structure, device)
    context = api.io.build_context_from_atom_array(atoms, device=device)
    builder = api.io.prepare_atom37_pose_builder(atoms, context)
    build = api.io.pose_stack_from_atom37_and_topology
    given = build(xyz, atoms, context, optimize_hydrogens=False)
    real = given.real_atoms
    hydrogen = backend.array(hydrogen_mask(given))
    prepared = (
        dict(optimize_hydrogens=True)
        if backend.framework == "torch"
        else dict(opt_h=True)
    )
    for pose in (
        build(xyz, atoms, context, optimize_hydrogens=True, packer_seed=0),
        builder(xyz, **prepared),
    ):
        backend.assert_close(pose.block_type_ind, given.block_type_ind)
        actual, expected = pose.coords[real], given.coords[real]
        backend.assert_close(actual[~hydrogen], expected[~hydrogen])
        assert bool((actual[hydrogen] != expected[hydrogen]).any())


def test_atom37_missing_heavy_atoms_need_backprop_compatible_rebuild_off(
    biotite_1ubq, api, backend, device
):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 3))
    # GLN2 CD is a non-leaf atom that only the packer can build.
    cd = np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "CD"))[0]
    xyz[:, cd] = np.nan
    x = backend.array(xyz)
    if backend.framework == "torch":
        x.requires_grad_()
    context = api.io.build_context_from_atom_array(atoms, device=device)
    builder = api.io.prepare_atom37_pose_builder(atoms, context)
    off = (
        dict(optimize_hydrogens=False)
        if backend.framework == "torch"
        else dict(opt_h=False)
    )
    for build in (
        lambda: api.io.pose_stack_from_atom37_and_topology(x, atoms, context),
        lambda: builder(x),
        lambda: builder(x, **off),
    ):
        with pytest.raises(ValueError, match=r"(?s)missing heavy atoms.*bt=GLN"):
            build()

    for prepared in (None, builder):
        pose, pullback = backend.atom37_pose(
            x, atoms, context, builder=prepared, optimize=True, backprop=False, seed=0
        )
        assert np.isfinite(real_coords(pose)).all()
        bt = pose.block_type(0, 1)
        start = int(pose.block_coord_offset[0, 1])

        def weight(name):
            result = np.zeros(pose.coords.shape, np.float32)
            result[0, start + bt.atom_to_idx[name]] = 1
            return result

        for name in ("CD", "CB", "OE1"):
            assert np.count_nonzero(pullback(weight(name), retain_graph=True)) == 0
        assert np.count_nonzero(pullback(weight("CA"))) > 0


@pytest.mark.parametrize("prebuilt", [True, False])
def test_atom37_pose_uses_ligand_context(api, backend, device, prebuilt):
    path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    params = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    atoms, xyz = atomized_atom37(atom_array_from_file(path), device)
    context = api.io.build_context_from_atom_array(
        atoms,
        device=device,
        prepare_ligands=True,
        ligand_params_files=[str(params)] if prebuilt else None,
        ligand_seed=20260909,
    )
    pose, pullback = backend.atom37_pose(xyz, atoms, context, optimize=True)
    pbt = pose.packed_block_types
    assert any(block.name == "LG1" for block in pbt.active_block_types)
    assert np.isfinite(real_coords(pose)).all()
    assert np.count_nonzero(pullback()) > 0
    if prebuilt:
        return

    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        if backend.framework == "torch":
            from tmol.io.details._missing_atoms import _apply_h_geometric_completion

            missing = pbt.h_completion_ann.eligible[
                pose.block_type_ind.clamp_min(0).long()
            ]
            assert missing.any()

            def complete(x):
                return _apply_h_geometric_completion(
                    pbt,
                    x,
                    missing,
                    pose.block_coord_offset,
                    pose.block_type_ind,
                    pose.inter_residue_connections,
                )[pose.real_atoms]

            assert backend.module.autograd.gradcheck(
                complete, (coords.requires_grad_(),), fast_mode=True
            )
        else:
            from jax.test_util import check_grads
            from tmol_jax.io._completion import (
                _completion_info,
                complete_hydrogens,
                execution_metadata,
            )

            missing = _completion_info(pbt).eligible[
                np.maximum(0, to_numpy(pose.block_type_ind))
            ]
            assert missing.any()
            metadata = execution_metadata(pose.replace(coords=coords), missing)
            check_grads(
                lambda x: complete_hydrogens(x, *metadata)[pose.real_atoms],
                (coords,),
                order=1,
                modes=("rev",),
                eps=1e-6,
                atol=1e-5,
                rtol=1e-3,
            )


@pytest.fixture
def gln_missing_oe1(api, device):
    """Gly-Gln-Gly as an AtomArray plus Atom37 coordinates lacking only GLN OE1."""
    atoms = [
        (150, "GLY", "N", "N", (24.148, 3.226, -38.132), 0),
        (150, "GLY", "CA", "C", (25.358, 2.929, -38.869), 1),
        (150, "GLY", "C", "C", (25.349, 3.550, -40.252), 2),
        (150, "GLY", "O", "O", (26.407, 3.790, -40.828), 3),
        (151, "GLN", "N", "N", (24.168, 3.897, -40.736), 0),
        (151, "GLN", "CA", "C", (23.942, 4.335, -42.120), 1),
        (151, "GLN", "C", "C", (24.898, 5.482, -42.454), 2),
        (151, "GLN", "O", "O", (25.628, 5.426, -43.444), 3),
        (151, "GLN", "CB", "C", (22.499, 4.818, -42.276), 4),
        (151, "GLN", "CG", "C", (21.669, 4.013, -43.253), 5),
        (151, "GLN", "CD", "C", (22.148, 4.168, -44.684), 6),
        (151, "GLN", "OE1", "O", (0.0, 0.0, 0.0), 7),
        (151, "GLN", "NE2", "N", (21.510, 5.069, -45.424), 8),
        (152, "GLY", "N", "N", (24.901, 6.515, -41.618), 0),
        (152, "GLY", "CA", "C", (25.774, 7.657, -41.836), 1),
        (152, "GLY", "C", "C", (27.245, 7.372, -41.574), 2),
        (152, "GLY", "O", "O", (28.111, 7.789, -42.339), 3),
    ]
    single, double = struc.BondType.SINGLE, struc.BondType.DOUBLE
    bonds = [
        (0, 1, single), (1, 2, single), (2, 3, double), (2, 4, single),
        (4, 5, single), (5, 6, single), (6, 7, double), (5, 8, single),
        (8, 9, single), (9, 10, single), (10, 11, double), (10, 12, single),
        (6, 13, single), (13, 14, single), (14, 15, single), (15, 16, double),
    ]  # fmt: skip
    array = struc.AtomArray(len(atoms))
    array.coord = np.asarray([a[4] for a in atoms], dtype=np.float32)
    array.res_id = np.asarray([a[0] for a in atoms], dtype=np.int32)
    array.res_name = np.asarray([a[1] for a in atoms])
    array.atom_name = np.asarray([a[2] for a in atoms])
    array.element = np.asarray([a[3] for a in atoms])
    array.chain_id = np.asarray(["A"] * len(atoms))
    array.hetero = np.zeros(len(atoms), dtype=bool)
    array.bonds = struc.BondList(
        len(atoms), np.asarray([(a, b, int(k)) for a, b, k in bonds], dtype=np.uint32)
    )
    token = array.res_id - 150
    slot = np.asarray([a[5] for a in atoms])
    array.set_annotation("token_id", token)
    array.set_annotation("atom37_slot", slot)
    xyz = np.full((1, 3, 37, 3), np.nan, np.float32)
    xyz[0, token, slot] = array.coord
    xyz[0, 1, 7] = np.nan
    context = api.io.build_context_from_atom_array(array, device=device)
    return array, xyz, context, api.io.prepare_atom37_pose_builder(array, context)


def test_missing_gln_oe1_is_built_from_ne2_when_replayed(backend, gln_missing_oe1):
    """The cached replay path builds a missing OE1 from NE2, as the direct one does."""
    structure, xyz, context, builder = gln_missing_oe1
    atom37 = backend.array(xyz)
    direct, first, replayed = (
        backend.atom37_pose(atom37, structure, context, builder=plan)[0]
        for plan in (None, builder, builder)
    )
    _same_coords(replayed, direct)
    for pose in (direct, first, replayed):
        bt = pose.block_type(0, 1)
        offset = int(pose.block_coord_offset[0, 1])
        coords = to_numpy(pose.coords)[0, offset:]
        oxygen = coords[bt.atom_to_idx["OE1"]]
        assert 1.15 < np.linalg.norm(coords[bt.atom_to_idx["CD"]] - oxygen) < 1.35
        assert np.linalg.norm(coords[bt.atom_to_idx["NE2"]] - oxygen) < 2.5


def test_cached_terminal_chi_routes_use_current_atom_presence(backend, gln_missing_oe1):
    structure, xyz, context, builder = gln_missing_oe1

    def build(coords):
        return backend.atom37_pose(
            backend.array(coords), structure, context, builder=builder
        )

    expected, _ = build(xyz)
    # The sibling cannot supply a missing terminal atom if both are missing.
    both_missing = xyz.copy()
    both_missing[0, 1, 8] = np.nan
    with pytest.raises(ValueError, match="missing"):
        build(both_missing)
    actual, pullback = build(xyz)
    _same_coords(actual, expected)
    oxygen = (
        int(actual.block_coord_offset[0, 1])
        + actual.block_type(0, 1).atom_to_idx["OE1"]
    )
    weights = np.zeros(actual.coords.shape, np.float32)
    weights[0, oxygen] = 1
    assert np.count_nonzero(pullback(weights)[0, 1, 8]) > 0


def _full_slot_map(api, context, device):
    co = context.canonical_ordering
    return api.io.atom37_slot_map_for_ordering(
        co, co.restypes_ordered_atom_names, device=device
    )


@pytest.mark.parametrize(
    "source",
    [
        ("pdb", "1ubq.pdb"),
        ("covalent_fixtures", "lys_biotin_1bdo.cif"),
        ("covalent_fixtures", "nglycan_tree_1ax2.cif"),
    ],
    ids=["canonical_protein", "conjugated_lysine", "glycan_tree"],
)
def test_tensor_path_matches_the_atom_array_path(
    source, api, backend, device, build_context, build_pose
):
    """Build from tensors alone, including noncanonical chemistry and connections."""
    atoms = biotite.structure.io.load_structure(data_path(*source), model=1)
    assert isinstance(atoms, struc.AtomArray)
    context = build_context(atoms)
    co = context.canonical_ordering
    fields = backend.canonical_form(
        atoms, canonical_ordering=co, missing_density_distance_threshold=0.0
    )
    reference = build_pose(
        atoms, context=context, missing_density_distance_threshold=0.0
    )
    slot_map = _full_slot_map(api, context, device)
    types = to_numpy(fields["res_types"])
    indices = to_numpy(slot_map)[types.clip(min=0)]
    p, r, slot = np.nonzero((indices >= 0) & (types[..., None] >= 0))
    slots = np.full((*indices.shape, 3), np.nan, np.float32)
    slots[p, r, slot] = to_numpy(fields["coords"])[p, r, indices[p, r, slot]]
    topology = {
        key: fields.get(key)
        for key in (
            "res_types",
            "chain_id",
            "disulfides",
            "cyclic_bonds",
            "covalent_bonds",
            "res_not_connected",
        )
    }
    topology.update(context=context, slot_map=slot_map)
    pose, pullback = backend.atom37_pose(
        backend.array(slots), None, context, tensor=(lambda x: x, topology)
    )
    assert pose.n_poses == reference.n_poses
    for name in ("block_type_ind", "inter_residue_connections"):
        np.testing.assert_array_equal(
            to_numpy(getattr(pose, name)), to_numpy(getattr(reference, name))
        )
    pbt = pose.packed_block_types
    assert [bt.name for bt in pbt.active_block_types] == [
        bt.name for bt in reference.packed_block_types.active_block_types
    ]
    # Terminal atoms are rebuilt from ideal geometry. Bound their number
    # as well as their errors so the exception cannot grow silently.
    real = to_numpy(pose.real_atoms)
    rebuilt = np.zeros_like(real)
    offsets = to_numpy(pose.block_coord_offset)
    for p, b in zip(*np.nonzero(to_numpy(pose.block_type_ind) >= 0)):
        bt = pose.block_type(p, b)
        excluded = co.termini_only_atoms_by_class.get(bt.io_equiv_class, ())
        for name in excluded:
            if name in bt.atom_to_idx:
                rebuilt[p, offsets[p, b] + bt.atom_to_idx[name]] = True
    shared = rebuilt & to_numpy(reference.real_atoms)
    assert shared.sum() <= 8
    for mask, atol in ((real & ~rebuilt, 1e-3), (shared, 0.1)):
        np.testing.assert_allclose(
            to_numpy(pose.coords)[mask],
            to_numpy(reference.coords)[mask],
            rtol=0,
            atol=atol,
            equal_nan=False,
        )
    assert np.count_nonzero(pullback()) > 0


@pytest.fixture
def protein_slots(biotite_1ubq, build_context, api, device):
    context = build_context(biotite_1ubq)
    return context, _full_slot_map(api, context, device)


def test_slot_map_leaves_terminus_atoms_unmapped(protein_slots):
    """Amino-acid terminal H1/H2/H3 are ordinary base atoms in other classes."""
    context, slots = protein_slots
    co = context.canonical_ordering
    checked = 0
    for i, name in enumerate(co.restype_io_equiv_classes):
        terminal = co.termini_only_atoms_by_class.get(name, ())
        for slot, atom in enumerate(co.restypes_ordered_atom_names[name]):
            if atom in terminal:
                assert int(slots[i, slot]) == -1
                checked += 1
    assert checked > 0


def test_tensor_path_rejects_more_slots_than_the_map_covers(
    protein_slots, biotite_1ubq, backend, api
):
    context, slots = protein_slots
    fields = backend.canonical_form(
        biotite_1ubq, canonical_ordering=context.canonical_ordering
    )
    types = fields["res_types"]
    coords = backend.array(np.zeros((*types.shape, slots.shape[1] + 1, 3), np.float32))
    with pytest.raises(ValueError, match="slot map covers"):
        api.io.pose_stack_from_atom37(
            coords, types, fields["chain_id"], context, slot_map=slots
        )


def test_tensor_path_refuses_a_residue_type_the_slot_map_cannot_route(
    protein_slots, backend, api
):
    context, slots = protein_slots
    ala = context.canonical_ordering.restype_io_equiv_classes.index("ALA")
    blanked = to_numpy(slots).copy()
    blanked[ala] = -1
    coords = backend.array(np.zeros((1, 1, slots.shape[1], 3), np.float32))
    with pytest.raises(ValueError, match="routes no atom of residue type"):
        api.io.pose_stack_from_atom37(
            coords,
            backend.array([[ala]], np.int32),
            backend.array([[0]], np.int32),
            context,
            slot_map=backend.array(blanked),
        )


def test_atom37_opth_keeps_input_hydrogens(
    biotite_1ubq, backend, api, device, build_context, complete_sidechains
):
    # Drop every other SER/THR hydroxyl hydrogen. A TYR without HH is deprotonated.
    atoms = biotite_1ubq
    drop = np.flatnonzero(
        np.isin(atoms.atom_name, ["HG", "HG1"])
        & np.isin(atoms.res_name, ["SER", "THR"])
    )[::2]
    dropped = {(int(atoms.res_id[i]) - 1, str(atoms.atom_name[i])) for i in drop}
    atoms, xyz = atomized_atom37(atoms[~np.isin(np.arange(len(atoms)), drop)], device)
    context = build_context(atoms)
    build = api.io.pose_stack_from_atom37_and_topology
    given = build(xyz, atoms, context, optimize_hydrogens=False)
    unrestricted = complete_sidechains(
        given,
        api.beta2016_score_function(device=device),
        None,
        backend.array(np.zeros(given.block_type_ind.shape, bool)),
    )
    pose = build(xyz, atoms, context, packer_seed=0)
    backend.assert_close(pose.block_type_ind, given.block_type_ind)

    # Locate the missing hydrogens independently in the packed atom order.
    missing = np.zeros(pose.coords.shape[:2], bool)
    for block, name in dropped:
        offset = int(pose.block_coord_offset[0, block])
        missing[0, offset + pose.block_type(0, block).atom_to_idx[name]] = True
    assert (missing & to_numpy(pose.real_atoms)).sum() == len(dropped)
    missing = backend.array(missing)
    backend.assert_close(pose.coords[missing], unrestricted.coords[missing], atol=1e-3)
    shift = to_numpy(pose.coords[missing] - given.coords[missing])
    assert (np.linalg.norm(shift, axis=-1) > 1e-2).any()
    observed = pose.real_atoms & ~missing
    backend.assert_close(pose.coords[observed], given.coords[observed])


def test_prepared_atom37_builder_replays_variable_leaf_presence(
    biotite_1ubq, backend, api, build_context
):
    structure = first_residues(biotite_1ubq, 2)
    oxygen = int(np.flatnonzero(structure.atom_name == "O")[0])
    structure.coord[oxygen] = np.nan
    structure, xyz = atomized_atom37(structure, n_poses=2)
    x = backend.array(xyz)
    context = build_context(structure)
    builder = api.io.prepare_atom37_pose_builder(structure, context)
    if backend.framework == "torch":
        from functools import partial

        replay = partial(builder, optimize_hydrogens=False)
        x.requires_grad_()
        first = replay(x)

        def gradient(loss, *, retain=False):
            return backend.module.autograd.grad(
                loss(first.coords), x, retain_graph=retain
            )[0]

    else:
        replay = builder.prepare(x, opt_h=False)
        first = replay(x)

        def gradient(loss, *, retain=False):
            return backend.module.grad(lambda coords: loss(replay.coordinates(coords)))(
                x
            )

    assert np.isfinite(real_coords(first)).all()
    guidance = gradient(lambda c: (c[first.real_atoms] ** 2).sum(), retain=True)
    assert np.isfinite(to_numpy(guidance)).all()
    assert np.count_nonzero(to_numpy(guidance[:, oxygen, 1])) == 0

    ca_source = int(np.flatnonzero(structure.atom_name == "CA")[0])
    ca = int(first.block_coord_offset[0, 0]) + first.block_type(0, 0).atom_to_idx["CA"]
    expected = np.zeros_like(xyz)
    expected[:, ca_source, 1] = 1
    backend.assert_close(
        gradient(lambda c: c[:, ca].sum()),
        backend.array(expected),
        rtol=1.3e-6,
        atol=1e-5,
    )

    observed = xyz.copy()
    observed[:, oxygen, 1] = [1, 2, 3]
    second = backend.array(observed)
    direct = api.io.pose_stack_from_atom37_and_topology(
        second, structure, context, optimize_hydrogens=False
    )
    actual = replay(second)
    assert np.isfinite(real_coords(first)).all()
    if backend.framework == "torch":
        assert builder._topology_cache_safe
        assert set(builder._pose_topologies) == {x.shape[0]}
    else:
        assert actual.packed_block_types is first.packed_block_types
    backend.assert_close(actual.coords, direct.coords, rtol=1.3e-6, atol=1e-5)
