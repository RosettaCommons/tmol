"""Atom37 routing, missing coordinates and differentiable pose construction."""

import biotite.structure as struc
import biotite.structure.io
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.data import data_path
from tests.scientific.io.atom37 import atomized_atom37, first_residues
from tests.scientific.pose import real_coords
from tmol_core.io import atom_array_from_file
from tmol_core.io.atom37 import Atom37MappingError, validate_mainchain_coords
from tmol_core.runtime import get_runtime, to_numpy

_CLOSE = dict(rtol=1.3e-6, atol=1e-5)


@pytest.fixture
def residue(biotite_1ubq, api, device):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 1))
    return atoms, xyz, api.io.build_context_from_atom_array(atoms, device=device)


def _same_coords(a, b):
    assert_allclose(to_numpy(a.coords), to_numpy(b.coords), equal_nan=False, **_CLOSE)


def _ctx(api, atoms, device, **kw):
    return api.io.build_context_from_atom_array(atoms, device=device, **kw)


def _prep(api, atoms, device):
    ctx = _ctx(api, atoms, device)
    return ctx, api.io.prepare_atom37_pose_builder(atoms, ctx)


def _atom_idx(pose, block, name, p=0):
    return (
        int(pose.block_coord_offset[p, block])
        + pose.block_type(p, block).atom_to_idx[name]
    )


def _unit_weight(pose, block, name):
    w = np.zeros(pose.coords.shape, np.float32)
    w[0, _atom_idx(pose, block, name)] = 1
    return w


def _find_atom(atoms, name, i=0):
    return int(np.flatnonzero(atoms.atom_name == name)[i])


def _opt_kw(backend, value):
    return {"optimize_hydrogens" if backend.framework == "torch" else "opt_h": value}


def _load(*parts):
    return biotite.structure.io.load_structure(data_path(*parts), model=1)


def _same_topo(a, b, *, strict=False):
    for k in ("block_type_ind", "inter_residue_connections"):
        assert_array_equal(
            to_numpy(getattr(a, k)), to_numpy(getattr(b, k)), strict=strict
        )


def _canonical_grad(backend, atoms, xyz):
    def coords(x):
        fs = backend.canonical_form(atoms, atom37_coords=x)
        assert fs["atom_b_factor"].shape[0] == len(x)
        return backend.xp.nan_to_num(fs["coords"])

    return backend.scorer_value_and_grad(coords, backend.array(xyz))


def _full_slot_map(api, context, device):
    co = context.canonical_ordering
    return api.io.atom37_slot_map_for_ordering(
        co, co.restypes_ordered_atom_names, device=device
    )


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


def test_canonical_form_routes_batched_atom37_and_gradients(
    biotite_1ubq, backend, api, device
):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 2), n_poses=2)
    coords, grad = _canonical_grad(backend, atoms, xyz)
    assert coords.shape[0] == 2
    n_idx = _ctx(api, atoms, device).canonical_ordering.restypes_atom_index_mapping[
        atoms.res_name[0]
    ]["N"]
    assert_array_equal(coords[:, 0, n_idx], xyz[:, 0, 1], strict=True)
    assert_array_equal(grad[:, 0, 1], 1)
    assert not np.count_nonzero(grad[:, :, 0])


def test_all_nan_atom37_coordinate_is_missing_not_reference_fallback(residue, backend):
    atoms, xyz, ctx = residue
    ox = _find_atom(atoms, "O")
    xyz[:, ox, 1] = np.nan
    fs = backend.canonical_form(atoms, atom37_coords=backend.array(xyz))
    idx = ctx.canonical_ordering.restypes_atom_index_mapping[atoms.res_name[ox]]["O"]
    assert np.isnan(to_numpy(fs["coords"])[0, 0, idx]).all()
    _, grad = _canonical_grad(backend, atoms, xyz)
    assert not np.count_nonzero(grad[:, ox, 1])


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
        val = xyz.shape[1] if value == "past_end" else value
        atoms.set_annotation(field, np.full(len(atoms), val, np.int64))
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
    coords, entries = np.zeros((3, 2, 4, 3), np.float32), (
        (0, 1, "A:1:N"),
        (1, 2, "A:2:CA"),
    )
    validate_mainchain_coords(backend.array(coords), entries)
    coords[2, 0, 1] = coords[0, 1, 2] = np.nan
    coords[2, 1, 2] = np.inf
    with pytest.raises(Atom37MappingError) as err:
        validate_mainchain_coords(backend.array(coords), entries)
    m = str(err.value)
    assert (
        m.index("pose=2 residue=A:1:N")
        < m.index("pose=0 residue=A:2:CA")
        < m.index("pose=2 residue=A:2:CA")
    )


def test_partly_absent_mainchain_triplets_are_still_missing(backend):
    p = np.zeros((1, 1, 2, 3), np.float32)
    p[0, 0, 0, 1] = np.nan
    with pytest.raises(Atom37MappingError, match="pose=0 residue=A:1:N"):
        validate_mainchain_coords(backend.array(p), ((0, 0, "A:1:N"),))


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
def test_atom37_mapped_coordinates_are_reference_independent(residue, build):
    unres = residue[0].copy()
    unres.coord[:] = np.nan
    exp, _ = build()
    act, pb = build(unres)
    assert act.max_n_blocks == 1
    _same_coords(act, exp)
    assert np.count_nonzero(pb()) > 0


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize(
    ("triplet", "message"),
    [([np.nan, 1.0, 2.0], "partial NaN"), ([np.inf, 1.0, 2.0], "contains infinity")],
)
def test_atom37_rejects_malformed_mapped_triplets(residue, build, triplet, message):
    residue[1][0, 0, 1] = triplet
    with pytest.raises(Atom37MappingError, match=message):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_required_mainchain_missing_from_both_sources_errors(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    n = _find_atom(atoms, "N")
    if reference_missing:
        atoms.coord[n] = np.nan
    xyz[:, n, 1] = np.nan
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
    ox = _find_atom(atoms, "O")
    atoms.coord[ox] = np.nan if reference_missing else 100.0
    xyz[:, ox, 1] = np.nan
    first, pb = build()
    second, _ = build()
    _same_coords(first, second)
    rebuilt = to_numpy(first.coords)[0, _atom_idx(first, 0, "O")]
    assert np.isfinite(rebuilt).all()
    if not reference_missing:
        assert not np.all(rebuilt == 100)
    grad = pb(_unit_weight(first, 0, "O"))
    assert np.count_nonzero(grad) > 0 and np.count_nonzero(grad[:, ox, 1]) == 0


@pytest.mark.parametrize("filename", ["1ubq.pdb", "1bna.pdb", "3zp8.pdb"])
def test_atom37_pose_supports_protein_dna_and_rna(api, backend, device, filename):
    src = _load("pdb", filename)
    assert isinstance(src, struc.AtomArray)
    atoms, xyz = atomized_atom37(first_residues(src, 2), device, n_poses=2)
    pose, pb = backend.atom37_pose(xyz, atoms, _ctx(api, atoms, device), optimize=True)
    assert pose.n_poses == 2
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    assert np.count_nonzero(pb()) > 0


def test_pose_stack_from_biotite_accepts_atom37_directly(
    residue, api, backend, build_pose
):
    atoms, xyz, ctx = residue
    pose = build_pose(atoms, context=ctx, atom37_coords=backend.array(xyz))
    assert pose.n_poses == 1 and np.isfinite(real_coords(pose)).all()
    coords = get_runtime().from_numpy(xyz, device="cpu")
    inf = api.pose_stack_from_atom_array(
        atoms, atom37_coords=coords, optimize_hydrogens=False
    )
    assert inf.coords.device == coords.device and np.isfinite(real_coords(inf)).all()


def test_atom37_pose_can_return_atom_mapping(residue, api, backend):
    atoms, xyz, ctx = residue
    mapped, det = api.io.pose_stack_from_atom37_and_topology(
        backend.array(xyz),
        atoms,
        ctx,
        optimize_hydrogens=False,
        return_atom_mapping=True,
    )
    n_real = int(mapped.real_atoms.sum())
    assert det["can_atom_mapping"].shape[0] == det["ps_atom_mapping"].shape[0] == n_real


def test_atom37_gradients_survive_hydrogen_optimization(residue, backend):
    atoms, xyz, ctx = residue
    _, pb = backend.atom37_pose(backend.array(xyz), atoms, ctx, optimize=True)
    assert np.count_nonzero(pb()) > 0


def test_geometric_gap_drops_bond_inferred_from_consecutive_numbering(
    tmp_path, backend
):
    """Renumbering after a deletion must not reconnect the resulting geometry gap."""
    lines = [
        f"{s[:22]}{int(s[22:26]) - 1:4d}{s[26:]}" if int(s[22:26]) > 5 else s
        for s in data_path("pdb", "1ubq.pdb").read_text().splitlines()
        if s.startswith("ATOM") and int(s[22:26]) <= 10 and int(s[22:26]) != 5
    ]
    path = tmp_path / "ubq_gap.pdb"
    path.write_text("\n".join([*lines, "END"]) + "\n")
    fs = backend.canonical_form(atom_array_from_file(path))
    gaps, bonds = to_numpy(fs["res_not_connected"]), to_numpy(fs["covalent_bonds"])
    assert gaps[0, 3, 1] and gaps[0, 4, 0]
    assert not np.any((np.sort(bonds[:, [1, 3]], axis=1) == [3, 4]).all(axis=1))


@pytest.mark.parametrize(
    "filename,closed",
    [("1ubq.pdb", False), ("1bna.pdb", False), ("3zp8.pdb", False), ("1ubq.pdb", True)],
)
def test_prepared_atom37_builder_matches_direct_pose(
    filename, closed, api, backend, device
):
    s = first_residues(_load("pdb", filename), 2)
    if closed:
        s = s[s.element != "H"]
        s.bonds = struc.BondList(s.array_length())
        s.bonds.add_bond(
            _find_atom(s, "C", -1), _find_atom(s, "N"), struc.BondType.SINGLE
        )
    s, a37 = atomized_atom37(s, device, n_poses=2)
    ctx, bldr = _prep(api, s, device)
    if closed:
        bonds = backend.atom37_covalent_bonds(bldr, a37)
        assert bonds.shape == (2, 5) and bonds[:, 0].tolist() == [0, 1]
    exp, _ = backend.atom37_pose(a37, s, ctx)
    act, _ = backend.atom37_pose(a37, s, ctx, builder=bldr)
    _same_coords(act, exp)
    _same_topo(act, exp, strict=True)


@pytest.mark.parametrize(
    ("residue_start", "residue_stop", "res_name"), [(4, 8, "THR"), (64, 68, "HIS")]
)
def test_explicit_opth_flags_preserve_previous_results(
    biotite_1ubq, api, backend, device, residue_start, residue_stop, res_name
):
    st = struc.get_residue_starts(biotite_1ubq, add_exclusive_stop=True)
    s = biotite_1ubq[st[residue_start] : st[residue_stop]].copy()
    assert res_name in s.res_name
    s, xyz = atomized_atom37(s[s.element != "H"], device)
    ctx, bldr = _prep(api, s, device)
    pres, _ = backend.atom37_pose(xyz, s, ctx, builder=bldr)
    exp, _ = backend.atom37_pose(xyz, s, ctx, optimize=True, seed=0)
    act, pb = backend.atom37_pose(xyz, s, ctx, builder=bldr, optimize=True, seed=0)
    _same_coords(act, exp)
    for p in (exp, pres):
        assert_array_equal(to_numpy(act.block_type_ind), to_numpy(p.block_type_ind))
    assert not np.allclose(to_numpy(act.coords), to_numpy(pres.coords))
    assert np.count_nonzero(pb()) > 0


def test_atom37_opth_does_not_flip(biotite_1ubq, backend, api, device):
    from .hydrogens import hydrogen_mask

    s = biotite_1ubq[biotite_1ubq.element != "H"]

    def od1(p):
        rows = [
            _atom_idx(p, b, "OD1")
            for b in range(p.max_n_blocks)
            if p.block_type(0, b).base_name == "ASN"
        ]
        return p.coords[0, rows]

    unfl = api.pose_stack_from_atom_array(s, device=device, optimize_hydrogens=False)
    loaded = api.pose_stack_from_atom_array(s, device=device, packer_seed=0)
    assert (np.linalg.norm(to_numpy(od1(loaded) - od1(unfl)), axis=-1) > 0.5).any()

    atoms, xyz = atomized_atom37(s, device)
    ctx, bldr = _prep(api, atoms, device)
    fn = api.io.pose_stack_from_atom37_and_topology
    giv = fn(xyz, atoms, ctx, optimize_hydrogens=False)
    real, hyd = giv.real_atoms, backend.array(hydrogen_mask(giv))
    for p in (
        fn(xyz, atoms, ctx, optimize_hydrogens=True, packer_seed=0),
        bldr(xyz, **_opt_kw(backend, True)),
    ):
        backend.assert_close(p.block_type_ind, giv.block_type_ind)
        act, exp = p.coords[real], giv.coords[real]
        backend.assert_close(act[~hyd], exp[~hyd])
        assert bool((act[hyd] != exp[hyd]).any())


def test_atom37_missing_heavy_atoms_need_backprop_compatible_rebuild_off(
    biotite_1ubq, api, backend, device
):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 3))
    xyz[:, np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "CD"))[0]] = np.nan
    x = backend.array(xyz)
    if backend.framework == "torch":
        x.requires_grad_()
    ctx, bldr = _prep(api, atoms, device)
    for call in (
        lambda: api.io.pose_stack_from_atom37_and_topology(x, atoms, ctx),
        lambda: bldr(x),
        lambda: bldr(x, **_opt_kw(backend, False)),
    ):
        with pytest.raises(ValueError, match=r"(?s)missing heavy atoms.*bt=GLN"):
            call()

    for prep in (None, bldr):
        p, pb = backend.atom37_pose(
            x, atoms, ctx, builder=prep, optimize=True, backprop=False, seed=0
        )
        assert np.isfinite(real_coords(p)).all()
        for nm in ("CD", "CB", "OE1"):
            assert np.count_nonzero(pb(_unit_weight(p, 1, nm), retain_graph=True)) == 0
        assert np.count_nonzero(pb(_unit_weight(p, 1, "CA"))) > 0


@pytest.mark.parametrize("prebuilt", [True, False])
def test_atom37_pose_uses_ligand_context(api, backend, device, prebuilt):
    path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    params = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    atoms, xyz = atomized_atom37(atom_array_from_file(path), device)
    ctx = _ctx(
        api,
        atoms,
        device,
        prepare_ligands=True,
        ligand_params_files=[str(params)] if prebuilt else None,
        ligand_seed=20260909,
    )
    pose, pb = backend.atom37_pose(xyz, atoms, ctx, optimize=True)
    pbt = pose.packed_block_types
    assert any(b.name == "LG1" for b in pbt.active_block_types)
    assert np.isfinite(real_coords(pose)).all() and np.count_nonzero(pb()) > 0
    if prebuilt:
        return

    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        if backend.framework == "torch":
            from tmol.io.details._missing_atoms import _apply_h_geometric_completion

            miss = pbt.h_completion_ann.eligible[
                pose.block_type_ind.clamp_min(0).long()
            ]
            assert miss.any()

            def fn(x):
                return _apply_h_geometric_completion(
                    pbt,
                    x,
                    miss,
                    pose.block_coord_offset,
                    pose.block_type_ind,
                    pose.inter_residue_connections,
                )[pose.real_atoms]

            assert backend.module.autograd.gradcheck(
                fn, (coords.requires_grad_(),), fast_mode=True
            )
        else:
            from jax.test_util import check_grads
            from tmol_jax.io._completion import (
                _completion_info,
                complete_hydrogens,
                execution_metadata,
            )

            miss = _completion_info(pbt).eligible[
                np.maximum(0, to_numpy(pose.block_type_ind))
            ]
            assert miss.any()
            meta = execution_metadata(pose.replace(coords=coords), miss)
            check_grads(
                lambda x: complete_hydrogens(x, *meta)[pose.real_atoms],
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
    s, d = struc.BondType.SINGLE, struc.BondType.DOUBLE
    bonds = [
        (0, 1, s), (1, 2, s), (2, 3, d), (2, 4, s), (4, 5, s), (5, 6, s),
        (6, 7, d), (5, 8, s), (8, 9, s), (9, 10, s), (10, 11, d), (10, 12, s),
        (6, 13, s), (13, 14, s), (14, 15, s), (15, 16, d),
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
    token, slot = array.res_id - 150, np.asarray([a[5] for a in atoms])
    array.set_annotation("token_id", token)
    array.set_annotation("atom37_slot", slot)
    xyz = np.full((1, 3, 37, 3), np.nan, np.float32)
    xyz[0, token, slot] = array.coord
    xyz[0, 1, 7] = np.nan
    context = api.io.build_context_from_atom_array(array, device=device)
    return array, xyz, context, api.io.prepare_atom37_pose_builder(array, context)


def test_missing_gln_oe1_is_built_from_ne2_when_replayed(backend, gln_missing_oe1):
    """The cached replay path builds a missing OE1 from NE2, as the direct one does."""
    arr, xyz, ctx, bldr = gln_missing_oe1
    a37 = backend.array(xyz)
    direct, first, rep = (
        backend.atom37_pose(a37, arr, ctx, builder=p)[0] for p in (None, bldr, bldr)
    )
    _same_coords(rep, direct)
    for pose in (direct, first, rep):
        bt = pose.block_type(0, 1)
        c = to_numpy(pose.coords)[0, int(pose.block_coord_offset[0, 1]) :]
        ox = c[bt.atom_to_idx["OE1"]]
        assert 1.15 < np.linalg.norm(c[bt.atom_to_idx["CD"]] - ox) < 1.35
        assert np.linalg.norm(c[bt.atom_to_idx["NE2"]] - ox) < 2.5


def test_cached_terminal_chi_routes_use_current_atom_presence(backend, gln_missing_oe1):
    arr, xyz, ctx, bldr = gln_missing_oe1

    def run(c):
        return backend.atom37_pose(backend.array(c), arr, ctx, builder=bldr)

    exp, _ = run(xyz)
    both = xyz.copy()
    both[0, 1, 8] = np.nan
    with pytest.raises(ValueError, match="missing"):
        run(both)
    act, pb = run(xyz)
    _same_coords(act, exp)
    assert np.count_nonzero(pb(_unit_weight(act, 1, "OE1"))[0, 1, 8]) > 0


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
    atoms = _load(*source)
    assert isinstance(atoms, struc.AtomArray)
    ctx = build_context(atoms)
    co = ctx.canonical_ordering
    fs = backend.canonical_form(
        atoms, canonical_ordering=co, missing_density_distance_threshold=0.0
    )
    ref = build_pose(atoms, context=ctx, missing_density_distance_threshold=0.0)
    sm = _full_slot_map(api, ctx, device)
    tys = to_numpy(fs["res_types"])
    inds = to_numpy(sm)[tys.clip(min=0)]
    p, r, sl = np.nonzero((inds >= 0) & (tys[..., None] >= 0))
    slots = np.full((*inds.shape, 3), np.nan, np.float32)
    slots[p, r, sl] = to_numpy(fs["coords"])[p, r, inds[p, r, sl]]
    keys = (
        "res_types", "chain_id", "disulfides",
        "cyclic_bonds", "covalent_bonds", "res_not_connected",
    )  # fmt: skip
    top = {k: fs.get(k) for k in keys} | {"context": ctx, "slot_map": sm}
    pose, pb = backend.atom37_pose(
        backend.array(slots), None, ctx, tensor=(lambda x: x, top)
    )
    assert pose.n_poses == ref.n_poses
    _same_topo(pose, ref)
    assert [bt.name for bt in pose.packed_block_types.active_block_types] == [
        bt.name for bt in ref.packed_block_types.active_block_types
    ]
    real = to_numpy(pose.real_atoms)
    reb, offs = np.zeros_like(real), to_numpy(pose.block_coord_offset)
    for p, b in zip(*np.nonzero(to_numpy(pose.block_type_ind) >= 0)):
        bt = pose.block_type(p, b)
        for nm in co.termini_only_atoms_by_class.get(bt.io_equiv_class, ()):
            if nm in bt.atom_to_idx:
                reb[p, offs[p, b] + bt.atom_to_idx[nm]] = True
    sh = reb & to_numpy(ref.real_atoms)
    assert sh.sum() <= 8
    for mask, atol in ((real & ~reb, 1e-3), (sh, 0.1)):
        assert_allclose(
            to_numpy(pose.coords)[mask],
            to_numpy(ref.coords)[mask],
            rtol=0,
            atol=atol,
            equal_nan=False,
        )
    assert np.count_nonzero(pb()) > 0


@pytest.fixture
def protein_slots(biotite_1ubq, build_context, api, device):
    context = build_context(biotite_1ubq)
    return context, _full_slot_map(api, context, device)


def test_slot_map_leaves_terminus_atoms_unmapped(protein_slots):
    """Amino-acid terminal H1/H2/H3 are ordinary base atoms in other classes."""
    ctx, slots = protein_slots
    co = ctx.canonical_ordering
    checked = 0
    for i, nm in enumerate(co.restype_io_equiv_classes):
        term = co.termini_only_atoms_by_class.get(nm, ())
        for sl, at in enumerate(co.restypes_ordered_atom_names[nm]):
            if at in term:
                assert int(slots[i, sl]) == -1
                checked += 1
    assert checked > 0


def test_tensor_path_rejects_more_slots_than_the_map_covers(
    protein_slots, biotite_1ubq, backend, api
):
    ctx, slots = protein_slots
    fs = backend.canonical_form(biotite_1ubq, canonical_ordering=ctx.canonical_ordering)
    tys = fs["res_types"]
    wide = backend.array(np.zeros((*tys.shape, slots.shape[1] + 1, 3), np.float32))
    with pytest.raises(ValueError, match="slot map covers"):
        api.io.pose_stack_from_atom37(wide, tys, fs["chain_id"], ctx, slot_map=slots)


def test_tensor_path_refuses_a_residue_type_the_slot_map_cannot_route(
    protein_slots, backend, api
):
    ctx, slots = protein_slots
    ala = ctx.canonical_ordering.restype_io_equiv_classes.index("ALA")
    blank = to_numpy(slots).copy()
    blank[ala] = -1
    coords = backend.array(np.zeros((1, 1, slots.shape[1], 3), np.float32))
    with pytest.raises(ValueError, match="routes no atom of residue type"):
        api.io.pose_stack_from_atom37(
            coords,
            backend.array([[ala]], np.int32),
            backend.array([[0]], np.int32),
            ctx,
            slot_map=backend.array(blank),
        )


def test_atom37_opth_keeps_input_hydrogens(
    biotite_1ubq, backend, api, device, build_context, complete_sidechains
):
    ats = biotite_1ubq
    drop = np.flatnonzero(
        np.isin(ats.atom_name, ["HG", "HG1"]) & np.isin(ats.res_name, ["SER", "THR"])
    )[::2]
    dropped = {(int(ats.res_id[i]) - 1, str(ats.atom_name[i])) for i in drop}
    ats, xyz = atomized_atom37(ats[~np.isin(np.arange(len(ats)), drop)], device)
    ctx = build_context(ats)
    fn = api.io.pose_stack_from_atom37_and_topology
    giv = fn(xyz, ats, ctx, optimize_hydrogens=False)
    unres = complete_sidechains(
        giv,
        api.beta2016_score_function(device=device),
        None,
        backend.array(np.zeros(giv.block_type_ind.shape, bool)),
    )
    pose = fn(xyz, ats, ctx, packer_seed=0)
    backend.assert_close(pose.block_type_ind, giv.block_type_ind)

    miss = np.zeros(pose.coords.shape[:2], bool)
    for blk, nm in dropped:
        miss[0, _atom_idx(pose, blk, nm)] = True
    assert (miss & to_numpy(pose.real_atoms)).sum() == len(dropped)
    miss = backend.array(miss)
    backend.assert_close(pose.coords[miss], unres.coords[miss], atol=1e-3)
    assert (
        np.linalg.norm(to_numpy(pose.coords[miss] - giv.coords[miss]), axis=-1) > 1e-2
    ).any()
    obs = pose.real_atoms & ~miss
    backend.assert_close(pose.coords[obs], giv.coords[obs])


def test_prepared_atom37_builder_replays_variable_leaf_presence(
    biotite_1ubq, backend, api, build_context
):
    s = first_residues(biotite_1ubq, 2)
    ox = _find_atom(s, "O")
    s.coord[ox] = np.nan
    s, xyz = atomized_atom37(s, n_poses=2)
    x = backend.array(xyz)
    ctx = build_context(s)
    bldr = api.io.prepare_atom37_pose_builder(s, ctx)
    if backend.framework == "torch":
        from functools import partial

        rep = partial(bldr, optimize_hydrogens=False)
        x.requires_grad_()
        first = rep(x)

        def grad(loss, *, retain=False):
            return backend.module.autograd.grad(
                loss(first.coords), x, retain_graph=retain
            )[0]

    else:
        rep = bldr.prepare(x, opt_h=False)
        first = rep(x)

        def grad(loss, *, retain=False):
            return backend.module.grad(lambda c: loss(rep.coordinates(c)))(x)

    assert np.isfinite(real_coords(first)).all()
    gd = grad(lambda c: (c[first.real_atoms] ** 2).sum(), retain=True)
    assert (
        np.isfinite(to_numpy(gd)).all()
        and np.count_nonzero(to_numpy(gd[:, ox, 1])) == 0
    )

    ca_s, ca = _find_atom(s, "CA"), _atom_idx(first, 0, "CA")
    exp = np.zeros_like(xyz)
    exp[:, ca_s, 1] = 1
    backend.assert_close(grad(lambda c: c[:, ca].sum()), backend.array(exp), **_CLOSE)

    obs = xyz.copy()
    obs[:, ox, 1] = [1, 2, 3]
    sec = backend.array(obs)
    direct = api.io.pose_stack_from_atom37_and_topology(
        sec, s, ctx, optimize_hydrogens=False
    )
    act = rep(sec)
    assert np.isfinite(real_coords(first)).all()
    if backend.framework == "torch":
        assert bldr._topology_cache_safe and set(bldr._pose_topologies) == {x.shape[0]}
    else:
        assert act.packed_block_types is first.packed_block_types
    backend.assert_close(act.coords, direct.coords, **_CLOSE)
