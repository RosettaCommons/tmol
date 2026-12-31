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


def test_atom37_builder_structure_keyword(residue, api):
    atoms, _, context = residue
    assert callable(
        api.prepare_atom37_pose_builder(biotite_structure=atoms, context=context)
    )


@pytest.mark.jax_only
def test_atom37_legacy_structure_keyword(residue, api):
    atoms, _, context = residue
    assert callable(api.prepare_atom37_pose_builder(structure=atoms, context=context))
    with pytest.raises(TypeError, match="only one"):
        api.prepare_atom37_pose_builder(atoms, context, structure=atoms)


def _prep(api, atoms, dev):
    ctx = api.io.build_context_from_atom_array(atoms, device=dev)
    return ctx, api.io.prepare_atom37_pose_builder(atoms, ctx)


def _aidx(pose, blk, name, p=0):
    return (
        int(pose.block_coord_offset[p, blk]) + pose.block_type(p, blk).atom_to_idx[name]
    )


def _uweight(pose, blk, name):
    w = np.zeros(pose.coords.shape, np.float32)
    w[0, _aidx(pose, blk, name)] = 1
    return w


def _find(atoms, name, i=0):
    return int(np.flatnonzero(atoms.atom_name == name)[i])


def _same_topo(a, b, *, strict=False):
    for k in ("block_type_ind", "inter_residue_connections"):
        assert_array_equal(
            to_numpy(getattr(a, k)), to_numpy(getattr(b, k)), strict=strict
        )


def _can_grad(backend, atoms, xyz):
    def coords(x):
        fs = backend.canonical_form(atoms, atom37_coords=x)
        assert fs["atom_b_factor"].shape[0] == len(x)
        return backend.xp.nan_to_num(fs["coords"])

    return backend.scorer_value_and_grad(coords, backend.array(xyz))


def _slot_map(api, ctx, dev):
    co = ctx.canonical_ordering
    return api.io.atom37_slot_map_for_ordering(
        co, co.restypes_ordered_atom_names, device=dev
    )


def _opth_kw(backend, val):
    return {"optimize_hydrogens" if backend.framework == "torch" else "opt_h": val}


@pytest.fixture
def build(backend, residue, adapter):
    atoms, xyz, ctx = residue

    def construct(s=atoms):
        io = backend.api().io
        b = io.prepare_atom37_pose_builder(s, ctx) if adapter == "prepared" else None
        return backend.atom37_pose(backend.array(xyz.copy()), s, ctx, builder=b)

    return construct


def test_canonical_form_routes_batched_atom37_and_gradients(
    biotite_1ubq, backend, api, device
):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 2), n_poses=2)
    coords, grad = _can_grad(backend, atoms, xyz)
    assert coords.shape[0] == 2
    ctx = api.io.build_context_from_atom_array(atoms, device=device)
    ni = ctx.canonical_ordering.restypes_atom_index_mapping[atoms.res_name[0]]["N"]
    assert_array_equal(coords[:, 0, ni], xyz[:, 0, 1], strict=True)
    assert_array_equal(grad[:, 0, 1], 1)
    assert not np.count_nonzero(grad[:, :, 0])


def test_all_nan_atom37_coordinate_is_missing_not_reference_fallback(residue, backend):
    atoms, xyz, ctx = residue
    ox = _find(atoms, "O")
    xyz[:, ox, 1] = np.nan
    fs = backend.canonical_form(atoms, atom37_coords=backend.array(xyz))
    idx = ctx.canonical_ordering.restypes_atom_index_mapping[atoms.res_name[ox]]["O"]
    assert np.isnan(to_numpy(fs["coords"])[0, 0, idx]).all()
    assert not np.count_nonzero(_can_grad(backend, atoms, xyz)[1][:, ox, 1])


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
    coords = np.zeros((3, 2, 4, 3), np.float32)
    entries = ((0, 1, "A:1:N"), (1, 2, "A:2:CA"))
    validate_mainchain_coords(backend.array(coords), entries)
    coords[2, 0, 1] = coords[0, 1, 2] = np.nan
    coords[2, 1, 2] = np.inf
    with pytest.raises(Atom37MappingError) as err:
        validate_mainchain_coords(backend.array(coords), entries)
    m = str(err.value)
    pos = [
        m.index(s)
        for s in (
            "pose=2 residue=A:1:N",
            "pose=0 residue=A:2:CA",
            "pose=2 residue=A:2:CA",
        )
    ]
    assert pos == sorted(pos)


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
    assert act.max_n_blocks == 1 and np.count_nonzero(pb()) > 0
    _same_coords(act, exp)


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
    n = _find(atoms, "N")
    if reference_missing:
        atoms.coord[n] = np.nan
    xyz[:, n, 1] = np.nan
    msg = "Required mainchain.*Atom37/Biotite.*never fall back"
    with pytest.raises(Atom37MappingError, match=msg):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_missing_leaf_completion_is_deterministic_and_differentiable(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    ox = _find(atoms, "O")
    atoms.coord[ox] = np.nan if reference_missing else 100.0
    xyz[:, ox, 1] = np.nan
    first, pb = build()
    _same_coords(first, build()[0])
    reb = to_numpy(first.coords)[0, _aidx(first, 0, "O")]
    assert np.isfinite(reb).all() and (reference_missing or not np.all(reb == 100))
    grad = pb(_uweight(first, 0, "O"))
    assert np.count_nonzero(grad) > 0 and np.count_nonzero(grad[:, ox, 1]) == 0


@pytest.mark.parametrize("filename", ["1ubq.pdb", "1bna.pdb", "3zp8.pdb"])
def test_atom37_pose_supports_protein_dna_and_rna(api, backend, device, filename):
    src = biotite.structure.io.load_structure(data_path("pdb", filename), model=1)
    assert isinstance(src, struc.AtomArray)
    atoms, xyz = atomized_atom37(first_residues(src, 2), device, n_poses=2)
    ctx = api.io.build_context_from_atom_array(atoms, device=device)
    pose, pb = backend.atom37_pose(xyz, atoms, ctx, optimize=True)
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
    fn = api.io.pose_stack_from_atom37_and_topology
    mapped, det = fn(
        backend.array(xyz),
        atoms,
        ctx,
        optimize_hydrogens=False,
        return_atom_mapping=True,
    )
    n = int(mapped.real_atoms.sum())
    assert det["can_atom_mapping"].shape[0] == det["ps_atom_mapping"].shape[0] == n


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
    raw = biotite.structure.io.load_structure(data_path("pdb", filename), model=1)
    s = first_residues(raw, 2)
    if closed:
        s = s[s.element != "H"]
        s.bonds = struc.BondList(s.array_length())
        s.bonds.add_bond(_find(s, "C", -1), _find(s, "N"), struc.BondType.SINGLE)
    s, a37 = atomized_atom37(s, device, n_poses=2)
    ctx, bldr = _prep(api, s, device)
    if closed:
        bonds = backend.atom37_covalent_bonds(bldr, a37)
        assert bonds.shape == (2, 5) and bonds[:, 0].tolist() == [0, 1]
    exp = backend.atom37_pose(a37, s, ctx)[0]
    act = backend.atom37_pose(a37, s, ctx, builder=bldr)[0]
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
    pres = backend.atom37_pose(xyz, s, ctx, builder=bldr)[0]
    exp = backend.atom37_pose(xyz, s, ctx, optimize=True, seed=0)[0]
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
        asns = [
            b for b in range(p.max_n_blocks) if p.block_type(0, b).base_name == "ASN"
        ]
        return p.coords[0, [_aidx(p, b, "OD1") for b in asns]]

    unfl = api.pose_stack_from_atom_array(s, device=device, optimize_hydrogens=False)
    loaded = api.pose_stack_from_atom_array(s, device=device, packer_seed=0)
    assert (np.linalg.norm(to_numpy(od1(loaded) - od1(unfl)), axis=-1) > 0.5).any()

    atoms, xyz = atomized_atom37(s, device)
    ctx, bldr = _prep(api, atoms, device)
    fn = api.io.pose_stack_from_atom37_and_topology
    giv = fn(xyz, atoms, ctx, optimize_hydrogens=False)
    real, hyd = giv.real_atoms, backend.array(hydrogen_mask(giv))
    ps = (
        fn(xyz, atoms, ctx, optimize_hydrogens=True, packer_seed=0),
        bldr(xyz, **_opth_kw(backend, True)),
    )
    for p in ps:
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
    fn = api.io.pose_stack_from_atom37_and_topology
    kw = _opth_kw(backend, False)
    for call in (lambda: fn(x, atoms, ctx), lambda: bldr(x), lambda: bldr(x, **kw)):
        with pytest.raises(ValueError, match=r"(?s)missing heavy atoms.*bt=GLN"):
            call()

    for prep in (None, bldr):
        opts = dict(builder=prep, optimize=True, backprop=False, seed=0)
        p, pb = backend.atom37_pose(x, atoms, ctx, **opts)
        assert np.isfinite(real_coords(p)).all()
        for nm in ("CD", "CB", "OE1"):
            assert np.count_nonzero(pb(_uweight(p, 1, nm), retain_graph=True)) == 0
        assert np.count_nonzero(pb(_uweight(p, 1, "CA"))) > 0


@pytest.mark.parametrize("prebuilt", [True, False])
def test_atom37_pose_uses_ligand_context(api, backend, device, prebuilt):
    path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    params = data_path("protein_ligand_test", "ace.xtal-lig.mmff94.tmol")
    atoms, xyz = atomized_atom37(atom_array_from_file(path), device)
    ctx = api.io.build_context_from_atom_array(
        atoms,
        device=device,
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
            from tmol.io.details._missing_atoms import (
                _apply_h_geometric_completion as comp,
            )

            bti = pose.block_type_ind
            miss = pbt.h_completion_ann.eligible[bti.clamp_min(0).long()]
            assert miss.any()
            args = (pose.block_coord_offset, bti, pose.inter_residue_connections)

            def fn(x):
                return comp(pbt, x, miss, *args)[pose.real_atoms]

            gc_ok = backend.module.autograd.gradcheck
            assert gc_ok(fn, (coords.requires_grad_(),), fast_mode=True)
        else:
            from jax.test_util import check_grads
            from tmol_jax.io import _completion as comp

            bti = np.maximum(0, to_numpy(pose.block_type_ind))
            miss = comp._completion_info(pbt).eligible[bti]
            assert miss.any()
            meta = comp.execution_metadata(pose.replace(coords=coords), miss)

            def fn(x):
                return comp.complete_hydrogens(x, *meta)[pose.real_atoms]

            opts = dict(order=1, modes=("rev",), eps=1e-6, atol=1e-5, rtol=1e-3)
            check_grads(fn, (coords,), **opts)


@pytest.fixture
def gln_missing_oe1(api, device):
    """Gly-Gln-Gly as an AtomArray plus Atom37 coordinates lacking only GLN OE1."""
    res_spec = [
        (
            150,
            "GLY",
            "N CA C O",
            [
                (24.148, 3.226, -38.132),
                (25.358, 2.929, -38.869),
                (25.349, 3.550, -40.252),
                (26.407, 3.790, -40.828),
            ],
        ),
        (
            151,
            "GLN",
            "N CA C O CB CG CD OE1 NE2",
            [
                (24.168, 3.897, -40.736),
                (23.942, 4.335, -42.120),
                (24.898, 5.482, -42.454),
                (25.628, 5.426, -43.444),
                (22.499, 4.818, -42.276),
                (21.669, 4.013, -43.253),
                (22.148, 4.168, -44.684),
                (0.0, 0.0, 0.0),
                (21.510, 5.069, -45.424),
            ],
        ),
        (
            152,
            "GLY",
            "N CA C O",
            [
                (24.901, 6.515, -41.618),
                (25.774, 7.657, -41.836),
                (27.245, 7.372, -41.574),
                (28.111, 7.789, -42.339),
            ],
        ),
    ]
    rows = [
        (r, rn, an, an[0], c, i)
        for r, rn, ans, cs in res_spec
        for i, (an, c) in enumerate(zip(ans.split(), cs, strict=True))
    ]
    rid, rname, aname, elem, coord, slot = zip(*rows, strict=True)
    n = len(rows)
    arr = struc.AtomArray(n)
    arr.coord, arr.res_id = np.asarray(coord, np.float32), np.asarray(rid, np.int32)
    arr.res_name, arr.atom_name, arr.element = map(np.asarray, (rname, aname, elem))
    arr.chain_id, arr.hetero = np.full(n, "A"), np.zeros(n, bool)
    s, d = int(struc.BondType.SINGLE), int(struc.BondType.DOUBLE)
    dbl = {(2, 3), (6, 7), (10, 11), (15, 16)}
    edges = [(i, i + 1) for i in range(n - 1) if i not in (3, 7, 11, 12)] + [
        (2, 4),
        (5, 8),
        (10, 12),
        (6, 13),
    ]
    arr.bonds = struc.BondList(
        n, np.asarray([(a, b, d if (a, b) in dbl else s) for a, b in edges], np.uint32)
    )
    tok, sl = arr.res_id - 150, np.asarray(slot)
    arr.set_annotation("token_id", tok)
    arr.set_annotation("atom37_slot", sl)
    xyz = np.full((1, 3, 37, 3), np.nan, np.float32)
    xyz[0, tok, sl] = arr.coord
    xyz[0, 1, 7] = np.nan
    return arr, xyz, *_prep(api, arr, device)


def test_missing_gln_oe1_is_built_from_ne2_when_replayed(backend, gln_missing_oe1):
    """The cached replay path builds a missing OE1 from NE2, as the direct one does."""
    arr, xyz, ctx, bldr = gln_missing_oe1
    a37 = backend.array(xyz)
    ps = [backend.atom37_pose(a37, arr, ctx, builder=p)[0] for p in (None, bldr, bldr)]
    _same_coords(ps[2], ps[0])
    for pose in ps:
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
    assert np.count_nonzero(pb(_uweight(act, 1, "OE1"))[0, 1, 8]) > 0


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
    ctx = build_context(atoms)
    co = ctx.canonical_ordering
    kw = dict(missing_density_distance_threshold=0.0)
    fs = backend.canonical_form(atoms, canonical_ordering=co, **kw)
    ref = build_pose(atoms, context=ctx, **kw)
    sm = _slot_map(api, ctx, device)
    tys = to_numpy(fs["res_types"])
    inds = to_numpy(sm)[tys.clip(min=0)]
    p, r, sl = np.nonzero((inds >= 0) & (tys[..., None] >= 0))
    slots = np.full((*inds.shape, 3), np.nan, np.float32)
    slots[p, r, sl] = to_numpy(fs["coords"])[p, r, inds[p, r, sl]]
    keys = "res_types chain_id disulfides cyclic_bonds covalent_bonds res_not_connected"
    top = {k: fs.get(k) for k in keys.split()} | {"context": ctx, "slot_map": sm}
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
    for p, b in zip(*np.nonzero(to_numpy(pose.block_type_ind) >= 0), strict=True):
        bt = pose.block_type(p, b)
        for nm in co.termini_only_atoms_by_class.get(bt.io_equiv_class, ()):
            if nm in bt.atom_to_idx:
                reb[p, offs[p, b] + bt.atom_to_idx[nm]] = True
    sh = reb & to_numpy(ref.real_atoms)
    assert sh.sum() <= 8 and np.count_nonzero(pb()) > 0
    pc, rc = to_numpy(pose.coords), to_numpy(ref.coords)
    for mask, atol in ((real & ~reb, 1e-3), (sh, 0.1)):
        assert_allclose(pc[mask], rc[mask], rtol=0, atol=atol, equal_nan=False)


@pytest.fixture
def protein_slots(biotite_1ubq, build_context, api, device):
    ctx = build_context(biotite_1ubq)
    return ctx, _slot_map(api, ctx, device)


def test_slot_map_leaves_terminus_atoms_unmapped(protein_slots):
    """Amino-acid terminal H1/H2/H3 are ordinary base atoms in other classes."""
    ctx, slots = protein_slots
    co, checked = ctx.canonical_ordering, 0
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
    rt, ch, sm = (
        backend.array([[ala]], np.int32),
        backend.array([[0]], np.int32),
        backend.array(blank),
    )
    with pytest.raises(ValueError, match="routes no atom of residue type"):
        api.io.pose_stack_from_atom37(coords, rt, ch, ctx, slot_map=sm)


def test_atom37_opth_keeps_input_hydrogens(
    biotite_1ubq, backend, api, device, build_context, complete_sidechains
):
    ats = biotite_1ubq
    m = np.isin(ats.atom_name, ["HG", "HG1"]) & np.isin(ats.res_name, ["SER", "THR"])
    drop = np.flatnonzero(m)[::2]
    dropped = {(int(ats.res_id[i]) - 1, str(ats.atom_name[i])) for i in drop}
    ats, xyz = atomized_atom37(ats[~np.isin(np.arange(len(ats)), drop)], device)
    ctx, fn = build_context(ats), api.io.pose_stack_from_atom37_and_topology
    giv = fn(xyz, ats, ctx, optimize_hydrogens=False)
    z = backend.array(np.zeros(giv.block_type_ind.shape, bool))
    unres = complete_sidechains(
        giv, api.beta2016_score_function(device=device), None, z
    )
    pose = fn(xyz, ats, ctx, packer_seed=0)
    backend.assert_close(pose.block_type_ind, giv.block_type_ind)
    miss = np.zeros(pose.coords.shape[:2], bool)
    for blk, nm in dropped:
        miss[0, _aidx(pose, blk, nm)] = True
    assert (miss & to_numpy(pose.real_atoms)).sum() == len(dropped)
    miss = backend.array(miss)
    backend.assert_close(pose.coords[miss], unres.coords[miss], atol=1e-3)
    diff = to_numpy(pose.coords[miss] - giv.coords[miss])
    assert (np.linalg.norm(diff, axis=-1) > 1e-2).any()
    keep = pose.real_atoms & ~miss
    backend.assert_close(pose.coords[keep], giv.coords[keep])


def test_prepared_atom37_builder_replays_variable_leaf_presence(
    biotite_1ubq, backend, api, build_context
):
    s = first_residues(biotite_1ubq, 2)
    ox = _find(s, "O")
    s.coord[ox] = np.nan
    s, xyz = atomized_atom37(s, n_poses=2)
    x, ctx = backend.array(xyz), build_context(s)
    bldr = api.io.prepare_atom37_pose_builder(s, ctx)
    is_torch = backend.framework == "torch"
    if is_torch:
        from functools import partial

        rep = partial(bldr, optimize_hydrogens=False)
        x.requires_grad_()
    else:
        rep = bldr.prepare(x, opt_h=False)
    first = rep(x)

    def grad(loss, *, retain=False):
        if is_torch:
            return backend.module.autograd.grad(
                loss(first.coords), x, retain_graph=retain
            )[0]
        return backend.module.grad(lambda c: loss(rep.coordinates(c)))(x)

    assert np.isfinite(real_coords(first)).all()
    gd = to_numpy(grad(lambda c: (c[first.real_atoms] ** 2).sum(), retain=True))
    assert np.isfinite(gd).all() and np.count_nonzero(gd[:, ox, 1]) == 0
    exp = np.zeros_like(xyz)
    exp[:, _find(s, "CA"), 1] = 1
    ca_g = grad(lambda c: c[:, _aidx(first, 0, "CA")].sum())
    backend.assert_close(ca_g, backend.array(exp), **_CLOSE)

    obs = xyz.copy()
    obs[:, ox, 1] = [1, 2, 3]
    sec = backend.array(obs)
    fn = api.io.pose_stack_from_atom37_and_topology
    direct, act = fn(sec, s, ctx, optimize_hydrogens=False), rep(sec)
    assert np.isfinite(real_coords(first)).all()
    if is_torch:
        assert bldr._topology_cache_safe and set(bldr._pose_topologies) == {x.shape[0]}
    else:
        assert act.packed_block_types is first.packed_block_types
    backend.assert_close(act.coords, direct.coords, **_CLOSE)
