"""Check covalent attachments across preparation, export and context reuse."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.core.io.atomworks import assert_metal_bonds_are_coordination
from tests.data import data_path
from tests.scientific.execution import score_and_minimize
from tests.scientific.io import (
    assert_same_connections,
    assert_same_energy,
    assert_same_pose,
)
from tests.scientific.ligand.preparation import residue_charges
from tests.scientific.pose import assert_all_source_connections
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import to_numpy

DATA = data_path("atomworks_regressions")


def _active_blocks(pose):
    bts = pose.packed_block_types.active_block_types
    return [bts[i] for i in pose.block_type_ind[0].tolist() if i >= 0]


def _has_double_bond(bt, a1, a2):
    return any({a, b} == {a1, a2} and o == "DOUBLE" for a, b, o, *_ in bt.bonds)


def _atom_type(bt, name, *, prefer_genbonded=False):
    a = next(a for a in bt.atoms if a.name == name)
    return (a.genbonded_type or a.atom_type) if prefer_genbonded else a.atom_type


def _filter_resolved(stem, metals, *, mode, nan_atom=None):
    array = atom_array_from_file(DATA / f"{stem}.cif.zst")
    if nan_atom is not None:
        r, a = nan_atom
        array.coord[(array.res_name == r) & (array.atom_name == a)] = np.nan
    is_metal = np.isin(np.char.upper(array.element), metals)
    assert_metal_bonds_are_coordination(array, is_metal)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    obs = np.isfinite(array.coord).all(-1)
    if mode == "any":
        resolved = np.logical_or.reduceat(obs, starts[:-1])
    else:
        bb = np.isin(array.atom_name, ("N", "CA", "C")) & obs
        resolved = np.add.reduceat(bb, starts[:-1]) == 3
        if mode == "backbone_or_noncanonical":
            resolved |= ~struc.filter_canonical_amino_acids(array)[starts[:-1]]
    keep = np.repeat(resolved, np.diff(starts)) & ~is_metal & (array.res_name != "HOH")
    return array[keep]


def _prepare_context(api, build_context, array, output):
    db, _ = api.ligand.prepare_ligands(array, seed=20260914, params_output=output)
    return db, build_context(array, param_db=db)


def _restore(build_context, build_pose, array, output, *, source=None, **kw):
    ctx = build_context(array, prepare_ligands=True, ligand_params_files=[str(output)])
    return ctx, build_pose(array if source is None else source, context=ctx, **kw)


def _minimize_keeping_connections(pose, context, **kw):
    _, minimized = score_and_minimize(pose, context, **kw)
    assert_same_connections(minimized, pose)


def test_full_9ewf_conjugate_survives_export_and_minimization(
    tmp_path, build_context, build_pose, api
):
    """Exercise the complete 9EWF adduct containing the orphan-H ligand."""
    array = atom_array_from_file(DATA / "full_conjugate_9ewf.cif.zst")
    array = array[array.res_name != "HOH"]
    src_coords, src_bonds = array.coord.copy(), array.bonds.as_array().copy()

    def orphans():
        return (
            (array.atom_name == "H10A") & (array.bonds.get_all_bonds()[0][:, 0] < 0)
        ).sum()

    assert orphans() == 2
    output = tmp_path / "full_9ewf.tmol"
    db, _ = api.ligand.prepare_ligands(array, seed=20260914, params_output=output)
    np.testing.assert_array_equal(array.coord, src_coords)
    np.testing.assert_array_equal(array.bonds.as_array(), src_bonds)
    assert orphans() == 2

    context = build_context(array, param_db=db)
    pose = build_pose(array, context=context)
    assert int((pose.block_type_ind >= 0).sum()) == 1040
    assert_all_source_connections(pose, array)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    bts, coords = pose.packed_block_types.active_block_types, to_numpy(pose.coords)[0]
    for blk, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        src = array[a:b]
        obs = (src.element != "H") & np.isfinite(src.coord).all(axis=-1)
        bt = bts[int(pose.block_type_ind[0, blk])]
        off = int(pose.block_coord_offset[0, blk])
        idx = [off + bt.atom_to_idx[n] for n in src.atom_name[obs]]
        np.testing.assert_allclose(
            coords[idx], src.coord[obs], atol=1e-5, rtol=0, equal_nan=False, strict=True
        )
        if src.res_name[0] == "A1H7V":
            assert "H10A" not in bt.atom_to_idx
            bonded = {n for u, v, *_ in bt.bonds for n in (u, v)}
            assert {x.name for x in bt.atoms} == bonded
    _, restored = _restore(build_context, build_pose, array, output)
    assert_same_pose(restored, pose)
    _minimize_keeping_connections(pose, context, max_iter=3)


@pytest.mark.parametrize(
    "fixture,components",
    [
        ("sulfur_attachments_3t14", {"H2S", "S2H"}),
        # VDF is 8CH1's altloc B ligand; the reader keeps altloc A (LAO)
        ("vdf_attachment_8ch1_b", {"VDF"}),
    ],
)
def test_small_attachment_frames_and_minimization(
    fixture, components, build_context, build_pose
):
    from tmol_core.ligand._fragmentation import _full_ideal_coords

    # Exercise the generator length fallback when the attachment is unresolved.
    nan_atom = ("VDF", "OP3") if "VDF" in components else None
    metals = ("ZN", "NA", "MG", "CA")
    array = _filter_resolved(fixture, metals, mode="any", nan_atom=nan_atom)
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    assert_all_source_connections(pose, array)
    attached = [bt for bt in _active_blocks(pose) if bt.base_name in components]
    assert {bt.base_name for bt in attached} == components
    cp = context.parameter_database.scoring.cartbonded.connection_params

    def pair(p):
        return p.atm1.lstrip("+"), p.atm2.lstrip("+")

    for bt in attached:
        assert any(c.name.startswith("conj_") for c in bt.connections)
        ideal = _full_ideal_coords(bt)
        assert all(np.isfinite(x).all() for x in ideal.values())
        if bt.base_name == "VDF":
            nbrs = {b if a == "OP3" else a for a, b, *_ in bt.bonds if "OP3" in (a, b)}
            assert nbrs == {"P"}  # OP3 has no H; its other bond crosses blocks.
            frame = next(ic for ic in bt.icoors if ic.name == "conj_OP3")
            targets = {
                p.x0 for r in cp for p in r.angle_parameters if pair(p) == ("P", "OP3")
            }
            lengths = {
                p.x0 for r in cp for p in r.length_parameters if "OP3" in pair(p)
            }
            assert len(targets) == 1 and len(lengths) == 1
            assert np.pi - frame.theta == pytest.approx(targets.pop(), abs=1e-8)
            assert frame.d == pytest.approx(lengths.pop(), abs=1e-8)
        else:
            for a, b, *_ in bt.bonds:
                if a.startswith("H") or b.startswith("H"):
                    assert 1.2 < np.linalg.norm(ideal[a] - ideal[b]) < 1.5
    _minimize_keeping_connections(pose, context)


@pytest.mark.parametrize(
    "code,acyl,carbon,oxygen,departed,links",
    [
        ("2rm9", "GLU", "CD", "OE1", "OE2", 1),
        ("6n0a", "ASN", "CG", "OD1", "ND2", 4),
    ],
)
def test_sidechain_substitutions_retain_chemistry(
    code,
    acyl,
    carbon,
    oxygen,
    departed,
    links,
    tmp_path,
    build_context,
    build_pose,
    api,
):
    from tmol_core.ligand._conjugation_patches import _hydrogens_on

    array = _filter_resolved(f"isopeptide_{code}", ("CA", "ZN", "FE"), mode="backbone")
    output = tmp_path / "isopeptide.tmol"
    db, context = _prepare_context(api, build_context, array, output)
    pose = build_pose(array, context=context)
    assert_all_source_connections(pose, array)
    attached = [(b, {c.atom for c in b.connections}) for b in _active_blocks(pose)]
    acyl_types = [b for b, cs in attached if b.base_name == acyl and carbon in cs]
    partners = [b for b, cs in attached if b.base_name == "LYS" and "NZ" in cs]
    assert len(acyl_types) == len(partners) == links
    base = {rt.name: rt for rt in db.chemical.residues}
    for bt in acyl_types:
        assert departed not in bt.atom_to_idx and _has_double_bond(bt, carbon, oxygen)
    for bt in partners:
        assert len(_hydrogens_on(bt, "NZ", db.chemical)) == 1
        assert _atom_type(bt, "NZ", prefer_genbonded=True) == "Nad"
    for bt in (*acyl_types, *partners):
        base_q = sum(residue_charges(db, base[bt.base_name]).values())
        assert sum(residue_charges(db, bt).values()) == pytest.approx(base_q, abs=1e-8)
        assert np.isfinite(bt.compute_ideal_coords()).all()
    _, restored = _restore(build_context, build_pose, array, output)
    assert_all_source_connections(restored, array)
    assert_same_pose(restored, pose)
    _minimize_keeping_connections(pose, context)


def test_ester_and_thioester_contexts_survive_reuse_and_export(
    tmp_path, build_context, build_pose, backend, api
):
    array = _filter_resolved(
        "attachment_contexts_8trb", ("NA", "ZN"), mode="backbone_or_noncanonical"
    )
    output = tmp_path / "contexts.tmol"
    _, context = _prepare_context(api, build_context, array, output)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    ranges = [np.arange(a, b) for a, b in zip(starts[-2::-1], starts[:0:-1])]
    reverse = array[np.concatenate(ranges)]
    energies, orig_blocks = [], []
    for source in (array, reverse):
        pose = build_pose(source, context=context, find_additional_disulfides=False)
        assert_all_source_connections(pose, source)
        bts = pose.packed_block_types.active_block_types
        bt_ind = pose.block_type_ind[0].tolist()
        plm = [i for i in bt_ind if bts[i].base_name == "PLM"]
        assert len({bts[i].conjugation_context for i in plm}) == 2
        for i in plm:
            bt = bts[i]
            ((site, partner, p_atom),) = bt.conjugation_context
            assert site == "C1" and "O1" not in bt.atom_to_idx
            assert _has_double_bond(bt, "C1", "O2")
            assert (partner, p_atom) in (("SER", "OG"), ("CYS", "SG"))
            assert _atom_type(bt, "O2") == ("Oal" if partner == "SER" else "OG2")
        counts, choices, _ = api.PackerPalette().block_types_from_original(
            pose.packed_block_types, pose.block_type_ind64
        )
        for blk, orig in enumerate(bt_ind):
            if orig in plm:
                cands = choices[0, blk, : int(counts[0, blk])].tolist()
                ctx = bts[orig].conjugation_context
                assert all(bts[c].conjugation_context == ctx for c in cands)
        blocks = [bts[i] for i in bt_ind]
        if source is array:
            orig_blocks = blocks
            orig_coords = [
                pose.coords[0, off : off + bt.n_atoms]
                for bt, off in zip(blocks, pose.block_coord_offset[0].tolist())
            ]
        else:
            assert [b.name for b in blocks] == [b.name for b in orig_blocks[::-1]]
            # Test reordered scoring on identical conformation without relaxing tolerance.
            assert np.isfinite(to_numpy(pose.coords)).all()
            pose = pose.replace(coords=backend.xp.concatenate(orig_coords[::-1])[None])
        energies.append(score_and_minimize(pose, context)[0])
    assert_same_energy(*energies)

    kw = {"source": reverse, "find_additional_disulfides": False}
    restored_ctx, restored = _restore(build_context, build_pose, array, output, **kw)
    assert_all_source_connections(restored, reverse)
    r_bts = restored.packed_block_types.active_block_types
    r_blocks = [r_bts[i] for i in restored.block_type_ind[0].tolist()]
    assert [b.name for b in r_blocks] == [
        bts[i].name for i in pose.block_type_ind[0].tolist()
    ]
    for orig, loaded in zip(orig_blocks[::-1], r_blocks):
        assert orig.conjugation_context == loaded.conjugation_context
        assert orig.atoms == loaded.atoms and orig.icoors == loaded.icoors
    restored = restored.replace(coords=backend.xp.asarray(pose.coords, copy=True))
    assert_same_energy(score_and_minimize(restored, restored_ctx)[0], energies[-1])

    # Reuse context for a separate input containing only one attachment.
    ends = array.bonds.as_array()[:, :2]
    pair = next(p for p in ends if set(array.res_name[p]) == {"PLM", "CYS"})
    residues = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    subset = array[np.isin(residues, residues[pair])]
    reused = build_pose(subset, context=context)
    assert_all_source_connections(reused, subset)
    plm = next(bt for bt in _active_blocks(reused) if bt.base_name == "PLM")
    assert plm.conjugation_context == (("C1", "CYS", "SG"),)
    assert _atom_type(plm, "O2") == "OG2"
    score_and_minimize(reused, context)
