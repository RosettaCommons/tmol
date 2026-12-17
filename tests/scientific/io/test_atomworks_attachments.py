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


def test_full_9ewf_conjugate_survives_export_and_minimization(
    tmp_path, build_context, build_pose, api
):
    """Exercise the complete 9EWF adduct containing the orphan-H ligand."""

    array = atom_array_from_file(DATA / "full_conjugate_9ewf.cif.zst")
    array = array[array.res_name != "HOH"]
    source_coords = array.coord.copy()
    source_bonds = array.bonds.as_array().copy()
    neighbors, _ = array.bonds.get_all_bonds()
    orphan = (array.atom_name == "H10A") & (neighbors[:, 0] < 0)
    assert orphan.sum() == 2

    output = tmp_path / "full_9ewf.tmol"
    database, _ = api.ligand.prepare_ligands(array, seed=20260914, params_output=output)
    np.testing.assert_array_equal(array.coord, source_coords)
    np.testing.assert_array_equal(array.bonds.as_array(), source_bonds)
    neighbors, _ = array.bonds.get_all_bonds()
    assert ((array.atom_name == "H10A") & (neighbors[:, 0] < 0)).sum() == 2

    context = build_context(array, param_db=database)
    pose = build_pose(array, context=context)
    assert int((pose.block_type_ind >= 0).sum()) == 1040
    assert_all_source_connections(pose, array)

    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    types = pose.packed_block_types.active_block_types
    coords = to_numpy(pose.coords)[0]
    for block, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        source = array[start:stop]
        observed = (source.element != "H") & np.isfinite(source.coord).all(axis=-1)
        bt = types[int(pose.block_type_ind[0, block])]
        offset = int(pose.block_coord_offset[0, block])
        indices = [offset + bt.atom_to_idx[name] for name in source.atom_name[observed]]
        np.testing.assert_allclose(
            coords[indices],
            source.coord[observed],
            atol=1e-5,
            rtol=0,
            equal_nan=False,
            strict=True,
        )
        if source.res_name[0] == "A1H7V":
            assert "H10A" not in bt.atom_to_idx
            assert {atom.name for atom in bt.atoms} == {
                name for a, b, *_ in bt.bonds for name in (a, b)
            }

    loaded = build_context(
        array, prepare_ligands=True, ligand_params_files=[str(output)]
    )
    restored = build_pose(array, context=loaded)
    assert_same_pose(restored, pose)
    _, minimized = score_and_minimize(pose, context, max_iter=3)
    assert_same_connections(minimized, pose)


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

    array = atom_array_from_file(DATA / f"{fixture}.cif.zst")
    if "VDF" in components:
        # Exercise the generator length fallback when the attachment is unresolved.
        array.coord[(array.res_name == "VDF") & (array.atom_name == "OP3")] = np.nan
    metals = np.isin(np.char.upper(array.element), ("ZN", "NA", "MG", "CA"))
    assert_metal_bonds_are_coordination(array, metals)
    # Retain every resolved non-water residue, including the complete adducts.
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    resolved = np.logical_or.reduceat(np.isfinite(array.coord).all(-1), starts[:-1])
    array = array[
        np.repeat(resolved, np.diff(starts)) & (array.res_name != "HOH") & ~metals
    ]
    context = build_context(array, prepare_ligands=True, ligand_seed=20260909)
    pose = build_pose(array, context=context)
    assert_all_source_connections(pose, array)
    types = pose.packed_block_types.active_block_types
    attached = [
        types[i]
        for i in pose.block_type_ind[0].tolist()
        if i >= 0 and types[i].base_name in components
    ]
    assert {bt.base_name for bt in attached} == components
    for bt in attached:
        assert any(c.name.startswith("conj_") for c in bt.connections)
        ideal = _full_ideal_coords(bt)
        assert all(np.isfinite(x).all() for x in ideal.values())
        if bt.base_name == "VDF":
            neighbors = {
                b if a == "OP3" else a for a, b, *_ in bt.bonds if "OP3" in (a, b)
            }
            assert neighbors == {"P"}  # OP3 has no H; its other bond crosses blocks.
            frame = next(ic for ic in bt.icoors if ic.name == "conj_OP3")
            targets = {
                p.x0
                for r in context.parameter_database.scoring.cartbonded.connection_params
                for p in r.angle_parameters
                if p.atm1.lstrip("+") == "P" and p.atm2.lstrip("+") == "OP3"
            }
            assert len(targets) == 1
            assert np.pi - frame.theta == pytest.approx(targets.pop(), abs=1e-8)
            lengths = {
                p.x0
                for r in context.parameter_database.scoring.cartbonded.connection_params
                for p in r.length_parameters
                if "OP3" in (p.atm1.lstrip("+"), p.atm2.lstrip("+"))
            }
            assert len(lengths) == 1
            assert frame.d == pytest.approx(lengths.pop(), abs=1e-8)
        else:
            for a, b, *_ in bt.bonds:
                if a.startswith("H") or b.startswith("H"):
                    assert 1.2 < np.linalg.norm(ideal[a] - ideal[b]) < 1.5
    _, minimized = score_and_minimize(pose, context)
    assert_same_connections(minimized, pose)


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

    array = atom_array_from_file(DATA / f"isopeptide_{code}.cif.zst")
    metals = np.isin(np.char.upper(array.element), ("CA", "ZN", "FE"))
    assert_metal_bonds_are_coordination(array, metals)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    backbone = np.isin(array.atom_name, ("N", "CA", "C"))
    observed = np.isfinite(array.coord).all(-1)
    resolved = np.add.reduceat(backbone & observed, starts[:-1]) == 3
    array = array[
        np.repeat(resolved, np.diff(starts)) & ~metals & (array.res_name != "HOH")
    ]
    output = tmp_path / "isopeptide.tmol"
    database, _ = api.ligand.prepare_ligands(array, seed=20260914, params_output=output)
    context = build_context(array, param_db=database)
    pose = build_pose(array, context=context)
    assert_all_source_connections(pose, array)
    types = pose.packed_block_types.active_block_types
    attached = [types[i] for i in pose.block_type_ind[0].tolist() if i >= 0]
    acyl_types = [
        bt
        for bt in attached
        if bt.base_name == acyl and any(c.atom == carbon for c in bt.connections)
    ]
    partners = [
        bt
        for bt in attached
        if bt.base_name == "LYS" and any(c.atom == "NZ" for c in bt.connections)
    ]
    assert len(acyl_types) == len(partners) == links
    base = {rt.name: rt for rt in database.chemical.residues}
    for bt in acyl_types:
        assert departed not in bt.atom_to_idx
        assert any(
            {a, b} == {carbon, oxygen} and order == "DOUBLE"
            for a, b, order, *_ in bt.bonds
        )
    for bt in partners:
        assert len(_hydrogens_on(bt, "NZ", database.chemical)) == 1
        assert (
            next(a.genbonded_type or a.atom_type for a in bt.atoms if a.name == "NZ")
            == "Nad"
        )
    for bt in (*acyl_types, *partners):
        assert sum(residue_charges(database, bt).values()) == pytest.approx(
            sum(residue_charges(database, base[bt.base_name]).values()), abs=1e-8
        )
        assert np.isfinite(bt.compute_ideal_coords()).all()
    loaded = build_context(
        array, prepare_ligands=True, ligand_params_files=[str(output)]
    )
    restored = build_pose(array, context=loaded)
    assert_all_source_connections(restored, array)
    assert_same_pose(restored, pose)
    _, minimized = score_and_minimize(pose, context)
    assert_same_connections(minimized, pose)


def test_ester_and_thioester_contexts_survive_reuse_and_export(
    tmp_path, build_context, build_pose, backend, api
):
    array = atom_array_from_file(DATA / "attachment_contexts_8trb.cif.zst")
    metals = np.isin(np.char.upper(array.element), ("NA", "ZN"))
    assert_metal_bonds_are_coordination(array, metals)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    backbone = np.isin(array.atom_name, ("N", "CA", "C")) & np.isfinite(
        array.coord
    ).all(-1)
    resolved = (
        np.add.reduceat(backbone, starts[:-1]) == 3
    ) | ~struc.filter_canonical_amino_acids(array)[starts[:-1]]
    array = array[
        np.repeat(resolved, np.diff(starts)) & ~metals & (array.res_name != "HOH")
    ]
    output = tmp_path / "contexts.tmol"
    database, _ = api.ligand.prepare_ligands(array, seed=20260914, params_output=output)
    context = build_context(array, param_db=database)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    reverse = array[
        np.concatenate([np.arange(a, b) for a, b in zip(starts[-2::-1], starts[:0:-1])])
    ]
    energies, original_blocks = [], []
    for source in (array, reverse):
        pose = build_pose(source, context=context, find_additional_disulfides=False)
        assert_all_source_connections(pose, source)
        types = pose.packed_block_types.active_block_types
        plm = [
            i for i in pose.block_type_ind[0].tolist() if types[i].base_name == "PLM"
        ]
        assert len({types[i].conjugation_context for i in plm}) == 2
        for i in plm:
            bt = types[i]
            ((site, partner, partner_atom),) = bt.conjugation_context
            assert site == "C1"
            assert "O1" not in bt.atom_to_idx
            assert any(
                {a, b} == {"C1", "O2"} and order == "DOUBLE"
                for a, b, order, *_ in bt.bonds
            )
            assert (partner, partner_atom) in (("SER", "OG"), ("CYS", "SG"))
            assert next(a.atom_type for a in bt.atoms if a.name == "O2") == (
                "Oal" if partner == "SER" else "OG2"
            )
        counts, choices, _ = api.PackerPalette().block_types_from_original(
            pose.packed_block_types, pose.block_type_ind64
        )
        for block, original in enumerate(pose.block_type_ind[0].tolist()):
            if original in plm:
                for candidate in choices[0, block, : int(counts[0, block])].tolist():
                    assert (
                        types[candidate].conjugation_context
                        == types[original].conjugation_context
                    )
        blocks = [types[i] for i in pose.block_type_ind[0].tolist()]
        if source is array:
            original_blocks = blocks
            original_coords = [
                pose.coords[0, offset : offset + bt.n_atoms]
                for bt, offset in zip(blocks, pose.block_coord_offset[0].tolist())
            ]
        else:
            assert [bt.name for bt in blocks] == [
                bt.name for bt in original_blocks[::-1]
            ]
            # Missing sidechains may be packed differently. Test reordered
            # scoring on the same conformation without relaxing its tolerance.
            assert np.isfinite(to_numpy(pose.coords)).all()
            pose = pose.replace(
                coords=backend.xp.concatenate(original_coords[::-1])[None]
            )
        energies.append(score_and_minimize(pose, context)[0])
    assert_same_energy(*energies)
    restored_context = build_context(
        array, prepare_ligands=True, ligand_params_files=[str(output)]
    )
    restored = build_pose(
        reverse, context=restored_context, find_additional_disulfides=False
    )
    assert_all_source_connections(restored, reverse)
    assert [
        restored.packed_block_types.active_block_types[i].name
        for i in restored.block_type_ind[0].tolist()
    ] == [types[i].name for i in pose.block_type_ind[0].tolist()]
    for original, loaded in zip(
        original_blocks[::-1],
        [
            restored.packed_block_types.active_block_types[i]
            for i in restored.block_type_ind[0].tolist()
        ],
    ):
        assert (original.conjugation_context, original.atoms, original.icoors) == (
            loaded.conjugation_context,
            loaded.atoms,
            loaded.icoors,
        )
    restored = restored.replace(coords=backend.xp.asarray(pose.coords, copy=True))
    energy, _ = score_and_minimize(restored, restored_context)
    assert_same_energy(energy, energies[-1])
    # Reuse both contexts for a separate input containing only one attachment.
    ends = array.bonds.as_array()[:, :2]
    pair = next(pair for pair in ends if set(array.res_name[pair]) == {"PLM", "CYS"})
    residues = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    subset = array[np.isin(residues, residues[pair])]
    reused = build_pose(subset, context=context)
    assert_all_source_connections(reused, subset)
    plm = next(
        reused.packed_block_types.active_block_types[i]
        for i in reused.block_type_ind[0].tolist()
        if reused.packed_block_types.active_block_types[i].base_name == "PLM"
    )
    assert plm.conjugation_context == (("C1", "CYS", "SG"),)
    assert next(a.atom_type for a in plm.atoms if a.name == "O2") == "OG2"
    score_and_minimize(reused, context)
