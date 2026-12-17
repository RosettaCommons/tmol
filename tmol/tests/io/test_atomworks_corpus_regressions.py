"""Difficult, unmodified AtomWorks fixtures and their explicit input contracts."""

from pathlib import Path

import attr
import numpy as np
import biotite.structure as struc
import pytest
import torch

from tests.core.io.atomworks import assert_metal_bonds_are_coordination
from tests.scientific.ligand.preparation import residue_charges
from tests.scientific.execution import score_and_minimize
from tests.scientific.pose import assert_all_source_connections
from tmol import (
    atom_array_from_file,
    pose_stack_from_atom_array,
    beta2016_score_function,
)

DATA = Path(__file__).parents[1] / "data" / "atomworks_regressions"


def test_partial_sugar_rings_construct_score_and_minimize(torch_device, monkeypatch):
    from tmol.io import build_context_from_atom_array
    from tmol.io.details import _build_missing_leaf_atoms as leaf
    from rdkit import Chem
    from tmol.ligand._conjugate_model import _capped_conjugate_models

    array = atom_array_from_file(DATA / "partial_sugar_rings_2msb.cif.zst")
    sugars = [
        r for r in struc.residue_iter(array) if r.res_name[0] in ("NAG", "BMA", "MAN")
    ]
    partial = sugars[-1]
    assert partial.res_name[0] == "MAN"
    assert set(partial.atom_name) == set("C1 C2 C3 C4 C5 C6 O2 O3 O4 O5 O6".split())
    assert set(partial.atom_name[np.isfinite(partial.coord).all(axis=-1)]) == {"C1"}
    bonds = {
        frozenset((str(partial.atom_name[a]), str(partial.atom_name[b])))
        for a, b, _ in partial.bonds.as_array()
    }
    ring = ("C1", "C2", "C3", "C4", "C5", "O5", "C1")
    assert all(frozenset(pair) in bonds for pair in zip(ring[:-1], ring[1:]))
    template = array._custom_ccd_registry["MAN"]
    stereo = dict(zip(template.atom_name, template.stereo))
    assert [stereo[name] for name in ("C1", "C2", "C3", "C4", "C5")] == list("SSSSR")
    template_before = template.copy()
    metal = array.element == "CA"
    assert_metal_bonds_are_coordination(array, metal)
    array = array[~metal & (array.res_name != "HOH")]
    supplied = array.coord.copy()
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    last_man = max(
        i for i in range(len(starts) - 1) if array.res_name[starts[i]] == "MAN"
    )
    start, stop = starts[last_man : last_man + 2]
    centers = {
        i
        for i in range(start, stop)
        if array.atom_name[i] in ("C1", "C2", "C3", "C4", "C5")
    }
    assigned = set()
    for model in _capped_conjugate_models(array, context.parameter_database.chemical):
        for local, source_index in enumerate(model.source_atom_indices):
            if source_index in centers:
                assert (
                    model.molecule.GetAtomWithIdx(local).GetChiralTag()
                    != Chem.ChiralType.CHI_UNSPECIFIED
                )
                assigned.add(source_index)
    assert assigned == centers
    assert template.equal_annotations(template_before)
    np.testing.assert_array_equal(template.coord, template_before.coord)
    original = leaf._build_missing_by_context
    calls = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(leaf, "_build_missing_by_context", record)
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    np.testing.assert_array_equal(array.coord, supplied)
    # the heavy atoms, grown before any hydrogen
    assert len(calls) == 1
    (pbt, coords, missing, targets, offsets, types, connections), kwargs, result = (
        calls[0]
    )
    assert kwargs.get("heavy_only", True)
    completed, built = result
    assert int(targets.sum()) == 23
    torch.testing.assert_close(built, targets, rtol=0, atol=0)
    changed = built
    finite = ~missing
    torch.testing.assert_close(completed[finite], coords[finite], rtol=0, atol=0)

    # Both rings keep every internal distance, including the closure bond, and
    # every heavy-atom tetrahedral center keeps its generated handedness.
    anchors = set()
    for pi, bi in torch.nonzero(_blocks_with(targets, offsets, types, pbt)).tolist():
        bt = pbt.active_block_types[int(types[pi, bi])]
        offset = int(offsets[pi, bi])
        ring = [bt.atom_to_idx[n] for n in ("C1", "C2", "C3", "C4", "C5", "O5")]
        ideal = pose.coords.new_tensor(bt.ideal_coords[bt.at_to_icoor_ind])
        xyz = pose.coords[pi, offset : offset + bt.n_atoms]
        torch.testing.assert_close(
            torch.cdist(xyz[ring], xyz[ring]),
            torch.cdist(ideal[ring], ideal[ring]),
            atol=1e-4,
            rtol=1e-5,
        )
        for atom in range(bt.n_atoms):
            neighbors = sorted({b for a, b in bt.bond_indices if a == atom})
            heavy = [
                n
                for n in neighbors
                if not bool(pbt.atom_is_hydrogen[int(types[pi, bi]), n])
            ]
            if len(heavy) == 3:
                before = torch.linalg.det(ideal[heavy] - ideal[atom])
                if abs(float(before)) > 0.1:
                    assert before * torch.linalg.det(xyz[heavy] - xyz[atom]) > 0
        for ai in (
            torch.nonzero(finite[pi, offset : offset + bt.n_atoms]).flatten().tolist()
        ):
            anchors.add((pi, offset + ai))
        for ci in range(len(bt.connections)):
            other, port = connections[pi, bi, ci].tolist()
            if other >= 0:
                partner = int(pbt.conn_atom[int(types[pi, other]), port])
                anchors.add((pi, int(offsets[pi, other]) + partner))

    # Gradients reach the observed atoms the rebuilt ones are placed from,
    # including each connection partner.
    indices = tuple(torch.tensor(sorted(anchors), device=torch_device).T)
    base = coords.detach().double()
    values = base[indices].clone().requires_grad_()

    def finish(values):
        rebuilt, _ = original(
            pbt,
            base.index_put(indices, values),
            missing,
            targets,
            offsets,
            types,
            connections,
        )
        return rebuilt[changed]

    assert torch.autograd.gradcheck(finish, (values,), fast_mode=True)

    # Moving the whole input rigidly moves the rebuilt atoms with it.
    rotation = base.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = base.new_tensor([12, -4, 7])
    moved, _ = original(
        pbt, base @ rotation.T + shift, missing, targets, offsets, types, connections
    )
    torch.testing.assert_close(
        moved[changed], finish(values).detach() @ rotation.T + shift
    )

    _, minimized = score_and_minimize(pose, context, max_iter=100)
    assert torch.isfinite(minimized.coords[minimized.real_atoms]).all()


def _blocks_with(atoms, offsets, types, pbt):
    """[n_poses, max_n_blocks]: blocks holding any of the given pose atoms."""
    out = torch.zeros(types.shape, dtype=torch.bool, device=types.device)
    for pi, a in torch.nonzero(atoms).tolist():
        for bi in range(types.shape[1]):
            if types[pi, bi] < 0:
                continue
            start = int(offsets[pi, bi])
            if start <= a < start + pbt.active_block_types[int(types[pi, bi])].n_atoms:
                out[pi, bi] = True
    return out


@pytest.mark.parametrize(
    "fixture,blocks,missing",
    [
        ("missing_ribose_oxygen_6dp5", 5, "O2'"),
        ("missing_sugar_carbon_7n5v", 2, "C2'"),
        ("retinyl_lysine_4xxj", 3, None),
        ("missing_proline_ring_7no8", 3, "CD"),
        ("orphan_hydrogen_9ewf", 1, None),
    ],
)
def test_random_cif_completion_and_relax(fixture, blocks, missing, torch_device):
    from tmol.io import build_context_from_atom_array
    from tmol import run_cart_min
    from tmol import fast_relax

    array = atom_array_from_file(DATA / f"{fixture}.cif")
    if fixture == "orphan_hydrogen_9ewf":
        neighbors, _ = array.bonds.get_all_bonds()
        assert ((array.element == "H") & (neighbors[:, 0] < 0)).any()
    if missing:
        assert np.isnan(array.coord[array.atom_name == missing]).any()
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    assert int((pose.block_type_ind >= 0).sum()) == blocks
    if fixture == "missing_proline_ring_7no8":
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        assert bt.name == "PRO:nterm"
        for hydrogen in ("H2", "H3"):
            distance = (
                pose.coords[0, bt.atom_to_idx[hydrogen]]
                - pose.coords[0, bt.atom_to_idx["N"]]
            ).norm()
            assert 0.9 < float(distance) < 1.1
    assert_all_source_connections(pose, array)
    if missing:
        for bi, residue in enumerate(struc.residue_iter(array)):
            bt = pose.packed_block_types.active_block_types[
                int(pose.block_type_ind[0, bi])
            ]
            offset = int(pose.block_coord_offset[0, bi])
            observed = residue[np.isfinite(residue.coord).all(axis=-1)]
            indices = [offset + bt.atom_to_idx[name] for name in observed.atom_name]
            np.testing.assert_allclose(
                pose.coords[0, indices].cpu(), observed.coord, atol=1e-5
            )
    elif fixture == "retinyl_lysine_4xxj":
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        assert bt.base_name == "LYR" and bt.properties.polymer.is_polymer
        assert any(
            {a, b} == {"NZ", "C1"} and order == "SINGLE" for a, b, order, _ in bt.bonds
        )
    else:
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        heavy = array[array.element != "H"]
        assert set(heavy.atom_name) <= set(bt.atom_to_idx)
        heavy = heavy[np.isfinite(heavy.coord).all(axis=1)]
        torch.testing.assert_close(
            pose.coords[0, [bt.atom_to_idx[name] for name in heavy.atom_name]],
            pose.coords.new_tensor(heavy.coord),
        )
        assert {atom.name for atom in bt.atoms} == {
            name for a, b, *_ in bt.bonds for name in (a, b)
        }
    score_and_minimize(pose, context)
    score = beta2016_score_function(
        device=torch_device, param_db=context.parameter_database
    )
    relaxed = fast_relax(
        pose,
        score,
        minimizer=lambda current, sfxn, **kw: run_cart_min(
            current, sfxn, optimizer_kwargs={"max_iter": 100}
        ),
        num_repeats=1,
        schedule=[1.0],
    )
    assert torch.equal(
        relaxed.inter_residue_connections, pose.inter_residue_connections
    )
    coords = relaxed.coords.detach().requires_grad_(True)
    energy = score.render_whole_pose_scoring_module(relaxed)(coords).sum()
    assert (
        torch.isfinite(energy)
        and torch.isfinite(torch.autograd.grad(energy, coords)[0]).all()
    )
    if missing:
        for bi, ti in enumerate(relaxed.block_type_ind[0].tolist()):
            bt = relaxed.packed_block_types.active_block_types[ti]
            offset = int(relaxed.block_coord_offset[0, bi])
            for a, b, *_ in bt.bonds:
                if (
                    missing in (a, b)
                    and not a.startswith("H")
                    and not b.startswith("H")
                ):
                    length = torch.linalg.vector_norm(
                        coords[0, offset + bt.atom_to_idx[a]]
                        - coords[0, offset + bt.atom_to_idx[b]]
                    )
                    assert 1.2 < float(length.detach()) < 1.8


def test_full_9ewf_conjugate_survives_export_and_minimization(torch_device, tmp_path):
    """Exercise the complete 9EWF adduct containing the orphan-H ligand."""
    from tmol.io import build_context_from_atom_array
    from tmol.ligand import prepare_ligands

    array = atom_array_from_file(DATA / "full_conjugate_9ewf.cif.zst")
    array = array[array.res_name != "HOH"]
    source_coords = array.coord.copy()
    source_bonds = array.bonds.as_array().copy()
    neighbors, _ = array.bonds.get_all_bonds()
    orphan = (array.atom_name == "H10A") & (neighbors[:, 0] < 0)
    assert orphan.sum() == 2

    output = tmp_path / "full_9ewf.tmol"
    database, _ = prepare_ligands(array, seed=20260914, params_output=output)
    np.testing.assert_array_equal(array.coord, source_coords)
    np.testing.assert_array_equal(array.bonds.as_array(), source_bonds)
    neighbors, _ = array.bonds.get_all_bonds()
    assert ((array.atom_name == "H10A") & (neighbors[:, 0] < 0)).sum() == 2

    context = build_context_from_atom_array(
        array, device=torch_device, param_db=database
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    assert int((pose.block_type_ind >= 0).sum()) == 1040
    assert_all_source_connections(pose, array)

    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    types = pose.packed_block_types.active_block_types
    for block, (start, stop) in enumerate(zip(starts[:-1], starts[1:])):
        source = array[start:stop]
        observed = (source.element != "H") & np.isfinite(source.coord).all(axis=-1)
        bt = types[int(pose.block_type_ind[0, block])]
        offset = int(pose.block_coord_offset[0, block])
        indices = [offset + bt.atom_to_idx[name] for name in source.atom_name[observed]]
        torch.testing.assert_close(
            pose.coords[0, indices],
            pose.coords.new_tensor(source.coord[observed]),
            atol=1e-5,
            rtol=0,
        )
        if source.res_name[0] == "A1H7V":
            assert "H10A" not in bt.atom_to_idx
            assert {atom.name for atom in bt.atoms} == {
                name for a, b, *_ in bt.bonds for name in (a, b)
            }

    loaded = build_context_from_atom_array(
        array,
        device=torch_device,
        prepare_ligands=True,
        ligand_params_files=[str(output)],
    )
    restored = pose_stack_from_atom_array(
        array, device=torch_device, context=loaded, optimize_hydrogens=False
    )
    torch.testing.assert_close(restored.coords, pose.coords)
    torch.testing.assert_close(restored.block_type_ind, pose.block_type_ind)
    torch.testing.assert_close(
        restored.inter_residue_connections, pose.inter_residue_connections
    )
    _, minimized = score_and_minimize(pose, context, max_iter=3)
    assert torch.equal(
        minimized.inter_residue_connections, pose.inter_residue_connections
    )


@pytest.mark.parametrize(
    "fixture,components",
    [
        ("sulfur_attachments_3t14", {"H2S", "S2H"}),
        # VDF is 8CH1's altloc B ligand; the reader keeps altloc A (LAO)
        ("vdf_attachment_8ch1_b", {"VDF"}),
    ],
)
def test_small_attachment_frames_and_minimization(fixture, components, torch_device):
    from tmol.io import build_context_from_atom_array
    from tmol.ligand._fragmentation import _full_ideal_coords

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
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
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
    assert torch.equal(
        minimized.inter_residue_connections, pose.inter_residue_connections
    )


@pytest.mark.parametrize(
    "code,acyl,carbon,oxygen,departed,links",
    [
        ("2rm9", "GLU", "CD", "OE1", "OE2", 1),
        ("6n0a", "ASN", "CG", "OD1", "ND2", 4),
    ],
)
def test_sidechain_substitutions_retain_chemistry(
    code, acyl, carbon, oxygen, departed, links, torch_device, tmp_path
):
    from tmol.io import build_context_from_atom_array
    from tmol.ligand import prepare_ligands
    from tmol.ligand._conjugation_patches import _hydrogens_on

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
    database, _ = prepare_ligands(array, seed=20260914, params_output=output)
    context = build_context_from_atom_array(
        array, device=torch_device, param_db=database
    )
    pose = pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    assert_all_source_connections(pose, array)
    types = pose.packed_block_types.active_block_types
    attached = [types[i] for i in pose.block_type_ind[0].tolist() if i >= 0]
    acyl_types = [
        bt
        for bt in attached
        if bt.base_name == acyl and any(c.atom == carbon for c in bt.connections)
    ]
    partner, site, hydrogens, generic = ("LYS", "NZ", 1, "Nad")
    partners = [
        bt
        for bt in attached
        if bt.base_name == partner and any(c.atom == site for c in bt.connections)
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
        assert len(_hydrogens_on(bt, site, database.chemical)) == hydrogens
        assert (
            next(a.genbonded_type or a.atom_type for a in bt.atoms if a.name == site)
            == generic
        )
        if not hydrogens:
            physical = next(a.atom_type for a in bt.atoms if a.name == site)
            traits = next(t for t in database.chemical.atom_types if t.name == physical)
            assert not traits.is_donor and not traits.is_acceptor
    for bt in (*acyl_types, *partners):
        assert sum(residue_charges(database, bt).values()) == pytest.approx(
            sum(residue_charges(database, base[bt.base_name]).values()), abs=1e-8
        )
        assert np.isfinite(bt.compute_ideal_coords()).all()
    loaded = build_context_from_atom_array(
        array,
        device=torch_device,
        prepare_ligands=True,
        ligand_params_files=[str(output)],
    )
    restored = pose_stack_from_atom_array(
        array, device=torch_device, context=loaded, optimize_hydrogens=False
    )
    assert_all_source_connections(restored, array)
    torch.testing.assert_close(restored.coords, pose.coords)
    _, minimized = score_and_minimize(pose, context)
    assert torch.equal(
        minimized.inter_residue_connections, pose.inter_residue_connections
    )


def test_ester_and_thioester_contexts_survive_reuse_and_export(torch_device, tmp_path):
    from tmol.io import build_context_from_atom_array
    from tmol.ligand import prepare_ligands
    from tmol import PackerPalette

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
    database, _ = prepare_ligands(array, seed=20260914, params_output=output)
    context = build_context_from_atom_array(
        array, device=torch_device, param_db=database
    )
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    reverse = array[
        np.concatenate([np.arange(a, b) for a, b in zip(starts[-2::-1], starts[:0:-1])])
    ]
    energies, original_blocks = [], []
    for source in (array, reverse):
        pose = pose_stack_from_atom_array(
            source,
            device=torch_device,
            context=context,
            optimize_hydrogens=False,
            find_additional_disulfides=False,
        )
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
        counts, choices, _ = PackerPalette().block_types_from_original(
            pose.packed_block_types, pose.block_type_ind.to(torch.int64)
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
                pose.coords[0, offset : offset + bt.n_atoms].clone()
                for bt, offset in zip(blocks, pose.block_coord_offset[0].tolist())
            ]
        else:
            assert [bt.name for bt in blocks] == [
                bt.name for bt in original_blocks[::-1]
            ]
            # Missing sidechains may be packed differently. Test reordered
            # scoring on the same conformation without relaxing its tolerance.
            assert torch.isfinite(pose.coords).all()
            pose = attr.evolve(
                pose, coords=torch.cat(original_coords[::-1]).unsqueeze(0)
            )
        energies.append(score_and_minimize(pose, context)[0])
    torch.testing.assert_close(energies[0], energies[1], atol=0.002, rtol=1e-5)
    restored_context = build_context_from_atom_array(
        array,
        device=torch_device,
        prepare_ligands=True,
        ligand_params_files=[str(output)],
    )
    restored = pose_stack_from_atom_array(
        reverse,
        device=torch_device,
        context=restored_context,
        optimize_hydrogens=False,
        find_additional_disulfides=False,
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
    restored = attr.evolve(restored, coords=pose.coords.clone())
    energy, _ = score_and_minimize(restored, restored_context)
    torch.testing.assert_close(energy, energies[-1], atol=0.002, rtol=1e-5)
    # Reuse both contexts for a separate input containing only one attachment.
    ends = array.bonds.as_array()[:, :2]
    pair = next(pair for pair in ends if set(array.res_name[pair]) == {"PLM", "CYS"})
    residues = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    subset = array[np.isin(residues, residues[pair])]
    reused = pose_stack_from_atom_array(
        subset, device=torch_device, context=context, optimize_hydrogens=False
    )
    assert_all_source_connections(reused, subset)
    plm = next(
        reused.packed_block_types.active_block_types[i]
        for i in reused.block_type_ind[0].tolist()
        if reused.packed_block_types.active_block_types[i].base_name == "PLM"
    )
    assert plm.conjugation_context == (("C1", "CYS", "SG"),)
    assert next(a.atom_type for a in plm.atoms if a.name == "O2") == "OG2"
    score_and_minimize(reused, context)
