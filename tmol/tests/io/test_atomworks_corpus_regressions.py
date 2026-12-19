"""Difficult, unmodified AtomWorks fixtures and their explicit input contracts."""

import numpy as np
import biotite.structure as struc
import torch

from tests.data import data_path
from tests.core.io.atomworks import assert_metal_bonds_are_coordination
from tests.scientific.execution import score_and_minimize
from tmol import (
    atom_array_from_file,
    pose_stack_from_atom_array,
)

DATA = data_path("atomworks_regressions")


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
