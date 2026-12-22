"""Check Torch reconstruction of partial sugar rings before hydrogen placement."""

import torch

from tests.data import data_path
from tmol import atom_array_from_file, pose_stack_from_atom_array
from tmol.io import build_context_from_atom_array
from tmol.io.details import _missing_atoms as leaf


def test_partial_sugar_ring_gradients_and_rigid_motion(torch_device, monkeypatch):
    array = atom_array_from_file(
        data_path("atomworks_regressions", "partial_sugar_rings_2msb.cif.zst")
    )
    array = array[(array.element != "CA") & (array.res_name != "HOH")]
    context = build_context_from_atom_array(
        array, device=torch_device, prepare_ligands=True, ligand_seed=20260909
    )
    original = leaf._build_missing_by_context
    calls = []

    def record(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(leaf, "_build_missing_by_context", record)
    pose_stack_from_atom_array(
        array, device=torch_device, context=context, optimize_hydrogens=False
    )
    # the heavy atoms, grown before any hydrogen
    assert len(calls) == 1
    (pbt, coords, missing, targets, offsets, types, connections), kwargs, result = (
        calls[0]
    )
    assert kwargs.get("heavy_only", True)
    completed, built = result
    assert int(targets.sum()) == 23
    torch.testing.assert_close(built, targets, rtol=0, atol=0)
    finite = ~missing
    torch.testing.assert_close(completed[finite], coords[finite], rtol=0, atol=0)

    # Perturb the observed anchors of each reconstructed ring.
    anchors = set()
    for pi, bi in torch.nonzero(_blocks_with(targets, offsets, types, pbt)).tolist():
        bt = pbt.active_block_types[int(types[pi, bi])]
        offset = int(offsets[pi, bi])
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
        return rebuilt[built]

    assert torch.autograd.gradcheck(finish, (values,), fast_mode=True)

    # Moving the whole input rigidly moves the rebuilt atoms with it.
    rotation = base.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = base.new_tensor([12, -4, 7])
    moved, _ = original(
        pbt, base @ rotation.T + shift, missing, targets, offsets, types, connections
    )
    torch.testing.assert_close(
        moved[built], finish(values).detach() @ rotation.T + shift
    )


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
