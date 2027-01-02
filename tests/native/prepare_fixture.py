"""Prepare the standalone test inputs with NumPy and the CPU native library."""

import argparse
from pathlib import Path
import struct
import sys

import numpy as np

from tmol_core._native import CpuPlan, Host, _DTYPES
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler, pack_sparse
from tmol_core.pack._host_scoring import prepare_rotamer_score
from tmol_core.scoring._host import prepare_score


def verify_torch(source, cases):
    """Compare with the public frontend independently of operand preparation."""
    import torch

    import tmol

    pose = tmol.pose_stack_from_file(
        source, optimize_hydrogens=False, device=torch.device("cpu")
    )
    np.testing.assert_array_equal(pose.coords.numpy(), cases[0][0])
    score = tmol.beta2016_score_function(
        device=pose.device
    ).render_whole_pose_scoring_module(pose)
    for x, y, dy in cases:
        value, gradient = score.value_and_grad(torch.from_numpy(x))
        np.testing.assert_allclose(y, value.detach().numpy(), atol=0.005, rtol=1e-7)
        np.testing.assert_allclose(dy, gradient.detach().numpy(), atol=0.05, rtol=1e-7)


def export_packing(path, pose, rotamers, db, host):
    score = prepare_rotamer_score(pose, rotamers, db, host)
    values, indices = score(rotamers.coords)
    counts = rotamers.n_rots_for_block
    energies, selected = pack_sparse(host, counts, indices, values, seed=42)
    keep = np.zeros(rotamers.n_rotamers_total, bool)
    keep[selected] = True
    expected = values[keep[indices[1]] & keep[indices[2]]].sum(dtype=np.float64)
    np.testing.assert_allclose(energies, expected, atol=1e-3)
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sii", b"TMOLIG01", counts.size, values.size))
        counts.tofile(stream)
        indices[1:].tofile(stream)
        values.tofile(stream)
    print(f"{values.size} sparse entries, selected energy {energies.item()}")


def prepare(path, library, *, check_torch=False, packing=None):
    if sys.byteorder != "little":
        raise RuntimeError("native test fixtures require little-endian arrays")
    host = Host(library)
    db = ParameterDatabase.get_default()
    source = Path(__file__).parents[2] / "tmol/tests/data/pdb/1ubq.pdb"
    pose = prepare_pose(source, db, host)
    rotamers = PreparedDunbrackSampler(pose, db, host).build_rotamers(pose.coords)
    if not (
        (rotamers.n_rots_for_block > 0).all()
        and rotamers.n_rotamers_total > pose.block_type_ind.size
        and np.isfinite(rotamers.coords).all()
    ):
        raise ValueError("invalid native 1UBQ rotamers")
    if packing is not None:
        export_packing(packing, pose, rotamers, db, host)
    prepared = prepare_score(pose, db, host)
    inputs, terms, flags, reach, precise = prepared
    x = pose.coords
    moved = x.copy()
    moved[0, 0, 0] += 0.04
    with CpuPlan(host, prepared) as score:
        y, dy = score.value_and_grad(x)
        z, dz = score.value_and_grad(moved)
    if not all(np.isfinite(a).all() for a in (y, dy, z, dz)):
        raise ValueError("nonfinite reference energy or gradient")
    if np.array_equal(y, z) or np.array_equal(dy, dz):
        raise ValueError("fixture must exercise changing coordinates")
    if check_torch:
        verify_torch(source, [(x, y, dy), (moved, z, dz)])
    with path.open("wb") as file:
        # TMOLUBQ1 fixes the fixture schema, beta2016, pose atom order and
        # angstrom units. This is not a portable plan serialization format.
        file.write(
            struct.pack(
                "<8sIIQQdB", b"TMOLUBQ1", 1, len(inputs), terms, flags, reach, precise
            )
        )
        for array in (*inputs, y, dy, moved, z, dz):
            file.write(
                struct.pack(
                    "<BBQ", _DTYPES.index(array.dtype), array.ndim, array.nbytes
                )
            )
            file.write(struct.pack(f"<{array.ndim}q", *array.shape))
            array.tofile(file)
    print(
        f"{rotamers.n_rotamers_total} rotamers, {len(inputs)} inputs, "
        f"{path.stat().st_size} bytes, energies {y.item()}, {z.item()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--packing", type=Path, help="export live 1UBQ rotamer energies"
    )
    parser.add_argument(
        "--library", type=Path, help="CPU library from the same checkout"
    )
    parser.add_argument(
        "--check-torch",
        action="store_true",
        help="compare against Torch after preparation",
    )
    args = parser.parse_args()
    prepare(
        args.output, args.library, check_torch=args.check_torch, packing=args.packing
    )
