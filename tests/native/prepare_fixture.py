"""Export one trusted, same-build test case for the standalone plan consumer."""

import argparse
from pathlib import Path
import struct
import sys

import torch

import tmol

DTYPES = (
    torch.float32,
    torch.float64,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
    torch.bool,
)


def prepare(path):
    if sys.byteorder != "little":
        raise RuntimeError("native test fixtures require little-endian arrays")
    device = torch.device("cpu")
    pose = tmol.pose_stack_from_file(
        Path(__file__).parents[2] / "tmol/tests/data/pdb/1ubq.pdb",
        optimize_hydrogens=False,
        device=device,
    )
    scorer = tmol.beta2016_score_function(
        device=device
    ).render_whole_pose_scoring_module(pose)
    # Reuse the adapter's real operand packing and never serialize a handle.
    plan = scorer._prepare_whole_pose_plan()._fork()
    plan._plan_op = lambda *args: args
    x = pose.coords
    inputs, terms, flags, reach, _, precise = plan._run(
        x, scorer.weights, scorer.offset, True
    )
    moved = x.clone()
    moved[0, 0, 0] += 0.04
    y, dy = scorer.value_and_grad(x)
    z, dz = scorer.value_and_grad(moved)
    if torch.equal(y, z) or torch.equal(dy, dz):
        raise ValueError("fixture must exercise changing coordinates")
    with path.open("wb") as file:
        # TMOLUBQ1 fixes the fixture schema, beta2016, pose atom order and
        # angstrom units. This is not a portable plan serialization format.
        file.write(
            struct.pack(
                "<8sIIQQdB", b"TMOLUBQ1", 1, len(inputs), terms, flags, reach, precise
            )
        )
        for tensor in (*inputs, y, dy, moved, z, dz):
            array = tensor.detach().contiguous().numpy()
            file.write(
                struct.pack(
                    "<BBQ", DTYPES.index(tensor.dtype), array.ndim, array.nbytes
                )
            )
            file.write(struct.pack(f"<{array.ndim}q", *array.shape))
            array.tofile(file)
    print(
        f"{len(inputs)} inputs, {path.stat().st_size} bytes, energies {y.item()}, {z.item()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
