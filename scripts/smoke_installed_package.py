#!/usr/bin/env python3
"""Load and score with an installed wheel, outside the source checkout."""

import argparse
import sys
from importlib.metadata import version
from pathlib import Path

import torch
import tmol
from tmol._cpp_lib import _ensure_loaded, _find_extension_library

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--distribution", default="tmol")
parser.add_argument("--version", required=True)
parser.add_argument("--pdb", type=Path, required=True)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--shared", action="store_true")
args = parser.parse_args()
assert version(args.distribution) == args.version, version(args.distribution)
assert tmol.__version__ == args.version, tmol.__version__
assert Path(tmol.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
_ensure_loaded()
assert _find_extension_library()
device = torch.device(args.device)
api = tmol.get_backend("torch")
pose = api.pose_stack_from_file(args.pdb, device=device)
scorer = api.beta2016_score_function(device=device).render_whole_pose_scoring_module(
    pose
)
coords = pose.coords.detach().clone().requires_grad_(True)
score = scorer(coords)
assert score.numel() == 1 and torch.isfinite(score).all(), score
score.sum().backward()
assert coords.grad is not None and torch.isfinite(coords.grad).all()
if args.shared:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_loaded_runtime import check_loaded

    cuda = (
        args.distribution.removeprefix("tmol-ops-")
        if args.distribution != "tmol"
        else None
    )
    check_loaded("cpu" if args.device == "cpu" else cuda, cuda_target=cuda)
print(
    f"{args.distribution} {tmol.__version__}, torch {torch.__version__}, {device}: {score.tolist()}"
)
