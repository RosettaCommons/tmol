from tmol._load_ext import _load_ops

_ops = _load_ops(
    __name__,
    __file__,
    [
        "compiled.ops.cpp",
        "gridscore.cpu.cpp",
        "gridscore.cuda.cu",
    ],
    "tmol_gridscore",
)

build_grid = _ops.build_grid
interpolate_with_derivatives = _ops.interpolate_with_derivatives
live_hbond = _ops.live_hbond
live_lk_ball = _ops.live_lk_ball
grid_score_atoms = _ops.grid_score_atoms
grid_score_waters = _ops.grid_score_waters
