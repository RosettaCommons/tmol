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

bspline_prefilter_3d_inplace = _ops.bspline_prefilter_3d_inplace
build_grid = _ops.build_grid
interpolate_with_derivatives = _ops.interpolate_with_derivatives
interpolate_with_derivatives_scaled = _ops.interpolate_with_derivatives_scaled
live_hbond = _ops.live_hbond
live_hbond_energy = _ops.live_hbond_energy
live_lk_ball = _ops.live_lk_ball
live_lk_ball_energy = _ops.live_lk_ball_energy
grid_score_atoms = _ops.grid_score_atoms
grid_score_atoms_scaled = _ops.grid_score_atoms_scaled
grid_score_atoms_energy = _ops.grid_score_atoms_energy
grid_score_atoms_energy_scaled = _ops.grid_score_atoms_energy_scaled
grid_score_waters = _ops.grid_score_waters
grid_score_waters_scaled = _ops.grid_score_waters_scaled
grid_score_waters_packed = _ops.grid_score_waters_packed
grid_score_waters_energy = _ops.grid_score_waters_energy
grid_score_waters_energy_scaled = _ops.grid_score_waters_energy_scaled
grid_score_waters_energy_packed = _ops.grid_score_waters_energy_packed
