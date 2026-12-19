import torch

from tmol._load_ext import _load_bridge

_load_bridge()
_ops = torch.ops.tmol_constraint
_get_torsion_angle = _ops.get_torsion_angle
_expand_constraint_candidates = _ops.expand_constraint_candidates
