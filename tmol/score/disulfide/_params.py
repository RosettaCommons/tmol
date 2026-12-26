import attr
import torch

from tmol.types._torch import Tensor
from tmol.types._tensor import TensorGroup
from tmol.types._functional import _validate_args
from tmol_core.database.disulfide import DisulfideDatabase
from tmol_core.scoring.disulfide import DISULFIDE_FIELDS


@attr.s(
    slots=True,
    frozen=True,
    these={name: attr.ib(type=Tensor[torch.float32][...]) for name in DISULFIDE_FIELDS},
)
class DisulfideGlobalParams(TensorGroup):
    @classmethod
    @_validate_args
    def from_database(cls, disulfide_database: DisulfideDatabase, device: torch.device):
        params = disulfide_database.global_parameters
        values = torch.tensor(
            [getattr(params, name) for name in DISULFIDE_FIELDS],
            dtype=torch.float32,
            device=device,
        )
        return cls(*values.split(1))
