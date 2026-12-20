from functools import cached_property

import attr
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.database.scoring import HBondDatabase
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.types._attrs import ValidateAttrs
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol_core.scoring.hbond import (
    HBondBlockTypeParams,
    HBondChemicalData,
    pack_hbond_blocks,
    prepare_hbond_block,
)

from .._annotation_cache import AnnotationKey, _get_or_store_annotation
from ._params import HBondParamResolver


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondPackedBlockTypesParams(ValidateAttrs):
    tile_n_donH: Tensor[torch.int32][:, :]
    tile_n_don_hvy: Tensor[torch.int32][:, :]
    tile_n_acc: Tensor[torch.int32][:, :]
    tile_donH_inds: Tensor[torch.int32][:, :, :]
    tile_donH_hvy_inds: Tensor[torch.int32][:, :, :]
    tile_don_hvy_inds: Tensor[torch.int32][:, :, :]
    tile_which_donH_of_donH_hvy: Tensor[torch.int32][:, :, :]
    tile_acc_inds: Tensor[torch.int32][:, :, :]
    tile_donorH_type: Tensor[torch.int32][:, :, :]
    tile_acceptor_type: Tensor[torch.int32][:, :, :]
    tile_acceptor_hybridization: Tensor[torch.int32][:, :, :]
    tile_acceptor_n_attached_H: Tensor[torch.int32][:, :, :]
    is_hydrogen: Tensor[torch.int32][:, :]


class HBondDependentTerm(BondDependentTerm):
    hbond_database: HBondDatabase
    device: torch.device
    tile_size = 32

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self._chemical_database = param_db.chemical
        self.hbond_database = param_db.scoring.hbond
        self._hbond_chemistry = HBondChemicalData.from_database(
            param_db.chemical, self.hbond_database
        )
        self._hbond_block_key = AnnotationKey.from_sources(
            param_db.chemical, param_db.scoring.hbond, settings=(self.tile_size,)
        )
        self._hbond_packed_key = AnnotationKey.from_sources(
            param_db.chemical,
            param_db.scoring.hbond,
            settings=(self.device, self.tile_size),
        )

    @cached_property
    def hbond_resolver(self) -> HBondParamResolver:
        """Expose the full parameter tables on demand; scoring uses compact tables."""
        return HBondParamResolver.from_database(
            self._chemical_database, self.hbond_database, self.device
        )

    def setup_block_type(self, block_type: RefinedResidueType) -> HBondBlockTypeParams:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_hbond_annotation",
            self._hbond_block_key,
            lambda: prepare_hbond_block(
                block_type, self._hbond_chemistry, self.tile_size
            ),
            attr="hbbt_params",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> HBondPackedBlockTypesParams:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            blocks = (
                HBondDependentTerm.setup_block_type(self, bt)
                for bt in pbt.active_block_types
            )
            arrays = pack_hbond_blocks(blocks, pbt.max_n_atoms, self.tile_size)
            return HBondPackedBlockTypesParams(
                **{k: torch.as_tensor(v, device=self.device) for k, v in arrays.items()}
            )

        return _get_or_store_annotation(
            pbt,
            "_hbond_annotation",
            self._hbond_packed_key,
            build,
            attr="hbpbt_params",
            block_fields=("hbbt_params",),
        )
