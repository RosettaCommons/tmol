import attr
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.database.scoring import HBondDatabase
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.score._chemical_database import AtomTypeParamResolver
from tmol.types._attrs import ValidateAttrs
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol_core.scoring.hbond import (  # noqa: F401
    HBondBlockTypeParams,
    HBondChemicalData,
    attached_H_for_don as _attached_H_for_don,
    pack_hbond_blocks,
    prepare_hbond_block,
)

from .._annotation_cache import AnnotationKey, _cached_annotation, _store_annotation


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
    atom_type_resolver: AtomTypeParamResolver
    hbond_database: HBondDatabase
    device: torch.device
    tile_size = 32

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.atom_type_resolver = AtomTypeParamResolver.from_database(
            param_db.chemical, torch.device("cpu")
        )
        self.hbond_database = param_db.scoring.hbond
        chem = self._hbond_chemistry = HBondChemicalData.from_database(
            param_db.chemical, self.hbond_database
        )
        self._hbond_atom_type_index = self.atom_type_resolver.index
        self._hbond_hybridization = chem.hybridization
        self._hbond_is_hydrogen = chem.is_hydrogen
        self._hbond_acceptor_types = chem.acceptor_types
        self._hbond_donor_types = chem.donor_types
        self._hbond_block_key = AnnotationKey.from_sources(
            param_db.chemical, param_db.scoring.hbond, settings=(self.tile_size,)
        )
        self._hbond_packed_key = AnnotationKey.from_sources(
            param_db.chemical,
            param_db.scoring.hbond,
            settings=(self.device, self.tile_size),
        )

    def setup_block_type(self, block_type: RefinedResidueType):
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_hbond_annotation", self._hbond_block_key
        )
        if cached is not None:
            return cached
        bonds = block_type.intrares_indexed_bonds
        params = prepare_hbond_block(
            block_type,
            self._hbond_chemistry,
            bonds.bonds.cpu().numpy()[0],
            bonds.bond_spans.cpu().numpy()[0],
            self.tile_size,
        )
        block_type.hbbt_params = params
        return _store_annotation(
            block_type,
            "_hbond_annotation",
            self._hbond_block_key,
            params,
            fields=("hbbt_params",),
        )

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes):
        super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types, "_hbond_annotation", self._hbond_packed_key
        )
        if cached is not None:
            return cached
        blocks = [
            HBondDependentTerm.setup_block_type(self, bt)
            for bt in packed_block_types.active_block_types
        ]
        arrays = pack_hbond_blocks(
            blocks, packed_block_types.max_n_atoms, self.tile_size
        )
        params = HBondPackedBlockTypesParams(
            **{
                k: torch.tensor(v, dtype=torch.int32, device=self.device)
                for k, v in arrays.items()
            }
        )
        packed_block_types.hbpbt_params = params
        return _store_annotation(
            packed_block_types,
            "_hbond_annotation",
            self._hbond_packed_key,
            params,
            fields=("hbpbt_params",),
            bindings=tuple(
                (bt, "hbbt_params") for bt in packed_block_types.active_block_types
            ),
        )
