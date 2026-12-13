import numpy
import pandas
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol.score._energy_term import EnergyTerm
from tmol.types._array import NDArray
from tmol.utility import resolve_device
from tmol_core.scoring.atom_ids import AtomNames, packed_atom_ids

from ._annotation_cache import AnnotationKey, _cached_annotation, _store_annotation
from ._chemical_database import AtomTypeParamResolver


class AtomTypeDependentTerm(EnergyTerm, AtomNames):
    atom_type_resolver: AtomTypeParamResolver
    atom_type_index: pandas.Index
    np_is_hydrogen: NDArray[bool]
    np_is_heavyatom: NDArray[bool]
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        resolver = AtomTypeParamResolver.from_database(
            param_db.chemical, device=torch.device("cpu")
        )
        super().__init__(param_db=param_db, device=device)
        self.atom_type_resolver = resolver
        self.atom_type_index = resolver.index
        self.np_is_hydrogen = resolver.params.is_hydrogen.cpu().numpy()
        self.np_is_heavyatom = numpy.logical_not(self.np_is_hydrogen)
        self.device = device
        self._atom_type_key = AnnotationKey.from_sources(param_db.chemical)
        self._packed_atom_type_key = AnnotationKey.from_sources(
            param_db.chemical, settings=(self.device,)
        )

    def setup_block_type(self, block_type: RefinedResidueType):
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_atom_type_annotation", self._atom_type_key
        )
        if cached is not None:
            return cached
        if not hasattr(block_type, "atom_unique_ids"):
            (
                block_type.atom_unique_ids,
                block_type.atom_wildcard_ids,
                block_type.atom_cross_ids,
            ) = self._create_uniq_and_wildcard_names_for_bt(block_type)
        atom_types = self.atom_type_resolver.block_type_indices(block_type)
        heavy_inds = numpy.nonzero(self.np_is_heavyatom[atom_types])[0]
        block_type.atom_types, block_type.heavy_atom_inds = atom_types, heavy_inds
        return _store_annotation(
            block_type,
            "_atom_type_annotation",
            self._atom_type_key,
            (atom_types, heavy_inds),
            fields=("atom_types", "heavy_atom_inds"),
        )

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes):
        super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types, "_atom_type_annotation", self._packed_atom_type_key
        )
        if cached is not None:
            return cached
        block_params = []
        for bt in packed_block_types.active_block_types:
            self.setup_block_type(bt)
            block_params.append(
                _cached_annotation(bt, "_atom_type_annotation", self._atom_type_key)
            )
        atom_types = numpy.full(
            (packed_block_types.n_types, packed_block_types.max_n_atoms),
            -1,
            dtype=numpy.int32,
        )
        host_ids = packed_atom_ids(
            packed_block_types.active_block_types, packed_block_types.max_n_atoms
        )
        for i, (indices, _) in enumerate(block_params):
            atom_types[i, : len(indices)] = indices
        heavy_list = [heavy for _, heavy in block_params]
        n_heavy = numpy.array([len(h) for h in heavy_list], dtype=numpy.int32)
        heavy_arr = numpy.full(
            (
                packed_block_types.n_types,
                int(numpy.max(n_heavy)) if n_heavy.size else 0,
            ),
            -1,
            dtype=numpy.int32,
        )
        for i, inds in enumerate(heavy_list):
            heavy_arr[i, : len(inds)] = inds

        def t(a):
            return torch.as_tensor(a, device=self.device)

        vals = {
            "atom_types": t(atom_types),
            "n_heavy_atoms": t(n_heavy),
            "heavy_atom_inds": t(heavy_arr),
            "atom_unique_ids": t(host_ids.atom_unique_ids),
            "atom_wildcard_ids": t(host_ids.atom_wildcard_ids),
            "atom_cross_ids": t(host_ids.atom_cross_ids),
            "atom_unique_id_index": host_ids.atom_unique_id_index,
            "atom_unique_id_data": host_ids,
        }
        for k, v in vals.items():
            setattr(packed_block_types, k, v)
        return _store_annotation(
            packed_block_types,
            "_atom_type_annotation",
            self._packed_atom_type_key,
            (vals["atom_types"], vals["n_heavy_atoms"], vals["heavy_atom_inds"]),
            fields=tuple(vals),
            bindings=tuple(
                (bt, f)
                for bt in packed_block_types.active_block_types
                for f in ("atom_types", "heavy_atom_inds")
            ),
        )
