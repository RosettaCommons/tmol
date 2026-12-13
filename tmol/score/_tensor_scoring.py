"""Save fixed-topology scoring as tensors, with shared immutable parameters.

Artifacts contain only tensors and primitive containers and load with
``weights_only=True``. They are qualified runtime artifacts, not a portable
chemical file format. No PoseStack, parameter database, RDKit object, native
handle or coordinate-dependent intermediate is retained by a bound scorer.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from tmol.score._score_function import (
    RotamerScoringModule,
    WholePoseScoringModule,
    _global_score_hooks,
    _score_module_has_custom_call,
)
from tmol.score._tensor_score_terms import (
    _export_term_arguments,
    _packing_iterators,
    _score_kernels,
)
from tmol.score.common._scoring_module import (
    TermRotamerScoringModule,
    TermWholePoseScoringModule,
    ZeroTermPoseScoringModule,
)
from tmol.utility import resolve_device

_SCHEMA = "tmol.tensor-scoring.v1"
_Scalar = int | float | bool | None


def _tensor_key(tensor: torch.Tensor) -> str:
    header = f"{tensor.dtype}:{tuple(tensor.shape)}:".encode()
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    digest = hashlib.sha256(header)
    digest.update(data)
    return digest.hexdigest()


def _check_header(state: dict[str, Any], runtime_id: str, kind: str) -> None:
    if (
        state["schema"] != _SCHEMA
        or state["runtime_id"] != runtime_id
        or state["kind"] != kind
    ):
        raise ValueError("Tensor scoring schema, runtime or artifact kind differs")


def _metadata_key(state: dict[str, Any]) -> str:
    metadata = {
        k: v for k, v in state.items() if k not in ("tensors", "metadata_sha256")
    }
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def _packing_metadata(term: TermRotamerScoringModule) -> dict[str, Any]:
    iterators = _packing_iterators()
    iterator = term.packing_score_iterator
    if term.classname == "HBond":
        from tmol.score.hbond._hbond_energy_term import HBondEnergyTerm

        if (
            getattr(iterator, "__func__", None)
            is not HBondEnergyTerm.iter_packing_rotamer_scores
        ):
            raise ValueError("Unsupported H-bond packing iterator")
    elif iterator is not None and (
        term.classname not in iterators or iterator is not iterators[term.classname]
    ):
        raise ValueError("Unsupported packing iterator")
    return {
        "accepts_shared_dispatch": term.accepts_shared_dispatch,
        "dispatch_key": term.rotamer_dispatch_key,
        "packing_iterator": iterator is not None,
    }


class ScoringTensorParameters:
    """Deduplicated global score tables, prepared offline and loaded once.

    Args:
        runtime_id: The exact qualified TMol/native/physics runtime identity.
            Use the same identity during export and load; a version label alone
            is insufficient when using development builds.

    Table identities include dtype, shape and all bytes. Ligand names are never
    used as identities. Per-topology and compact residue-type tensors stay in
    the corresponding plan, keeping GPU memory independent of dataset size.
    """

    def __init__(self, runtime_id: str | None = None) -> None:
        if runtime_id is None:
            from tmol.score._energy_tensor_plan import _tensor_runtime_id

            runtime_id = _tensor_runtime_id()
        if not runtime_id:
            raise ValueError("An explicit qualified runtime identity is required")
        self.runtime_id = runtime_id
        self.device = torch.device("cpu")
        self._tables: dict[str, torch.Tensor] = {}
        self._tables_f64: dict[str, torch.Tensor] = {}
        self._sealed = False

    @property
    def nbytes(self) -> int:
        """Unique parameter tensor bytes (excluding runtime work buffers)."""
        return sum(
            t.numel() * t.element_size()
            for tables in (self._tables, self._tables_f64)
            for t in tables.values()
        )

    def _add(self, tensor: torch.Tensor) -> str:
        if self._sealed:
            raise ValueError("A loaded parameter bundle cannot be extended")
        key = _tensor_key(tensor)
        if key not in self._tables:
            self._tables[key] = tensor.detach().cpu().contiguous().clone()
        return key

    def _resolve(self, key: str, dtype: torch.dtype) -> torch.Tensor:
        table = self._tables[key]
        if dtype == torch.float64 and table.dtype == torch.float32:
            if key not in self._tables_f64:
                self._tables_f64[key] = table.double()
            return self._tables_f64[key]
        return table

    def to(self, device: torch.device | str) -> ScoringTensorParameters:
        """Return a copy of this parameter bundle on ``device``."""
        target = torch.empty(0, device=device).device
        if target.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        result = type(self)(self.runtime_id)
        result.device = target
        result._tables = {k: t.to(target) for k, t in self._tables.items()}
        result._tables_f64 = {k: t.to(target) for k, t in self._tables_f64.items()}
        result._sealed = self._sealed
        return result

    def save(self, path: str | Path) -> None:
        """Save once after exporting all desired plans into this bundle."""
        torch.save(
            {
                "schema": _SCHEMA,
                "kind": "parameters",
                "runtime_id": self.runtime_id,
                "tables": {k: t.detach().cpu() for k, t in self._tables.items()},
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        runtime_id: str | None = None,
        *,
        device: torch.device | None = None,
    ) -> ScoringTensorParameters:
        """Validate and load the shared tables once on the target rank/device."""
        if runtime_id is None:
            from tmol.score._energy_tensor_plan import _tensor_runtime_id

            runtime_id = _tensor_runtime_id()
        if not runtime_id:
            raise ValueError("An explicit qualified runtime identity is required")
        resolved = resolve_device(device)
        if resolved.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _check_header(state, runtime_id, "parameters")
        result = cls(runtime_id)
        result.device = torch.empty(0, device=resolved).device
        for key, tensor in state["tables"].items():
            if type(tensor) is not torch.Tensor or _tensor_key(tensor) != key:
                raise ValueError("Corrupt shared scoring tensor")
            result._tables[key] = tensor.to(result.device)
        result._sealed = True
        return result


class TensorScoringPlan:
    """A saved fixed-topology scorer containing tensors and explicit metadata.

    Export offline using ``from_scorer``. Load and ``bind`` before the training
    forward, then pass live coordinates directly to the returned callable.
    Scoring and backward do no file I/O, chemistry preparation or rendering.
    """

    def __init__(self, state: dict[str, Any]) -> None:
        self._state = state

    @classmethod
    def from_scorer(
        cls,
        scorer: WholePoseScoringModule | RotamerScoringModule,
        coordinate_shape: tuple[int, ...],
        parameters: ScoringTensorParameters,
        *,
        share_block_types: bool = False,
    ) -> TensorScoringPlan:
        """Capture supported standard terms, rejecting custom terms or hooks.

        This operation belongs offline, after preparing the exact chemistry,
        topology, atom layout and score weights. It never samples coordinates.
        """
        if (
            type(scorer) not in (WholePoseScoringModule, RotamerScoringModule)
            or _global_score_hooks()
        ):
            raise ValueError(
                "Only ordinary scorers without global hooks can be exported"
            )
        rotamers = type(scorer) is RotamerScoringModule
        if scorer.weights.device.type not in ("cpu", "cuda"):
            raise ValueError("Tensor scoring currently supports CPU and CUDA")
        if len(coordinate_shape) != (2 if rotamers else 3) or coordinate_shape[-1] != 3:
            raise ValueError("Coordinate shape differs from the scorer kind")
        local: dict[str, torch.Tensor] = {}
        # Several terms cast the same type table independently. Preserve exact
        # byte identity even when the rendered scorer has separate allocations.
        by_digest: dict[str, str] = {}
        aliases: dict[tuple, tuple[torch.Tensor, str]] = {}

        def encode(value: torch.Tensor | _Scalar, shared: bool = False) -> tuple:
            if isinstance(value, torch.Tensor):
                if value.requires_grad:
                    raise ValueError("Trainable score parameters cannot be exported")
                if shared:
                    return ("shared", parameters._add(value))
                identity = (
                    value.device,
                    value.dtype,
                    value.untyped_storage().data_ptr(),
                    value.storage_offset(),
                    tuple(value.shape),
                    tuple(value.stride()),
                )
                if identity not in aliases:
                    cpu = value.detach().cpu().contiguous()
                    digest = _tensor_key(cpu)
                    if digest not in by_digest:
                        key = str(len(local))
                        by_digest[digest] = key
                        local[key] = cpu.clone()
                    aliases[identity] = (value, by_digest[digest])
                return ("local", aliases[identity][1])
            if type(value) not in (int, float, bool, type(None)):
                raise ValueError(
                    f"Unsupported scoring argument: {type(value).__name__}"
                )
            return ("scalar", value)

        terms = []
        kernels = _score_kernels(rotamers=rotamers)
        for term in scorer.term_modules:
            if _score_module_has_custom_call(term) or term.classname not in kernels:
                raise ValueError(f"Unsupported custom scoring term: {term.classname}")
            if type(term) is ZeroTermPoseScoringModule:
                terms.append(
                    {"name": term.classname, "zero": True, "shape": term.shape}
                )
                continue
            if type(term) is not (
                TermRotamerScoringModule if rotamers else TermWholePoseScoringModule
            ):
                raise ValueError(f"Unsupported scoring module: {type(term).__name__}")
            arguments, shared = _export_term_arguments(
                term, rotamers=rotamers, share_block_types=share_block_types
            )
            terms.append(
                {
                    "name": term.classname,
                    "zero": False,
                    "n_score_types": term.n_score_types,
                    "common": tuple(encode(p) for p in term.common_parameters),
                    "arguments": tuple(
                        encode(p, i in shared) for i, p in enumerate(arguments)
                    ),
                    "cutoff": term.block_neighbor_cutoff,
                }
            )
            if rotamers:
                terms[-1].update(_packing_metadata(term))
            else:
                terms[-1].update(
                    {
                        "n_atoms": encode(
                            term._neighbor_block_type_n_atoms, share_block_types
                        ),
                        "score_only_in_no_grad": term.score_only_in_no_grad,
                    }
                )
        if scorer.weights.requires_grad:
            raise ValueError("Trainable score weights cannot be exported")
        weights = encode(scorer.weights.detach().flatten(), True)
        state = {
            "schema": _SCHEMA,
            "kind": "plan",
            "rotamers": rotamers,
            "runtime_id": parameters.runtime_id,
            "coordinate_shape": tuple(coordinate_shape),
            "terms": terms,
            "weights": weights,
            "tensors": local,
            "checksums": {k: digest for digest, k in by_digest.items()},
        }
        state["metadata_sha256"] = _metadata_key(state)
        return cls(state)

    @property
    def nbytes(self) -> int:
        """Unique local tensor bytes to stage for this topology."""
        return sum(
            t.numel() * t.element_size() for t in self._state["tensors"].values()
        )

    def to(self, device: torch.device | str) -> TensorScoringPlan:
        """Return a copy with local plan tensors staged on ``device``."""
        target = torch.empty(0, device=device).device
        state = dict(self._state)
        state["tensors"] = {k: t.to(target) for k, t in self._state["tensors"].items()}
        return type(self)(state)

    def save(self, path: str | Path) -> None:
        """Save the local record; global tables remain in the shared bundle."""
        torch.save(self._state, path)

    @classmethod
    def load(cls, path: str | Path, runtime_id: str) -> TensorScoringPlan:
        """Load a tensor-only record, validating it before native kernel use."""
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        _check_header(state, runtime_id, "plan")
        if _metadata_key(state) != state["metadata_sha256"]:
            raise ValueError("Corrupt scoring plan metadata")
        if state["tensors"].keys() != state["checksums"].keys():
            raise ValueError("Tensor scoring record is incomplete")
        for key, tensor in state["tensors"].items():
            if (
                type(tensor) is not torch.Tensor
                or _tensor_key(tensor) != state["checksums"][key]
            ):
                raise ValueError("Corrupt local scoring tensor")
        return cls(state)

    def bind(
        self,
        parameters: ScoringTensorParameters,
        *,
        dtype: torch.dtype | None = None,
    ) -> BoundTensorScorer | RotamerScoringModule:
        """Stage local tensors and bind existing kernels, without rendering.

        Shared tensors are reused by every bound plan on this device. Different
        bindings own their native execution state and derivative buffers. Keep
        a binding alive through backward; release it afterwards for a bounded
        stream of disjoint records.
        """
        if dtype is None:
            dtype = torch.get_default_dtype()
        state = self._state
        _check_header(state, parameters.runtime_id, "plan")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Tensor scoring requires float32 or float64 coordinates")
        device = parameters.device
        local = {k: t.to(device) for k, t in state["tensors"].items()}
        local_f64: dict[str, torch.Tensor] = {}

        def decode(value: tuple, convert: bool = False) -> torch.Tensor | _Scalar:
            kind, item = value
            if kind == "local":
                if (
                    convert
                    and dtype == torch.float64
                    and local[item].dtype == torch.float32
                ):
                    if item not in local_f64:
                        local_f64[item] = local[item].double()
                    return local_f64[item]
                return local[item]
            if kind == "shared":
                return parameters._resolve(item, dtype if convert else torch.float32)
            if kind == "scalar" and type(item) in (int, float, bool, type(None)):
                return item
            raise ValueError("Invalid scoring tensor reference")

        rotamers = state["rotamers"]
        kernels = _score_kernels(rotamers=rotamers)
        modules = []
        for term in state["terms"]:
            name = term["name"]
            if name not in kernels:
                raise ValueError(f"Unsupported score kernel: {name}")
            if term["zero"]:
                lanes, poses = term["shape"]
                module = ZeroTermPoseScoringModule(name, lanes, poses, device)
                module.n_score_types = lanes
            else:
                common = tuple(decode(p) for p in term["common"])
                if len(common) != (13 if rotamers else 12):
                    raise ValueError("Incompatible common scoring layout")
                arguments = tuple(decode(p, True) for p in term["arguments"])
                if rotamers:
                    module = TermRotamerScoringModule._from_tensors(
                        name,
                        common,
                        arguments,
                        kernels[name],
                        term["cutoff"],
                        term["accepts_shared_dispatch"],
                        term["dispatch_key"],
                        (
                            _packing_iterators()[name]
                            if term["packing_iterator"]
                            else None
                        ),
                    )
                else:
                    if common[3].shape[0] != state["coordinate_shape"][0]:
                        raise ValueError("Incompatible common scoring layout")
                    module = TermWholePoseScoringModule._from_tensors(
                        name,
                        common,
                        arguments,
                        kernels[name],
                        decode(term["n_atoms"]),
                        term["cutoff"],
                        term["score_only_in_no_grad"],
                    )
                    if dtype == torch.float64:
                        module._static_tail_for_coords(
                            torch.empty(0, dtype=torch.float64, device=device)
                        )
                module.n_score_types = term["n_score_types"]
            modules.append(module)
        weights = decode(state["weights"])
        if (
            not isinstance(weights, torch.Tensor)
            or weights.ndim != 1
            or weights.numel() != sum(m.n_score_types for m in modules)
        ):
            raise ValueError("Incompatible scoring weights")
        if rotamers:
            return RotamerScoringModule(weights, modules)
        return BoundTensorScorer(
            WholePoseScoringModule(weights, modules),
            tuple(state["coordinate_shape"]),
            device,
            dtype,
        )


class BoundTensorScorer:
    """Coordinate-only callable backed by a staged tensor plan.

    This has the ordinary whole-pose score semantics, including per-term and
    unweighted scoring. It does not run OptH or complete missing atoms: supply
    the same complete coordinates that the original rendered scorer accepts.
    """

    def __init__(
        self,
        scorer: WholePoseScoringModule,
        shape: tuple[int, int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self._scorer = scorer
        self._shape = shape
        self._device = device
        self._dtype = dtype

    def fork(self) -> BoundTensorScorer:
        """Bind another head sharing immutable tensors and independent execution state."""
        return BoundTensorScorer(
            WholePoseScoringModule(
                self._scorer.weights.flatten(), self._scorer.term_modules
            ),
            self._shape,
            self._device,
            self._dtype,
        )

    def __call__(
        self,
        coords: torch.Tensor,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Score current coordinates and preserve their autograd connection."""
        if tuple(coords.shape) != self._shape or coords.device != self._device:
            raise ValueError("Coordinates differ from the prepared shape or device")
        if coords.dtype != self._dtype:
            raise ValueError("Coordinates differ from the prepared scoring dtype")
        return self._scorer(coords, sum_terms=sum_terms, apply_weights=apply_weights)
