from operator import attrgetter
from typing import TYPE_CHECKING

from tmol_core.scoring.channels import bind_score_term
from tmol_core.scoring.na_torsion_params import (
    NA_BLOCK_FIELDS,
    NA_NATIVE_PARAMETER_FIELDS,
    NA_SCALAR_ATTRIBUTE_FIELDS,
    NA_TABLE_FIELDS,
    pack_na_block_parameters,
)
from tmol_core.scoring.na_torsion_reference import na_torsion_scores
from tmol_core.scoring.na_torsion_topology import prepare_na_torsion_topology

if TYPE_CHECKING:
    from tmol.pack import RotamerSet

import numpy
import torch

from .._energy_term import EnergyTerm, _ScoreKernels
from .._annotation_cache import AnnotationKey, _get_or_store_annotation

from tmol._load_ext import _load_bridge
from tmol.score.common._scoring_module import _diagonal_rotamer_scores
from tmol.database import ParameterDatabase
from tmol.chemical import RefinedResidueType
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from ._params import NaTorsionParams, _block_type_params
from tmol.utility import resolve_device

_BLOCK_ATTRS = tuple(f"na_torsion_{name}" for name in NA_BLOCK_FIELDS)
_block_parameters = attrgetter(*_BLOCK_ATTRS)
_subterm_parameters = attrgetter(*NA_TABLE_FIELDS, *NA_SCALAR_ATTRIBUTE_FIELDS)
_native_parameters = attrgetter(
    *NA_NATIVE_PARAMETER_FIELDS, *NA_SCALAR_ATTRIBUTE_FIELDS
)


@bind_score_term
class NaTorsionEnergyTerm(EnergyTerm):
    """Score nucleic-acid backbone, sugar-pucker, and glycosidic torsions."""

    device: torch.device

    def __init__(
        self,
        param_db: ParameterDatabase,
        *,
        device: torch.device | None = None,
    ):
        device = resolve_device(device)
        super(NaTorsionEnergyTerm, self).__init__(param_db=param_db, device=device)
        self.params = NaTorsionParams.from_database(param_db.scoring.na_torsion, device)
        self.element_for_atom_type = {
            at.name: at.element for at in param_db.chemical.atom_types
        }
        self.device = device
        self._block_annotation_key = AnnotationKey.from_sources(param_db.chemical)
        self._packed_annotation_key = AnnotationKey.from_sources(
            param_db.chemical, settings=(self.device,)
        )
        self._pose_annotation_key = AnnotationKey.from_sources(
            param_db.chemical, settings=(self.device,)
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> dict[str, int | numpy.ndarray]:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_na_torsion_annotation",
            self._block_annotation_key,
            lambda: _block_type_params(block_type, self.element_for_atom_type),
            attr="na_torsion_params",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            packed = pack_na_block_parameters(
                [self.setup_block_type(bt) for bt in pbt.active_block_types]
            )
            vals = tuple(
                torch.as_tensor(v, device=self.device) for v in packed.values()
            )
            for name, v in zip(_BLOCK_ATTRS, vals):
                setattr(pbt, name, v)
            pbt.na_torsion_has_any = bool(
                (packed["base"] >= 0).any() or (packed["down"] >= 0).any()
            )
            return vals

        return _get_or_store_annotation(
            pbt,
            "_na_torsion_annotation",
            self._packed_annotation_key,
            build,
            fields=(*_BLOCK_ATTRS, "na_torsion_has_any"),
            block_fields=("na_torsion_params",),
        )

    def setup_poses(
        self, pose_stack: PoseStack
    ) -> tuple[tuple[torch.Tensor, ...], bool]:
        super().setup_poses(pose_stack)

        def build():
            pbt = pose_stack.packed_block_types
            bt = pose_stack.block_type_ind64
            has_na = bool(
                (pbt.na_torsion_base[bt.clamp_min(0)] >= 0)[bt >= 0].any()
            )
            if not has_na:
                shape = pose_stack.block_coord_offset.shape
                dev = pose_stack.device
                uaids_shape = pbt.na_torsion_uaids.shape
                ring_shape = pbt.na_torsion_ring.shape
                params = (
                    torch.full(shape, -1, dtype=torch.int64, device=dev),
                    torch.zeros(shape, dtype=torch.bool, device=dev),
                    torch.zeros(
                        (*shape, uaids_shape[1], uaids_shape[2]),
                        dtype=torch.int64,
                        device=dev,
                    ),
                    torch.zeros(
                        (*shape, uaids_shape[1]), dtype=torch.bool, device=dev
                    ),
                    torch.zeros(
                        (*shape, ring_shape[1]), dtype=torch.int64, device=dev
                    ),
                    torch.zeros(
                        (*shape, ring_shape[1]), dtype=torch.bool, device=dev
                    ),
                    torch.full(shape, -1, dtype=torch.int64, device=dev),
                )
                pose_stack.na_torsion_pose_params = params
                pose_stack.na_torsion_has_na = False
                return (params, False)
            params = _pose_indices(
                pose_stack.block_type_ind_for_rot,
                *_block_parameters(pbt),
                pbt.atom_downstream_of_conn,
                pose_stack.block_coord_offset,
                pose_stack.inter_residue_connections,
                pose_stack.max_n_pose_atoms,
            )
            pose_stack.na_torsion_pose_params = params
            pose_stack.na_torsion_has_na = bool(params[1].any())
            return (params, pose_stack.na_torsion_has_na)

        return _get_or_store_annotation(
            pose_stack,
            "_na_torsion_annotation",
            self._pose_annotation_key,
            build,
            fields=("na_torsion_pose_params", "na_torsion_has_na"),
        )

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(_eval_na_torsion_for_pose, _eval_na_torsion_for_rotamers)

    def _pose_has_na(self, pose_stack: PoseStack):
        if hasattr(pose_stack, "na_torsion_has_na"):
            return pose_stack.na_torsion_has_na
        pbt = pose_stack.packed_block_types
        bt = pose_stack.block_type_ind64
        return bool(
            (pbt.na_torsion_base.to(torch.int64)[bt.clamp_min(0)] >= 0)[bt >= 0].any()
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        return not self._pose_has_na(pose_stack)

    def block_pair_score_term_is_invariant_zero_off_diagonal(
        self, pose_stack: PoseStack
    ) -> bool:
        # The torsions may read atoms from a bonded neighbour, but their energy
        # is attributed to the nucleotide's diagonal block-pair entry.
        return True

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | bool]:
        has_na = self._pose_has_na(pose_stack)
        return [
            has_na,
            *pose_stack.na_torsion_pose_params,
            *_native_parameters(self.params),
        ]

    def subterm_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        """Inputs to the differentiable reference implementation."""
        pbt = pose_stack.packed_block_types
        return [
            *_block_parameters(pbt),
            pbt.atom_downstream_of_conn,
            pose_stack.block_coord_offset,
            pose_stack.inter_residue_connections,
            *_subterm_parameters(self.params),
        ]

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: "RotamerSet"
    ) -> list[torch.Tensor | bool]:
        """Resolve candidate torsion atom indices once when rendering."""
        pbt = pose_stack.packed_block_types
        base, is_na, torsions, _, torsion_ok, rings, ring_ok, prev = _rotamer_indices(
            rotamer_set.block_type_ind_for_rot,
            rotamer_set.pose_for_rot,
            rotamer_set.block_ind_for_rot,
            rotamer_set.coord_offset_for_rot,
            rotamer_set.rot_offset_for_block,
            rotamer_set.first_rot_block_type,
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            *_block_parameters(pbt),
        )
        return [
            self._pose_has_na(pose_stack),
            base,
            is_na,
            torsions,
            torsion_ok,
            rings,
            ring_ok,
            prev,
            *_native_parameters(self.params),
        ]


def _eval_na_torsion_for_pose(*args):
    coords = args[0]
    has_na, base, *params, output_bp = args[13:]
    if not has_na:
        shape = (*base.shape, base.shape[-1]) if output_bp else base.shape[:1]
        return coords.new_zeros((2, *shape)), None
    scores, aux = _na_scores(coords, base, *params, reduce=not output_bp)
    return (torch.diag_embed(scores) if output_bp else scores), aux


def _pose_indices(*args):
    # Static topology is prepared once on the host. Coordinate execution stays
    # on the requested device and uses these immutable index arrays.
    device = args[0].device
    arrays = [a.detach().cpu().numpy() for a in args[:-1]]
    return tuple(
        torch.as_tensor(value, device=device)
        for value in prepare_na_torsion_topology(*arrays, args[-1])
    )


def _rotamer_indices(*inputs):
    """Use host topology preparation for devices without a native launch."""
    device = inputs[0].device
    target = device if device.type in ("cpu", "cuda") else torch.device("cpu")
    result = _load_bridge().na_rotamer_topology(
        [value.to(device=target, dtype=torch.int64) for value in inputs]
    )
    return tuple(value.to(device=device) for value in result)


def _eval_na_torsion_for_rotamers(*args):
    rot_coords, pose_ind_for_rot, n_rots_for_pose = args[0], args[6], args[8]
    has_na, *params, output_bp = args[14:]
    n_rots, n_poses = pose_ind_for_rot.shape[0], n_rots_for_pose.shape[0]
    score = (
        _na_scores(rot_coords, *params, reduce=False)[0]
        if has_na
        else rot_coords.new_zeros((2, n_rots))
    )
    return _diagonal_rotamer_scores(score, pose_ind_for_rot, n_poses, output_bp)


def _na_scores(
    coords, base, is_na, torsions, torsion_ok, rings, ring_ok, prev, *params, reduce
):
    """Select the same differentiation path for poses, blocks and rotamers."""
    topology = (base, is_na, torsions, torsion_ok, rings, ring_ok, prev)
    # Native derivatives cover coordinates only. The last two inputs are scalars.
    if coords.device.type not in ("cpu", "cuda") or any(
        p.requires_grad for p in params[:-2]
    ):
        scores = na_torsion_scores(coords, *topology, *params)
        return (scores.sum(-1) if reduce else scores), None

    if reduce:
        return _load_bridge().na_torsion_pose(
            coords, [*topology, *params[:-2]], *params[-2:]
        )

    # Atom and previous-block indices are flat, so a row per entry skips
    # reduction while preserving derivatives through neighboring residues.
    rows = (t.reshape(base.numel(), 1, *t.shape[base.ndim :]) for t in topology)
    scores = _NativeNaEntryScore.apply(coords, *rows, *params)
    return scores.reshape(2, *base.shape), None


class _NativeNaEntryScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, *args):
        tables, ctx.constants = args[:-2], args[-2:]
        ctx.save_for_backward(coords, *tables)
        # The unused cotangent input avoids an allocation on the forward path.
        return _load_bridge().na_torsion_native(
            coords, tables, *ctx.constants, coords, False
        )[0]

    @staticmethod
    def backward(ctx, grad_output):
        coords, *tables = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Preserve higher coordinate derivatives through the portable path.
            score = na_torsion_scores(coords, *tables, *ctx.constants).squeeze(-1)
            gradient = torch.autograd.grad(
                score, coords, grad_output, create_graph=True
            )[0]
        else:
            gradient = _load_bridge().na_torsion_native(
                coords, tables, *ctx.constants, grad_output, True
            )[1]
        return (gradient,) + (None,) * (len(tables) + len(ctx.constants))
