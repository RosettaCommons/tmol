from functools import wraps
from typing import NamedTuple

import torch

from tmol.score.common._convert_float64 import _convert_float64
from tmol_core.io.tensor_plan import pose_score_inputs, rotamer_score_inputs
from tmol_core.pack.streaming import block_pair_count, packing_windows


def _reusable_setup(fn):
    """Keep cached parameters and block annotations usable by later autograd calls."""

    @wraps(fn)
    def setup(*args, **kwargs):
        if not torch.is_inference_mode_enabled():
            return fn(*args, **kwargs)
        with torch.inference_mode(False), torch.no_grad():
            return fn(*args, **kwargs)

    return setup


@_reusable_setup
def _scoring_weights(weights: torch.Tensor) -> torch.nn.Parameter:
    """Own a versioned copy so in-place updates cannot change sibling scorers."""
    return torch.nn.Parameter(weights.detach().clone(), requires_grad=False)


class _PoseInputs(NamedTuple):
    common: tuple
    n_atoms: torch.Tensor
    inter_residue_connections: torch.Tensor | None
    inter_block_bondsep: object

    def _ensure_bondsep(self):
        return self.inter_block_bondsep


class _RotamerInputs(NamedTuple):
    common: tuple


def _precompute_connected_rotamer_dispatch(common, conns):
    """Emit connected upper-block pairs followed by each valid rotamer's diagonal."""
    first, block, pose, types = common[2], common[4].long(), common[5].long(), common[6]
    counts, groups = common[9], common[11]
    other = conns[pose, block, :, 0].long()
    # The last column is the diagonal, even on topologies with no connections.
    valid = (types >= 0)[:, None]
    neighbors = torch.cat((other.clamp_min(0), block[:, None]), dim=1)
    group = groups[pose, block, None]
    same = (group >= 0) & (group == groups[pose[:, None], neighbors])
    widths = counts[pose[:, None], neighbors].long()
    widths = torch.where(same, 1, widths)
    widths[:, :-1] *= other > block[:, None]
    widths[:, -1] = 1
    widths = (widths * valid).flatten()
    owners = torch.repeat_interleave(widths)
    stride = neighbors.shape[1]
    left, slot = owners // stride, owners % stride
    starts = widths.cumsum(0) - widths
    offset = torch.arange(owners.numel(), device=owners.device) - starts[owners]
    p = pose[left]
    paired = left - first[p, block[left]]
    offset = torch.where(same.flatten()[owners], paired, offset)
    right = first[p, neighbors.flatten()[owners]] + offset
    right = torch.where(slot == stride - 1, left, right)
    return owners.int(), torch.stack((p, left, right)).int()


def _parameter_versions(tensors):
    """Track the floating inputs baked into a cast, plan or graph."""
    return {
        t: None if t.is_inference() else t._version
        for t in tensors
        if isinstance(t, torch.Tensor) and t.is_floating_point()
    }


def _parameters_changed(versions):
    return any(
        t.requires_grad or version is None or t._version != version
        for t, version in versions.items()
    )


class _CoordinateIndependentScore(torch.autograd.Function):
    """Preserve the score gradient and optionally return a zero coordinate derivative."""

    @staticmethod
    def forward(ctx, coords, score, materialize):
        ctx.shape = coords.shape if materialize else None
        return score

    @staticmethod
    def backward(ctx, grad_output):
        grad = None if ctx.shape is None else grad_output.new_zeros(ctx.shape)
        return grad, grad_output, None


def _coordinate_independent_score(
    coords: torch.Tensor, score: torch.Tensor, *, materialize=False
) -> torch.Tensor:
    """Absent terms need a zero derivative even when scored on their own."""
    if torch.is_grad_enabled() and coords.requires_grad:
        return _CoordinateIndependentScore.apply(coords, score, materialize)
    return score


class ZeroTermPoseScoringModule(torch.nn.Module):
    """Keep absent terms in channel order without running the native scorer.

    Inference expands a scalar buffer without allocating the output matrix.
    """

    def __init__(self, classname, n_score_types, n_poses, device, max_n_blocks=None):
        super().__init__()
        self.classname = classname
        shape = [n_score_types, n_poses]
        if max_n_blocks is not None:
            shape.extend([max_n_blocks, max_n_blocks])
        self.shape = tuple(shape)
        self.register_buffer(
            "_zero_f32", torch.zeros((), dtype=torch.float32, device=device)
        )
        # MPS has no float64, so the float64 zero lives on the host there. A
        # float64 pose cannot reach this backend anyway -- the dispatch macros
        # reject that dtype before any kernel runs -- so the buffer exists only
        # to keep the dtype switch in forward() total.
        f64_device = torch.device("cpu") if device.type == "mps" else device
        self.register_buffer(
            "_zero_f64", torch.zeros((), dtype=torch.float64, device=f64_device)
        )

    def forward(self, coords):
        zero = self._zero_f64 if coords.dtype == torch.float64 else self._zero_f32
        return _coordinate_independent_score(
            coords, zero.expand(self.shape), materialize=True
        )


class TermScoringModule(torch.nn.Module):
    def __init__(
        self,
        classname,
        term_parameters,
        term_score_poses,
    ):
        super().__init__()
        self.classname = classname
        # Gradient settings on a rendered term must stay local to that scorer.
        self.term_parameters = [
            torch.nn.Parameter(t, requires_grad=False) if type(t) is torch.Tensor else t
            for t in term_parameters
        ]
        self.term_score_poses = term_score_poses

    def _build_static_tails(self, block_pair_scoring: bool) -> None:
        # Pre-build the non-coordinate argument list used by every forward.
        # Float64 scoring is mainly used by gradcheck, so defer those copies
        # until a float64 input actually arrives.
        self._static_tail_f32 = (
            *self.common_parameters,
            *self.term_parameters,
            block_pair_scoring,
        )
        self._static_tail_f64 = None
        self._parameter_versions = _parameter_versions(self.term_parameters)

    def _static_tail_for_coords(self, coords: torch.Tensor) -> tuple[object, ...]:
        if coords.dtype != torch.float64:
            return self._static_tail_f32
        # A detached cast would lose the gradient, and a cached one would
        # keep the pre-update parameter value across training steps.
        if _parameters_changed(self._parameter_versions):
            return self._double_tail()
        if self._static_tail_f64 is None:
            self._static_tail_f64 = self._double_tail()
        return self._static_tail_f64

    @_reusable_setup
    def _double_tail(self):
        args = list(self._static_tail_f32)
        _convert_float64(args)
        return tuple(args)


class TermPoseScoringModule(TermScoringModule):
    def __init__(
        self,
        classname,
        pose_stack,
        term_parameters,
        term_score_poses,
        block_neighbor_cutoff=None,
        block_pair_scoring=False,
    ):
        super().__init__(classname, term_parameters, term_score_poses)

        # Keep the shared integer topology without wrapping it in Parameters.
        if isinstance(pose_stack, _PoseInputs):
            self.common_parameters, n_atoms = pose_stack.common, pose_stack.n_atoms
        else:
            self.common_parameters = pose_score_inputs(pose_stack)
            n_atoms = pose_stack.packed_block_types.n_atoms
        self.n_poses, self.max_n_blocks = self.common_parameters[2].shape
        self.block_neighbor_cutoff = block_neighbor_cutoff
        self._neighbor_block_type_n_atoms = n_atoms
        self.register_buffer(
            "_empty_block_neighbors",
            torch.empty((0,), dtype=torch.int32, device=n_atoms.device),
        )
        self.register_buffer(
            "_empty_movable_blocks",
            torch.empty((0, 0), dtype=torch.int32, device=n_atoms.device),
        )
        self._build_static_tails(block_pair_scoring)

    def build_compact_block_neighbors(self, coords, reach, movable_blocks=None):
        """Build a common compact list of conservative block-neighbor pairs.

        ``movable_blocks`` is an int [n_poses, max_n_blocks] mask; pairs of two
        frozen blocks are omitted. ``None`` keeps every pair.
        """
        from tmol.score.ljlk.potentials._compiled import _build_compact_block_neighbors

        flat = coords.detach().flatten(start_dim=0, end_dim=-2)
        if movable_blocks is None:
            movable_blocks = self._empty_movable_blocks
        return _build_compact_block_neighbors(
            flat,
            self.common_parameters[0],
            self.common_parameters[3],
            self.common_parameters[4],
            self.common_parameters[5],
            self.common_parameters[6],
            self._neighbor_block_type_n_atoms,
            movable_blocks,
            reach,
        )[0]

    def _score_flat(self, coords, flat, shared_block_neighbors=None):
        tail = self._static_tail_for_coords(coords)
        if self.block_neighbor_cutoff is not None:
            neighbors = (
                self._empty_block_neighbors
                if shared_block_neighbors is None
                else shared_block_neighbors
            )
            scores, _ = self.term_score_poses(flat, *tail, neighbors)
            return scores
        scores, _ = self.term_score_poses(flat, *tail)
        return scores


class TermWholePoseScoringModule(TermPoseScoringModule):
    def __init__(
        self,
        classname,
        pose_stack,
        term_parameters,
        term_score_poses,
        block_neighbor_cutoff=None,
        score_only_in_no_grad=False,
    ):
        super().__init__(
            classname,
            pose_stack,
            term_parameters,
            term_score_poses,
            block_neighbor_cutoff=block_neighbor_cutoff,
            block_pair_scoring=False,
        )
        self._inter_residue_connections = pose_stack.inter_residue_connections
        self._inter_block_bondsep = (
            pose_stack._ensure_bondsep() if block_neighbor_cutoff is not None else None
        )
        self.score_only_in_no_grad = score_only_in_no_grad

    def forward(self, coords, shared_block_neighbors=None, *, flat_coords=None):
        flat = (
            coords.flatten(start_dim=0, end_dim=-2)
            if flat_coords is None
            else flat_coords
        )
        if (
            self.score_only_in_no_grad
            and not torch.is_grad_enabled()
            and flat.requires_grad
        ):
            flat = flat.detach()
        return self._score_flat(coords, flat, shared_block_neighbors)


class TermBlockPairScoringModule(TermPoseScoringModule):
    def __init__(
        self,
        classname,
        pose_stack,
        term_parameters,
        term_score_poses,
        block_neighbor_cutoff=None,
    ):
        super().__init__(
            classname,
            pose_stack,
            term_parameters,
            term_score_poses,
            block_neighbor_cutoff=block_neighbor_cutoff,
            block_pair_scoring=True,
        )

    def forward(self, coords, shared_block_neighbors=None):
        return self._score_flat(
            coords, coords.flatten(start_dim=0, end_dim=-2), shared_block_neighbors
        )


def _iter_rotamer_dispatches(common, n_atoms, reach, window):
    """Compute spheres once and stream pair indices in native candidate order."""
    from tmol._load_ext import _load_bridge

    bridge = _load_bridge()
    coords, offsets = common[:2]
    first_bt, rot_bt = common[4], common[7]
    counts, starts, groups = common[10:13]
    rot_spheres, block_spheres = bridge.rotamer_spheres(
        coords, [offsets, first_bt, rot_bt, counts, starts, n_atoms]
    )
    args = [first_bt, counts, starts, rot_spheres, groups]
    for begin, size in packing_windows(block_pair_count(*first_bt.shape), window):
        yield bridge.rotamer_dispatch_page(
            block_spheres, args, reach, begin, begin + size
        )


def _shared_rotamer_tensors(coords, args, *, param_end):
    """Pack the tensor arguments for terms that can reuse a pair list.

    The first 12 tensors describe the rotamer set. Skip the scalar
    max_n_rots_per_pose and any options after the term parameters.
    [0, 0] requests a search. [3, 0] is a valid list containing no pairs.
    """
    shared = args[-1]
    if shared.ndim != 2 or (shared.size(0) != 3 and shared.shape != (0, 0)):
        raise RuntimeError(
            "shared rotamer dispatch indices must have shape [3, nnz] or [0, 0]"
        )
    if shared.dtype != torch.int32:
        raise RuntimeError("shared rotamer dispatch indices must have dtype int32")
    if shared.device != coords.device:
        raise RuntimeError(
            "shared rotamer dispatch indices must be on the coordinate device"
        )
    return [*args[:12], *args[13:param_end], shared]


class TermRotamerScoringModule(TermScoringModule):
    def __init__(
        self,
        classname,
        rotamer_set,
        term_parameters,
        term_score_poses,
        lockstep_group_for_block,
        block_neighbor_cutoff=None,
        accepts_shared_dispatch=False,
        rotamer_dispatch_key=None,
        packing_score_iterator=None,
    ):
        super().__init__(classname, term_parameters, term_score_poses)

        prepared = isinstance(rotamer_set, _RotamerInputs)
        common = (
            rotamer_set.common
            if prepared
            else tuple(
                t if isinstance(t, int) or t.dtype == torch.int32 else t.to(torch.int32)
                for t in rotamer_score_inputs(rotamer_set, lockstep_group_for_block)
            )
        )
        self.common_parameters = common
        self.n_poses = common[7].shape[0]
        self.n_rots = common[0].shape[0]
        self.block_neighbor_cutoff = block_neighbor_cutoff
        self.accepts_shared_dispatch = accepts_shared_dispatch
        self.rotamer_dispatch_key = rotamer_dispatch_key
        self.packing_score_iterator = packing_score_iterator
        self.register_buffer(
            "_empty_dispatch_indices",
            torch.empty((0, 0), dtype=torch.int32, device=common[0].device),
        )
        self._build_static_tails(True)
        self._fast_nograd_tail_f32 = None
        if prepared and classname in ("CartBonded", "GenBonded"):
            dispatch = _precompute_connected_rotamer_dispatch(
                common, term_parameters[0]
            )
            self._fast_nograd_tail_f32 = (*self._static_tail_f32[:-1], *dispatch, True)

    def forward(self, coords, shared_dispatch_indices=None):
        """Return (scores, indices) without creating any sparse tensor.

        scores:  [n_subterms, nnz] float32
        indices: [3, nnz]          int32  (pose, rot_i, rot_j in global rot numbering)
        """
        flat = coords.flatten(start_dim=0, end_dim=-2)
        fast_tail = self._fast_nograd_tail_f32
        if (
            fast_tail is not None
            and not torch.is_grad_enabled()
            and coords.dtype == torch.float32
        ):
            tail = fast_tail
        else:
            tail = self._static_tail_for_coords(coords)
        if self.accepts_shared_dispatch:
            if shared_dispatch_indices is None:
                shared_dispatch_indices = self._empty_dispatch_indices
            scores, indices = self.term_score_poses(
                flat, *tail, shared_dispatch_indices
            )
        else:
            scores, indices = self.term_score_poses(flat, *tail)
        return scores, indices

    def iter_packing_entries(self, coords, *, topology_only):
        """Yield bounded raw score/index pages for packing."""
        if self.packing_score_iterator is None:
            raise NotImplementedError
        flat = coords.flatten(start_dim=0, end_dim=-2)
        tail = self._static_tail_for_coords(coords)
        yield from self.packing_score_iterator(flat, *tail, topology_only)

    def forward_split(self, coords):
        scores, indices = self.forward(coords)
        # Legacy path: kept for any callers outside RotamerScoringModule.
        # Prefer forward + caller-side weighting to avoid the torch.stack
        # memory cost (stacking creates a [n_subterms, n_poses, n_rots, n_rots]
        # 4D sparse tensor whose index storage is n_subterms x nnz x 4 int32).
        return torch.stack(
            [
                torch.sparse_coo_tensor(
                    indices,
                    scores[subterm, :],
                    size=(self.n_poses, self.n_rots, self.n_rots),
                    device=scores.device,
                )
                for subterm in range(scores.size(0))
            ]
        )
