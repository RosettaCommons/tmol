from collections.abc import Callable, Sequence
import torch

from tmol.score.common._convert_float64 import _convert_float64


@torch.inference_mode(False)
def _scoring_weights(weights: torch.Tensor) -> torch.nn.Parameter:
    """Own a versioned copy so in-place updates cannot change sibling scorers."""
    return torch.nn.Parameter(weights.detach().clone(), requires_grad=False)


def _precompute_connected_rotamer_dispatch(
    common_parameters: Sequence[torch.Tensor | int],
    conns: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    first_rot = common_parameters[2]
    block_ind = common_parameters[4]
    pose_ind = common_parameters[5]
    btype_ind = common_parameters[6]
    n_rots_blk = common_parameters[9]
    lockstep = common_parameters[11]
    assert isinstance(first_rot, torch.Tensor)
    assert isinstance(block_ind, torch.Tensor)
    assert isinstance(pose_ind, torch.Tensor)
    assert isinstance(btype_ind, torch.Tensor)
    assert isinstance(n_rots_blk, torch.Tensor)
    assert isinstance(lockstep, torch.Tensor)
    dev = block_ind.device
    n_rots = int(block_ind.shape[0])
    max_c = int(conns.shape[2])
    stride = max_c + 1
    if n_rots == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty((3, 0), dtype=torch.int32, device=dev),
        )
    valid_rot = btype_ind >= 0
    counts = torch.zeros((n_rots, stride), dtype=torch.int64, device=dev)
    counts[:, max_c] = valid_rot.to(torch.int64)
    if max_c > 0:
        p_e = pose_ind[:, None].long().expand(n_rots, max_c)
        b_e = block_ind[:, None].long().expand(n_rots, max_c)
        c_slots = torch.arange(max_c, device=dev)[None, :].expand(n_rots, max_c)
        other_b = conns[p_e, b_e, c_slots, 0].long()
        ok = valid_rot[:, None] & (other_b >= 0) & (b_e < other_b)
        ob_safe = other_b.clamp_min(0)
        g1 = lockstep[p_e, b_e]
        g2 = lockstep[p_e, ob_safe]
        same_grp = (g1 >= 0) & (g1 == g2)
        ob_n = n_rots_blk[p_e, ob_safe].to(torch.int64)
        counts[:, :max_c] = torch.where(
            ok, torch.where(same_grp, torch.ones_like(ob_n), ob_n), 0
        )
    flat_c = counts.reshape(-1)
    total = int(flat_c.sum().item())
    if total == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty((3, 0), dtype=torch.int32, device=dev),
        )
    rc_idx = torch.arange(n_rots * stride, dtype=torch.int32, device=dev)
    rotconn = torch.repeat_interleave(rc_idx, flat_c)
    offsets = flat_c.cumsum(0) - flat_c
    r1 = (rotconn // stride).long()
    c1 = (rotconn % stride).long()
    p1 = pose_ind[r1].long()
    b1 = block_ind[r1].long()
    local_r2 = (
        torch.arange(total, dtype=torch.int64, device=dev) - offsets[rotconn.long()]
    )
    is_diag = c1 == max_c
    c1_safe = c1.clamp_max(max(max_c - 1, 0))
    b2 = (
        conns[p1, b1, c1_safe, 0].long().clamp_min(0)
        if max_c > 0
        else torch.zeros_like(b1)
    )
    g1_f = lockstep[p1, b1]
    g2_f = lockstep[p1, b2]
    same_f = (g1_f >= 0) & (g1_f == g2_f)
    local_r1 = r1 - first_rot[p1, b1].long()
    r2_inter = first_rot[p1, b2].long() + torch.where(same_f, local_r1, local_r2)
    r2 = torch.where(is_diag, r1, r2_inter)
    disp = torch.stack((p1.to(torch.int32), r1.to(torch.int32), r2.to(torch.int32)))
    return rotconn.contiguous(), disp.contiguous()


class _CoordinateIndependentScore(torch.autograd.Function):
    """Attach a no-op coordinate edge without launching a device kernel."""

    @staticmethod
    def forward(ctx, coords, score):
        return score

    @staticmethod
    def backward(ctx, grad_output):
        return None, grad_output


def _coordinate_independent_score(
    coords: torch.Tensor, score: torch.Tensor
) -> torch.Tensor:
    """Preserve backward compatibility for a coordinate-independent score.

    Args:
        coords: Coordinates accepted by the score term.
        score: A score with no mathematical dependence on ``coords``.

    Returns:
        ``score`` with a no-op autograd edge only when ``coords`` requires one.
    """
    if torch.is_grad_enabled() and coords.requires_grad:
        return _CoordinateIndependentScore.apply(coords, score)
    return score


class ZeroTermPoseScoringModule(torch.nn.Module):
    """A zero-cost placeholder for a score term absent from a pose topology.

    The scalar buffers expand to the requested output shape without allocating
    or launching a device kernel. Keeping the module in the score-function
    output preserves score-type ordering for callers requesting per-term
    energies.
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
        # Some callers benchmark or inspect a single energy term by calling
        # backward() even when that term has no coordinate dependence. Attach
        # a custom no-op edge so that convention remains valid without a
        # reduction kernel or a persistent leaf gradient.
        return _coordinate_independent_score(coords, zero.expand(self.shape))


class TermScoringModule(torch.nn.Module):
    def __init__(
        self,
        classname,
        term_parameters,
        term_score_poses,
    ):
        super(TermScoringModule, self).__init__()
        self.classname = classname
        self.term_parameters = []

        self.add_parameters(self.term_parameters, term_parameters)

        self.term_score_poses = term_score_poses

    def _build_static_tails(self, block_pair_scoring: bool) -> None:
        # Pre-build the non-coordinate argument list used by every forward.
        # Float64 scoring is mainly used by gradcheck, so defer those copies
        # until a float64 input actually arrives.
        tail = list(self.common_parameters) + list(self.term_parameters)
        self._static_tail_f32 = tuple(tail) + (block_pair_scoring,)
        self._static_tail_f64 = None

    def _static_tail_for_coords(self, coords: torch.Tensor) -> tuple[object, ...]:
        if coords.dtype != torch.float64:
            return self._static_tail_f32
        if self._static_tail_f64 is None:
            tail_f64 = list(self._static_tail_f32[:-1])
            _convert_float64(tail_f64)
            self._static_tail_f64 = tuple(tail_f64) + (self._static_tail_f32[-1],)
        return self._static_tail_f64

    def add_parameters(self, table, params):
        def _p(t):
            return torch.nn.Parameter(t, requires_grad=False)

        for param in params:
            table += [_p(param) if type(param) is torch.Tensor else param]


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

        self.common_parameters = []
        self.add_parameters(
            self.common_parameters,
            [
                pose_stack.rot_coord_offset,
                pose_stack.pose_ind_for_atom,
                pose_stack.first_rot_for_block,
                pose_stack.block_type_ind,  # block_type for first rot for block
                pose_stack.block_ind_for_rot,
                pose_stack.pose_ind_for_rot,
                pose_stack.block_type_ind_for_rot,
                pose_stack.n_rots_for_pose,
                pose_stack.rot_offset_for_pose,
                pose_stack.n_rots_for_block,
                pose_stack.rot_offset_for_block,
                pose_stack.max_n_rots_per_pose,
            ],
        )
        self.n_poses = pose_stack.first_rot_for_block.shape[0]
        self.max_n_blocks = pose_stack.first_rot_for_block.shape[1]
        self.block_neighbor_cutoff = block_neighbor_cutoff
        self._neighbor_block_type_n_atoms = pose_stack.packed_block_types.n_atoms
        self.register_buffer(
            "_empty_block_neighbors",
            torch.empty((0,), dtype=torch.int32, device=pose_stack.device),
        )
        self.register_buffer(
            "_empty_movable_blocks",
            torch.empty((0, 0), dtype=torch.int32, device=pose_stack.device),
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
    @classmethod
    def _from_tensors(
        cls,
        classname: str,
        common_parameters: Sequence[torch.Tensor | int],
        term_parameters: Sequence[torch.Tensor | int | float | bool | None],
        term_score_poses: Callable,
        block_type_n_atoms: torch.Tensor,
        block_neighbor_cutoff: float | None,
        score_only_in_no_grad: bool,
    ) -> "TermWholePoseScoringModule":
        module = cls.__new__(cls)
        TermScoringModule.__init__(module, classname, term_parameters, term_score_poses)
        module.common_parameters = []
        module.add_parameters(module.common_parameters, common_parameters)
        assert isinstance(common_parameters[3], torch.Tensor)
        module.n_poses, module.max_n_blocks = common_parameters[3].shape
        module.block_neighbor_cutoff = block_neighbor_cutoff
        module.score_only_in_no_grad = score_only_in_no_grad
        module._neighbor_block_type_n_atoms = block_type_n_atoms
        module.register_buffer(
            "_empty_block_neighbors",
            torch.empty((0,), dtype=torch.int32, device=block_type_n_atoms.device),
        )
        module.register_buffer(
            "_empty_movable_blocks",
            torch.empty((0, 0), dtype=torch.int32, device=block_type_n_atoms.device),
        )
        module._build_static_tails(False)
        return module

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


class TermRotamerScoringModule(TermScoringModule):
    @classmethod
    def _from_tensors(
        cls,
        classname: str,
        common_parameters: Sequence[torch.Tensor | int],
        term_parameters: Sequence[torch.Tensor | int | float | bool | None],
        term_score_poses: Callable,
        block_neighbor_cutoff: float | None,
        accepts_shared_dispatch: bool,
        rotamer_dispatch_key: str | None,
        packing_score_iterator: Callable | None,
    ) -> "TermRotamerScoringModule":
        module = cls.__new__(cls)
        TermScoringModule.__init__(module, classname, term_parameters, term_score_poses)
        module.common_parameters = []
        module.add_parameters(module.common_parameters, common_parameters)
        assert isinstance(common_parameters[7], torch.Tensor)
        assert isinstance(common_parameters[0], torch.Tensor)
        module.n_poses = common_parameters[7].shape[0]
        module.n_rots = common_parameters[0].shape[0]
        module.block_neighbor_cutoff = block_neighbor_cutoff
        module.accepts_shared_dispatch = accepts_shared_dispatch
        module.rotamer_dispatch_key = rotamer_dispatch_key
        module.packing_score_iterator = packing_score_iterator
        module.register_buffer(
            "_empty_dispatch_indices",
            torch.empty((0, 0), dtype=torch.int32, device=common_parameters[0].device),
        )
        module._build_static_tails(True)
        module._fast_nograd_tail_f32 = None
        if classname in ("CartBonded", "GenBonded") and isinstance(
            term_parameters[0], torch.Tensor
        ):
            rc, dp = _precompute_connected_rotamer_dispatch(
                module.common_parameters, term_parameters[0]
            )
            module._fast_nograd_tail_f32 = (
                *module._static_tail_f32[:-1],
                rc,
                dp,
                module._static_tail_f32[-1],
            )
        return module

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
        super(TermRotamerScoringModule, self).__init__(
            classname, term_parameters, term_score_poses
        )

        self.common_parameters = []

        def _i32(x):
            return x if isinstance(x, int) else x.to(torch.int32)

        self.add_parameters(
            self.common_parameters,
            [
                _i32(t)
                for t in [
                    rotamer_set.coord_offset_for_rot,  # rot coord offset
                    rotamer_set.pose_ind_for_atom,
                    # In a RotamerSet, each block's first rotamer is also its
                    # offset into the global rotamer table.
                    rotamer_set.rot_offset_for_block,  # first_rot_for_block
                    rotamer_set.first_rot_block_type,  # first rot block type
                    rotamer_set.block_ind_for_rot,
                    rotamer_set.pose_for_rot,
                    rotamer_set.block_type_ind_for_rot,
                    rotamer_set.n_rots_for_pose,
                    rotamer_set.rot_offset_for_pose,
                    rotamer_set.n_rots_for_block,
                    rotamer_set.rot_offset_for_block,
                    lockstep_group_for_block,
                    rotamer_set.max_n_rots_per_pose,
                ]
            ],
        )
        self.n_poses = rotamer_set.n_rots_for_pose.shape[0]
        self.n_rots = rotamer_set.coord_offset_for_rot.shape[0]
        self.block_neighbor_cutoff = block_neighbor_cutoff
        self.accepts_shared_dispatch = accepts_shared_dispatch
        self.rotamer_dispatch_key = rotamer_dispatch_key
        self.packing_score_iterator = packing_score_iterator
        self.register_buffer(
            "_empty_dispatch_indices",
            torch.empty((0, 0), dtype=torch.int32, device=rotamer_set.coords.device),
        )
        self._build_static_tails(True)

    def forward(self, coords, shared_dispatch_indices=None):
        """Return (scores, indices) without creating any sparse tensor.

        scores:  [n_subterms, nnz] float32
        indices: [3, nnz]          int32  (pose, rot_i, rot_j in global rot numbering)
        """
        flat = coords.flatten(start_dim=0, end_dim=-2)
        fast_tail = getattr(self, "_fast_nograd_tail_f32", None)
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
