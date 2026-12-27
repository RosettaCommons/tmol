"""Energy-ranked RMS-diverse selection shared by the aligner and the GA."""

import math

import torch

from tmol.dock._lbfgs_compiled import greedy_diverse_mask as _greedy_diverse_mask_op


def ligand_heavy_atom_rms(coords1: torch.Tensor, coords2: torch.Tensor) -> torch.Tensor:
    """Unsymmetrized heavy-atom coordinate RMS with broadcasting."""
    delta = coords1 - coords2
    mean_sq = torch.mean(torch.sum(delta * delta, dim=-1), dim=-1)
    is_zero = mean_sq == 0
    safe_sq = torch.where(is_zero, torch.ones_like(mean_sq), mean_sq)
    return torch.where(is_zero, torch.zeros_like(mean_sq), torch.sqrt(safe_sq))


def _greedy_diverse_mask(too_close: torch.Tensor) -> torch.Tensor:
    """Greedy independent set over a symmetric conflict matrix, in rank order.

    Accepting every undecided candidate that no better-ranked undecided
    candidate conflicts with, then rejecting that candidate's neighbors, picks
    the same set as a sequential walk down the ranking: the priority order is
    fixed, so a candidate's fate never depends on the order decisions are made.
    """
    if too_close.device.type in ("cpu", "cuda"):
        return _greedy_diverse_mask_op(too_close)

    n_candidates = too_close.shape[0]
    device = too_close.device
    rank = torch.arange(n_candidates, device=device)
    blocked_by = too_close & (rank[:, None] > rank[None, :])

    undecided = torch.ones(n_candidates, dtype=torch.bool, device=device)
    kept = torch.zeros(n_candidates, dtype=torch.bool, device=device)
    # Each round accepts at least the best undecided candidate, so the loop
    # cannot run more times than there are candidates.
    for _ in range(n_candidates):
        if not bool(undecided.any()):
            break
        accepted = undecided & ~(blocked_by & undecided[None, :]).any(dim=1)
        kept |= accepted
        undecided &= ~accepted
        undecided &= ~(too_close & accepted[None, :]).any(dim=1)
    return kept


def select_diverse_low_energy(
    energies: torch.Tensor,
    coords: torch.Tensor,
    *,
    npool: int,
    rmsdthreshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select energy-ranked RMS niches, then fill from rejected candidates."""
    n_candidates = energies.shape[0]
    if npool < 0:
        raise ValueError("npool must be non-negative")
    if npool > n_candidates:
        raise ValueError("npool cannot exceed the number of candidates")
    if npool == 0:
        return (
            torch.empty(0, dtype=torch.int64, device=energies.device),
            torch.zeros((), dtype=torch.int64, device=energies.device),
        )

    order = torch.argsort(energies, stable=True)
    if rmsdthreshold == 0 and torch.isfinite(coords).all():
        selected = order[:npool]
        return selected, torch.full(
            (), selected.numel(), dtype=torch.int64, device=energies.device
        )
    flat = coords[order].reshape(n_candidates, -1)
    distance = torch.cdist(flat, flat, compute_mode="donot_use_mm_for_euclid_dist")
    too_close = ~(distance / math.sqrt(coords.shape[1]) >= rmsdthreshold)
    too_close.fill_diagonal_(False)

    kept = _greedy_diverse_mask(too_close)
    kept_ranks = torch.argsort(~kept, stable=True)[:npool]
    n_kept = kept.sum(dtype=torch.int64).clamp(max=npool)
    return order[kept_ranks], n_kept
