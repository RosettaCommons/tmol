"""Table-driven rotamer packing for the docking GA.

Each ``block_pair_energies`` call fills all movable pairs for an assignment.
Receptor scores contribute only to one-body terms; moves use table lookups.
Every residue keeps its current conformation as rotamer index ``n_rotamers[g]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tmol.dock.rotamers import RotamerGeneLibrary


@dataclass(frozen=True)
class RotamerPairTable:
    """Share absolute pair energies across candidates.

    ``pairs[(g, h)]`` with ``g < h`` has shape ``[n_rot_g, n_rot_h]``.
    """

    pairs: dict[tuple[int, int], torch.Tensor]
    n_rotamers: tuple[int, ...]

    @property
    def n_groups(self) -> int:
        return len(self.n_rotamers)


def _assignment_genes(
    base: torch.Tensor, library: RotamerGeneLibrary, assignment: torch.Tensor
) -> torch.Tensor:
    """Genes for ``[row, group]`` rotamer indices, keeping own chis at ``n_rotamers[g]``."""
    genes = base.expand(assignment.shape[0], -1).clone()
    if not library.n_sidechain_columns:
        return genes
    safe = torch.minimum(assignment, library.n_rotamers[None, :] - 1)
    keep = (assignment >= library.n_rotamers)[:, library.column_group]
    columns = genes[:, -library.n_sidechain_columns :]
    columns.copy_(torch.where(keep, columns, library._gather(safe).to(genes.dtype)))
    return genes


def _flex_blocks(backend, library: RotamerGeneLibrary) -> torch.Tensor:
    """Compact movable block index of each rotamer group, in group order."""
    blocks = tuple(backend.sidechain_blocks)
    if len(blocks) != library.n_groups:
        raise ValueError(
            f"backend has {len(blocks)} flexible sidechains but the rotamer "
            f"library has {library.n_groups} groups"
        )
    receptor = sorted(set(blocks) | set(backend.context_blocks))
    compact = {block: rank + 1 for rank, block in enumerate(receptor)}
    return torch.tensor([compact[b] for b in blocks], dtype=torch.int64, device="cpu")


def _pad_and_pose(layout, genes: torch.Tensor):
    keep = genes.shape[0]
    padding = layout.template.n_poses - keep
    if padding < 0:
        raise ValueError("scoring batch exceeds the table layout's capacity")
    if padding:
        genes = torch.cat((genes, genes[-1:].expand(padding, -1)))
    return layout.pose_stack_from_genes(genes), keep


def _score_pairs(layout, backend, genes: torch.Tensor):
    pose, keep = _pad_and_pose(layout, genes)
    return pose, backend.block_pair_energies(pose)[:keep].double()


def _score_batch(layout, backend, flex: torch.Tensor, genes: torch.Tensor):
    """Return receptor energies, flex pairs and block totals for one batch."""
    # Block pairs first: it builds the scorer that the receptor-only
    # block would otherwise build without its movable-movable data.
    pose, matrix = _score_pairs(layout, backend, genes)
    with backend.receptor_terms_only():
        energies = backend.score(pose)[: genes.shape[0]].double()
    raw_pairs = matrix[:, flex[:, None], flex[None, :]]
    pairs = raw_pairs + raw_pairs.transpose(-1, -2)
    pairs.diagonal(dim1=1, dim2=2).zero_()
    own = (
        matrix[:, flex, :].sum(dim=2)
        + matrix[:, :, flex].sum(dim=1)
        - matrix[:, flex, flex]
        - pairs.sum(dim=2)
    )
    return energies, pairs, own


def _schedule_pair_rows(
    n_rot: list[int],
) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Pack disjoint (g, h) rotamer pairs onto shared scoring rows."""
    groups = len(n_rot)
    remaining = [(g, h) for g in range(groups) for h in range(g + 1, groups)]
    free_at = [0] * groups
    schedule: list[tuple[int, int, int, int]] = []
    while remaining:
        g, h = min(
            remaining,
            key=lambda p: (
                max(free_at[p[0]], free_at[p[1]]),
                -(n_rot[p[0]] * n_rot[p[1]]),
            ),
        )
        remaining.remove((g, h))
        start = max(free_at[g], free_at[h])
        end = start + n_rot[g] * n_rot[h]
        free_at[g] = free_at[h] = end
        schedule.append((g, h, start, end))
    return max(free_at, default=0), schedule


def build_pair_table(
    layout,
    backend,
    library: RotamerGeneLibrary,
    reference_genes: torch.Tensor,
    table_layout=None,
) -> RotamerPairTable:
    """Measure placement-independent sidechain pairs at the current repulsive weight."""
    device = reference_genes.device
    flex_host = _flex_blocks(backend, library).tolist()
    n_rot = [int(v) for v in library.n_rotamers.tolist()]
    wide = layout if table_layout is None else table_layout
    chunk, base = wide.template.n_poses, reference_genes[:1]
    total_rows, schedule = _schedule_pair_rows(n_rot)
    measured = {
        (g, h): torch.empty(n_rot[g] * n_rot[h], dtype=torch.float64, device=device)
        for g, h, _, _ in schedule
    }
    for start in range(0, total_rows, chunk):
        end = min(start + chunk, total_rows)
        rows = torch.zeros((end - start, len(n_rot)), dtype=torch.int64, device=device)
        active = []
        for g, h, p_start, p_end in schedule:
            lo, hi = max(start, p_start), min(end, p_end)
            if lo < hi:
                target = slice(lo - p_start, hi - p_start)
                batch = slice(lo - start, hi - start)
                index = torch.arange(target.start, target.stop, device=device)
                rows[batch, g] = index // n_rot[h]
                rows[batch, h] = index % n_rot[h]
                active.append((g, h, batch, target))
        _, matrix = _score_pairs(wide, backend, _assignment_genes(base, library, rows))
        for g, h, batch, target in active:
            fg, fh = flex_host[g], flex_host[h]
            measured[g, h][target] = matrix[batch, fg, fh] + matrix[batch, fh, fg]
    pairs = {k: v.reshape(n_rot[k[0]], n_rot[k[1]]) for k, v in measured.items()}
    return RotamerPairTable(pairs=pairs, n_rotamers=tuple(n_rot))


def build_candidate_tables(
    layout,
    backend,
    library: RotamerGeneLibrary,
    genes: torch.Tensor,
    table: RotamerPairTable,
    table_layout=None,
) -> tuple[list[torch.Tensor], dict[tuple[int, int], torch.Tensor]]:
    """Move one group at a time to measure one-body terms and current-chi pairs.

    One-body energies are relative to the candidate's current conformation,
    so the last column stays zero.
    """
    device, n_cand = genes.device, genes.shape[0]
    flex = _flex_blocks(backend, library).to(device)
    one_body = [
        torch.zeros((n_cand, n + 1), dtype=torch.float64, device=device)
        for n in table.n_rotamers
    ]
    blocks = {}
    for (g, h), shared in table.pairs.items():
        n_g, n_h = table.n_rotamers[g], table.n_rotamers[h]
        block = torch.empty(
            (n_cand, n_g + 1, n_h + 1), dtype=torch.float64, device=device
        )
        block[:, :n_g, :n_h] = shared[None]
        blocks[g, h] = block

    configs = [None] + [
        (g, r) for g, n in enumerate(table.n_rotamers) for r in range(n)
    ]
    wide = layout if table_layout is None else table_layout
    per_batch = max(1, wide.template.n_poses // n_cand)
    n_sc = library.n_sidechain_columns
    col_genes = library.column_genes.to(genes.dtype)

    for start in range(0, len(configs), per_batch):
        batch = configs[start : start + per_batch]
        shape = (len(batch), n_cand)
        batch_genes = genes.unsqueeze(0).expand(*shape, -1).clone()
        if n_sc and col_genes.shape[1]:
            sc = batch_genes[:, :, -n_sc:]
            for idx, config in enumerate(batch):
                if config is not None:
                    group, rotamer = config
                    sc[idx] = torch.where(
                        library.column_group == group, col_genes[:, rotamer], sc[idx]
                    )
        flat = batch_genes.reshape(len(batch) * n_cand, -1)
        receptor, pairs, own = _score_batch(wide, backend, flex, flat)
        receptor = receptor.reshape(shape)
        pairs = pairs.reshape(*shape, *pairs.shape[1:])
        own = own.reshape(*shape, own.shape[1])
        for i, config in enumerate(batch):
            if config is None:
                # Clone: views would retain this batch's full measurement storage.
                base_receptor, base_own = receptor[i].clone(), own[i].clone()
                for (g, h), block in blocks.items():
                    block[:, -1, -1] = pairs[i, :, g, h]
                continue
            group, rotamer = config
            one_body[group][:, rotamer] = (receptor[i] - base_receptor) + (
                own[i, :, group] - base_own[:, group]
            )
            for (g, h), block in blocks.items():
                if group == g:
                    block[:, rotamer, -1] = pairs[i, :, g, h]
                elif group == h:
                    block[:, -1, rotamer] = pairs[i, :, g, h]
    return one_body, blocks


def _delta_all(
    assignment: torch.Tensor,
    group: int,
    one_body: list[torch.Tensor],
    group_neighbors: list[tuple[int, torch.Tensor]],
    rows: torch.Tensor,
) -> torch.Tensor:
    """Energy change of every rotamer of ``group``, ``[candidate, rotamer]``."""
    current = assignment[:, group]
    delta = one_body[group] - one_body[group][rows, current][:, None]
    for partner_group, block in group_neighbors:
        partner = assignment[:, partner_group]
        against = block[rows, :, partner]
        delta = delta + (against - against[rows, current][:, None])
    return delta


def pack_candidates(
    genes: torch.Tensor,
    layout,
    backend,
    library: RotamerGeneLibrary,
    *,
    generator: torch.Generator,
    outer: int,
    inner_mult: float,
    table: RotamerPairTable | None = None,
    table_layout=None,
    quench: bool = True,
) -> tuple[torch.Tensor, RotamerPairTable]:
    """Repack every candidate's flexible sidechains over precomputed tables."""
    if table is None:
        table = build_pair_table(layout, backend, library, genes, table_layout)
    one_body, blocks = build_candidate_tables(
        layout, backend, library, genes, table, table_layout
    )
    # Start where Rosetta starts: every residue holding its own conformation.
    start = torch.tensor(
        table.n_rotamers, dtype=torch.int64, device=genes.device
    ).expand(genes.shape[0], -1)
    best = anneal_tables(
        start,
        one_body,
        blocks,
        table,
        generator=generator,
        outer=outer,
        inner_mult=inner_mult,
        quench=quench,
    )
    return _assignment_genes(genes, library, best), table


#: Mirrors FunnelSchedule in the packer kernels, at a GA-sized move budget.
HIGH_TEMP, LOW_TEMP = 30.0, 0.3
HIGH_TEMP_LATER, LOW_TEMP_LATER = 0.2, 0.1


def _assignment_energy(
    assignment: torch.Tensor,
    one_body: list[torch.Tensor],
    blocks: dict[tuple[int, int], torch.Tensor],
) -> torch.Tensor:
    """Energy of ``[candidate, group]`` indices, up to a constant."""
    rows = torch.arange(assignment.shape[0], device=assignment.device)
    total = sum(terms[rows, assignment[:, g]] for g, terms in enumerate(one_body))
    for (g, h), block in blocks.items():
        total = total + block[rows, assignment[:, g], assignment[:, h]]
    return total


def anneal_tables(
    assignment: torch.Tensor,
    one_body: list[torch.Tensor],
    blocks: dict[tuple[int, int], torch.Tensor],
    table: RotamerPairTable,
    *,
    generator: torch.Generator,
    outer: int,
    inner_mult: float,
    quench: bool = True,
) -> torch.Tensor:
    """Anneal in two temperature stages, optionally quenching the best assignment."""
    device, n_cand, groups = assignment.device, assignment.shape[0], table.n_groups
    inner = max(1, int(round(inner_mult * sum(table.n_rotamers))))

    current = assignment.clone()
    current_energy = _assignment_energy(current, one_body, blocks)
    best, best_energy = current.clone(), current_energy.clone()
    rows = torch.arange(n_cand, device=device)
    zeros = torch.zeros(n_cand, dtype=current_energy.dtype, device=device)

    neighbors: list[list[tuple[int, torch.Tensor]]] = [[] for _ in range(groups)]
    for (g, h), block in blocks.items():
        neighbors[g].append((h, block))
        neighbors[h].append((g, block.transpose(1, 2)))

    def update_best() -> None:
        nonlocal best, best_energy
        improved = current_energy < best_energy
        best = torch.where(improved[:, None], current, best)
        best_energy = torch.where(improved, current_energy, best_energy)

    def apply_move(group: int, choice: torch.Tensor, delta: torch.Tensor, take) -> None:
        nonlocal current_energy
        current[:, group] = torch.where(take, choice, current[:, group])
        current_energy = current_energy + torch.where(take, delta, zeros)

    rng = dict(generator=generator, device=device)

    def run(hot: float, cold: float) -> None:
        draws = torch.randint(groups, (outer, inner), **rng)
        # Keep the RNG draw even when the only possible group is zero.
        choices = [[0] * inner] * outer if groups == 1 else draws.tolist()
        del draws
        for i, group_choices in enumerate(choices):
            temperature = (hot - cold) * math.exp(-(i + 1)) + cold
            for group in group_choices:
                n_r = table.n_rotamers[group]
                if n_r < 2:
                    continue
                proposal = torch.randint(n_r + 1, (n_cand,), **rng)
                cur = current[:, group]
                prev = one_body[group][rows, cur]
                delta = one_body[group][rows, proposal] - prev
                for partner_group, block in neighbors[group]:
                    p = current[:, partner_group]
                    delta = delta + (block[rows, proposal, p] - block[rows, cur, p])
                scaled = torch.where(prev > 1, delta / prev.clamp(min=1e-6), delta)
                accept = (delta < 0) | (
                    torch.rand((n_cand,), **rng).double()
                    < torch.exp(-scaled.clamp(min=0) / temperature)
                )
                apply_move(group, proposal, delta, accept)
                update_best()

    run(HIGH_TEMP, LOW_TEMP)
    current, current_energy = best.clone(), best_energy.clone()
    run(HIGH_TEMP_LATER, LOW_TEMP_LATER)

    if quench:
        current, current_energy = best.clone(), best_energy.clone()
        for group in range(groups):
            delta, choice = _delta_all(
                current, group, one_body, neighbors[group], rows
            ).min(dim=1)
            apply_move(group, choice, delta, delta < 0)
        update_best()
    return best
