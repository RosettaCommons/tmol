"""Table-driven rotamer packing for the docking GA.

The search energy is pairwise over rotamer choices, so a pack step is split
into one-body terms and sidechain-sidechain pair terms, after which moves are
table lookups rather than pose rescorings.

The split is read off the scoring backend rather than recovered by
differencing whole-pose energies: ``block_pair_energies`` resolves the
movable-movable energy per block pair, so one scoring call fills every pair
term of an assignment at once, and only the receptor terms -- which are
one-body in a rotamer choice -- come from a scalar.

Every residue carries its own current conformation as rotamer index
``n_rotamers[g]``, as GridScorer.cc:2538 does, so packing is never forced to
discretize a minimized sidechain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tmol.dock.rotamers import RotamerGeneLibrary


@dataclass(frozen=True)
class RotamerPairTable:
    """Library-rotamer sidechain-sidechain energies, shared by all candidates.

    ``pairs[(g, h)]`` with ``g < h`` is ``[n_rot_g, n_rot_h]``. The entries are
    absolute pair energies, not residuals against a reference rotamer, so the
    current-conformation row and column measured per candidate drop straight
    into the same block.
    """

    pairs: dict[tuple[int, int], torch.Tensor]
    n_rotamers: tuple[int, ...]

    @property
    def n_groups(self) -> int:
        return len(self.n_rotamers)


def _assignment_genes(
    base: torch.Tensor, library: RotamerGeneLibrary, assignment: torch.Tensor
) -> torch.Tensor:
    """Genes for ``[row, group]`` rotamer indices, one row per assignment.

    Index ``n_rotamers[g]`` keeps the row's own chis for group ``g``.
    """
    genes = base.expand(assignment.shape[0], -1).clone()
    if not library.n_sidechain_columns:
        return genes
    safe = torch.minimum(assignment, library.n_rotamers[None, :] - 1)
    keep = (assignment >= library.n_rotamers)[:, library.column_group]
    columns = genes[:, -library.n_sidechain_columns :]
    columns.copy_(torch.where(keep, columns, library._gather(safe).to(genes.dtype)))
    return genes


def _flex_blocks(backend, library: RotamerGeneLibrary) -> torch.Tensor:
    """Compact movable block index of each rotamer group, in group order.

    The compact pose is the ligand followed by the flexible sidechains and
    their retained context in source order, so a block's compact index is its
    rank among them. Idempotent on a backend already holding compact indices.
    """
    blocks = tuple(backend.sidechain_blocks)
    if len(blocks) != library.n_groups:
        raise ValueError(
            f"backend has {len(blocks)} flexible sidechains but the rotamer "
            f"library has {library.n_groups} groups"
        )
    receptor = sorted(set(blocks) | set(backend.context_blocks))
    compact = {block: rank + 1 for rank, block in enumerate(receptor)}
    return torch.tensor([compact[b] for b in blocks], dtype=torch.int64, device="cpu")


def _reduce(
    matrix: torch.Tensor, flex: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flex-flex pair energies and each group's own-block total.

    ``matrix`` is the upper-triangular block-pair matrix. The own-block total
    gathers everything block ``g`` sees except the other flexible sidechains:
    its internal energy, the ligand and the frozen context. That is exactly
    the part of the energy a single rotamer choice owns.
    """
    raw_pairs = matrix[:, flex[:, None], flex[None, :]]
    pairs = raw_pairs + raw_pairs.transpose(-1, -2)
    pairs.diagonal(dim1=1, dim2=2).zero_()
    diagonal = matrix[:, flex, flex]
    own = (
        matrix[:, flex, :].sum(dim=2)
        + matrix[:, :, flex].sum(dim=1)
        - diagonal
        - pairs.sum(dim=2)
    )
    return pairs, own


def _pad_and_pose(layout, genes: torch.Tensor):
    keep = genes.shape[0]
    padding = layout.template.n_poses - keep
    if padding < 0:
        raise ValueError("scoring batch exceeds the table layout's capacity")
    if padding:
        genes = torch.cat((genes, genes[-1:].expand(padding, -1)))
    return layout.pose_stack_from_genes(genes), keep


def _score_batch(layout, backend, flex: torch.Tensor, genes: torch.Tensor):
    """Receptor energies, flex pairs and block totals for one batch.

    Pad short batches to the layout's fixed capacity, then trim the outputs.
    """
    pose, keep = _pad_and_pose(layout, genes)
    # Block pairs first: it builds the scorer that the receptor-only
    # block would otherwise build without its movable-movable data.
    matrix = backend.block_pair_energies(pose)[:keep].double()
    with backend.receptor_terms_only():
        energies = backend.score(pose)[:keep].double()
    pairs, own = _reduce(matrix, flex)
    return energies, pairs, own


def _score_configs(layout, table_layout, backend, library, flex, genes, configs):
    """Yield a bounded batch of (group, rotamer) configurations at a time."""
    n_cand = genes.shape[0]
    wide = table_layout if table_layout is not None else layout
    per_batch = max(1, wide.template.n_poses // n_cand)
    n_sc = library.n_sidechain_columns
    sc_offset = genes.shape[1] - n_sc
    col_genes = library.column_genes.to(genes.dtype)
    group_cols = [
        torch.nonzero(library.column_group == g, as_tuple=False).flatten()
        for g in range(library.n_groups)
    ]
    for start in range(0, len(configs), per_batch):
        batch = configs[start : start + per_batch]
        batch_genes = genes.unsqueeze(0).expand(len(batch), n_cand, -1).clone()
        for idx, config in enumerate(batch):
            if config is not None and n_sc:
                group, rotamer = config
                cols = group_cols[group]
                if cols.numel():
                    batch_genes[idx, :, sc_offset + cols] = col_genes[cols, rotamer]
        receptor, pairs, own = _score_batch(
            wide, backend, flex, batch_genes.reshape(len(batch) * n_cand, -1)
        )
        yield (
            batch,
            receptor.reshape(len(batch), n_cand),
            pairs.reshape(len(batch), n_cand, *pairs.shape[1:]),
            own.reshape(len(batch), n_cand, own.shape[1]),
        )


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
    total = max(free_at, default=0)
    return total, schedule


def build_pair_table(
    layout,
    backend,
    library: RotamerGeneLibrary,
    reference_genes: torch.Tensor,
    table_layout=None,
) -> RotamerPairTable:
    """Measure the library sidechain-sidechain table, at any one placement.

    The pair terms involve no ligand atom and no other group, so the placement
    and the rest of the assignment do not matter: the table serves every
    candidate of every generation at the repulsive weight it was built at.
    """
    device = reference_genes.device
    flex_host = _flex_blocks(backend, library).tolist()
    n_rot = [int(v) for v in library.n_rotamers.tolist()]
    groups = len(n_rot)
    wide = table_layout if table_layout is not None else layout
    chunk = wide.template.n_poses
    base = reference_genes[:1]

    total_rows, schedule = _schedule_pair_rows(n_rot)
    measured = {
        (g, h): torch.empty(n_rot[g] * n_rot[h], dtype=torch.float64, device=device)
        for g, h, _, _ in schedule
    }
    for start in range(0, total_rows, chunk):
        end = min(start + chunk, total_rows)
        rows = torch.zeros((end - start, groups), dtype=torch.int64, device=device)
        active = []
        for g, h, p_start, p_end in schedule:
            lo = max(start, p_start)
            hi = min(end, p_end)
            if lo >= hi:
                continue
            index = torch.arange(lo - p_start, hi - p_start, device=device)
            rows[lo - start : hi - start, g] = index // n_rot[h]
            rows[lo - start : hi - start, h] = index % n_rot[h]
            active.append((g, h, lo, hi, p_start))
        pose, keep = _pad_and_pose(wide, _assignment_genes(base, library, rows))
        matrix = backend.block_pair_energies(pose)[:keep].double()
        for g, h, lo, hi, p_start in active:
            fg, fh = flex_host[g], flex_host[h]
            sl = slice(lo - start, hi - start)
            measured[(g, h)][lo - p_start : hi - p_start] = (
                matrix[sl, fg, fh] + matrix[sl, fh, fg]
            )

    pairs = {
        (g, h): values.reshape(n_rot[g], n_rot[h])
        for (g, h), values in measured.items()
    }
    return RotamerPairTable(pairs=pairs, n_rotamers=tuple(n_rot))


def build_candidate_tables(
    layout,
    backend,
    library: RotamerGeneLibrary,
    genes: torch.Tensor,
    table: RotamerPairTable,
    table_layout=None,
) -> tuple[list[torch.Tensor], dict[tuple[int, int], torch.Tensor]]:
    """One-body terms and full pair blocks for every candidate.

    One config per (group, rotamer) moves that group alone and leaves the rest
    of the population at its own chis, which measures the group's one-body
    term and, in the same call, its pair energy against every other group's
    current conformation. One-body terms are relative to the candidate's own
    conformation, so index ``n_rotamers[g]`` is zero by construction.
    """
    device = genes.device
    n_cand = genes.shape[0]
    groups = table.n_groups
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
        (g, r) for g in range(groups) for r in range(table.n_rotamers[g])
    ]
    for batch, receptor, pairs, own in _score_configs(
        layout, table_layout, backend, library, flex, genes, configs
    ):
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


def _group_neighbors(
    groups: int, blocks: dict[tuple[int, int], torch.Tensor]
) -> list[list[tuple[int, torch.Tensor, bool]]]:
    neighbors: list[list[tuple[int, torch.Tensor, bool]]] = [[] for _ in range(groups)]
    for (g, h), block in blocks.items():
        neighbors[g].append((h, block, True))
        neighbors[h].append((g, block, False))
    return neighbors


def _delta(
    assignment: torch.Tensor,
    group: int,
    proposal: torch.Tensor,
    one_body: list[torch.Tensor],
    group_neighbors: list[tuple[int, torch.Tensor, bool]],
    rows: torch.Tensor,
) -> torch.Tensor:
    """Energy change from moving ``group`` to ``proposal`` in every candidate."""
    current = assignment[:, group]
    delta = one_body[group][rows, proposal] - one_body[group][rows, current]
    for partner_group, block, is_first in group_neighbors:
        partner = assignment[:, partner_group]
        if is_first:
            delta = delta + (
                block[rows, proposal, partner] - block[rows, current, partner]
            )
        else:
            delta = delta + (
                block[rows, partner, proposal] - block[rows, partner, current]
            )
    return delta


def _delta_all(
    assignment: torch.Tensor,
    group: int,
    one_body: list[torch.Tensor],
    group_neighbors: list[tuple[int, torch.Tensor, bool]],
    rows: torch.Tensor,
) -> torch.Tensor:
    """Energy change of every rotamer of ``group``, ``[candidate, rotamer]``."""
    current = assignment[:, group]
    delta = one_body[group] - one_body[group][rows, current][:, None]
    for partner_group, block, is_first in group_neighbors:
        partner = assignment[:, partner_group]
        against = block[rows, :, partner] if is_first else block[rows, partner, :]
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
    """Repack every candidate's flexible sidechains over precomputed tables.

    ``table`` holds only the library-rotamer pair terms and is reusable at the
    repulsive weight it was measured at; the current-conformation terms are
    rebuilt per call because the candidates have moved.
    """
    if table is None:
        table = build_pair_table(layout, backend, library, genes, table_layout)
    one_body, blocks = build_candidate_tables(
        layout, backend, library, genes, table, table_layout
    )
    # Start where Rosetta starts: every residue holding its own conformation.
    start = (
        torch.tensor(table.n_rotamers, dtype=torch.int64, device=genes.device)[None, :]
        .expand(genes.shape[0], -1)
        .clone()
    )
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
HIGH_TEMP = 30.0
LOW_TEMP = 0.3
HIGH_TEMP_LATER = 0.2
LOW_TEMP_LATER = 0.1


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
    """Anneal every candidate's rotamer assignment over the tables.

    Two temperature stages then a quench, as the relax packer's funnel does;
    inner counts scale with the rotamer total rather than a fixed step count.
    Index ``n_rotamers[g]`` keeps the candidate's own chis, so no pass is
    forced to discretize a sidechain.
    """
    device = assignment.device
    n_cand = assignment.shape[0]
    groups = table.n_groups
    n_total = sum(table.n_rotamers)
    inner = max(1, int(round(inner_mult * n_total)))

    current = assignment.clone()
    current_energy = _assignment_energy(current, one_body, blocks)
    best, best_energy = current.clone(), current_energy.clone()

    rows = torch.arange(n_cand, device=device)
    zeros = torch.zeros(n_cand, dtype=current_energy.dtype, device=device)
    neighbors = _group_neighbors(groups, blocks)

    def update_best() -> None:
        nonlocal best, best_energy
        improved = current_energy < best_energy
        best = torch.where(improved[:, None], current, best)
        best_energy = torch.where(improved, current_energy, best_energy)

    def run(hot: float, cold: float, n_outer: int) -> None:
        nonlocal current_energy
        choices = (
            torch.randint(groups, (n_outer, inner), generator=generator, device=device)
            .cpu()
            .tolist()
        )
        for i, group_choices in enumerate(choices):
            temperature = (hot - cold) * math.exp(-(i + 1)) + cold
            for group in group_choices:
                n_r = table.n_rotamers[group]
                if n_r < 2:
                    continue
                proposal = torch.randint(
                    n_r + 1, (n_cand,), generator=generator, device=device
                )
                delta = _delta(
                    current, group, proposal, one_body, neighbors[group], rows
                )
                prev = one_body[group][rows, current[:, group]]
                scaled = torch.where(prev > 1, delta / prev.clamp(min=1e-6), delta)
                accept = (delta < 0) | (
                    torch.rand((n_cand,), generator=generator, device=device).double()
                    < torch.exp(-scaled.clamp(min=0) / temperature)
                )
                current[:, group] = torch.where(accept, proposal, current[:, group])
                current_energy = current_energy + torch.where(accept, delta, zeros)
                update_best()

    run(HIGH_TEMP, LOW_TEMP, outer)
    current, current_energy = best.clone(), best_energy.clone()
    run(HIGH_TEMP_LATER, LOW_TEMP_LATER, outer)

    if quench:
        current, current_energy = best.clone(), best_energy.clone()
        for group in range(groups):
            delta, choice = _delta_all(
                current, group, one_body, neighbors[group], rows
            ).min(dim=1)
            take = delta < 0
            current[:, group] = torch.where(take, choice, current[:, group])
            current_energy = current_energy + torch.where(take, delta, zeros)
        update_best()
    return best
