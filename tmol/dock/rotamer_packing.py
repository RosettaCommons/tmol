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
    safe = torch.minimum(assignment, library.n_rotamers[None, :] - 1)
    for group in range(library.n_groups):
        column = torch.full(
            (assignment.shape[0],),
            group,
            dtype=torch.int64,
            device=assignment.device,
        )
        moved = library.substitute(genes, column, safe)
        keeps = assignment[:, group] >= library.n_rotamers[group]
        genes = torch.where(keeps[:, None], genes, moved)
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
    return torch.tensor([compact[b] for b in blocks], dtype=torch.int64)


def _reduce(matrix: torch.Tensor, flex: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Flex-flex pair energies and each group's own-block total.

    ``matrix`` is the upper-triangular block-pair matrix. The own-block total
    gathers everything block ``g`` sees except the other flexible sidechains:
    its internal energy, the ligand and the frozen context. That is exactly
    the part of the energy a single rotamer choice owns.
    """
    full = matrix + matrix.transpose(-1, -2)
    pairs = full[:, flex[:, None], flex[None, :]]
    diagonal = torch.diagonal(matrix, dim1=1, dim2=2)[:, flex]
    pairs = pairs - torch.diag_embed(torch.diagonal(pairs, dim1=1, dim2=2))
    own = full[:, flex].sum(dim=2) - diagonal - pairs.sum(dim=2)
    return pairs, own


def _score_rows(layout, backend, flex: torch.Tensor, genes: torch.Tensor, chunk: int):
    """Yield row offset, receptor energies, flex pair energies and block totals."""
    for start in range(0, genes.shape[0], chunk):
        rows = genes[start : start + chunk]
        keep = rows.shape[0]
        if keep < chunk:
            rows = torch.cat((rows, rows[-1:].expand(chunk - keep, -1)), dim=0)
        pose = layout.pose_stack_from_genes(rows)
        # Block pairs first: it builds the scorer that the receptor-only
        # block would otherwise build without its movable-movable data.
        matrix = backend.block_pair_energies(pose).double()
        with backend.receptor_terms_only():
            energies = backend.score(pose)
        row_pairs, row_own = _reduce(matrix, flex)
        yield start, energies[:keep].double(), row_pairs[:keep], row_own[:keep]


def _score_configs(layout, table_layout, backend, library, flex, genes, configs):
    """Yield a bounded batch of (group, rotamer) configurations at a time.

    None measures each candidate's current conformation. A configuration moves
    just one sidechain, so only its row of the pair matrix needs to be retained.
    """
    n_cand = genes.shape[0]
    wide = table_layout if table_layout is not None else layout
    per_batch = max(1, wide.template.n_poses // n_cand)
    # Unselected columns only need valid indices; substitute writes one group.
    current = (library.n_rotamers - 1)[None, :].expand(n_cand, -1)
    for start in range(0, len(configs), per_batch):
        batch = configs[start : start + per_batch]
        rows = []
        for config in batch:
            if config is None:
                rows.append(genes)
            else:
                group, rotamer = config
                assignment = current.clone()
                assignment[:, group] = rotamer
                rows.append(
                    library.substitute(
                        genes,
                        torch.full((n_cand,), group, device=genes.device),
                        assignment,
                    )
                )
        _, receptor, pairs, own = next(
            _score_rows(wide, backend, flex, torch.cat(rows), wide.template.n_poses)
        )
        yield (
            batch,
            receptor.reshape(len(batch), n_cand),
            pairs.reshape(len(batch), n_cand, *pairs.shape[1:]),
            own.reshape(len(batch), n_cand, own.shape[1]),
        )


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
    flex = _flex_blocks(backend, library).to(device)
    n_rot = [int(v) for v in library.n_rotamers.tolist()]
    groups = len(n_rot)
    wide = table_layout if table_layout is not None else layout
    chunk = wide.template.n_poses
    base = reference_genes[:1]

    pairs: dict[tuple[int, int], torch.Tensor] = {}
    for g in range(groups):
        for h in range(g + 1, groups):
            measured = torch.empty(
                n_rot[g] * n_rot[h], dtype=torch.float64, device=device
            )
            for start in range(0, measured.numel(), chunk):
                index = torch.arange(
                    start, min(start + chunk, measured.numel()), device=device
                )
                rows = torch.zeros(
                    (index.numel(), groups), dtype=torch.int64, device=device
                )
                rows[:, g] = index // n_rot[h]
                rows[:, h] = index % n_rot[h]
                _, _, values, _ = next(
                    _score_rows(
                        wide,
                        backend,
                        flex,
                        _assignment_genes(base, library, rows),
                        chunk,
                    )
                )
                measured[start : start + index.numel()] = values[:, g, h]
            pairs[(g, h)] = measured.reshape(n_rot[g], n_rot[h])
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
    n_groups: int,
) -> torch.Tensor:
    """Energy of ``[candidate, group]`` indices, up to a constant."""
    rows = torch.arange(assignment.shape[0], device=assignment.device)
    total = sum(one_body[g][rows, assignment[:, g]] for g in range(n_groups))
    for (g, h), block in blocks.items():
        total = total + block[rows, assignment[:, g], assignment[:, h]]
    return total


def _delta(
    assignment: torch.Tensor,
    group: int,
    proposal: torch.Tensor,
    one_body: list[torch.Tensor],
    blocks: dict[tuple[int, int], torch.Tensor],
    n_groups: int,
    rows=None,
) -> torch.Tensor:
    """Energy change from moving ``group`` to ``proposal`` in every candidate."""
    if rows is None:
        rows = torch.arange(assignment.shape[0], device=assignment.device)
    current = assignment[:, group]
    delta = one_body[group][rows, proposal] - one_body[group][rows, current]
    for (g, h), block in blocks.items():
        if group == g:
            partner = assignment[:, h]
            delta = delta + (
                block[rows, proposal, partner] - block[rows, current, partner]
            )
        elif group == h:
            partner = assignment[:, g]
            delta = delta + (
                block[rows, partner, proposal] - block[rows, partner, current]
            )
    return delta


def _delta_all(
    assignment: torch.Tensor,
    group: int,
    one_body: list[torch.Tensor],
    blocks: dict[tuple[int, int], torch.Tensor],
) -> torch.Tensor:
    """Energy change of every rotamer of ``group``, ``[candidate, rotamer]``."""
    rows = torch.arange(assignment.shape[0], device=assignment.device)
    current = assignment[:, group]
    delta = one_body[group] - one_body[group][rows, current][:, None]
    for (g, h), block in blocks.items():
        if group == g:
            against = block[rows, :, assignment[:, h]]
        elif group == h:
            against = block[rows, assignment[:, g], :]
        else:
            continue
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
    current_energy = _assignment_energy(current, one_body, blocks, groups)
    best, best_energy = current.clone(), current_energy.clone()

    rows = torch.arange(n_cand, device=device)

    def run(hot: float, cold: float, n_outer: int) -> None:
        nonlocal current_energy, best, best_energy
        # One host transfer per stage, rather than a GPU sync for every move.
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
                    current, group, proposal, one_body, blocks, groups, rows=rows
                )
                # Rosetta raises acceptance when the current rotamer is bad.
                prev = one_body[group][rows, current[:, group]]
                scaled = torch.where(prev > 1, delta / prev.clamp(min=1e-6), delta)
                accept = (delta < 0) | (
                    torch.rand((n_cand,), generator=generator, device=device).double()
                    < torch.exp(-scaled.clamp(min=0) / temperature)
                )
                current[:, group] = torch.where(accept, proposal, current[:, group])
                current_energy = current_energy + torch.where(
                    accept, delta, torch.zeros_like(delta)
                )
                improved = current_energy < best_energy
                best = torch.where(improved[:, None], current, best)
                best_energy = torch.where(improved, current_energy, best_energy)

    run(HIGH_TEMP, LOW_TEMP, outer)
    current, current_energy = best.clone(), best_energy.clone()
    run(HIGH_TEMP_LATER, LOW_TEMP_LATER, outer)

    if quench:
        # One sweep per group, taking its best rotamer against the rest as
        # they stand, rather than walking its rotamers one at a time.
        current, current_energy = best.clone(), best_energy.clone()
        for group in range(groups):
            deltas = _delta_all(current, group, one_body, blocks)
            delta, choice = deltas.min(dim=1)
            take = delta < 0
            current[:, group] = torch.where(take, choice, current[:, group])
            current_energy = current_energy + torch.where(
                take, delta, torch.zeros_like(delta)
            )
        improved = current_energy < best_energy
        best = torch.where(improved[:, None], current, best)
        best_energy = torch.where(improved, current_energy, best_energy)
    return best
