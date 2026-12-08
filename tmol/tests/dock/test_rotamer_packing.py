"""Streaming packing tables must reproduce an independently scored objective."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from tmol.dock.rotamers import RotamerGeneLibrary
from tmol.dock.rotamer_packing import (
    _assignment_energy,
    _assignment_genes,
    anneal_tables,
    build_pair_table,
    build_candidate_tables,
)


class PairBackend:
    def __init__(self, groups):
        self.sidechain_blocks = tuple(range(1, groups + 1))
        self.context_blocks = ()
        self.batch_sizes = []

    def block_pair_energies(self, genes):
        self.batch_sizes.append(len(genes))
        n, groups = genes.shape
        matrix = genes.new_zeros((n, groups + 1, groups + 1))
        matrix[:, 1:, 1:] = torch.triu(genes[:, :, None] * genes[:, None, :])
        return matrix

    def receptor_terms_only(self):
        return nullcontext()

    def score(self, genes):
        return genes.square().sum(1) * 0.3


def packing_case(n_cand, groups, n_rot, batch, device):
    generator = torch.Generator(device=device).manual_seed(19)
    genes = torch.randn(
        (n_cand, groups), dtype=torch.float64, generator=generator, device=device
    )
    library = RotamerGeneLibrary(
        torch.randn((groups, n_rot), generator=generator, device=device),
        torch.arange(groups, device=device),
        torch.full((groups,), n_rot, device=device),
    )
    layout = SimpleNamespace(
        template=SimpleNamespace(n_poses=batch), pose_stack_from_genes=lambda x: x
    )
    return genes, library, layout, PairBackend(groups)


@pytest.mark.parametrize("batch", [4, 12])
def test_streamed_tables_match_direct_scoring(torch_device, batch):
    genes, library, layout, backend = packing_case(4, 3, 2, batch, torch_device)
    table = build_pair_table(layout, backend, library, genes)
    one_body, blocks = build_candidate_tables(layout, backend, library, genes, table)
    current = library.n_rotamers.expand(len(genes), -1).clone()
    baseline = _assignment_energy(current, one_body, blocks, table.n_groups)

    def direct(assignment):
        coords = _assignment_genes(genes, library, assignment)
        return backend.score(coords) + backend.block_pair_energies(coords).sum((1, 2))

    initial = direct(current)
    for assignment in torch.cartesian_prod(*[torch.arange(3, device=torch_device)] * 3):
        choices = assignment.expand(len(genes), -1)
        torch.testing.assert_close(
            _assignment_energy(choices, one_body, blocks, table.n_groups) - baseline,
            direct(choices) - initial,
        )
    assert max(backend.batch_sizes) <= batch

    def anneal():
        return anneal_tables(
            current,
            one_body,
            blocks,
            table,
            generator=torch.Generator(device=torch_device).manual_seed(6),
            outer=2,
            inner_mult=0.5,
        )

    best = anneal()
    torch.testing.assert_close(best, anneal())
    assert bool((direct(best) <= initial + 1e-10).all())
