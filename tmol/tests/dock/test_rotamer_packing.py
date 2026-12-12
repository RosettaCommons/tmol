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


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_docking_rotamers_include_nucleic_acids(
    request, fixture, default_database, torch_device
):
    from tmol.dock.rotamers import _rotamer_chis
    from tmol.tests.pack.rotamer.test_na_chi_sampler import _pose_stack

    pose = _pose_stack(request.getfixturevalue(fixture), torch_device)
    block_type = pose.block_type(0, 0)
    chi = next(
        i for i, torsion in enumerate(block_type.torsions) if torsion.name == "chi1"
    )
    # Only the selected blocks and logical torsion indices are used when
    # measuring library chis; no inverse-kinematics mapping is needed here.
    selection = SimpleNamespace(
        sidechain_blocks=(0,),
        sidechain_torsions=(SimpleNamespace(block=0, torsion_index=chi),),
    )
    original = pose.coords.clone()
    chis, counts = _rotamer_chis(pose, selection, default_database)
    assert counts[0] > 1  # library rotamers in addition to the input conformation
    assert chis[0].shape == (counts[0], 1)
    assert chis[0].device == torch_device
    assert torch.isfinite(chis[0]).all()
    torch.testing.assert_close(pose.coords, original, equal_nan=True)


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


@pytest.mark.parametrize("broadcast", [False, True])
def test_assignment_keeps_current_chis_and_ligand_columns(torch_device, broadcast):
    library = RotamerGeneLibrary(
        torch.tensor(
            [[10, 11, 12], [20, 21, 22], [30, 31, float("nan")]],
            dtype=torch.float32,
            device=torch_device,
        ),
        torch.tensor([0, 0, 1], device=torch_device),
        torch.tensor([3, 2], device=torch_device),
    )
    genes = torch.tensor(
        [[9, 8, 101, 102, 103], [7, 6, 201, 202, 203]],
        dtype=torch.float64,
        device=torch_device,
    )
    original = genes.clone()
    assignment = torch.tensor([[2, 2], [3, 1]], device=torch_device)
    result = _assignment_genes(genes[:1] if broadcast else genes, library, assignment)
    expected = genes[[0, 0] if broadcast else [0, 1]].clone()
    expected[0, 2:4] = expected.new_tensor([12, 22])
    expected[1, 4] = 31
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(genes, original, rtol=0, atol=0)


@pytest.mark.parametrize("batch", [4, 7, 12])
def test_streamed_tables_match_direct_scoring(torch_device, batch):
    genes, library, layout, backend = packing_case(4, 3, 2, batch, torch_device)
    table = build_pair_table(layout, backend, library, genes)
    one_body, blocks = build_candidate_tables(layout, backend, library, genes, table)
    current = library.n_rotamers.expand(len(genes), -1).clone()
    baseline = _assignment_energy(current, one_body, blocks)

    def direct(assignment):
        coords = _assignment_genes(genes, library, assignment)
        return backend.score(coords) + backend.block_pair_energies(coords).sum((1, 2))

    initial = direct(current)
    for assignment in torch.cartesian_prod(*[torch.arange(3, device=torch_device)] * 3):
        choices = assignment.expand(len(genes), -1)
        torch.testing.assert_close(
            _assignment_energy(choices, one_body, blocks) - baseline,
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
