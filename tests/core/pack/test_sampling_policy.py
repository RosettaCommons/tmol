"""Host-only palette construction and residue sampling budgets."""

from types import SimpleNamespace as NS

import attr
import numpy as np
import pytest

from tmol_core.chemical import ChiSamples
from tmol_core.pack.chi import (
    apply_chi_sample_budget,
    budgeted_chi_samples,
    chi4_by_defining_atom,
)
from tmol_core.pack.conformer_layout import _load_rotamer_parents
from tmol_core.pack.conjugated import (
    ConjugatedGroup,
    GroupSamplingTopology,
    group_task_rows,
    sampled_group_chi,
)
from tmol_core.pack.task import PackerPalette


def test_packer_palette_smoke():
    assert PackerPalette()


def sample(name, values=(0.0, 120.0, 240.0), expansions=(), is_proton=False):
    return ChiSamples(
        chi_dihedral=name, samples=values, expansions=expansions, is_proton=is_proton
    )


def test_budget_preserves_owner_when_chi_names_repeat():
    samples = [sample("chi1"), sample("chi1", values=(30.0, 60.0, 90.0))]
    assert budgeted_chi_samples(samples, [10, 2], 3, 3) == ((1, samples[1]),)


def test_independent_library_does_not_remove_child_chi():
    samples = [sample("chi1"), sample("chi2")]
    assert budgeted_chi_samples(samples, [1, 2], 81, 81, library_size=9) == tuple(
        enumerate(samples)
    )
    assert apply_chi_sample_budget(samples, [1, 2], 81, 81, n_library_chi=1) == (
        samples[1],
    )


def test_budget_retains_a_proton_placement_and_rejects_oversize_library():
    kept = budgeted_chi_samples(
        [sample("chi2", expansions=(20,), is_proton=True)], [2], 1, 1
    )
    assert (
        len(kept) == 1 and kept[0][1].samples == (0.0,) and kept[0][1].expansions == ()
    )
    with pytest.raises(ValueError, match="required 11 library states"):
        budgeted_chi_samples([], [], 10, 10, library_size=11)


def test_group_budget_keeps_correct_residue_and_linkage():
    anchor = NS(n_atoms=1, torsions=[NS(name="chi1"), NS(name="chi2")])
    children = [
        NS(
            n_atoms=2,
            chi_samples=[sample("chi1", values=vals)],
            torsion_to_uaids={"chi1": [(0, -1, -1)] * 2 + [(1, -1, -1)] * 2},
        )
        for vals in ((0.0, 120.0, 240.0), (30.0, 60.0, 90.0))
    ]
    rkd = NS(bfto_2_orig=np.array([0, 3, 4, 1, 2]), preds=np.array([-1, 4, 1, 0, 3]))
    topo = GroupSamplingTopology(
        [anchor, *children],
        np.array([0, 1, 3, 5]),
        {},
        rkd,
        {frozenset((1, 2)): 2, frozenset((3, 4)): 4},
    )
    group = ConjugatedGroup(0, (0, 1, 2), ((0, 0, 1, 0), (1, 1, 2, 0)))
    assert sampled_group_chi(group, topo, 27, 27, library_size=3) == [
        (2, children[1].chi_samples[0])
    ]


def test_topology_cache_separates_external_constraints_and_is_bounded(monkeypatch):
    from tmol_core.pack import conjugated

    pbt = NS(active_block_types=[object(), object()])
    monkeypatch.setattr(conjugated, "group_sampling_topology", lambda *args: object())

    def topo(g):
        return conjugated.cached_group_sampling_topology(pbt, g, (0, 1))

    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    free = topo(group)
    fixed = topo(attr.evolve(group, external_links=((1, 1, 2, 0),)))
    assert fixed is not free
    assert topo(attr.evolve(group, external_links=((1, 1, 3, 7),))) is fixed
    for port in range(33):
        topo(attr.evolve(group, external_links=((1, port, 2, 0),)))
    assert len(pbt.conjugated_sampling_topology_cache) == 32 and topo(group) is not free


def test_load_rotamer_parents_accepts_empty_conformer():
    compact = _load_rotamer_parents(
        np.zeros((1, 1), np.int32),
        0,
        np.zeros(1, dtype=np.int32),
        np.zeros(1, np.int64),
    )
    np.testing.assert_array_equal(compact, np.zeros(1, dtype=np.int32))


def test_load_ig():
    from tests.data import ubiquitin_interaction_graph

    one_body, two_body = ubiquitin_interaction_graph()
    assert len(one_body) == 76
    counts = [one_body[str(i + 1)].shape[0] for i in range(76)]
    for i, r in enumerate(counts, 1):
        for j, c in enumerate(counts, 1):
            if f"{i}-{j}" in two_body:
                assert two_body[f"{i}-{j}"].shape[:2] == (r, c)


def test_chi_atom_table_is_keyed_by_the_atom_each_chi_turns():
    """Chi are keyed by third atom; ring-closing chi whose fourth atom does not move are omitted."""
    parent = np.array([0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 0], dtype=np.int32)
    restype = NS(
        torsion_to_uaids={
            k: tuple((i,) for i in range(s, s + 4))
            for k, s in (("chi1", 1), ("chi10", 9), ("chi2", 5))
        },
        rotamer_kinforest=NS(
            kinforest_idx=np.arange(13, dtype=np.int32), parent=parent
        ),
    )
    table = chi4_by_defining_atom([restype], 13)
    np.testing.assert_array_equal(table[0, 3], [1, 2, 3, 4])
    np.testing.assert_array_equal(table[0, 7], [5, 6, 7, 8])
    assert (table[0, 11] == -1).all() and (table[0, 0] == -1).all()


def test_group_rows_ignore_disabled_padding_and_keep_last_duplicate():
    pose, block = np.array([9, 0, 0, 0, 0]), np.array([9, 1, 0, 1, 0])
    allowed, mask = np.array([False, True, True, True, True]), np.array([[False, True]])
    kinds = np.array([2, 3, 4, 3, 4])
    assert group_task_rows(pose, block, kinds, allowed, mask) == {(0, 1, 3): 3}
    assert group_task_rows(pose, block, kinds[:4], allowed, mask) == {(0, 1, 3): 3}
    with pytest.raises(IndexError):
        group_task_rows(pose, block, [2, 3], allowed[:1], mask)


@pytest.mark.parametrize("limit,lengths", [(9, [3, 3]), (3, [3, 1]), (1, [1, 1])])
def test_budget_freezes_heavy_chi_before_shallow_protons(limit, lengths):
    chis = [
        sample("chi1", is_proton=True),
        sample("chi2"),
        sample("chi3", is_proton=True),
    ]
    result = budgeted_chi_samples(chis, [1, 0, 4], 1, limit)
    assert tuple(i for i, _ in result) == (0, 2)
    assert [len(cs.samples) for _, cs in result] == lengths
