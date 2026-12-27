"""Host-only palette construction and residue sampling budgets."""

from types import SimpleNamespace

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
    sampled_group_chi,
)
from tmol_core.pack.task import PackerPalette


def test_packer_palette_smoke():
    assert PackerPalette()


def sample(name, values=(0.0, 120.0, 240.0), expansions=()):
    return ChiSamples(
        chi_dihedral=name, samples=values, expansions=expansions, is_proton=False
    )


def test_budget_preserves_owner_when_chi_names_repeat():
    samples = [sample("chi1"), sample("chi1", values=(30.0, 60.0, 90.0))]
    kept = budgeted_chi_samples(samples, [10, 2], 3, 3)
    assert kept == ((1, samples[1]),)


def test_independent_library_does_not_remove_child_chi():
    samples = [sample("chi1"), sample("chi2")]
    kept = budgeted_chi_samples(samples, [1, 2], 81, 81, library_size=9)
    assert kept == tuple(enumerate(samples))
    # Single-block callers still omit chi that their own library supplies.
    assert apply_chi_sample_budget(samples, [1, 2], 81, 81, n_library_chi=1) == (
        samples[1],
    )


def test_budget_retains_a_proton_placement_and_rejects_oversize_library():
    import attr

    proton = attr.evolve(sample("chi2", expansions=(20,)), is_proton=True)
    kept = budgeted_chi_samples([proton], [2], 1, 1)
    assert len(kept) == 1
    assert kept[0][1].samples == (0.0,)
    assert kept[0][1].expansions == ()
    with pytest.raises(ValueError, match="required 11 library states"):
        budgeted_chi_samples([], [], 10, 10, library_size=11)


def test_group_budget_keeps_correct_residue_and_linkage():
    anchor = SimpleNamespace(
        n_atoms=1, torsions=[SimpleNamespace(name="chi1"), SimpleNamespace(name="chi2")]
    )
    children = [
        SimpleNamespace(
            n_atoms=2,
            chi_samples=[sample("chi1", values=values)],
            torsion_to_uaids={"chi1": [(0, -1, -1)] * 2 + [(1, -1, -1)] * 2},
        )
        for values in ((0.0, 120.0, 240.0), (30.0, 60.0, 90.0))
    ]
    # Child 1 is further from the root and must freeze before child 2.
    rkd = SimpleNamespace(
        bfto_2_orig=np.array([0, 3, 4, 1, 2]), preds=np.array([-1, 4, 1, 0, 3])
    )
    topology = GroupSamplingTopology(
        [anchor, *children],
        np.array([0, 1, 3, 5]),
        {},
        rkd,
        {frozenset((1, 2)): 2, frozenset((3, 4)): 4},
    )
    group = ConjugatedGroup(0, (0, 1, 2), ((0, 0, 1, 0), (1, 1, 2, 0)))
    kept = sampled_group_chi(group, topology, 27, 27, library_size=3)
    assert kept == [(2, children[1].chi_samples[0])]


def test_topology_cache_separates_external_constraints_and_is_bounded(monkeypatch):
    import attr
    from tmol_core.pack import conjugated

    pbt = SimpleNamespace(active_block_types=[object(), object()])
    monkeypatch.setattr(conjugated, "group_sampling_topology", lambda *args: object())

    def topology(group):
        return conjugated.cached_group_sampling_topology(pbt, group, (0, 1))

    group = ConjugatedGroup(0, (0, 1), ((0, 0, 1, 0),))
    free = topology(group)
    attached = attr.evolve(group, external_links=((1, 1, 2, 0),))
    fixed = topology(attached)
    assert fixed is not free
    # Which external pose block supplies the same constraint does not alter
    # the group's topology; an external owner's/port's identity does.
    equivalent = attr.evolve(group, external_links=((1, 1, 3, 7),))
    assert topology(equivalent) is fixed
    for port in range(33):
        attached = attr.evolve(group, external_links=((1, port, 2, 0),))
        topology(attached)
    assert len(pbt.conjugated_sampling_topology_cache) == 32
    assert topology(group) is not free


def test_load_rotamer_parents_accepts_empty_conformer():
    parents = np.zeros((1, 1), dtype=np.int32)
    n_atoms = np.zeros(1, dtype=np.int32)
    offsets = np.zeros(1, dtype=np.int64)

    compact = _load_rotamer_parents(parents, 0, n_atoms, offsets)

    np.testing.assert_array_equal(compact, np.zeros(1, dtype=np.int32))


def test_load_ig():
    from tests.data import ubiquitin_interaction_graph

    one_body, two_body = ubiquitin_interaction_graph()
    assert len(one_body) == 76
    counts = [one_body[str(i + 1)].shape[0] for i in range(76)]
    for i, rows in enumerate(counts, 1):
        for j, columns in enumerate(counts, 1):
            key = f"{i}-{j}"
            if key in two_body:
                assert two_body[key].shape[:2] == (rows, columns)


def test_chi_atom_table_is_keyed_by_the_atom_each_chi_turns():
    """Chi are not numbered without gaps, so position must not be the key.

    A chi whose fourth atom its third does not move -- one that closes a ring
    -- is left out, since no value written for it could take effect.
    """
    # atom 4 hangs off 3 and atom 8 off 7, but atom 12 hangs off the root
    parent = np.array([0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 0], dtype=np.int32)
    restype = SimpleNamespace(
        torsion_to_uaids={
            "chi1": ((1,), (2,), (3,), (4,)),
            "chi10": ((9,), (10,), (11,), (12,)),
            "chi2": ((5,), (6,), (7,), (8,)),
        },
        rotamer_kinforest=SimpleNamespace(
            kinforest_idx=np.arange(13, dtype=np.int32),
            parent=parent,
        ),
    )
    table = chi4_by_defining_atom([restype], 13)

    # every settable chi sits at the row of its third atom, whatever its number
    np.testing.assert_array_equal(table[0, 3], [1, 2, 3, 4])
    np.testing.assert_array_equal(table[0, 7], [5, 6, 7, 8])
    # chi10 cannot move atom 12, so it gets no row
    assert (table[0, 11] == -1).all()
    assert (table[0, 0] == -1).all()


def test_group_rows_ignore_disabled_padding_and_keep_last_duplicate():
    from tmol_core.pack.conjugated import group_task_rows

    pose = np.array([9, 0, 0, 0, 0])
    block = np.array([9, 1, 0, 1, 0])
    allowed = np.array([False, True, True, True, True])
    mask = np.array([[False, True]])
    kinds = np.array([2, 3, 4, 3, 4])
    assert group_task_rows(pose, block, kinds, allowed, mask) == {(0, 1, 3): 3}
    assert group_task_rows(pose, block, kinds[:4], allowed, mask) == {(0, 1, 3): 3}
    with pytest.raises(IndexError):
        group_task_rows(pose, block, [2, 3], allowed[:1], mask)


@pytest.mark.parametrize("limit,lengths", [(9, [3, 3]), (3, [3, 1]), (1, [1, 1])])
def test_budget_freezes_heavy_chi_before_shallow_protons(limit, lengths):
    import attr

    chis = [
        attr.evolve(sample("chi1"), is_proton=True),
        sample("chi2"),
        attr.evolve(sample("chi3"), is_proton=True),
    ]
    result = budgeted_chi_samples(chis, [1, 0, 4], 1, limit)
    assert tuple(i for i, _ in result) == (0, 2)
    assert [len(cs.samples) for i, cs in result] == lengths
