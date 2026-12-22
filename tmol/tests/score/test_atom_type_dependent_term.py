import torch
import attr
import numpy

from tmol import PackedBlockTypes
from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score._chemical_database import AtomTypeParamResolver


def test_atom_type_parameters_are_cached(default_database, torch_device):
    first = AtomTypeParamResolver.from_database(default_database.chemical, torch_device)
    second = AtomTypeParamResolver.from_database(
        default_database.chemical, torch_device
    )
    assert first is second


def test_setup_block_type(fresh_default_restype_set, default_database, torch_device):
    rt_list = fresh_default_restype_set.residue_types
    atdt = AtomTypeDependentTerm(default_database, device=torch_device)
    for rt in rt_list:
        atdt.setup_block_type(rt)
        assert hasattr(rt, "atom_types")
        assert hasattr(rt, "heavy_atom_inds")


def test_store_atom_types_in_packed_residue_types(
    default_database, fresh_default_restype_set, torch_device
):
    pbt = PackedBlockTypes.from_restype_list(
        default_database.chemical,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=torch_device,
    )

    atdt = AtomTypeDependentTerm(default_database, device=torch_device)
    atdt.setup_packed_block_types(pbt)

    assert hasattr(pbt, "atom_types")
    assert pbt.atom_types.shape == (pbt.n_types, pbt.max_n_atoms)
    assert pbt.atom_types.dtype == torch.int32
    assert pbt.atom_types.device == torch_device

    _check_atom_tables(atdt, pbt, default_database)


def _check_atom_tables(term, pbt, database):
    elements = {at.name: at.element for at in database.chemical.atom_types}
    indices = pbt.atom_types.cpu().numpy()
    heavy = pbt.heavy_atom_inds.cpu().numpy()
    counts = pbt.n_heavy_atoms.cpu().numpy()
    for i, rt in enumerate(pbt.active_block_types):
        expected = term.atom_type_index.get_indexer([a.atom_type for a in rt.atoms])
        non_h = [j for j, a in enumerate(rt.atoms) if elements[a.atom_type] != "H"]
        numpy.testing.assert_array_equal(rt.atom_types, expected)
        numpy.testing.assert_array_equal(rt.heavy_atom_inds, non_h)
        numpy.testing.assert_array_equal(
            numpy.flatnonzero(term.np_is_heavyatom[expected]), non_h
        )
        numpy.testing.assert_array_equal(indices[i, : rt.n_atoms], expected)
        assert numpy.all(indices[i, rt.n_atoms :] == -1)
        assert counts[i] == len(non_h)
        numpy.testing.assert_array_equal(heavy[i, : counts[i]], non_h)
        assert numpy.all(heavy[i, counts[i] :] == -1)


def test_new_packed_set_uses_current_resolver_for_shared_blocks(
    default_database, fresh_default_restype_set, torch_device
):
    original = AtomTypeDependentTerm(default_database, device=torch_device)
    restypes = fresh_default_restype_set.residue_types
    for rt in restypes:
        original.setup_block_type(rt)
    reversed_database = attr.evolve(
        default_database,
        chemical=attr.evolve(
            default_database.chemical,
            atom_types=tuple(reversed(default_database.chemical.atom_types)),
        ),
    )
    current = AtomTypeDependentTerm(reversed_database, device=torch_device)
    pbt = PackedBlockTypes.from_restype_list(
        reversed_database.chemical,
        fresh_default_restype_set,
        restypes,
        device=torch_device,
    )
    current.setup_packed_block_types(pbt)
    _check_atom_tables(current, pbt, reversed_database)


def test_reused_blocks_and_packed_set_follow_order_and_element_changes(
    default_database, fresh_default_restype_set, torch_device
):
    altered = attr.evolve(
        default_database,
        chemical=attr.evolve(
            default_database.chemical,
            atom_types=tuple(
                attr.evolve(a, element="H") if a.name == "CH2" else a
                for a in reversed(default_database.chemical.atom_types)
            ),
        ),
    )
    pbt = PackedBlockTypes.from_restype_list(
        default_database.chemical,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=torch_device,
    )
    databases = (default_database, altered)
    terms = [AtomTypeDependentTerm(db, device=torch_device) for db in databases]
    for state in (0, 1, 0, 1):
        term = terms[state]
        term.setup_packed_block_types(pbt)
        _check_atom_tables(term, pbt, databases[state])
