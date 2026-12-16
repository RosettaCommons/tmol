"""Charge coverage, atom representative mapping and reuse of a packed palette."""

import attr
import numpy as np
import pytest

from tmol_core.database.elec import CountPairReps, PartialCharges


def _residue(restypes, name):
    return next(rt for rt in restypes.residue_types if rt.name == name)


@pytest.fixture
def ala(fresh_default_restype_set):
    return _residue(fresh_default_restype_set, "ALA")


@pytest.fixture
def ala_pose(api, device, default_database, fresh_default_restype_set, ala):
    packed = api.PackedBlockTypes.from_restype_list(
        default_database.chemical, fresh_default_restype_set, [ala], device=device
    )
    return api.PoseStackBuilder.from_block_type_names(packed, [["ALA"]], [[1]])


def _with_charges(database, rows):
    elec = attr.evolve(database.scoring.elec, atom_charge_parameters=tuple(rows))
    return attr.evolve(database, scoring=attr.evolve(database.scoring, elec=elec))


def _without_ala(database):
    return tuple(
        r
        for r in database.scoring.elec.atom_charge_parameters
        if r.res.partition(":")[0] != "ALA"
    )


def test_missing_residue_charges_raise(backend, default_database, ala):
    missing = _with_charges(default_database, _without_ala(default_database))
    charges = backend.charge_lookup(missing.scoring.elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,N not found"):
        charges(ala)


@pytest.mark.parametrize("charge", [float("nan"), float("inf"), -float("inf"), 1e100])
def test_used_nonfinite_charge_rejected(backend, default_database, ala_pose, charge):
    rows = (
        attr.evolve(r, charge=charge) if r.res == "ALA" and r.atom == "CB" else r
        for r in default_database.scoring.elec.atom_charge_parameters
    )
    prepare = backend.prepare_elec(_with_charges(default_database, rows))
    with pytest.raises(ValueError, match="ALA.*CB.*non-finite"):
        prepare(ala_pose)


def test_reused_packed_set_does_not_hide_missing_charges(
    backend, default_database, ala_pose
):
    valid = backend.prepare_elec(default_database)
    valid(ala_pose)
    expected = backend.numpy(ala_pose.packed_block_types.elec_partial_charge).copy()
    missing = _with_charges(default_database, _without_ala(default_database))
    with pytest.raises(KeyError, match="ALA,N not found"):
        backend.prepare_elec(missing)(ala_pose)
    valid(ala_pose)
    np.testing.assert_array_equal(
        backend.numpy(ala_pose.packed_block_types.elec_partial_charge), expected
    )


def test_explicit_zero_charges_and_unused_bad_rows_allowed(
    backend, default_database, ala
):
    rows = (
        *_without_ala(default_database),
        *(PartialCharges("ALA", a.name, 0.0) for a in ala.atoms),
        PartialCharges("UNUSED", "X", float("nan")),
    )
    charges = backend.charge_lookup(_with_charges(default_database, rows).scoring.elec)
    np.testing.assert_array_equal(
        charges(ala), np.zeros(len(ala.atoms), dtype=np.float32)
    )


def test_default_water_uses_beta_nov16_partial_charges(
    backend, default_database, fresh_default_restype_set
):
    water = _residue(fresh_default_restype_set, "HOH")
    elec = default_database.scoring.elec
    rows = {r.atom: r.charge for r in elec.atom_charge_parameters if r.res == "HOH"}
    assert rows == {"O": -0.2896, "H1": 0.1448, "H2": 0.1448}
    np.testing.assert_array_equal(
        backend.charge_lookup(elec)(water),
        np.array([-0.2896, 0.1448, 0.1448], dtype=np.float32),
    )


def test_elec_param_resolver_w_missing_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    rows = elec.atom_cp_reps_parameters
    block = _residue(fresh_default_restype_set, rows[0].res)
    rest = tuple(row for row in rows if row.res.partition(":")[0] != block.name)
    modified = attr.evolve(elec, atom_cp_reps_parameters=rest)
    np.testing.assert_array_equal(
        backend.count_pair_reps(modified, block),
        np.arange(len(block.atoms), dtype=np.int32),
    )


def test_elec_param_resolver_w_bad_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    rows = elec.atom_cp_reps_parameters
    block = _residue(fresh_default_restype_set, rows[0].res)
    assert "XX" not in block.atom_to_idx
    bad = CountPairReps(res=block.name, atm_inner="XX", atm_outer="C")
    modified = attr.evolve(elec, atom_cp_reps_parameters=(bad, *rows))
    with pytest.raises(KeyError) as error:
        backend.count_pair_reps(modified, block)
    assert str(error.value) == f"'Invalid elec cp mapping: {block.name} C->XX'"


def test_elec_param_resolver_w_missing_partial_charge_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    first = elec.atom_charge_parameters[0]
    block = _residue(fresh_default_restype_set, first.res)
    modified = attr.evolve(elec, atom_charge_parameters=elec.atom_charge_parameters[1:])
    charges = backend.charge_lookup(modified)
    with pytest.raises(KeyError) as error:
        charges(block)
    assert (
        str(error.value) == f"'Elec charge for atom {first.res},{first.atom} not found'"
    )


def test_exact_combined_variant_charge_precedes_single_patch(
    backend, default_database, fresh_default_restype_set, ala
):
    combined = next(
        r
        for r in fresh_default_restype_set.residue_types
        if r.base_name == "ALA" and set(r.name.split(":")[1:]) == {"nterm", "cterm"}
    )
    # An extra patch must not inherit a less-specific combined charge row.
    extended = attr.evolve(combined, name=combined.name + ":other")
    rows = (
        PartialCharges("ALA", "CB", 0.1),
        PartialCharges("ALA:nterm", "CB", 0.2),
        PartialCharges(combined.name, "CB", 0.7),
    )
    elec = attr.evolve(
        default_database.scoring.elec,
        atom_charge_parameters=tuple(
            r
            for r in default_database.scoring.elec.atom_charge_parameters
            if not (r.res.startswith("ALA") and r.atom == "CB")
        )
        + rows,
        atom_cp_reps_parameters=default_database.scoring.elec.atom_cp_reps_parameters
        + (
            CountPairReps("ALA:nterm", "CB", "CA"),
            CountPairReps(combined.name, "CB", "N"),
        ),
    )
    lookup = backend.charge_lookup(elec)
    for rt, expected in ((combined, 0.7), (extended, 0.2), (ala, 0.1)):
        charges = lookup(rt)
        assert charges[rt.atom_to_idx["CB"]] == np.float32(expected)
    for rt, representative in ((combined, "N"), (extended, "CA"), (ala, "CB")):
        mapping = backend.count_pair_reps(elec, rt)
        assert mapping[rt.atom_to_idx["CB"]] == rt.atom_to_idx[representative]


def test_missing_applicable_charge_raises_instead_of_nan(
    backend, default_database, ala
):
    elec = attr.evolve(
        default_database.scoring.elec,
        atom_charge_parameters=tuple(
            row
            for row in default_database.scoring.elec.atom_charge_parameters
            if not (row.res == "ALA" and row.atom == "CB")
        )
        + (PartialCharges("ALA:nterm", "CB", 0.2),),
    )
    lookup = backend.charge_lookup(elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,CB not found"):
        lookup(ala)
