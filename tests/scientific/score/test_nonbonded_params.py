"""Nonbonded parameter coverage, atom representative mapping and palette reuse."""

import attr
import numpy as np
import pytest

from tests.data import tile_examples
from tmol_core.database.elec import CountPairReps, PartialCharges
from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CLASSES
from tmol_core.scoring.tiling import tile_subset_indices


def _residue(restypes, name):
    return next(rt for rt in restypes.residue_types if rt.name == name)


@pytest.fixture
def ala(fresh_default_restype_set):
    return _residue(fresh_default_restype_set, "ALA")


@pytest.fixture
def ala_pose(api, device, fresh_default_restype_set, ala):
    return _pose(api, device, fresh_default_restype_set, [ala])


def _pose(api, device, restypes, blocks):
    packed = api.PackedBlockTypes.from_restype_list(
        restypes.chem_db, restypes, blocks, device=device
    )
    names = [bt.name for bt in blocks]
    return api.PoseStackBuilder.from_block_type_names(
        packed, [names], [[1] * len(names)]
    )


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
    prepare = backend.prepare_term("elec", _with_charges(default_database, rows))
    with pytest.raises(ValueError, match="ALA.*CB.*non-finite"):
        prepare(ala_pose)


def test_reused_packed_set_does_not_hide_missing_charges(
    backend, default_database, ala_pose
):
    valid = backend.prepare_term("elec", default_database)
    valid(ala_pose)
    expected = backend.numpy(ala_pose.packed_block_types.elec_partial_charge).copy()
    missing = _with_charges(default_database, _without_ala(default_database))
    with pytest.raises(KeyError, match="ALA,N not found"):
        backend.prepare_term("elec", missing)(ala_pose)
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


_lj_terms = pytest.mark.parametrize(
    "term", ["ljlk", "lk_ball"], ids=TERM_CLASSES.__getitem__
)


def _with_ljlk(database, rows):
    ljlk = attr.evolve(database.scoring.ljlk, atom_type_parameters=tuple(rows))
    return attr.evolve(database, scoring=attr.evolve(database.scoring, ljlk=ljlk))


def _without_type(database, name):
    rows = database.scoring.ljlk.atom_type_parameters
    return _with_ljlk(database, (row for row in rows if row.name != name))


@_lj_terms
@pytest.mark.parametrize(
    "defect,field",
    [("missing", "lj_radius"), ("inf", "lj_radius"), ("float32_overflow", "lj_radius")]
    + [
        ("nan", f)
        for f in ("lj_radius", "lj_wdepth", "lk_dgfree", "lk_lambda", "lk_volume")
    ],
)
def test_used_incomplete_ljlk_type_rejected(
    backend, default_database, ala_pose, term, defect, field
):
    def transform(rows):
        for row in rows:
            if row.name != "CH3":
                yield row
            elif defect != "missing":
                value = {
                    "nan": float("nan"),
                    "inf": float("inf"),
                    "float32_overflow": 1e100,
                }[defect]
                yield attr.evolve(row, **{field: value})

    rows = transform(default_database.scoring.ljlk.atom_type_parameters)
    database = _with_ljlk(default_database, rows)
    with pytest.raises(ValueError, match=f"ALA.*CB.*CH3.*{field}"):
        backend.prepare_term(term, database)(ala_pose)


@_lj_terms
def test_empty_ljlk_table_reports_used_atoms(backend, default_database, ala_pose, term):
    with pytest.raises(ValueError, match="ALA.*CB.*CH3.*lj_radius"):
        backend.prepare_term(term, _with_ljlk(default_database, ()))(ala_pose)


@_lj_terms
def test_cached_packed_annotation_does_not_hide_missing_parameters(
    backend, default_database, ala_pose, term
):
    backend.prepare_term(term, default_database)(ala_pose)
    incomplete = _without_type(default_database, "CH3")
    with pytest.raises(ValueError, match="ALA.*CB.*CH3"):
        backend.prepare_term(term, incomplete)(ala_pose)
    # A failed validation must not poison the original configuration.
    backend.prepare_term(term, default_database)(ala_pose)


@_lj_terms
def test_unused_missing_parameters_and_zero_virtual_parameters_allowed(
    api, backend, device, default_database, fresh_default_restype_set, ala, term
):
    vrt = _residue(fresh_default_restype_set, "VRT")
    pose = _pose(api, device, fresh_default_restype_set, [ala, vrt])
    backend.prepare_term(term, _without_type(default_database, "CH2"))(pose)


def _prepare_hbond(backend, database, pose, hb):
    db = attr.evolve(database, scoring=attr.evolve(database.scoring, hbond=hb))
    backend.prepare_term("hbond", db)(pose)


@pytest.mark.parametrize(
    "field,value",
    [("c_0", float("nan")), ("xmin", float("inf")), ("min_val", -float("inf"))],
)
def test_nonfinite_referenced_polynomial_rejected(
    backend, default_database, ala_pose, field, value
):
    hb = default_database.scoring.hbond
    name = hb.pair_parameters[0].AHdist
    hb = attr.evolve(
        hb,
        polynomial_parameters=tuple(
            attr.evolve(p, **{field: value}) if p.name == name else p
            for p in hb.polynomial_parameters
        ),
    )
    with pytest.raises(ValueError, match=f"HBond polynomial.*{name}.*non-finite"):
        _prepare_hbond(backend, default_database, ala_pose, hb)


@pytest.mark.parametrize("kind", ["donor", "acceptor"])
@pytest.mark.parametrize("value", [float("nan"), 1e100])
def test_nonfinite_family_weight_rejected(
    backend, default_database, ala_pose, kind, value
):
    hb = default_database.scoring.hbond
    key = kind + "_type_params"
    rows = getattr(hb, key)
    hb = attr.evolve(hb, **{key: (attr.evolve(rows[0], weight=value), *rows[1:])})
    with pytest.raises(ValueError, match=f"HBond {kind}.*{rows[0].name}.*non-finite"):
        _prepare_hbond(backend, default_database, ala_pose, hb)


@pytest.mark.parametrize("kind", ["donor_type", "acceptor_type", "AHdist"])
def test_unknown_pair_reference_is_actionable(
    backend, default_database, ala_pose, kind
):
    hb = default_database.scoring.hbond
    hb = attr.evolve(
        hb,
        pair_parameters=(
            attr.evolve(hb.pair_parameters[0], **{kind: "UNREGISTERED"}),
            *hb.pair_parameters[1:],
        ),
    )
    with pytest.raises(ValueError, match="HBond.*UNREGISTERED"):
        _prepare_hbond(backend, default_database, ala_pose, hb)


@tile_examples([0, 1, 2])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_device_tiles(backend, indices, return_args, limit, padded, counts, dtype):
    with backend.double_precision():
        source = backend.array(indices, dtype)
        values, sizes = tile_subset_indices(source, 8, return_args, limit)
    assert values.device == sizes.device == source.device
    np.testing.assert_array_equal(
        to_numpy(values), np.array(padded, dtype), strict=True
    )
    np.testing.assert_array_equal(to_numpy(sizes), np.array(counts, dtype), strict=True)


@pytest.mark.parametrize("max_entry, n_tiles", [(None, 0), (11, 2)])
def test_empty_tiles(backend, max_entry, n_tiles):
    source = backend.array([], np.int32)
    for return_args in (False, True):
        values, sizes = tile_subset_indices(source, 8, return_args, max_entry)
        assert values.device == sizes.device == source.device
        np.testing.assert_array_equal(
            to_numpy(values), np.full(n_tiles * 8, -1, np.int32), strict=True
        )
        np.testing.assert_array_equal(
            to_numpy(sizes), np.zeros(n_tiles, np.int32), strict=True
        )
