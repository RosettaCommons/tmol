"""Nonbonded parameter coverage, atom representative mapping and palette reuse."""

import attr
import numpy as np
from numpy.testing import assert_array_equal, assert_equal
import pytest

from tests.data import data_path
from tmol_core.database.elec import CountPairReps, PartialCharges
from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CLASSES

_lj_terms = pytest.mark.parametrize(
    "term", ["ljlk", "lk_ball"], ids=TERM_CLASSES.__getitem__
)


def _residue(restypes, name):
    return next(rt for rt in restypes.residue_types if rt.name == name)


@pytest.fixture
def ala(fresh_default_restype_set):
    return _residue(fresh_default_restype_set, "ALA")


@pytest.fixture
def ala_pose(api, device, fresh_default_restype_set, ala):
    return _pose(api, device, fresh_default_restype_set, [ala])


def _packed(api, device, restypes, blocks):
    return api.PackedBlockTypes.from_restype_list(
        restypes.chem_db, restypes, blocks, device=device
    )


def _pose(api, device, restypes, blocks):
    packed = _packed(api, device, restypes, blocks)
    names = [bt.name for bt in blocks]
    return api.PoseStackBuilder.from_block_type_names(
        packed, [names], [[1] * len(names)]
    )


def _with_scoring(database, **terms):
    return attr.evolve(database, scoring=attr.evolve(database.scoring, **terms))


def _with_charges(database, rows):
    elec = attr.evolve(database.scoring.elec, atom_charge_parameters=tuple(rows))
    return _with_scoring(database, elec=elec)


def _without_ala(database):
    return tuple(
        row
        for row in database.scoring.elec.atom_charge_parameters
        if row.res.partition(":")[0] != "ALA"
    )


def _with_ljlk(database, rows):
    ljlk = attr.evolve(database.scoring.ljlk, atom_type_parameters=tuple(rows))
    return _with_scoring(database, ljlk=ljlk)


def _without_type(database, name):
    rows = database.scoring.ljlk.atom_type_parameters
    return _with_ljlk(database, (row for row in rows if row.name != name))


def _with_hbond(database, **fields):
    return _with_scoring(database, hbond=attr.evolve(database.scoring.hbond, **fields))


def test_missing_residue_charges_raise(backend, default_database, ala):
    missing = _with_charges(default_database, _without_ala(default_database))
    charges = backend.charge_lookup(missing.scoring.elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,N not found"):
        charges(ala)


def test_reused_packed_set_does_not_hide_missing_charges(
    backend, default_database, ala_pose
):
    missing = _with_charges(default_database, _without_ala(default_database))
    valid = backend.prepare_term("elec", default_database)
    valid(ala_pose)
    expected = backend.numpy(ala_pose.packed_block_types.elec_partial_charge).copy()
    with pytest.raises(KeyError, match="ALA,N not found"):
        backend.prepare_term("elec", missing)(ala_pose)
    valid(ala_pose)
    assert_array_equal(
        backend.numpy(ala_pose.packed_block_types.elec_partial_charge), expected
    )


def test_explicit_zero_charges_and_unused_bad_rows_allowed(
    backend, default_database, ala
):
    zero_rows = (
        *_without_ala(default_database),
        *(PartialCharges("ALA", atom.name, 0.0) for atom in ala.atoms),
        PartialCharges("UNUSED", "X", float("nan")),
    )
    elec = _with_charges(default_database, zero_rows).scoring.elec
    assert_array_equal(
        backend.charge_lookup(elec)(ala), np.zeros(len(ala.atoms), dtype=np.float32)
    )


def test_default_water_uses_beta_nov16_partial_charges(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    water = _residue(fresh_default_restype_set, "HOH")
    assert {
        row.atom: row.charge for row in elec.atom_charge_parameters if row.res == "HOH"
    } == {"O": -0.2896, "H1": 0.1448, "H2": 0.1448}
    assert_array_equal(
        backend.charge_lookup(elec)(water),
        np.array([-0.2896, 0.1448, 0.1448], dtype=np.float32),
    )


def test_elec_param_resolver_w_missing_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    cp_rows = elec.atom_cp_reps_parameters
    cp_block = _residue(fresh_default_restype_set, cp_rows[0].res)
    filtered = tuple(
        row for row in cp_rows if row.res.partition(":")[0] != cp_block.name
    )
    assert_array_equal(
        backend.count_pair_reps(
            attr.evolve(elec, atom_cp_reps_parameters=filtered), cp_block
        ),
        np.arange(len(cp_block.atoms), dtype=np.int32),
    )


def test_elec_param_resolver_w_bad_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    cp_rows = elec.atom_cp_reps_parameters
    cp_block = _residue(fresh_default_restype_set, cp_rows[0].res)
    assert "XX" not in cp_block.atom_to_idx
    bad_cp = CountPairReps(res=cp_block.name, atm_inner="XX", atm_outer="C")
    modified = attr.evolve(elec, atom_cp_reps_parameters=(bad_cp, *cp_rows))
    with pytest.raises(KeyError) as err:
        backend.count_pair_reps(modified, cp_block)
    assert str(err.value) == f"'Invalid elec cp mapping: {cp_block.name} C->XX'"


def test_elec_param_resolver_w_missing_partial_charge_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    first = elec.atom_charge_parameters[0]
    block = _residue(fresh_default_restype_set, first.res)
    modified = attr.evolve(elec, atom_charge_parameters=elec.atom_charge_parameters[1:])
    charges = backend.charge_lookup(modified)
    with pytest.raises(KeyError) as err:
        charges(block)
    assert (
        str(err.value) == f"'Elec charge for atom {first.res},{first.atom} not found'"
    )


def test_missing_applicable_charge_raises_instead_of_nan(
    backend, default_database, ala
):
    rows = tuple(
        row
        for row in default_database.scoring.elec.atom_charge_parameters
        if not (row.res == "ALA" and row.atom == "CB")
    ) + (
        PartialCharges("ALA:nterm", "CB", 0.2),
    )
    lookup = backend.charge_lookup(_with_charges(default_database, rows).scoring.elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,CB not found"):
        lookup(ala)


@pytest.mark.parametrize("charge", [float("nan"), float("inf"), -float("inf"), 1e100])
def test_used_nonfinite_charge_rejected(backend, default_database, ala_pose, charge):
    rows = (
        attr.evolve(r, charge=charge) if r.res == "ALA" and r.atom == "CB" else r
        for r in default_database.scoring.elec.atom_charge_parameters
    )
    prepare = backend.prepare_term("elec", _with_charges(default_database, rows))
    with pytest.raises(ValueError, match="ALA.*CB.*non-finite"):
        prepare(ala_pose)


@pytest.mark.jax_only
def test_ljlk_tables_use_32_bit_indices(backend, default_database, ala_pose):
    state = backend.prepare_term("ljlk", default_database)(ala_pose)
    assert all(p.dtype != np.int64 for p in state.parameters)


def test_exact_combined_variant_charge_precedes_single_patch(
    backend, default_database, fresh_default_restype_set, ala
):
    combined = next(
        rt
        for rt in fresh_default_restype_set.residue_types
        if rt.base_name == "ALA" and set(rt.name.split(":")[1:]) == {"nterm", "cterm"}
    )
    extended = attr.evolve(combined, name=combined.name + ":other")
    base_elec = default_database.scoring.elec
    kept_charges = tuple(
        row
        for row in base_elec.atom_charge_parameters
        if not (row.res.startswith("ALA") and row.atom == "CB")
    )
    elec = attr.evolve(
        base_elec,
        atom_charge_parameters=kept_charges
        + (
            PartialCharges("ALA", "CB", 0.1),
            PartialCharges("ALA:nterm", "CB", 0.2),
            PartialCharges(combined.name, "CB", 0.7),
        ),
        atom_cp_reps_parameters=base_elec.atom_cp_reps_parameters
        + (
            CountPairReps("ALA:nterm", "CB", "CA"),
            CountPairReps(combined.name, "CB", "N"),
        ),
    )
    lookup = backend.charge_lookup(elec)
    for rt, expected, rep in (
        (combined, 0.7, "N"),
        (extended, 0.2, "CA"),
        (ala, 0.1, "CB"),
    ):
        cb_idx = rt.atom_to_idx["CB"]
        assert lookup(rt)[cb_idx] == np.float32(expected)
        assert backend.count_pair_reps(elec, rt)[cb_idx] == rt.atom_to_idx[rep]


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
    bad_val = {"nan": float("nan"), "inf": float("inf"), "float32_overflow": 1e100}.get(
        defect
    )
    rows = [
        attr.evolve(row, **{field: bad_val}) if row.name == "CH3" else row
        for row in default_database.scoring.ljlk.atom_type_parameters
        if not (row.name == "CH3" and defect == "missing")
    ]
    database = _with_ljlk(default_database, rows)
    with pytest.raises(ValueError, match=f"ALA.*CB.*CH3.*{field}"):
        backend.prepare_term(term, database)(ala_pose)


@_lj_terms
def test_empty_ljlk_table_rejected(backend, default_database, ala_pose, term):
    with pytest.raises(ValueError, match="ALA.*CB.*CH3.*lj_radius"):
        backend.prepare_term(term, _with_ljlk(default_database, ()))(ala_pose)


@_lj_terms
def test_reused_packed_set_does_not_hide_incomplete_ljlk_type(
    backend, default_database, ala_pose, term
):
    backend.prepare_term(term, default_database)(ala_pose)
    incomplete = _without_type(default_database, "CH3")
    with pytest.raises(ValueError, match="ALA.*CB.*CH3"):
        backend.prepare_term(term, incomplete)(ala_pose)
    backend.prepare_term(term, default_database)(ala_pose)


@_lj_terms
def test_unused_incomplete_ljlk_type_allowed(
    api, backend, device, default_database, fresh_default_restype_set, ala, term
):
    vrt = _residue(fresh_default_restype_set, "VRT")
    arg = _residue(fresh_default_restype_set, "ARG")
    pose = _pose(api, device, fresh_default_restype_set, [ala, vrt])
    prepare = backend.prepare_term(term, _without_type(default_database, "CH2"))
    prepare(pose)
    packed = _packed(api, device, fresh_default_restype_set, [ala, vrt, arg])
    with_arg = pose.replace(packed_block_types=packed)
    with pytest.raises(ValueError, match="ARG.*CB.*CH2.*lj_radius"):
        prepare(with_arg)
    prepare(pose)


def _hbond_annotations(backend, database, pbt, *, pack):
    if backend.framework == "jax":
        from tmol_jax.score.terms import prepare_hbond_metadata

        return prepare_hbond_metadata(pbt, database)

    from tmol.score.hbond._hbond_dependent_term import HBondDependentTerm

    term = HBondDependentTerm(database, device=backend.device)
    blocks = []
    for block in pbt.active_block_types:
        term.setup_block_type(block)
        assert hasattr(block, "hbbt_params")
        blocks.append(block.hbbt_params)
    if not pack:
        return blocks, None
    term.setup_packed_block_types(pbt)
    return blocks, attr.asdict(pbt.hbpbt_params, recurse=False)


@pytest.mark.parametrize("stage", ["blocks", "packed", "reuse"])
def test_hbond_annotations(backend, default_database, pbt, stage):
    blocks, packed = _hbond_annotations(
        backend, default_database, pbt, pack=stage != "blocks"
    )
    for block, params in zip(pbt.active_block_types, blocks, strict=True):
        assert params.is_hydrogen.shape == (block.n_atoms,)
    if stage == "blocks":
        return
    if stage == "reuse":
        again, cached = _hbond_annotations(backend, default_database, pbt, pack=True)
        assert all(prev is curr for prev, curr in zip(blocks, again, strict=True))
        assert all(cached[field] is value for field, value in packed.items())
    for field, values in packed.items():
        for row, block in zip(to_numpy(values), blocks, strict=True):
            expected = getattr(block, field)
            assert_equal(row[: len(expected)], expected)


def test_serine_hbond_tiles(backend, default_database, fresh_default_restype_set, api):
    ser = _residue(fresh_default_restype_set, "SER")
    pbt = _packed(api, backend.device, fresh_default_restype_set, [ser])
    (params,), _ = _hbond_annotations(backend, default_database, pbt, pack=False)
    for counts in (params.tile_n_donH, params.tile_n_don_hvy, params.tile_n_acc):
        assert_equal(np.array([2], dtype=np.int32), counts)

    def tile(first, second):
        expected = np.full((1, 32), -1, dtype=np.int32)
        expected[0, :2] = first, second
        return expected

    atom = ser.atom_to_idx
    donors = tile(atom["N"], atom["OG"])
    assert_equal(tile(atom["H"], atom["HG"]), params.tile_donH_inds)
    assert_equal(donors, params.tile_don_hvy_inds)
    assert_equal(donors, params.tile_donH_hvy_inds)
    assert_equal(tile(0, 0), params.tile_which_donH_of_donH_hvy)
    assert_equal(tile(atom["O"], atom["OG"]), params.tile_acc_inds)
    assert_equal(tile(0, 1), params.tile_acceptor_n_attached_H)


@pytest.mark.parametrize(
    "field,value",
    [("c_0", float("nan")), ("xmin", float("inf")), ("min_val", -float("inf"))],
)
def test_nonfinite_referenced_polynomial_rejected(
    backend, default_database, ala_pose, field, value
):
    hb = default_database.scoring.hbond
    name = hb.pair_parameters[0].AHdist
    polys = tuple(
        attr.evolve(poly, **{field: value}) if poly.name == name else poly
        for poly in hb.polynomial_parameters
    )
    bad = _with_hbond(default_database, polynomial_parameters=polys)
    with pytest.raises(ValueError, match=f"HBond polynomial.*{name}.*non-finite"):
        backend.prepare_term("hbond", bad)(ala_pose)


@pytest.mark.parametrize("kind", ["donor", "acceptor"])
@pytest.mark.parametrize("value", [float("nan"), 1e100])
def test_nonfinite_family_weight_rejected(
    backend, default_database, ala_pose, kind, value
):
    key = kind + "_type_params"
    rows = getattr(default_database.scoring.hbond, key)
    bad = _with_hbond(
        default_database, **{key: (attr.evolve(rows[0], weight=value), *rows[1:])}
    )
    with pytest.raises(ValueError, match=f"HBond {kind}.*{rows[0].name}.*non-finite"):
        backend.prepare_term("hbond", bad)(ala_pose)


@pytest.mark.parametrize("kind", ["donor_type", "acceptor_type", "AHdist"])
def test_unknown_pair_reference_is_actionable(
    backend, default_database, ala_pose, kind
):
    pairs = default_database.scoring.hbond.pair_parameters
    bad = _with_hbond(
        default_database,
        pair_parameters=(attr.evolve(pairs[0], **{kind: "UNREGISTERED"}), *pairs[1:]),
    )
    with pytest.raises(ValueError, match="HBond.*UNREGISTERED"):
        backend.prepare_term("hbond", bad)(ala_pose)


def _pair_parameters(backend, chemical, hb):
    if backend.framework == "jax":
        from tmol_core.scoring.hbond import hbond_pair_parameters

        params = hbond_pair_parameters(chemical, hb)
        return params.donor_names, params.acceptor_names, params.polynomials
    from tmol.score.hbond._params import HBondParamResolver

    result = HBondParamResolver.from_database(chemical, hb, backend.device)
    polynomials = {
        kind: np.concatenate(
            [to_numpy(x) for x in (poly.range, poly.bound, poly.coeffs)], axis=-1
        )
        for kind in ("AHdist", "cosBAH", "cosAHD")
        for poly in (getattr(result.pair_params, kind),)
    }
    return (
        tuple(result.donor_type_index),
        tuple(result.acceptor_type_index),
        polynomials,
    )


def _compact_parameters(backend, chemical, hb):
    if backend.framework == "jax":
        from tmol_core.scoring.hbond import native_hbond_parameters

        tables = native_hbond_parameters(chemical, hb)
        return tables["pair_poly_table"], tables["global_param_table"]
    from tmol.score.hbond._params import CompactedHBondDatabase

    tables = CompactedHBondDatabase.from_database(chemical, hb, backend.device)
    return to_numpy(tables.pair_poly_table), to_numpy(tables.global_param_table)


def test_default_water_uses_beta_nov16_ljlk_parameters(default_database):
    params = {
        row.name: row for row in default_database.scoring.ljlk.atom_type_parameters
    }
    owat, hwat = params["Owat"], params["Hwat"]
    assert (owat.lj_radius, owat.lj_wdepth, owat.lk_dgfree) == (
        1.542743,
        0.161947,
        -4.5480,
    )
    assert (hwat.lj_radius, hwat.lj_wdepth) == (0.901681, 0.01)


def test_score_function_registers_hbond_term(default_database, api, device, backend):
    sfxn = api.ScoreFunction(default_database, device=device)
    sfxn.set_weight(api.ScoreType.hbond, 1.0)
    assert len(sfxn.all_terms()) == 1
    assert isinstance(sfxn.all_terms()[0], backend.term_classes().HBondEnergyTerm)


def test_default_hbond_database_covers_every_declared_pair(default_database):
    hbdb = default_database.scoring.hbond
    listed = {(p.donor_type, p.acceptor_type) for p in hbdb.pair_parameters}
    missing = [
        (d.name, a.name)
        for d in hbdb.donor_type_params
        for a in hbdb.acceptor_type_params
        if (d.name, a.name) not in listed
    ]
    assert not missing, f"pairs with no polynomials: {missing}"


def test_default_hbond_polynomials_are_finite(default_database, backend):
    _, _, polys = _pair_parameters(
        backend, default_database.chemical, default_database.scoring.hbond
    )
    assert all(np.isfinite(polys[k]).all() for k in ("AHdist", "cosBAH", "cosAHD"))


def test_unknown_atom_type_sentinel(default_database, backend):
    if backend.framework == "torch":
        from tmol.score.ljlk._params import LJLKParamResolver

        resolver = LJLKParamResolver.from_database(
            default_database.chemical, default_database.scoring.ljlk, backend.device
        )
        assert resolver.atom_type_index.isna()[-1]
        radius = resolver.type_params.lj_radius[-1].cpu().item()
    else:
        from tmol_core.scoring.atom_types import atom_type_parameters
        from tmol_core.scoring.ljlk import ljlk_type_parameters

        names, flags = atom_type_parameters(default_database.chemical.atom_types)
        table = ljlk_type_parameters(names, default_database.scoring.ljlk)
        assert table.names[-1] is None
        radius = table.fields(flags)["lj_radius"][-1]
    assert np.isnan(radius)


def test_an_acceptor_without_a_base_has_finite_gradients(backend, api, device):
    structure = api.atom_array_from_file(
        data_path("sweep_regressions", "oxygen_acceptor_1mbo.cif.zst")
    )
    pose, ctx = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        return_context=True,
        optimize_hydrogens=False,
    )
    assert any(
        bt.name.startswith("OXY") for bt in pose.packed_block_types.active_block_types
    )
    sfxn = api.ScoreFunction(ctx.parameter_database, device=device)
    sfxn.set_weight(api.ScoreType.hbond, 1.0)
    _, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(grad).all()
    assert np.isfinite(to_numpy(api.run_cart_min(pose, sfxn).coords)).all()


@pytest.mark.parametrize(
    "resolver",
    [_pair_parameters, _compact_parameters],
    ids=["HBondParamResolver", "CompactedHBondDatabase"],
)
def test_missing_declared_pair_rejected(default_database, backend, resolver):
    hb = default_database.scoring.hbond
    missing = hb.pair_parameters[0]
    hb = attr.evolve(hb, pair_parameters=hb.pair_parameters[1:])
    match = f"Missing HBond pair.*{missing.donor_type}.*{missing.acceptor_type}"
    with pytest.raises(ValueError, match=match):
        resolver(backend, default_database.chemical, hb)


def _empty_hbond_family(default_database, empty):
    hb = default_database.scoring.hbond
    fields = dict(pair_parameters=(), polynomial_parameters=())
    for kind in (["donor", "acceptor"] if empty == "both" else [empty]):
        fields[kind + "_type_params"] = ()
        fields[kind + "_atom_types"] = ()
        fields[kind + "_type_mapper"] = (
            getattr(hb, kind + "_type_mapper").iloc[:0].copy()
        )
    return attr.evolve(hb, **fields)


@pytest.mark.parametrize("empty", ["donor", "acceptor", "both"])
def test_empty_hbond_family_does_not_require_polynomials(
    default_database, backend, empty
):
    empty_hb = _empty_hbond_family(default_database, empty)
    _, _, polys = _pair_parameters(backend, default_database.chemical, empty_hb)
    assert polys["AHdist"][..., 4:].size == 0
    poly, params = _compact_parameters(backend, default_database.chemical, empty_hb)
    assert poly.size == 0 and np.isfinite(params).all()


@pytest.mark.parametrize("empty", ["donor", "acceptor", "both"])
def test_empty_hbond_family_scores_zero(default_database, backend, ubiquitin, empty):
    database = _with_scoring(
        default_database, hbond=_empty_hbond_family(default_database, empty)
    )
    pose = ubiquitin()
    energy, grad = backend.scorer_value_and_grad(
        backend.term_renderer("hbond", database, pose)(), pose.coords
    )
    assert np.count_nonzero(energy) == 0 and np.count_nonzero(grad) == 0


def test_last_pair_and_polynomial_definition_wins(default_database, backend):
    hb = default_database.scoring.hbond
    first = hb.pair_parameters[0]
    poly = next(p for p in hb.polynomial_parameters if p.name == first.AHdist)
    rep = attr.evolve(poly, name="replacement", c_0=0.123456789123)
    hb = attr.evolve(
        hb,
        pair_parameters=(*hb.pair_parameters, attr.evolve(first, AHdist=rep.name)),
        polynomial_parameters=(
            *hb.polynomial_parameters,
            attr.evolve(rep, c_0=99.0),
            rep,
        ),
    )
    donors, acceptors, polys = _pair_parameters(backend, default_database.chemical, hb)
    row = polys["AHdist"][
        donors.index(first.donor_type), acceptors.index(first.acceptor_type)
    ]
    assert row[-1] == rep.c_0
    assert_array_equal(row[:2], [rep.xmin, rep.xmax])


@pytest.mark.parametrize(
    "term",
    ["base", "hbond", "ljlk", "lk_ball"],
    ids=[
        "AtomTypeDependentTerm",
        *(TERM_CLASSES[k] for k in ("hbond", "ljlk", "lk_ball")),
    ],
)
def test_used_unregistered_chemical_type_rejected(
    default_database, backend, ala, ala_pose, term
):
    chemical = default_database.chemical
    atoms = tuple(a for a in chemical.atom_types if a.name != "CH3")
    database = attr.evolve(
        default_database, chemical=attr.evolve(chemical, atom_types=atoms)
    )
    with pytest.raises(ValueError, match="ALA.*CB.*CH3"):
        if backend.framework == "torch":
            from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm

            cls = (
                AtomTypeDependentTerm
                if term == "base"
                else getattr(backend.term_classes(), TERM_CLASSES[term])
            )
            cls(database, device=backend.device).setup_block_type(ala)
        elif term == "base":
            from tmol_core.scoring.atom_types import (
                atom_type_parameters,
                block_type_indices,
            )

            names, _ = atom_type_parameters(atoms)
            block_type_indices(names, ala)
        else:
            backend.prepare_term(term, database)(ala_pose)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_pose_total_matches_precise_sum_of_block_pairs(
    api, backend, device, requires_grad
):
    pose, context = api.pose_stack_from_file(
        data_path("covalent_fixtures", "nglycan_tree_1ax2.cif"),
        device=device,
        prepare_ligands=True,
        ligand_seed=20250828,
        optimize_hydrogens=False,
        return_context=True,
    )
    database, is_torch = context.parameter_database, backend.framework == "torch"
    if is_torch:
        from tests.scientific.execution import setup_torch_term

        term = setup_torch_term("LJLKEnergyTerm", database, pose)
        whole = term.render_whole_pose_scoring_module(pose)
        pairs = term.render_block_pair_scoring_module(pose)
    else:
        whole = backend.term_renderer("ljlk", database, pose)()
        pairs = backend.term_renderer("ljlk", database, pose, block_pairs=True)()

    def score(module, coords):
        if not is_torch and requires_grad:
            return backend.module.vjp(module, coords)[0]
        return module(coords)

    cuda = backend.requested_device == "cuda"
    with backend.double_precision():
        for dtype in ([np.float32, np.float64] if cuda else [np.float32]):
            coords = (
                pose.coords
                if dtype == np.float32
                else backend.array(to_numpy(pose.coords), dtype)
            )
            if is_torch:
                coords = coords.detach().requires_grad_(requires_grad)
            blocks = score(pairs, coords)
            expected = (
                blocks.double().sum(dim=(-1, -2))
                if is_torch
                else blocks.sum(axis=(-1, -2), dtype=np.float64)
            )
            actual = score(whole, coords)
            rtol = 1e-5 if cuda and dtype == np.float32 else np.finfo(np.float32).eps
            if is_torch:
                backend.module.testing.assert_close(
                    actual, expected, rtol=rtol, atol=0, check_dtype=False
                )
            else:
                backend.assert_close(actual.astype(np.float64), expected, rtol=rtol)
