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


def _assert_term_error(backend, term, db, pose, msg, exc=ValueError):
    with pytest.raises(exc, match=msg):
        backend.prepare_term(term, db)(pose)


def _residue(rts, name):
    return next(rt for rt in rts.residue_types if rt.name == name)


@pytest.fixture
def ala(fresh_default_restype_set):
    return _residue(fresh_default_restype_set, "ALA")


@pytest.fixture
def ala_pose(api, device, fresh_default_restype_set, ala):
    return _pose(api, device, fresh_default_restype_set, [ala])


def _packed(api, dev, rts, blocks):
    return api.PackedBlockTypes.from_restype_list(rts.chem_db, rts, blocks, device=dev)


def _pose(api, dev, rts, blocks):
    packed = _packed(api, dev, rts, blocks)
    names = [bt.name for bt in blocks]
    return api.PoseStackBuilder.from_block_type_names(
        packed, [names], [[1] * len(names)]
    )


def _with_scoring(db, term, **kw):
    return attr.evolve(
        db,
        scoring=attr.evolve(
            db.scoring, **{term: attr.evolve(getattr(db.scoring, term), **kw)}
        ),
    )


def _with_charges(db, rows):
    return _with_scoring(db, "elec", atom_charge_parameters=tuple(rows))


def _without_ala(db):
    return tuple(
        r
        for r in db.scoring.elec.atom_charge_parameters
        if r.res.partition(":")[0] != "ALA"
    )


def _with_ljlk(db, rows):
    return _with_scoring(db, "ljlk", atom_type_parameters=tuple(rows))


def _without_type(db, name):
    return _with_ljlk(
        db, (r for r in db.scoring.ljlk.atom_type_parameters if r.name != name)
    )


def test_missing_residue_charges_raise(backend, default_database, ala):
    db = _with_charges(default_database, _without_ala(default_database))
    charges = backend.charge_lookup(db.scoring.elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,N not found"):
        charges(ala)


def test_reused_packed_set_does_not_hide_missing_charges(
    backend, default_database, ala_pose
):
    miss = _with_charges(default_database, _without_ala(default_database))
    valid = backend.prepare_term("elec", default_database)
    valid(ala_pose)
    exp = backend.numpy(ala_pose.packed_block_types.elec_partial_charge).copy()
    _assert_term_error(backend, "elec", miss, ala_pose, "ALA,N not found", KeyError)
    valid(ala_pose)
    assert_array_equal(
        backend.numpy(ala_pose.packed_block_types.elec_partial_charge), exp
    )


def test_explicit_zero_charges_and_unused_bad_rows_allowed(
    backend, default_database, ala
):
    rows = (
        *_without_ala(default_database),
        *(PartialCharges("ALA", a.name, 0.0) for a in ala.atoms),
        PartialCharges("UNUSED", "X", float("nan")),
    )
    elec = _with_charges(default_database, rows).scoring.elec
    assert_array_equal(
        backend.charge_lookup(elec)(ala), np.zeros(len(ala.atoms), np.float32)
    )


def test_default_water_uses_beta_nov16_partial_charges(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    wat = _residue(fresh_default_restype_set, "HOH")
    qs = {r.atom: r.charge for r in elec.atom_charge_parameters if r.res == "HOH"}
    assert qs == {"O": -0.2896, "H1": 0.1448, "H2": 0.1448}
    assert_array_equal(
        backend.charge_lookup(elec)(wat),
        np.array([-0.2896, 0.1448, 0.1448], np.float32),
    )


def test_elec_param_resolver_w_missing_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    rows = elec.atom_cp_reps_parameters
    blk = _residue(fresh_default_restype_set, rows[0].res)
    mod = attr.evolve(
        elec,
        atom_cp_reps_parameters=tuple(
            r for r in rows if r.res.partition(":")[0] != blk.name
        ),
    )
    assert_array_equal(
        backend.count_pair_reps(mod, blk), np.arange(len(blk.atoms), dtype=np.int32)
    )


def test_elec_param_resolver_w_bad_cp_rep_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    rows = elec.atom_cp_reps_parameters
    blk = _residue(fresh_default_restype_set, rows[0].res)
    assert "XX" not in blk.atom_to_idx
    mod = attr.evolve(
        elec, atom_cp_reps_parameters=(CountPairReps(blk.name, "XX", "C"), *rows)
    )
    with pytest.raises(KeyError) as err:
        backend.count_pair_reps(mod, blk)
    assert str(err.value) == f"'Invalid elec cp mapping: {blk.name} C->XX'"


def test_elec_param_resolver_w_missing_partial_charge_exception_handling(
    backend, default_database, fresh_default_restype_set
):
    elec = default_database.scoring.elec
    first = elec.atom_charge_parameters[0]
    blk = _residue(fresh_default_restype_set, first.res)
    mod = attr.evolve(elec, atom_charge_parameters=elec.atom_charge_parameters[1:])
    charges = backend.charge_lookup(mod)
    with pytest.raises(KeyError) as err:
        charges(blk)
    assert (
        str(err.value) == f"'Elec charge for atom {first.res},{first.atom} not found'"
    )


def test_missing_applicable_charge_raises_instead_of_nan(
    backend, default_database, ala
):
    rows = tuple(
        r
        for r in default_database.scoring.elec.atom_charge_parameters
        if not (r.res == "ALA" and r.atom == "CB")
    ) + (
        PartialCharges("ALA:nterm", "CB", 0.2),
    )
    lk = backend.charge_lookup(_with_charges(default_database, rows).scoring.elec)
    with pytest.raises(KeyError, match="Elec charge for atom ALA,CB not found"):
        lk(ala)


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
    st = backend.prepare_term("ljlk", default_database)(ala_pose)
    assert all(p.dtype != np.int64 for p in st.parameters)


def test_exact_combined_variant_charge_precedes_single_patch(
    backend, default_database, fresh_default_restype_set, ala
):
    comb = next(
        rt
        for rt in fresh_default_restype_set.residue_types
        if rt.base_name == "ALA" and set(rt.name.split(":")[1:]) == {"nterm", "cterm"}
    )
    ext = attr.evolve(comb, name=comb.name + ":other")
    base = default_database.scoring.elec
    kept = tuple(
        r
        for r in base.atom_charge_parameters
        if not (r.res.startswith("ALA") and r.atom == "CB")
    )
    add_q = (
        PartialCharges("ALA", "CB", 0.1),
        PartialCharges("ALA:nterm", "CB", 0.2),
        PartialCharges(comb.name, "CB", 0.7),
    )
    add_cp = (
        CountPairReps("ALA:nterm", "CB", "CA"),
        CountPairReps(comb.name, "CB", "N"),
    )
    elec = attr.evolve(
        base,
        atom_charge_parameters=kept + add_q,
        atom_cp_reps_parameters=base.atom_cp_reps_parameters + add_cp,
    )
    lk = backend.charge_lookup(elec)
    for rt, exp, rep in ((comb, 0.7, "N"), (ext, 0.2, "CA"), (ala, 0.1, "CB")):
        cb = rt.atom_to_idx["CB"]
        assert lk(rt)[cb] == np.float32(exp)
        assert backend.count_pair_reps(elec, rt)[cb] == rt.atom_to_idx[rep]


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
    bad = {"nan": float("nan"), "inf": float("inf"), "float32_overflow": 1e100}.get(
        defect
    )
    rows = [
        attr.evolve(r, **{field: bad}) if r.name == "CH3" else r
        for r in default_database.scoring.ljlk.atom_type_parameters
        if not (r.name == "CH3" and defect == "missing")
    ]
    _assert_term_error(
        backend,
        term,
        _with_ljlk(default_database, rows),
        ala_pose,
        f"ALA.*CB.*CH3.*{field}",
    )


@_lj_terms
def test_empty_ljlk_table_rejected(backend, default_database, ala_pose, term):
    with pytest.raises(ValueError, match="ALA.*CB.*CH3.*lj_radius"):
        backend.prepare_term(term, _with_ljlk(default_database, ()))(ala_pose)


@_lj_terms
def test_reused_packed_set_does_not_hide_incomplete_ljlk_type(
    backend, default_database, ala_pose, term
):
    backend.prepare_term(term, default_database)(ala_pose)
    _assert_term_error(
        backend, term, _without_type(default_database, "CH3"), ala_pose, "ALA.*CB.*CH3"
    )
    backend.prepare_term(term, default_database)(ala_pose)


@_lj_terms
def test_unused_incomplete_ljlk_type_allowed(
    api, backend, device, default_database, fresh_default_restype_set, ala, term
):
    rts = fresh_default_restype_set
    vrt, arg = _residue(rts, "VRT"), _residue(rts, "ARG")
    pose = _pose(api, device, rts, [ala, vrt])
    prep = backend.prepare_term(term, _without_type(default_database, "CH2"))
    prep(pose)
    packed = _packed(api, device, rts, [ala, vrt, arg])
    with_arg = pose.replace(packed_block_types=packed)
    with pytest.raises(ValueError, match="ARG.*CB.*CH2.*lj_radius"):
        prep(with_arg)
    prep(pose)


def _hbond_annotations(backend, db, pbt, *, pack):
    if backend.framework == "jax":
        from tmol_jax.score.terms import prepare_hbond_metadata

        return prepare_hbond_metadata(pbt, db)

    from tmol.score.hbond._hbond_dependent_term import HBondDependentTerm

    term, blocks = HBondDependentTerm(db, device=backend.device), []
    for b in pbt.active_block_types:
        term.setup_block_type(b)
        assert hasattr(b, "hbbt_params")
        blocks.append(b.hbbt_params)
    if not pack:
        return blocks, None
    term.setup_packed_block_types(pbt)
    return blocks, attr.asdict(pbt.hbpbt_params, recurse=False)


@pytest.mark.parametrize("stage", ["blocks", "packed", "reuse"])
def test_hbond_annotations(backend, default_database, pbt, stage):
    blocks, packed = _hbond_annotations(
        backend, default_database, pbt, pack=stage != "blocks"
    )
    for b, ps in zip(pbt.active_block_types, blocks, strict=True):
        assert ps.is_hydrogen.shape == (b.n_atoms,)
    if stage == "blocks":
        return
    if stage == "reuse":
        again, cached = _hbond_annotations(backend, default_database, pbt, pack=True)
        assert all(p is c for p, c in zip(blocks, again, strict=True))
        assert all(cached[f] is v for f, v in packed.items())
    for f, vals in packed.items():
        for row, b in zip(to_numpy(vals), blocks, strict=True):
            exp = getattr(b, f)
            assert_equal(row[: len(exp)], exp)


def test_serine_hbond_tiles(backend, default_database, fresh_default_restype_set, api):
    ser = _residue(fresh_default_restype_set, "SER")
    pbt = _packed(api, backend.device, fresh_default_restype_set, [ser])
    (ps,), _ = _hbond_annotations(backend, default_database, pbt, pack=False)
    for cnt in (ps.tile_n_donH, ps.tile_n_don_hvy, ps.tile_n_acc):
        assert_equal(np.array([2], np.int32), cnt)

    def tile(a, b):
        exp = np.full((1, 32), -1, np.int32)
        exp[0, :2] = a, b
        return exp

    at = ser.atom_to_idx
    dons = tile(at["N"], at["OG"])
    assert_equal(tile(at["H"], at["HG"]), ps.tile_donH_inds)
    assert_equal(dons, ps.tile_don_hvy_inds)
    assert_equal(dons, ps.tile_donH_hvy_inds)
    assert_equal(tile(0, 0), ps.tile_which_donH_of_donH_hvy)
    assert_equal(tile(at["O"], at["OG"]), ps.tile_acc_inds)
    assert_equal(tile(0, 1), ps.tile_acceptor_n_attached_H)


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
        attr.evolve(p, **{field: value}) if p.name == name else p
        for p in hb.polynomial_parameters
    )
    bad = _with_scoring(default_database, "hbond", polynomial_parameters=polys)
    _assert_term_error(
        backend, "hbond", bad, ala_pose, f"HBond polynomial.*{name}.*non-finite"
    )


@pytest.mark.parametrize("kind", ["donor", "acceptor"])
@pytest.mark.parametrize("value", [float("nan"), 1e100])
def test_nonfinite_family_weight_rejected(
    backend, default_database, ala_pose, kind, value
):
    key = kind + "_type_params"
    rows = getattr(default_database.scoring.hbond, key)
    bad = _with_scoring(
        default_database,
        "hbond",
        **{key: (attr.evolve(rows[0], weight=value), *rows[1:])},
    )
    _assert_term_error(
        backend, "hbond", bad, ala_pose, f"HBond {kind}.*{rows[0].name}.*non-finite"
    )


@pytest.mark.parametrize("kind", ["donor_type", "acceptor_type", "AHdist"])
def test_unknown_pair_reference_is_actionable(
    backend, default_database, ala_pose, kind
):
    pairs = default_database.scoring.hbond.pair_parameters
    bad = _with_scoring(
        default_database,
        "hbond",
        pair_parameters=(attr.evolve(pairs[0], **{kind: "UNREGISTERED"}), *pairs[1:]),
    )
    _assert_term_error(backend, "hbond", bad, ala_pose, "HBond.*UNREGISTERED")


def _pair_parameters(backend, chem, hb):
    if backend.framework == "jax":
        from tmol_core.scoring.hbond import hbond_pair_parameters

        ps = hbond_pair_parameters(chem, hb)
        return ps.donor_names, ps.acceptor_names, ps.polynomials
    from tmol.score.hbond._params import HBondParamResolver

    res = HBondParamResolver.from_database(chem, hb, backend.device)
    polys = {
        k: np.concatenate([to_numpy(x) for x in (p.range, p.bound, p.coeffs)], axis=-1)
        for k in ("AHdist", "cosBAH", "cosAHD")
        for p in (getattr(res.pair_params, k),)
    }
    return tuple(res.donor_type_index), tuple(res.acceptor_type_index), polys


def _compact_parameters(backend, chem, hb):
    if backend.framework == "jax":
        from tmol_core.scoring.hbond import native_hbond_parameters

        t = native_hbond_parameters(chem, hb)
        return t["pair_poly_table"], t["global_param_table"]
    from tmol.score.hbond._params import CompactedHBondDatabase

    t = CompactedHBondDatabase.from_database(chem, hb, backend.device)
    return to_numpy(t.pair_poly_table), to_numpy(t.global_param_table)


def test_default_water_uses_beta_nov16_ljlk_parameters(default_database):
    ps = {r.name: r for r in default_database.scoring.ljlk.atom_type_parameters}
    ow, hw = ps["Owat"], ps["Hwat"]
    assert (ow.lj_radius, ow.lj_wdepth, ow.lk_dgfree) == (1.542743, 0.161947, -4.5480)
    assert (hw.lj_radius, hw.lj_wdepth) == (0.901681, 0.01)


def test_score_function_registers_hbond_term(default_database, api, device, backend):
    sf = api.ScoreFunction(default_database, device=device)
    sf.set_weight(api.ScoreType.hbond, 1.0)
    assert len(sf.all_terms()) == 1
    assert isinstance(sf.all_terms()[0], backend.term_classes().HBondEnergyTerm)


def test_default_hbond_database_covers_every_declared_pair(default_database):
    hb = default_database.scoring.hbond
    listed = {(p.donor_type, p.acceptor_type) for p in hb.pair_parameters}
    ds, acs = [d.name for d in hb.donor_type_params], [
        a.name for a in hb.acceptor_type_params
    ]
    miss = [(d, a) for d in ds for a in acs if (d, a) not in listed]
    assert not miss, f"pairs with no polynomials: {miss}"


def test_default_hbond_polynomials_are_finite(default_database, backend):
    _, _, polys = _pair_parameters(
        backend, default_database.chemical, default_database.scoring.hbond
    )
    assert all(np.isfinite(polys[k]).all() for k in ("AHdist", "cosBAH", "cosAHD"))


def test_unknown_atom_type_sentinel(default_database, backend):
    chem, lj = default_database.chemical, default_database.scoring.ljlk
    if backend.framework == "torch":
        from tmol.score.ljlk._params import LJLKParamResolver

        res = LJLKParamResolver.from_database(chem, lj, backend.device)
        assert res.atom_type_index.isna()[-1]
        rad = res.type_params.lj_radius[-1].cpu().item()
    else:
        from tmol_core.scoring.atom_types import atom_type_parameters
        from tmol_core.scoring.ljlk import ljlk_type_parameters

        names, flags = atom_type_parameters(chem.atom_types)
        tab = ljlk_type_parameters(names, lj)
        assert tab.names[-1] is None
        rad = tab.fields(flags)["lj_radius"][-1]
    assert np.isnan(rad)


def test_an_acceptor_without_a_base_has_finite_gradients(backend, api, device):
    st = api.atom_array_from_file(
        data_path("sweep_regressions", "oxygen_acceptor_1mbo.cif.zst")
    )
    pose, ctx = api.pose_stack_from_atom_array(
        st,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        return_context=True,
        optimize_hydrogens=False,
    )
    assert any(
        bt.name.startswith("OXY") for bt in pose.packed_block_types.active_block_types
    )
    sf = api.ScoreFunction(ctx.parameter_database, device=device)
    sf.set_weight(api.ScoreType.hbond, 1.0)
    _, grad = backend.score_and_grad(pose, sf)
    assert np.isfinite(grad).all()
    assert np.isfinite(to_numpy(api.run_cart_min(pose, sf).coords)).all()


@pytest.mark.parametrize(
    "resolver",
    [_pair_parameters, _compact_parameters],
    ids=["HBondParamResolver", "CompactedHBondDatabase"],
)
def test_missing_declared_pair_rejected(default_database, backend, resolver):
    hb = default_database.scoring.hbond
    m = hb.pair_parameters[0]
    mod = attr.evolve(hb, pair_parameters=hb.pair_parameters[1:])
    with pytest.raises(
        ValueError, match=f"Missing HBond pair.*{m.donor_type}.*{m.acceptor_type}"
    ):
        resolver(backend, default_database.chemical, mod)


def _empty_hbond_family(db, empty):
    hb = db.scoring.hbond
    fs = dict(pair_parameters=(), polynomial_parameters=())
    for k in (["donor", "acceptor"] if empty == "both" else [empty]):
        fs[k + "_type_params"] = fs[k + "_atom_types"] = ()
        fs[k + "_type_mapper"] = getattr(hb, k + "_type_mapper").iloc[:0].copy()
    return attr.evolve(hb, **fs)


@pytest.mark.parametrize("empty", ["donor", "acceptor", "both"])
def test_empty_hbond_family_does_not_require_polynomials(
    default_database, backend, empty
):
    ehb, chem = _empty_hbond_family(default_database, empty), default_database.chemical
    _, _, polys = _pair_parameters(backend, chem, ehb)
    assert polys["AHdist"][..., 4:].size == 0
    poly, ps = _compact_parameters(backend, chem, ehb)
    assert poly.size == 0 and np.isfinite(ps).all()


@pytest.mark.parametrize("empty", ["donor", "acceptor", "both"])
def test_empty_hbond_family_scores_zero(default_database, backend, ubiquitin, empty):
    db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring, hbond=_empty_hbond_family(default_database, empty)
        ),
    )
    pose = ubiquitin()
    e, g = backend.scorer_value_and_grad(
        backend.term_renderer("hbond", db, pose)(), pose.coords
    )
    assert np.count_nonzero(e) == 0 and np.count_nonzero(g) == 0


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
    ds, acs, polys = _pair_parameters(backend, default_database.chemical, hb)
    row = polys["AHdist"][ds.index(first.donor_type), acs.index(first.acceptor_type)]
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
    chem = default_database.chemical
    atoms = tuple(a for a in chem.atom_types if a.name != "CH3")
    db = attr.evolve(default_database, chemical=attr.evolve(chem, atom_types=atoms))
    with pytest.raises(ValueError, match="ALA.*CB.*CH3"):
        if backend.framework == "torch":
            from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm

            cls = (
                AtomTypeDependentTerm
                if term == "base"
                else getattr(backend.term_classes(), TERM_CLASSES[term])
            )
            cls(db, device=backend.device).setup_block_type(ala)
        elif term == "base":
            from tmol_core.scoring.atom_types import (
                atom_type_parameters,
                block_type_indices,
            )

            names, _ = atom_type_parameters(atoms)
            block_type_indices(names, ala)
        else:
            backend.prepare_term(term, db)(ala_pose)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_pose_total_matches_precise_sum_of_block_pairs(
    api, backend, device, requires_grad
):
    pose, ctx = api.pose_stack_from_file(
        data_path("covalent_fixtures", "nglycan_tree_1ax2.cif"),
        device=device,
        prepare_ligands=True,
        ligand_seed=20250828,
        optimize_hydrogens=False,
        return_context=True,
    )
    db, is_t = ctx.parameter_database, backend.framework == "torch"
    if is_t:
        from tests.scientific.execution import setup_torch_term

        tm = setup_torch_term("LJLKEnergyTerm", db, pose)
        whole, pairs = tm.render_whole_pose_scoring_module(
            pose
        ), tm.render_block_pair_scoring_module(pose)
    else:
        whole = backend.term_renderer("ljlk", db, pose)()
        pairs = backend.term_renderer("ljlk", db, pose, block_pairs=True)()

    def score(mod, c):
        return backend.module.vjp(mod, c)[0] if not is_t and requires_grad else mod(c)

    cuda = backend.requested_device == "cuda"
    with backend.double_precision():
        for dt in ([np.float32, np.float64] if cuda else [np.float32]):
            c = (
                pose.coords
                if dt == np.float32
                else backend.array(to_numpy(pose.coords), dt)
            )
            if is_t:
                c = c.detach().requires_grad_(requires_grad)
            blks = score(pairs, c)
            exp = (
                blks.double().sum(dim=(-1, -2))
                if is_t
                else blks.sum(axis=(-1, -2), dtype=np.float64)
            )
            act = score(whole, c)
            rtol = 1e-5 if cuda and dt == np.float32 else np.finfo(np.float32).eps
            if is_t:
                backend.module.testing.assert_close(
                    act, exp, rtol=rtol, atol=0, check_dtype=False
                )
            else:
                backend.assert_close(act.astype(np.float64), exp, rtol=rtol)
