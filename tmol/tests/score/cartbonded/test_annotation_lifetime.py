"""Bounded Cartbonded annotations and ownership on a reused pose."""

from functools import cached_property
import gc
import pickle
import weakref

import attr
import numpy as np
import pytest
import torch

from tmol import PackedBlockTypes, extended_pose_stack_from_sequences
from tmol.database import _inject_residue_params
from tmol.score import CartBondedEnergyTerm, GenBondedEnergyTerm
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.scoring.cartbonded import CartBondedPreparation
from tmol_core.scoring.genbonded import GenBondedPreparation


def setup(term, pose):
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)


def _prep_inputs(default_database):
    chem_db = default_database.chemical
    cart_db = default_database.scoring.cartbonded
    gen_db = default_database.scoring.genbonded
    dun_db = default_database.scoring.dun
    rts = ResidueTypeSet.from_database(chem_db)
    ala_bt = next(bt for bt in rts.residue_types if bt.name == "ALA")
    leu_bt = next(bt for bt in rts.residue_types if bt.name == "LEU")
    return chem_db, cart_db, gen_db, dun_db, ala_bt, leu_bt


def test_unindexed_cuda_device_reuses_annotations(default_database, torch_device):
    if torch_device.type != "cuda":
        pytest.skip("Unindexed CUDA must compare against its resolved device")
    pose = extended_pose_stack_from_sequences(["AA"], device=torch_device)
    term = CartBondedEnergyTerm(default_database, device=torch.device("cuda"))
    first = term.setup_packed_block_types(pose.packed_block_types)
    second = term.setup_packed_block_types(pose.packed_block_types)
    assert all(a is b for a, b in zip(first, second))


def test_equal_content_databases_do_not_alias_owner_annotations(
    default_database, torch_device
):
    pose = extended_pose_stack_from_sequences(["AA"], device=torch_device)
    equal_db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring,
            cartbonded=attr.evolve(default_database.scoring.cartbonded),
        ),
    )
    t0, t1 = (
        CartBondedEnergyTerm(db, device=torch_device)
        for db in (default_database, equal_db)
    )
    first = t0.setup_packed_block_types(pose.packed_block_types)
    second = t1.setup_packed_block_types(pose.packed_block_types)
    assert first[0] is not second[0]
    again = t0.setup_packed_block_types(pose.packed_block_types)
    assert all(a is b for a, b in zip(first, again))
    assert len(pose.packed_block_types._cartbonded_annotation) == 2


@pytest.mark.parametrize("reverse", [False, True])
def test_connection_ownership_follows_term_and_module(
    default_database, torch_device, reverse
):
    pose = extended_pose_stack_from_sequences(["AA"], device=torch_device)
    empty = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring,
            genbonded=attr.evolve(
                default_database.scoring.genbonded, rosetta_typed=frozenset()
            ),
        ),
    )
    terms = {
        "owned": CartBondedEnergyTerm(default_database, device=torch_device),
        "unowned": CartBondedEnergyTerm(empty, device=torch_device),
    }
    modules = {}
    for name in ("unowned", "owned") if reverse else ("owned", "unowned"):
        setup(terms[name], pose)
        modules[name] = terms[name].render_block_pair_scoring_module(pose)
    coords = pose.coords.double().clone()
    coords += 0.2 * torch.sin(
        torch.arange(coords.numel(), device=torch_device).reshape_as(coords)
    )
    coords.requires_grad_(True)
    energies = {name: mod(coords)[3, 0, 0, 1] for name, mod in modules.items()}
    assert energies["owned"].item() > 0.01 and energies["unowned"].item() == 0
    gradient = torch.autograd.grad(energies["unowned"], coords, retain_graph=True)[0]
    assert torch.count_nonzero(gradient) == 0
    for name, term in terms.items():
        assert (
            term.render_block_pair_scoring_module(pose)(coords)[3, 0, 0, 1].item()
            == energies[name].item()
        )
        assert modules[name](coords)[3, 0, 0, 1].item() == energies[name].item()


def test_eviction_bounds_annotations_and_preserves_rendered_modules(
    default_database, torch_device
):
    pose = extended_pose_stack_from_sequences(["AA"], device=torch_device)
    original = default_database.scoring.cartbonded.residue_params["ALA"]
    entries = []
    for i in range(5):
        row = attr.evolve(original.length_parameters[0], x0=1.0 + 0.2 * i)
        changed = _inject_residue_params(
            default_database,
            [],
            cartbonded_params={
                "ALA": attr.evolve(
                    original, length_parameters=(row, *original.length_parameters[1:])
                )
            },
        )
        term = CartBondedEnergyTerm(changed, device=torch_device)
        setup(term, pose)
        module = term.render_whole_pose_scoring_module(pose)
        entries.append((term, module, module(pose.coords)))
    pbt = pose.packed_block_types
    assert len(pbt._cartbonded_annotation) <= 2
    for term, module, expected in entries:
        torch.testing.assert_close(module(pose.coords), expected)
        torch.testing.assert_close(
            term.render_whole_pose_scoring_module(pose)(pose.coords), expected
        )
        assert len(pbt._cartbonded_annotation) <= 2


def test_bonded_host_caches_release_temporary_ligands_and_databases(
    default_database, torch_device
):
    base_raw = next(
        r
        for r in default_database.chemical.residues
        if not r.properties.polymer.is_polymer
    )
    lig_raw = attr.evolve(
        base_raw, name="TMPGC", base_name="TMPGC", name3="TGC", io_equiv_class="TGC"
    )
    chem = default_database.chemical.with_added_residues([lig_raw])
    db = attr.evolve(default_database, chemical=chem)
    rts = ResidueTypeSet.from_database(chem)
    lig_bt = next(bt for bt in rts.residue_types if bt.name == "TMPGC")
    pbt = PackedBlockTypes.from_restype_list(chem, rts, [lig_bt], device=torch_device)

    cart = CartBondedEnergyTerm(db, device=torch_device)
    gen = GenBondedEnergyTerm(db, device=torch_device)
    cart.setup_packed_block_types(pbt)
    gen.setup_packed_block_types(pbt)

    refs = tuple(weakref.ref(obj) for obj in (chem, db, lig_bt, pbt))
    del chem, db, rts, lig_bt, pbt, cart, gen
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_cartbonded_preparation_returns_unaliased_params_and_block_annotations(
    default_database,
):
    _, cart_db, gen_db, _, ala_bt, _ = _prep_inputs(default_database)
    prep1 = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    params1 = prep1.get_params_for_res("ALA")
    key = next(iter(params1))
    orig_val = params1[key][1]
    params1[key][1] = 9999.0
    params1[("INJECTED",)] = [0, 1.0, 2.0]

    ann1 = prep1.prepare_block(ala_bt)
    assert ("INJECTED",) not in ann1.cartbonded_params
    assert ann1.cartbonded_params[key][1] == orig_val
    ann1.cartbonded_params[key][1] = -8888.0

    prep2 = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    params2 = prep2.get_params_for_res("ALA")
    ann2 = prep2.prepare_block(ala_bt)
    assert ("INJECTED",) not in params2
    assert params2[key][1] == orig_val
    assert ann2.cartbonded_params[key][1] == orig_val


def test_bonded_preparation_subclasses_and_instance_overrides_bypass_caches(
    default_database,
):
    chem_db, cart_db, gen_db, dun_db, ala_bt, _ = _prep_inputs(default_database)
    stock_cart = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    stock_packed = stock_cart.prepare_packed([ala_bt])

    def _scale(fn, factor):
        def wrapped(res: str):
            out = fn(res)
            for vals in out.values():
                if len(vals) > 2:
                    vals[2] = vals[2] * factor
            return out

        return wrapped

    class ScaledCartPrep(CartBondedPreparation):
        def get_params_for_res(self, res: str):
            return _scale(super().get_params_for_res, 3.0)(res)

    inst_cart = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    inst_cart.get_params_for_res = _scale(inst_cart.get_params_for_res, 5.0)
    for prep in (ScaledCartPrep(cart_db, gen_db.rosetta_typed), inst_cart):
        assert not np.allclose(
            prep.prepare_packed([ala_bt]).cartbonded_params_hash_values,
            stock_packed.cartbonded_params_hash_values,
        )

    stock_gen = GenBondedPreparation(chem_db, gen_db, dun_db)
    _, _, stock_hier = stock_gen.prepare_block(ala_bt)
    stock_gen_packed = stock_gen.prepare_packed([ala_bt])
    alt_type = next(t for t in stock_gen._type_to_idx if t != ala_bt.atoms[0].atom_type)

    class CustomChemGenPrep(GenBondedPreparation):
        def get_atom_chem_type(self, block_type, atom_idx: int) -> str:
            return alt_type

    sub_gen = CustomChemGenPrep(chem_db, gen_db, dun_db)
    _, _, sub_hier = sub_gen.prepare_block(ala_bt)
    assert not np.array_equal(sub_hier, stock_hier)
    assert not np.array_equal(
        sub_gen.prepare_packed([ala_bt]).atom_type_hierarchy,
        stock_gen_packed.atom_type_hierarchy,
    )
    inst_gen = GenBondedPreparation(chem_db, gen_db, dun_db)
    inst_gen.get_atom_chem_type = lambda block_type, atom_idx: alt_type
    _, _, inst_hier = inst_gen.prepare_block(ala_bt)
    assert np.array_equal(inst_hier, sub_hier) and not np.array_equal(
        inst_hier, stock_hier
    )


def test_prepare_block_copies_improper_roots_overrides_pickle_and_lifetime(
    default_database,
):
    chem_db, cart_db, gen_db, dun_db, ala_bt, leu_bt = _prep_inputs(default_database)

    # 1. prepare_block() returns fresh writable copies isolated on same and fresh instances.
    cart_prep = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    ann1 = cart_prep.prepare_block(ala_bt)
    for arr in (
        ann1.cartbonded_subgraphs,
        ann1.cartbonded_subgraph_type_counts,
        ann1.cartbonded_subgraph_type_offsets,
    ):
        assert arr.flags.writeable
    orig_sub = ann1.cartbonded_subgraphs.copy()
    orig_counts = ann1.cartbonded_subgraph_type_counts.copy()
    orig_offsets = ann1.cartbonded_subgraph_type_offsets.copy()
    ann1.cartbonded_subgraphs[:] = -99
    ann1.cartbonded_subgraph_type_counts[:] = -99
    ann1.cartbonded_subgraph_type_offsets[:] = -99
    for ann_check in (
        cart_prep.prepare_block(ala_bt),
        CartBondedPreparation(cart_db, gen_db.rosetta_typed).prepare_block(ala_bt),
    ):
        np.testing.assert_array_equal(ann_check.cartbonded_subgraphs, orig_sub)
        np.testing.assert_array_equal(
            ann_check.cartbonded_subgraph_type_counts, orig_counts
        )
        np.testing.assert_array_equal(
            ann_check.cartbonded_subgraph_type_offsets, orig_offsets
        )

    gen_prep = GenBondedPreparation(chem_db, gen_db, dun_db)
    g1, p1, h1 = gen_prep.prepare_block(ala_bt)
    assert g1.flags.writeable and p1.flags.writeable and h1.flags.writeable
    orig_g, orig_p, orig_h = g1.copy(), p1.copy(), h1.copy()
    g1[:], p1[:], h1[:] = -99, -99.0, -99
    g2, p2, h2 = gen_prep.prepare_block(ala_bt)
    np.testing.assert_array_equal(g2, orig_g)
    np.testing.assert_array_equal(p2, orig_p)
    np.testing.assert_array_equal(h2, orig_h)

    # 2. CartBonded packed cache key includes frozenset(self.improper_roots).
    packed_default = cart_prep.prepare_packed([ala_bt])
    cart_prep.improper_roots = set()
    assert (
        cart_prep.prepare_packed([ala_bt]).cartbonded_subgraphs.shape[0]
        < packed_default.cartbonded_subgraphs.shape[0]
    )

    # 3. _padded_param_key override on subclass or instance disables cache and runs.
    sub_calls, inst_calls = [], []

    class CustomPaddedCartPrep(CartBondedPreparation):
        @staticmethod
        def _padded_param_key(k):
            sub_calls.append(k)
            return k + (-1,) * (4 - len(k))

    inst_pad = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    inst_pad._padded_param_key = lambda k: inst_calls.append(k) or (
        k + (-1,) * (4 - len(k))
    )
    for prep, calls in (
        (CustomPaddedCartPrep(cart_db, gen_db.rosetta_typed), sub_calls),
        (inst_pad, inst_calls),
    ):
        assert not prep._uses_default_preparation()
        prep.prepare_packed([ala_bt])
        assert len(calls) > 0

    # 4. _dunbrack_lookup cached_property, pickle round-trip, and weak chem_db ref.
    assert gen_prep._uses_default_preparation()
    _ = gen_prep._dunbrack_lookup
    assert gen_prep._uses_default_preparation()

    class CustomDunGenPrep(GenBondedPreparation):
        @cached_property
        def _dunbrack_lookup(self):
            return super()._dunbrack_lookup

    inst_dun = GenBondedPreparation(chem_db, gen_db, dun_db)
    inst_dun._dunbrack_lookup = ("override",)
    assert not CustomDunGenPrep(chem_db, gen_db, dun_db)._uses_default_preparation()
    assert not inst_dun._uses_default_preparation()

    roundtripped = pickle.loads(pickle.dumps(gen_prep))
    rg, rp, rh = roundtripped.prepare_block(leu_bt)
    sg, sp, sh = gen_prep.prepare_block(leu_bt)
    np.testing.assert_array_equal(rg, sg)
    np.testing.assert_array_equal(rp, sp)
    np.testing.assert_array_equal(rh, sh)

    temp_chem = attr.evolve(chem_db)
    chem_ref = weakref.ref(temp_chem)
    temp_gen = GenBondedPreparation(temp_chem, gen_db, dun_db)
    temp_gen.prepare_packed([ala_bt])
    del temp_chem
    gc.collect()
    assert chem_ref() is None
