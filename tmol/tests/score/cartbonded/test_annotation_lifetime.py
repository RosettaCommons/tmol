"""Bounded Cartbonded annotations and ownership on a reused pose."""

import gc
import weakref

import attr
import pytest
import torch

from tmol.database import _inject_residue_params
from tmol import extended_pose_stack_from_sequences
from tmol.score import CartBondedEnergyTerm, GenBondedEnergyTerm


def setup(term, pose):
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)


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
    equal_cartbonded = attr.evolve(default_database.scoring.cartbonded)
    equal_database = attr.evolve(
        default_database,
        scoring=attr.evolve(default_database.scoring, cartbonded=equal_cartbonded),
    )
    terms = [
        CartBondedEnergyTerm(database, device=torch_device)
        for database in (default_database, equal_database)
    ]

    first = terms[0].setup_packed_block_types(pose.packed_block_types)
    second = terms[1].setup_packed_block_types(pose.packed_block_types)

    assert first[0] is not second[0]
    again = terms[0].setup_packed_block_types(pose.packed_block_types)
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
    energies = {name: module(coords)[3, 0, 0, 1] for name, module in modules.items()}
    assert energies["owned"].item() > 0.01
    assert energies["unowned"].item() == 0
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
    terms, modules, energies = [], [], []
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
        terms.append(term)
        modules.append(module)
        energies.append(module(pose.coords))
    pbt = pose.packed_block_types
    assert len(pbt._cartbonded_annotation) <= 2
    for term, module, expected in zip(terms, modules, energies):
        torch.testing.assert_close(module(pose.coords), expected)
        torch.testing.assert_close(
            term.render_whole_pose_scoring_module(pose)(pose.coords), expected
        )
        assert len(pbt._cartbonded_annotation) <= 2


def test_bonded_host_caches_release_temporary_ligands_and_databases(
    default_database, torch_device
):
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol import PackedBlockTypes

    base_raw = next(
        r
        for r in default_database.chemical.residues
        if not r.properties.polymer.is_polymer
    )
    lig_raw = attr.evolve(
        base_raw,
        name="TMPGC",
        base_name="TMPGC",
        name3="TGC",
        io_equiv_class="TGC",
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

    refs = (
        weakref.ref(chem),
        weakref.ref(db),
        weakref.ref(lig_bt),
        weakref.ref(pbt),
    )
    del chem, db, rts, lig_bt, pbt, cart, gen
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_cartbonded_preparation_returns_unaliased_params(default_database):
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.scoring.cartbonded import CartBondedPreparation

    cart_db = default_database.scoring.cartbonded
    rosetta_typed = default_database.scoring.genbonded.rosetta_typed
    rts = ResidueTypeSet.from_database(default_database.chemical)
    ala_bt = next(bt for bt in rts.residue_types if bt.name == "ALA")

    prep1 = CartBondedPreparation(cart_db, rosetta_typed)
    params1 = prep1.get_params_for_res("ALA")
    key = next(iter(params1))
    orig_val = params1[key][1]
    params1[key][1] = 9999.0
    params1[("INJECTED",)] = [0, 1.0, 2.0]

    ann1 = prep1.prepare_block(ala_bt)
    assert ("INJECTED",) not in ann1.cartbonded_params
    assert ann1.cartbonded_params[key][1] == orig_val
    ann1.cartbonded_params[key][1] = -8888.0

    prep2 = CartBondedPreparation(cart_db, rosetta_typed)
    params2 = prep2.get_params_for_res("ALA")
    ann2 = prep2.prepare_block(ala_bt)
    assert ("INJECTED",) not in params2
    assert params2[key][1] == orig_val
    assert ann2.cartbonded_params[key][1] == orig_val


def test_bonded_preparation_subclasses_and_instance_overrides_bypass_caches(
    default_database,
):
    import numpy as np
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.scoring.cartbonded import CartBondedPreparation
    from tmol_core.scoring.genbonded import GenBondedPreparation

    cart_db = default_database.scoring.cartbonded
    gen_db = default_database.scoring.genbonded
    chem_db = default_database.chemical
    dun_db = default_database.scoring.dun
    rts = ResidueTypeSet.from_database(chem_db)
    ala_bt = next(bt for bt in rts.residue_types if bt.name == "ALA")

    # Warm stock CartBondedPreparation caches first.
    stock_cart = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    stock_packed = stock_cart.prepare_packed([ala_bt])

    class ScaledCartPrep(CartBondedPreparation):
        def get_params_for_res(self, res: str):
            out = super().get_params_for_res(res)
            for vals in out.values():
                if len(vals) > 2:
                    vals[2] = vals[2] * 3.0
            return out

    sub_cart = ScaledCartPrep(cart_db, gen_db.rosetta_typed)
    sub_packed = sub_cart.prepare_packed([ala_bt])
    assert not np.allclose(
        sub_packed.cartbonded_params_hash_values,
        stock_packed.cartbonded_params_hash_values,
    )

    # Instance-level override in __dict__ must also bypass caches.
    inst_cart = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    orig_get = inst_cart.get_params_for_res

    def _inst_get(res: str):
        out = orig_get(res)
        for vals in out.values():
            if len(vals) > 2:
                vals[2] = vals[2] * 5.0
        return out

    inst_cart.get_params_for_res = _inst_get
    inst_packed = inst_cart.prepare_packed([ala_bt])
    assert not np.allclose(
        inst_packed.cartbonded_params_hash_values,
        stock_packed.cartbonded_params_hash_values,
    )

    # Warm stock GenBondedPreparation caches first.
    stock_gen = GenBondedPreparation(chem_db, gen_db, dun_db)
    _, _, stock_hier = stock_gen.prepare_block(ala_bt)
    stock_gen_packed = stock_gen.prepare_packed([ala_bt])

    alt_type = next(t for t in stock_gen._type_to_idx if t != ala_bt.atoms[0].atom_type)

    class CustomChemGenPrep(GenBondedPreparation):
        def get_atom_chem_type(self, block_type, atom_idx: int) -> str:
            return alt_type

    sub_gen = CustomChemGenPrep(chem_db, gen_db, dun_db)
    _, _, sub_hier = sub_gen.prepare_block(ala_bt)
    sub_gen_packed = sub_gen.prepare_packed([ala_bt])
    assert not np.array_equal(sub_hier, stock_hier)
    assert not np.array_equal(
        sub_gen_packed.atom_type_hierarchy, stock_gen_packed.atom_type_hierarchy
    )

    # Instance-level override in __dict__ on GenBondedPreparation must bypass caches.
    inst_gen = GenBondedPreparation(chem_db, gen_db, dun_db)
    inst_gen.get_atom_chem_type = lambda block_type, atom_idx: alt_type
    _, _, inst_hier = inst_gen.prepare_block(ala_bt)
    assert np.array_equal(inst_hier, sub_hier)
    assert not np.array_equal(inst_hier, stock_hier)


def test_prepare_block_copies_improper_roots_overrides_pickle_and_lifetime(
    default_database,
):
    import gc
    import pickle
    import weakref
    from functools import cached_property
    import attr
    import numpy as np
    from tmol_core.chemical.restypes import ResidueTypeSet
    from tmol_core.scoring.cartbonded import CartBondedPreparation
    from tmol_core.scoring.genbonded import GenBondedPreparation

    chem_db = default_database.chemical
    cart_db = default_database.scoring.cartbonded
    gen_db = default_database.scoring.genbonded
    dun_db = default_database.scoring.dun
    rts = ResidueTypeSet.from_database(chem_db)
    ala_bt = next(bt for bt in rts.residue_types if bt.name == "ALA")
    leu_bt = next(bt for bt in rts.residue_types if bt.name == "LEU")

    # 1. prepare_block() returns fresh writable copies isolated from cached arrays.
    cart_prep = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    ann1 = cart_prep.prepare_block(ala_bt)
    assert ann1.cartbonded_subgraphs.flags.writeable
    assert ann1.cartbonded_subgraph_type_counts.flags.writeable
    assert ann1.cartbonded_subgraph_type_offsets.flags.writeable
    orig_sub = ann1.cartbonded_subgraphs.copy()
    ann1.cartbonded_subgraphs[:] = -99
    ann1.cartbonded_subgraph_type_counts[:] = -99
    ann1.cartbonded_subgraph_type_offsets[:] = -99
    ann2 = cart_prep.prepare_block(ala_bt)
    np.testing.assert_array_equal(ann2.cartbonded_subgraphs, orig_sub)

    gen_prep = GenBondedPreparation(chem_db, gen_db, dun_db)
    g1, p1, h1 = gen_prep.prepare_block(ala_bt)
    assert g1.flags.writeable and p1.flags.writeable and h1.flags.writeable
    orig_g, orig_p, orig_h = g1.copy(), p1.copy(), h1.copy()
    g1[:] = -99
    p1[:] = -99.0
    h1[:] = -99
    g2, p2, h2 = gen_prep.prepare_block(ala_bt)
    np.testing.assert_array_equal(g2, orig_g)
    np.testing.assert_array_equal(p2, orig_p)
    np.testing.assert_array_equal(h2, orig_h)

    # 2. CartBonded packed cache key includes frozenset(self.improper_roots).
    packed_default = cart_prep.prepare_packed([ala_bt])
    cart_prep.improper_roots = set()
    packed_no_imp = cart_prep.prepare_packed([ala_bt])
    assert (
        packed_no_imp.cartbonded_subgraphs.shape[0]
        < packed_default.cartbonded_subgraphs.shape[0]
    )

    # 3. _padded_param_key override on subclass or instance disables cache and runs.
    sub_calls = []

    class CustomPaddedCartPrep(CartBondedPreparation):
        @staticmethod
        def _padded_param_key(key):
            sub_calls.append(key)
            return key + (-1,) * (4 - len(key))

    sub_cart = CustomPaddedCartPrep(cart_db, gen_db.rosetta_typed)
    assert not sub_cart._uses_default_preparation()
    sub_cart.prepare_packed([ala_bt])
    assert len(sub_calls) > 0

    inst_calls = []
    inst_cart = CartBondedPreparation(cart_db, gen_db.rosetta_typed)
    inst_cart._padded_param_key = lambda key: (
        inst_calls.append(key) or (key + (-1,) * (4 - len(key)))
    )
    assert not inst_cart._uses_default_preparation()
    inst_cart.prepare_packed([ala_bt])
    assert len(inst_calls) > 0

    # 4. GenBonded _dunbrack_lookup cached_property: stock access stays default,
    # subclass or instance override disables cache.
    stock_gen = GenBondedPreparation(chem_db, gen_db, dun_db)
    assert stock_gen._uses_default_preparation()
    _ = stock_gen._dunbrack_lookup
    assert stock_gen._uses_default_preparation()

    dun_calls = []

    class CustomDunGenPrep(GenBondedPreparation):
        @cached_property
        def _dunbrack_lookup(self):
            dun_calls.append("sub")
            return super()._dunbrack_lookup

    sub_dun = CustomDunGenPrep(chem_db, gen_db, dun_db)
    assert not sub_dun._uses_default_preparation()

    inst_dun = GenBondedPreparation(chem_db, gen_db, dun_db)
    inst_dun._dunbrack_lookup = ("override",)
    assert not inst_dun._uses_default_preparation()

    # 5. GenBondedPreparation pickle round-trip succeeds and preserves behavior.
    roundtripped = pickle.loads(pickle.dumps(stock_gen))
    rg, rp, rh = roundtripped.prepare_block(leu_bt)
    sg, sp, sh = stock_gen.prepare_block(leu_bt)
    np.testing.assert_array_equal(rg, sg)
    np.testing.assert_array_equal(rp, sp)
    np.testing.assert_array_equal(rh, sh)

    # 6. Standalone GenBondedPreparation must not retain strong ref to chem_db.
    temp_chem = attr.evolve(chem_db)
    chem_ref = weakref.ref(temp_chem)
    temp_gen = GenBondedPreparation(temp_chem, gen_db, dun_db)
    temp_gen.prepare_packed([ala_bt])
    del temp_chem
    gc.collect()
    assert chem_ref() is None
