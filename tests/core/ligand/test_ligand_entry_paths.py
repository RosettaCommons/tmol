"""MOL2 and parameter file parsing without frontend dependencies."""

import functools
import pytest
from tests.data import COMT_MOL2


def test_nonstandard_residue_info_from_mol2_block_roundtrips() -> None:
    from tmol_core.ligand import nonstandard_residue_info_from_mol2
    from tmol_core.ligand._detect import _nonstandard_residue_info_from_mol2_block

    mol2_path = COMT_MOL2
    from_file = nonstandard_residue_info_from_mol2(mol2_path, res_name="LG1")
    from_block = _nonstandard_residue_info_from_mol2_block(
        mol2_path.read_text(), res_name="LG1"
    )
    assert from_file.atom_names == from_block.atom_names
    assert from_file.elements == from_block.elements


@pytest.mark.parametrize(
    "content, match",
    [
        ("- a\n- b\n", "Expected mapping"),
        ("chemical: {}\n", "no 'version' field"),
        ('version: "99.0"\nchemical: {}\n', "incompatible"),
        ('version: "1.0"\nresidues: []\n', "deprecated flat schema"),
    ],
)
def test_tmol_loader_rejects_bad_files(tmp_path, content, match) -> None:
    from tmol_core.ligand import load_params_file

    bad = tmp_path / "bad.tmol"
    bad.write_text(content)
    with pytest.raises(ValueError, match=match):
        load_params_file(bad)


@pytest.mark.parametrize("charge", [0, -1])
def test_mol2_oxyacid_type_preserves_declared_charge(charge):
    from rdkit import Chem
    from tmol_core.ligand._detect import _apply_mol2_metadata

    text = (
        "@<TRIPOS>MOLECULE\noxygen\n2 1 0\nSMALL\nNO_CHARGES\n"
        "@<TRIPOS>ATOM\n1 P 0 0 0 P.3\n2 O 1.5 0 0 O.co2\n"
        "@<TRIPOS>BOND\n1 1 2 1\n"
        f"@<TRIPOS>UNITY_ATOM_ATTR\n2 1\ncharge {charge}\n"
    )
    molecule = Chem.MolFromMol2Block(text, sanitize=False, removeHs=False)
    declared, synthesized = _apply_mol2_metadata(molecule, text)
    assert declared == {1: charge}
    assert 1 not in synthesized
    assert molecule.GetAtomWithIdx(1).GetFormalCharge() == charge


def test_rebuild_canonical_ordering_matches_full_build():
    """Incremental _rebuild_canonical_ordering must match full from_chemdb."""
    import attr
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.database.context import ParameterDatabase
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.ligand._detect import nonstandard_residue_info_from_smiles_via_mol2
    from tmol_core.ligand._preparation import prepare_single_ligand
    from tmol_core.ligand._registry import (
        _collect_new_atom_types,
        _extend_canonical_ordering,
        _rebuild_canonical_ordering,
    )

    base_chem = default_patched_chemical_database()
    lig_info = nonstandard_residue_info_from_smiles_via_mol2(
        "CC(=O)Oc1ccccc1C(=O)O", res_name="ASP9", seed=0
    )
    prep = prepare_single_ligand(lig_info)
    new_types = _collect_new_atom_types(
        base_chem, prep.residue_type, prep.atom_type_elements
    )
    extended_chem = base_chem.with_added_residues(
        residues=(prep.residue_type,),
        atom_types=(*base_chem.atom_types, *new_types),
    )
    assert _extend_canonical_ordering(extended_chem) is not None
    param_db = ParameterDatabase(scoring=None, chemical=extended_chem)
    rebuilt = _rebuild_canonical_ordering(param_db)
    full = CanonicalOrdering._build_from_chemdb(extended_chem)
    assert attr.asdict(rebuilt) == attr.asdict(full)


@functools.lru_cache(maxsize=1)
def _core_param_db():
    """Build a Torch-free ParameterDatabase from the default YAML scoring tables."""
    from pathlib import Path
    import attr
    from tmol_core.chemical.default import default_patched_chemical_database
    from tmol_core.database.context import ParameterDatabase
    from tmol_core.database.scoring import load_scoring_parameters

    @attr.s(auto_attribs=True, frozen=True)
    class _CoreScoring:
        cartbonded: object
        genbonded: object
        disulfide: object
        metal_coordination: object
        na_torsion: object
        dun: object
        elec: object
        hbond: object
        ljlk: object
        omega_bbdep: object
        rama: object
        ref: object

    scoring_dir = Path("tmol/database/default/scoring")
    params = load_scoring_parameters(
        str(scoring_dir),
        dun_loader=lambda _: None,
        rama_loader=lambda _: None,
        omega_loader=lambda _: None,
    )
    return ParameterDatabase(
        scoring=_CoreScoring(**params),
        chemical=default_patched_chemical_database(),
    )


def test_seeded_refinement_and_planar_translation_exact() -> None:
    """Seeded conformer refinement is deterministic and planar translation is exact."""
    from pathlib import Path
    import numpy as np
    from tmol_core.chemical.ideal_coords import full_ideal_coords
    from tmol_core.ligand import prepare_ligand_from_mol2, prepare_ligand_from_smiles
    from tmol_core.ligand import _numpy_conformer as nc

    param_db = _core_param_db()
    egfr = Path("tmol/tests/data/protein_ligand_test/egfr.lig.mol2")
    db1, _ = prepare_ligand_from_mol2(egfr, seed=0, param_db=param_db)
    db2, _ = prepare_ligand_from_mol2(egfr, seed=0, param_db=param_db)
    rt1 = next(r for r in db1.chemical.residues if r.name == "AQ4774")
    rt2 = next(r for r in db2.chemical.residues if r.name == "AQ4774")
    coords1 = full_ideal_coords(rt1)
    coords2 = full_ideal_coords(rt2)
    assert set(coords1) == set(coords2)
    for name in coords1:
        assert np.all(np.isfinite(coords1[name]))
        assert np.allclose(coords1[name], coords2[name], atol=1e-12, rtol=0.0)
    for a, b, *_ in rt1.bonds:
        bond_len = float(np.linalg.norm(coords1[a] - coords1[b]))
        assert 0.8 <= bond_len <= 2.2

    db_s, _ = prepare_ligand_from_smiles(
        "c1ccccc1CCc1ccccc1",
        res_name="ZZ1",
        seed=0,
        param_db=param_db,
        protonate=False,
    )
    rt_s = next(r for r in db_s.chemical.residues if r.name == "ZZ1")
    assert rt_s.default_jump_connection_atom in {"C7", "C8"}

    loss, grad = nc._planar_value_and_grad(
        np.array([[1e155, 0.0], [1e155, 1.0]]),
        np.array([0]),
        np.array([1]),
        np.array([1.0]),
    )
    assert loss == 0.0
    assert np.array_equal(grad, np.zeros((2, 2)))


def test_registry_batch_terminus_charges_atom_type_change_and_isolation() -> None:
    """Registry handles batch terminus refs, atom_type edits, and mutable isolation."""
    import attr
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.ligand import prepare_ligand_from_smiles
    from tmol_core.ligand._registry import (
        LigandPreparation,
        _inject_ligand_preparations,
        _rebuild_canonical_ordering,
    )

    param_db = _core_param_db()
    subset = param_db.create_stable_subset(["HOH"], ["nterm", "cterm"])
    base, _ = prepare_ligand_from_smiles("CO", res_name="KT6", param_db=subset, seed=0)
    ala = next(r for r in param_db.chemical.residues if r.name == "ALA")
    ala_q = {
        x.atom: x.charge
        for x in param_db.scoring.elec.atom_charge_parameters
        if x.res == "ALA"
    }
    ala_cart = param_db.scoring.cartbonded.residue_params["ALA"]
    xq9 = attr.evolve(
        ala, name="XQ9", name3="XQ9", base_name="XQ9", io_equiv_class="XQ9"
    )
    injected = _inject_ligand_preparations(
        base, [LigandPreparation(r, ala_q, ala_cart) for r in (ala, xq9)]
    )
    xq9_term_res = {
        x.res
        for x in injected.scoring.elec.atom_charge_parameters
        if x.res.startswith("XQ9:")
    }
    assert {"XQ9:nterm", "XQ9:cterm"} <= xq9_term_res

    replaced_types = tuple(
        attr.evolve(t, element="Si") if t.name == "CAbb" else t
        for t in param_db.chemical.atom_types
    )
    chem_si = param_db.chemical.with_added_residues([], atom_types=replaced_types)
    db_si = attr.evolve(param_db, chemical=chem_si)
    assert _rebuild_canonical_ordering(db_si).restypes_atom_elements["ALA"]["CA"] == (
        CanonicalOrdering._build_from_chemdb(chem_si).restypes_atom_elements["ALA"][
            "CA"
        ]
    )

    parent_co = _rebuild_canonical_ordering(param_db)
    _, co1 = prepare_ligand_from_smiles("CO", res_name="XX5", param_db=param_db, seed=0)
    _, co2 = prepare_ligand_from_smiles("CO", res_name="XX6", param_db=param_db, seed=0)
    assert (
        co1.restypes_atom_index_mapping["ALA"]
        is not parent_co.restypes_atom_index_mapping["ALA"]
    )
    assert (
        co2.restypes_atom_index_mapping["ALA"]
        is not co1.restypes_atom_index_mapping["ALA"]
    )
    orig_ca = parent_co.atom_index("ALA", "CA")
    co1.restypes_atom_index_mapping["ALA"]["CA"] = 999
    try:
        assert parent_co.atom_index("ALA", "CA") == orig_ca
        assert co2.atom_index("ALA", "CA") == orig_ca
    finally:
        co1.restypes_atom_index_mapping["ALA"]["CA"] = orig_ca


def test_custom_positional_executor_and_degree7_mmff_angles() -> None:
    """Custom executors returning None from prepare_parameters and degree-7 MMFF work."""
    from rdkit import Chem
    from tmol_core.ligand import _numpy_conformer as nc
    from tmol_core.ligand import prepare_ligand_from_smiles
    from tmol_core.ligand._conformer_generation import _mmff_bonds_angles

    class PositionalExecutor:
        def prepare_parameters(self, *args):
            return None

        def planar_refine(self, coordinates, pair_targets, max_iters):
            return nc.planar_refine(coordinates, pair_targets, max_iters)

        def chiral_anneal(
            self,
            coordinates,
            initial_lower,
            initial_upper,
            lower,
            upper,
            components,
            chirals,
            rng_seed,
        ):
            return nc.chiral_anneal(
                coordinates,
                initial_lower,
                initial_upper,
                lower,
                upper,
                components,
                chirals,
                rng_seed,
            )

        def stress_refine(
            self,
            coordinates,
            initial_lower,
            initial_upper,
            lower,
            upper,
            components,
            chirals,
        ):
            return nc.stress_refine(
                coordinates,
                initial_lower,
                initial_upper,
                lower,
                upper,
                components,
                chirals,
            )

    param_db = _core_param_db()
    executor = PositionalExecutor()
    for name, smi in (("XX1", "CCO"), ("XX2", "C[C@H](O)F")):
        _, co = prepare_ligand_from_smiles(
            smi,
            res_name=name,
            param_db=param_db,
            seed=0,
            conformer_execution=executor,
        )
        assert co.restype_index(name) >= 0

    class MockMMFF:
        def GetMMFFBondStretchParams(self, rd, i, j):
            return (0, 1, 1)

        def GetMMFFAngleBendParams(self, rd, i, j, k):
            return (0, 1, 90)

    mol = Chem.MolFromSmiles("F[I](F)(F)(F)(F)(F)F", sanitize=False)
    _, angles = _mmff_bonds_angles(mol, MockMMFF())
    assert len(angles) == 21


def test_polymer_fp32_icoors_coincident_frame_and_dangling_bond() -> None:
    """Polymer float32 precision, coincident fragment angle, and dangling bond KeyError."""
    import math
    import attr
    import numpy as np
    from tmol_core.chemical.icoor_tree import _icoor_geometry_from_coords
    from tmol_core.ligand._connection_params import _neighbors
    from tmol_core.ligand._fragmentation import _atom_icoors, _fragment_atom_tree
    from tmol_core.ligand._polymer_builder import _computed_icoors

    frames = {"A": ("A", "A", "A"), "B": ("A", "A", "A"), "C": ("B", "A", "A")}
    pts_f32 = {
        k: np.array(v, dtype=np.float32)
        for k, v in zip(frames, [[0, 0, 0], [1, 2, 3], [4.321, 1, 0]])
    }
    icoors = _computed_icoors(list(frames), frames, pts_f32)
    expected = _icoor_geometry_from_coords(
        np.array([pts_f32[k] for k in frames]),
        [0, 1, 2],
        {0: 0, 1: 0, 2: 1},
        {0: (0, 0), 1: (0, 0), 2: (0, 0)},
    )
    assert icoors[2].d == expected[2, 0]
    assert icoors[2].theta == expected[2, 1]

    coincident = {
        k: np.array(v, dtype=float)
        for k, v in zip(("A", "B", "C"), [[0, 0, 0], [1, 0, 0], [0, 0, 0]])
    }
    order, pa, gp = _fragment_atom_tree(
        ["A", "B", "C"], [("A", "B", "SINGLE"), ("A", "C", "SINGLE")], coincident
    )
    frag_icoors = _atom_icoors(order, pa, gp, coincident)
    assert frag_icoors[2].theta == math.pi

    param_db = _core_param_db()
    ala = next(r for r in param_db.chemical.residues if r.name == "ALA")
    broken = attr.evolve(ala, bonds=(*ala.bonds, ("CA", "ABSENT", "SINGLE", False)))
    with pytest.raises(KeyError, match="ABSENT"):
        _neighbors(broken)


def test_parent_co_mutation_alias_precedence_and_rotamer_graph_dangling_bond() -> None:
    """Parent CO edits, duplicate name3 aliases, and malformed rotamer bonds match master."""
    import attr
    from tmol_core.chemical import Name3Alias
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.ligand import prepare_ligand_from_smiles
    from tmol_core.ligand._rotamer_reference import _graph_from_residue_type

    param_db = _core_param_db()
    parent_co = CanonicalOrdering.from_chemdb(param_db.chemical)
    ala_map = parent_co.restypes_atom_index_mapping["ALA"]
    orig_ca = ala_map["CA"]
    try:
        ala_map["CA"] = 999
        child_db, child_co = prepare_ligand_from_smiles(
            "CO", res_name="ZX7", param_db=param_db, seed=0
        )
    finally:
        ala_map["CA"] = orig_ca
    assert child_co.atom_index("ALA", "CA") == orig_ca
    assert child_co.atom_index("ALA", "CA") == CanonicalOrdering._build_from_chemdb(
        child_db.chemical
    ).atom_index("ALA", "CA")

    prior_db, _ = prepare_ligand_from_smiles(
        "CO", res_name="ZX6", param_db=param_db, seed=0
    )
    aliases = (Name3Alias("ZX8", "ZX7"), Name3Alias("ZX8", "ZX6"))
    prior_db = attr.evolve(
        prior_db, chemical=attr.evolve(prior_db.chemical, name3_aliases=aliases)
    )
    aliased_db, aliased_co = prepare_ligand_from_smiles(
        "CO", res_name="ZX7", param_db=prior_db, seed=0
    )
    assert aliased_co.resolve_name3("ZX8") == "ZX6"
    assert aliased_co.resolve_name3("ZX8") == CanonicalOrdering._build_from_chemdb(
        aliased_db.chemical
    ).resolve_name3("ZX8")

    leu = next(r for r in param_db.chemical.residues if r.name == "LEU")
    bad_leu = attr.evolve(leu, bonds=(*leu.bonds, ("CA", "ABSENT", "SINGLE", False)))
    types = {a.name: a for a in param_db.chemical.atom_types}
    with pytest.raises(KeyError, match="ABSENT"):
        _graph_from_residue_type(bad_leu, types)


def test_appended_polymer_classes_match_full_ordering():
    import attr
    from tmol_core.chemical import Name3Alias
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.ligand._registry import _extend_canonical_ordering

    chemical = _core_param_db().chemical
    ala = next(r for r in chemical.residues if r.name == "ALA")
    chemical = attr.evolve(chemical, name3_aliases=(Name3Alias("XAN", "XZ1"),))
    added = [
        attr.evolve(ala, name=n, base_name=n, name3=n, io_equiv_class=n)
        for n in ("XZ1", "XZ2")
    ]
    child = chemical.with_added_residues(added)
    incremental = _extend_canonical_ordering(child)
    assert incremental == CanonicalOrdering._build_from_chemdb(child)
    assert incremental.name3_aliases["XAN"] == "XZ1"
    assert incremental.polymer_conn_inds.up_atom_for_co_restype[-2:] == (
        incremental.atom_index("XZ1", "C"),
        incremental.atom_index("XZ2", "C"),
    )
