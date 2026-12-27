"""Validate chemical patches and the exact diagnostics for invalid definitions."""

import cattr
import pytest
from attrs import evolve

from tmol_core.chemical import ChemicalDatabase, VariantType, _normalize_bond_tuples
from tmol_core.chemical.patching import PatchedChemicalDatabase


def _variant(name, display_name="bad", **fields):
    """Fill in unchanged fields and normalize the legacy two-atom bonds."""
    raw = dict(
        name=name,
        display_name=display_name,
        pattern="CC[SH]",
        remove_atoms=[],
        add_atoms=[],
        add_atom_aliases=[],
        modify_atoms=[],
        add_connections=[],
        add_bonds=[],
        icoors=[],
    )
    raw.update(fields)
    return cattr.structure(_normalize_bond_tuples([raw])[0], VariantType)


def _assert_invalid(*lines, **changes):
    database = evolve(ChemicalDatabase.get_default(), **changes)
    with pytest.raises(RuntimeError) as error:
        PatchedChemicalDatabase.from_chem_db(database)
    assert str(error.value) == "\n".join(lines)


def test_uncommon_patching_options():
    patch = _variant(
        "TestAddConnection",
        "addconn",
        remove_atoms=["<H1>"],
        add_connections=[{"name": "thiol", "atom": "<S1>"}],
        icoors=[
            {
                "name": "thiol",
                "phi": "-180.0 deg",
                "theta": "84.011803 deg",
                "d": 1.329369,
                "parent": "<S1>",
                "grand_parent": "<C2>",
                "great_grand_parent": "<C1>",
            }
        ],
    )
    database = evolve(ChemicalDatabase.get_default(), variants=(patch,))
    patched = PatchedChemicalDatabase.from_chem_db(database)
    assert "CYS:addconn" in {r.name for r in patched.residues}

    patch = _variant(
        "TestOddConnection",
        "oddconn",
        remove_atoms=["<H1>"],
        add_atoms=[{"name": "CDX", "atom_type": "CH3"}],
        add_atom_aliases=[
            {"name": "CDX", "alt_name": "CB"},
            {"name": "CDX", "alt_name": "CX"},
        ],
        add_bonds=[["CDX", "<S1>"]],
        icoors=[{"name": "CDX", "source": "<H1>"}],
    )
    database = evolve(ChemicalDatabase.get_default(), variants=(patch,))
    patched = PatchedChemicalDatabase.from_chem_db(database)
    cys = next(r for r in patched.residues if r.name == "CYS:oddconn")
    assert [a.alt_name for a in cys.atom_aliases if a.name == "CDX"] == ["CX"]


def test_patch_error_checks():
    patch = _variant(
        "TestDuplicateName",
        "dupl",
        add_atoms=[{"name": "HG", "atom_type": "Hpol"}],
        add_bonds=[["HG", "<S1>"]],
        icoors=[{"name": "HG", "source": "<H1>"}],
    )
    _assert_invalid(
        "Bad raw residue: CYS:dupl",
        "Error: duplicated_atom_name; atoms may appear only once",
        "Offending atoms:",
        '    "HG" appears 2 times',
        variants=(patch,),
    )

    patch = _variant(
        "TestIllegalBond",
        "illegal",
        remove_atoms=["<H1>"],
        add_atoms=[{"name": "HG2", "atom_type": "Hpol"}],
        add_bonds=[["<H1>", "HG2"]],
        icoors=[{"name": "HG2", "source": "<H1>"}],
    )
    _assert_invalid(
        "Bad raw residue: CYS:illegal",
        "Error: illegal_bond; must be between declared atoms",
        "Offending atoms:",
        '    Undeclared atom "HG" in bond ("HG", "HG2")',
        variants=(patch,),
    )


def test_patch_validation_missing_fields():
    patch = _variant("TestGonnaDropField", "drop")
    patch = evolve(patch, modify_atoms=None)
    _assert_invalid(
        "Bad patch: TestGonnaDropField",
        "Error: Undefined field: modify_atoms",
        variants=(patch,),
    )

    patch = evolve(patch, remove_atoms=None)
    _assert_invalid(
        "Bad patch: TestGonnaDropField",
        "Error: Undefined fields: remove_atoms, modify_atoms",
        variants=(patch,),
    )


def test_patch_validation_remove_atoms_reference():
    patch = _variant("BadPatchRemoveAtoms", remove_atoms=["HG"])
    _assert_invalid(
        "Bad patch: BadPatchRemoveAtoms",
        'Error: remove_nonreference_atom; atoms listed with "remove_atoms" must begin with "<" and end with ">".',
        "Offending atoms: HG",
        variants=(patch,),
    )


def test_patch_validation_modify_atoms_reference():
    patch = _variant(
        "BadPatchModifyAtoms", modify_atoms=[{"name": "CB", "atom_type": "CAbb"}]
    )
    _assert_invalid(
        "Bad patch: BadPatchModifyAtoms",
        'Error: modify_nonreference_atom; atoms listed with "modify_atoms" must begin with "<" and end with ">".',
        "Offending atoms: CB",
        variants=(patch,),
    )


def test_patch_validation_illegal_add_alias():
    patch = _variant(
        "BadPatchAddAlias",
        add_atoms=[{"name": "XX", "atom_type": "CH3"}],
        add_atom_aliases=[{"name": "YY", "alt_name": "ZZ"}],
    )
    _assert_invalid(
        "Bad patch BadPatchAddAlias",
        'Error: illegal_add_alias. Added atom alias must refer to newly added atoms. Bad add_atom_aliases from: "YY" --> "ZZ"',
        variants=(patch,),
    )


def test_patch_validation_illegal_bond():
    patch = _variant(
        "BadPatchBond",
        add_atoms=[{"name": "XX", "atom_type": "CH3"}],
        add_bonds=[["SG", "XX"]],
    )
    _assert_invalid(
        "Bad patch BadPatchBond",
        'Error: illegal bond; first atom in each bond must be either atom reference (start with "<" and end with ">") or an added atom.',
        'Offending bonds: ("SG" "XX")',
        variants=(patch,),
    )


def test_patch_validation_illegal_icoor():
    patch = _variant(
        "BadPatchICoor",
        add_atoms=[
            {"name": "XX", "atom_type": "CH3"},
            {"name": "YY", "atom_type": "CH3"},
        ],
        icoors=[
            {
                "name": "XX",
                "source": "<H1>",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "parent": "<S1>",
                "grand_parent": "<C1>",
                "great_grand_parent": "CB",
            },
            {
                "name": "YY",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "parent": "<S1>",
                "grand_parent": "<C1>",
            },
            {
                "name": "SG",
                "source": "<H1>",
                "phi": "80.0 deg",
                "theta": "60.0 deg",
                "d": 1.2,
                "grand_parent": "<C1>",
                "great_grand_parent": "<C2>",
            },
        ],
    )
    _assert_invalid(
        "Bad patch BadPatchICoor",
        'Error: illegal_icoor; icoor atoms must be for either atom reference (start with "<" and end with ">") or an added atom / connection,',
        'and ancestor atoms may only be omitted (i.e. "None") if the "source" atom is provided',
        "Offending icoors:",
        '    Icoor for XX with atom reference "great_grand_parent" of "CB"',
        '    Icoor for YY with atom reference "great_grand_parent" of "None"',
        '    Icoor for SG with atom reference "name" of "SG"',
        'Where the added atom / connection list is: "XX", "YY"',
        variants=(patch,),
    )


def _legacy_residue(name):
    """Match the original single-bond fixtures before introducing one error."""
    residue = next(r for r in ChemicalDatabase.get_default().residues if r.name == name)
    props = residue.properties
    return evolve(
        residue,
        bonds=tuple((a, b, "SINGLE", False) for a, b, *_ in residue.bonds),
        connections=tuple(evolve(c, type="SINGLE") for c in residue.connections),
        properties=evolve(props, polymer=evolve(props.polymer, backbone_type="alpha")),
        rama_reference=None,
        one_letter_code=None,
    )


def test_res_error_checks():
    # Keep only the backbone and the down connection. Psi still refers to up.
    gly = _legacy_residue("GLY")
    backbone = {"N", "CA", "C"}
    residue = evolve(
        gly,
        name="IllegalTorsion",
        base_name="IllegalTorsion",
        name3="ILL",
        io_equiv_class="ILL",
        atoms=tuple(a for a in gly.atoms if a.name in backbone),
        atom_aliases=(),
        bonds=tuple(b for b in gly.bonds if set(b[:2]) <= backbone),
        connections=tuple(c for c in gly.connections if c.name == "down"),
        torsions=tuple(t for t in gly.torsions if t.name in {"phi", "psi"}),
        icoors=tuple(i for i in gly.icoors if i.name in backbone | {"down"}),
    )
    _assert_invalid(
        "Bad raw residue: IllegalTorsion",
        "Error: illegal_torsion; Torsion atoms must be either previously-declared connections or previously-declared atoms",
        "Offending atom:",
        '    atom "up" of (N, CA, C, up) is not a declared connection',
        residues=(residue,),
    )


def test_validate_restype_bad_conns():
    ala = _legacy_residue("ALA")
    connections = tuple(
        evolve(c, atom="CX") if c.name == "up" else c for c in ala.connections
    )
    residue = evolve(ala, connections=connections)
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_connection; connection atom must be previously declared",
        "Offending connection:",
        '    connection "up" with undeclared atom "CX"',
        residues=(residue,),
    )


def test_validate_restype_bad_icoor():
    ala = _legacy_residue("ALA")
    errors = {"CB": {"name": "CX"}, "HB2": {"grand_parent": "CY"}}
    residue = evolve(
        ala, icoors=tuple(evolve(i, **errors.get(i.name, {})) for i in ala.icoors)
    )
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_icoor; must reference previoulsy-declared atoms or connections only.",
        "Offending icoors",
        '    icoor for CX: name atom "CX" undeclared',
        '    icoor for HB2: grand_parent atom "CY" undeclared',
        residues=(residue,),
    )


def test_patch_vf2_tie_break_and_compiled_pattern_immutability():
    """Patch matching preserves NetworkX VF2 tie-break order and immutable cached patterns."""
    import dataclasses

    from networkx.algorithms import isomorphism as iso

    from tmol_core.chemical import (
        Connection,
        IcoorVariant,
        Torsion,
        UnresolvedAtom,
        VariantScope,
    )
    from tmol_core.chemical.patching import RestypeGraphBuilder, _compiled_pattern
    from tmol_core.extern.pysmiles import read_smiles

    raw_db = ChemicalDatabase.get_default()
    gly = next(r for r in raw_db.residues if r.name == "GLY")
    icoors = tuple(
        (
            evolve(ic, great_grand_parent="O")
            if ic.name == "HA3" and ic.great_grand_parent == "HA2"
            else ic
        )
        for ic in gly.icoors
    )
    gly_rev = evolve(gly, bonds=tuple(reversed(gly.bonds)), icoors=icoors)
    ca_atom = next(a for a in gly.atoms if a.name == "CA")
    gb = RestypeGraphBuilder({a.name: a.element for a in raw_db.atom_types})
    rg_nx = gb.from_raw_res(gly_rev)

    def _atoms_match(x, y):
        return "element" not in y or "element" not in x or x["element"] == y["element"]

    for pattern in ("[H]C", "C[H]"):
        pg_nx = read_smiles(pattern, explicit_hydrogen=True, do_fill_valence=False)
        gm = iso.GraphMatcher(rg_nx, pg_nx, node_match=_atoms_match)
        first = next(gm.subgraph_monomorphisms_iter())
        expected_h = next(
            atom for atom, pnode in first.items() if pg_nx.nodes[pnode]["name"] == "H1"
        )
        expected_ic = next(ic for ic in gly_rev.icoors if ic.name == expected_h)

        strip_h = VariantType(
            name="stripH",
            display_name="stripH",
            pattern=pattern,
            remove_atoms=("<H1>",),
            modify_atoms=(evolve(ca_atom, name="<C1>"),),
            add_atoms=(),
            add_atom_aliases=(),
            add_connections=(),
            add_bonds=(),
            icoors=(),
            add_torsions=(),
            add_chi_samples=(),
        )
        patched = PatchedChemicalDatabase.from_chem_db(
            evolve(raw_db, residues=(gly_rev,), variants=(strip_h,))
        )
        p_gly = next(r for r in patched.residues if r.name == "GLY:stripH")
        removed = [
            a.name for a in gly_rev.atoms if a.name not in {x.name for x in p_gly.atoms}
        ]
        assert removed == [expected_h]

        # No-deletion patch consuming <H1> in add_torsions.
        add_tor = VariantType(
            name="addTor",
            display_name="addTor",
            pattern=pattern,
            remove_atoms=(),
            modify_atoms=(evolve(ca_atom, name="<C1>"),),
            add_atoms=(),
            add_atom_aliases=(),
            add_connections=(),
            add_bonds=(),
            icoors=(),
            add_torsions=(
                Torsion(
                    name="test_tor",
                    a=UnresolvedAtom(atom="<H1>"),
                    b=UnresolvedAtom(atom="<C1>"),
                    c=UnresolvedAtom(atom="C"),
                    d=UnresolvedAtom(atom="O"),
                ),
            ),
            add_chi_samples=(),
        )
        p_tor = next(
            r
            for r in PatchedChemicalDatabase.from_chem_db(
                evolve(raw_db, residues=(gly_rev,), variants=(add_tor,))
            ).residues
            if r.name == "GLY:addTor"
        )
        tor = next(t for t in p_tor.torsions if t.name == "test_tor")
        assert [tor.a.atom, tor.b.atom, tor.c.atom, tor.d.atom] == [
            expected_h,
            "CA",
            "C",
            "O",
        ]

        # No-deletion patch consuming <H1> as an internal-coordinate source.
        add_conn = VariantType(
            name="addConn",
            display_name="addConn",
            pattern=pattern,
            remove_atoms=(),
            modify_atoms=(),
            add_atoms=(),
            add_atom_aliases=(),
            add_connections=(Connection(name="side", atom="<C1>"),),
            add_bonds=(),
            icoors=(IcoorVariant(name="side", source="<H1>"),),
            add_torsions=(),
            add_chi_samples=(),
        )
        p_conn = next(
            r
            for r in PatchedChemicalDatabase.from_chem_db(
                evolve(raw_db, residues=(gly_rev,), variants=(add_conn,))
            ).residues
            if r.name == "GLY:addConn"
        )
        ic_side = next(ic for ic in p_conn.icoors if ic.name == "side")
        assert (
            ic_side.d,
            ic_side.parent,
            ic_side.grand_parent,
            ic_side.great_grand_parent,
        ) == (
            expected_ic.d,
            expected_ic.parent,
            expected_ic.grand_parent,
            expected_ic.great_grand_parent,
        )

    pat = _compiled_pattern("[H]C")
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        pat.nodes = ()
    for mapping in (pat.names, pat.elements, pat.placeholders, pat.adj):
        with pytest.raises(TypeError):
            mapping[0] = "X"

    # Unknown atom_type still raises KeyError even when no variant applies.
    bad_gly = evolve(
        gly,
        atoms=(evolve(gly.atoms[0], atom_type="CAb_typo"), *gly.atoms[1:]),
    )
    ser_only = VariantType(
        name="serOnly",
        display_name="serOnly",
        pattern="[H]C",
        remove_atoms=("<H1>",),
        modify_atoms=(),
        add_atoms=(),
        add_atom_aliases=(),
        add_connections=(),
        add_bonds=(),
        icoors=(),
        add_torsions=(),
        add_chi_samples=(),
        applies_to=VariantScope(base_names=("SER",)),
    )
    for variants in ((), (ser_only,)):
        with pytest.raises(KeyError, match="CAb_typo"):
            PatchedChemicalDatabase.from_chem_db(
                evolve(raw_db, residues=(bad_gly,), variants=variants)
            )
        base_db = PatchedChemicalDatabase.from_chem_db(
            evolve(raw_db, residues=(gly,), variants=variants)
        )
        with pytest.raises(KeyError, match="CAb_typo"):
            base_db.with_added_residues((bad_gly,))


def test_patch_same_name_scoped_variants_and_retype_icoor_order():
    """Same-name scoped variants stay distinct and retype-only patches sort icoors."""
    from tmol_core.chemical import VariantScope

    raw_db = ChemicalDatabase.get_default()
    gly = next(r for r in raw_db.residues if r.name == "GLY")
    ala = next(r for r in raw_db.residues if r.name == "ALA")
    ca_gly = next(a for a in gly.atoms if a.name == "CA")
    ca_ala = next(a for a in ala.atoms if a.name == "CA")

    v_gly = VariantType(
        name="same_name",
        display_name="G_ONLY",
        pattern="NCC",
        remove_atoms=(),
        modify_atoms=(evolve(ca_gly, name="<C1>"),),
        add_atoms=(),
        add_atom_aliases=(),
        add_connections=(),
        add_bonds=(),
        icoors=(),
        add_torsions=(),
        add_chi_samples=(),
        applies_to=VariantScope(base_names=("GLY",)),
    )
    v_ala = VariantType(
        name="same_name",
        display_name="A_ONLY",
        pattern="NCC",
        remove_atoms=(),
        modify_atoms=(evolve(ca_ala, name="<C1>"),),
        add_atoms=(),
        add_atom_aliases=(),
        add_connections=(),
        add_bonds=(),
        icoors=(),
        add_torsions=(),
        add_chi_samples=(),
        applies_to=VariantScope(base_names=("ALA",)),
    )
    patched = PatchedChemicalDatabase.from_chem_db(
        evolve(raw_db, residues=(gly, ala), variants=(v_gly, v_ala))
    )
    names = {r.name for r in patched.residues}
    assert {"GLY:G_ONLY", "ALA:A_ONLY"} <= names
    assert "GLY:A_ONLY" not in names
    assert "ALA:G_ONLY" not in names

    # Retyping-only patch (no variant.icoors and no remove_atoms) still runs
    # topological dependency ordering on icoors.
    icoors_acyclic = list(ala.icoors)
    icoors_acyclic[1] = evolve(
        icoors_acyclic[1], grand_parent="N", great_grand_parent="N"
    )
    o_idx = next(i for i, ic in enumerate(icoors_acyclic) if ic.name == "O")
    up_idx = next(i for i, ic in enumerate(icoors_acyclic) if ic.name == "up")
    icoors_acyclic[up_idx], icoors_acyclic[o_idx] = (
        icoors_acyclic[o_idx],
        icoors_acyclic[up_idx],
    )
    ala_reordered = evolve(ala, icoors=tuple(icoors_acyclic))
    patched_ord = PatchedChemicalDatabase.from_chem_db(
        evolve(raw_db, residues=(ala_reordered,), variants=(v_ala,))
    )
    patched_ala = next(r for r in patched_ord.residues if r.name == "ALA:A_ONLY")
    pos = {ic.name: i for i, ic in enumerate(patched_ala.icoors)}
    assert pos["up"] < pos["O"]


def test_ideal_coords_bit_exact_and_restypes_unshared_derived():
    """Batched ideal coords match sequential exactly; ResidueTypeSet isolates mutable derived fields."""
    import numpy as np

    from tmol_core.chemical.ideal_coords import (
        _build_coords_from_icoors_batch,
        _build_coords_sequential,
    )
    from tmol_core.chemical.restypes import (
        ResidueTypeSet,
        _icoors_arrays,
        refined_from_raw,
    )

    pdb = PatchedChemicalDatabase.from_chem_db(ChemicalDatabase.get_default())
    items = [_icoors_arrays(r.icoors)[1:] for r in pdb.residues]
    batched = _build_coords_from_icoors_batch(items)
    for (anc, geom), coords in zip(items, batched):
        np.testing.assert_array_equal(coords, _build_coords_sequential(anc, geom))

    # Batching >=34 four-atom trees with int8 local ancestors crosses offset 128.
    anc_i8 = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0]], dtype=np.int8)
    geom_4 = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.5], [0.0, 1.1, 1.5], [0.8, 1.1, 1.5]],
        dtype=np.float64,
    )
    ref_4 = _build_coords_sequential(anc_i8, geom_4)
    batched_i8 = _build_coords_from_icoors_batch([(anc_i8, geom_4)] * 40)
    assert len(batched_i8) == 40
    np.testing.assert_array_equal(batched_i8[-1], ref_4)

    # Torsionless polymer with mainchain_atoms=None refines cleanly, while
    # a polymer with torsions and mainchain_atoms=None still raises TypeError.
    gly = next(r for r in ChemicalDatabase.get_default().residues if r.name == "GLY")
    poly_none_mc_props = evolve(
        gly.properties,
        polymer=evolve(gly.properties.polymer, mainchain_atoms=None),
    )
    rt_none_mc = refined_from_raw(
        evolve(gly, torsions=(), properties=poly_none_mc_props)
    )
    assert rt_none_mc.n_torsions == 0
    assert rt_none_mc.is_torsion_mc.shape == (0,)
    with pytest.raises(TypeError):
        refined_from_raw(evolve(gly, properties=poly_none_mc_props))

    # Near-linear chain (theta = 1e-6) must also match sequential bit-for-bit.
    anc_lin = np.array(
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 2, 1], [4, 3, 2]],
        dtype=np.int32,
    )
    geom_lin = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.5],
            [0.0, 1e-6, 1.5],
            [0.5, 1e-6, 1.5],
            [1.2, 1e-6, 1.5],
            [-0.7, 1e-6, 1.5],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(
        _build_coords_from_icoors_batch([(anc_lin, geom_lin)])[0],
        _build_coords_sequential(anc_lin, geom_lin),
    )

    rts1 = ResidueTypeSet.from_database(pdb)
    rts2 = ResidueTypeSet.from_database(pdb)
    rt1, rt2 = rts1.residue_types[0], rts2.residue_types[0]
    assert rt1.coord_dtype is not rt2.coord_dtype
    assert rt1.bond_indices is not rt2.bond_indices
    assert rt1.connection_bond_types is not rt2.connection_bond_types
    assert rt1.connection_bond_in_ring is not rt2.connection_bond_in_ring
    rt1.bond_indices[0, 0] = 999
    assert rt2.bond_indices[0, 0] != 999


def test_chemical_regressions_validation_cache_uaid_and_path_distance(monkeypatch):
    """Cover patch validation, UAID broadcasting/width, cache bounds/isolation, and path distance."""
    import numpy as np

    from tmol_core.chemical import IcoorVariant
    from tmol_core.chemical.atom_resolution import resolve_selected_uaids
    from tmol_core.chemical.packed import PackedBlockTypesDeviceMixin
    from tmol_core.chemical.patching import _validate_patch
    from tmol_core.chemical.restypes import (
        ResidueTypeSet,
        WeakIdentityLRU,
        _path_distance_from_bonds,
        cached_refined_from_raw,
    )
    import tmol_core.chemical.restypes as restypes_mod

    # Patch validation must reject name=None even when source is provided.
    bad_patch = VariantType(
        name="bad_null_name",
        display_name="bad",
        pattern="[C]",
        remove_atoms=(),
        modify_atoms=(),
        add_atoms=(),
        add_atom_aliases=(),
        add_connections=(),
        add_bonds=(),
        icoors=(
            IcoorVariant(
                name=None,
                source="<C1>",
                phi=0.0,
                theta=0.0,
                d=1.0,
                parent=None,
                grand_parent=None,
                great_grand_parent=None,
            ),
        ),
        add_torsions=(),
        add_chi_samples=(),
    )
    with pytest.raises(RuntimeError, match="illegal_icoor"):
        _validate_patch(bad_patch)

    # UAID resolution: scalar inter-block, broadcasting, int8 non-overflow, and int64 output.
    bt = np.array([[0, 0], [0, 0]], dtype=np.int32)
    off = np.array([[0, 150], [10, 160]], dtype=np.int32)
    irc = np.array([[[[1, 0]], [[0, 0]]], [[[1, 0]], [[0, 0]]]], dtype=np.int32)
    ds = np.array([[[130, 1, 2]]], dtype=np.int32)

    _, idx_s, ok_s = resolve_selected_uaids(
        np.array([-1, 0, 0], dtype=np.int32), 0, 0, bt, off, irc, ds
    )
    assert int(idx_s) == 280 and bool(ok_s) and np.asarray(idx_s).dtype == np.int64

    _, idx_b, ok_b = resolve_selected_uaids(
        np.array([-1, 0, 0], dtype=np.int32),
        np.array([0, 1]),
        np.array([0, 0]),
        bt,
        off,
        irc,
        ds,
    )
    assert idx_b.tolist() == [280, 290] and ok_b.tolist() == [True, True]
    assert idx_b.dtype == np.int64

    _, idx_i8, ok_i8 = resolve_selected_uaids(
        np.array([[-1, 0, 0]], dtype=np.int8),
        np.array([0]),
        np.array([0]),
        bt,
        off,
        irc,
        ds,
    )
    assert idx_i8.tolist() == [280] and ok_i8.tolist() == [True]
    assert idx_i8.dtype == np.int64

    _, idx_loc, ok_loc = resolve_selected_uaids(
        np.array([[2, -1, -1]], dtype=np.int32),
        np.array([0]),
        np.array([1]),
        bt,
        off,
        irc,
        ds,
    )
    assert idx_loc.tolist() == [152] and ok_loc.tolist() == [True]
    assert idx_loc.dtype == np.int64

    # Refined input isolation, torsion_to_uaids list contract, device mixin invocation, and bounded cache.
    from tmol_core.chemical.atom_resolution import torsion_atom_indices
    from tmol_core.chemical.packed import PackedBlockTypesData

    pdb = PatchedChemicalDatabase.from_chem_db(ChemicalDatabase.get_default())
    rts = ResidueTypeSet.from_database(pdb)
    ala = next(r for r in rts.residue_types if r.name == "ALA")
    leu = next(r for r in rts.residue_types if r.name == "LEU")
    lys = next(r for r in rts.residue_types if r.name == "LYS")
    assert isinstance(next(iter(leu.torsion_to_uaids.values())), list)

    class _NumpyMixin(PackedBlockTypesDeviceMixin):
        @classmethod
        def _to_device(cls, value, device):
            return np.asarray(value)

    n_atoms_arr = np.array([ala.n_atoms, leu.n_atoms], dtype=np.int32)
    max_n = max(ala.n_atoms, leu.n_atoms)
    np.testing.assert_array_equal(
        _NumpyMixin.determine_real_atoms(max_n, n_atoms_arr, device="cpu"),
        PackedBlockTypesData.determine_real_atoms(max_n, n_atoms_arr),
    )
    np.testing.assert_array_equal(
        _NumpyMixin.determine_h_atoms(
            pdb, max_n, n_atoms_arr, [ala, leu], device="cpu"
        ),
        PackedBlockTypesData.determine_h_atoms(pdb, max_n, n_atoms_arr, [ala, leu]),
    )

    # Mixed ALA/LYS torsion indexing wraps negative indices per-residue and raises IndexError OOB.
    mix_bt = np.array([[0, 1]], dtype=np.int32)
    mix_off = np.array([[0, ala.n_atoms]], dtype=np.int32)
    mix_irc = np.full((1, 2, 2, 2), -1, dtype=np.int32)
    mix_irc[0, 0, 1] = [1, 0]
    mix_irc[0, 1, 0] = [0, 1]
    mix_ds = np.zeros((2, 2, 3), dtype=np.int32)
    max_pose_atoms = ala.n_atoms + lys.n_atoms
    inds_neg = torsion_atom_indices(
        [ala, lys],
        [(0, 0, -1, "ala_last"), (0, 1, 0, "lys0"), (0, 1, -1, "lys_last")],
        mix_bt,
        mix_off,
        mix_irc,
        mix_ds,
        max_pose_atoms,
    )
    inds_pos = torsion_atom_indices(
        [ala, lys],
        [
            (0, 0, len(ala.torsions) - 1, "ala_last"),
            (0, 1, 0, "lys0"),
            (0, 1, len(lys.torsions) - 1, "lys_last"),
        ],
        mix_bt,
        mix_off,
        mix_irc,
        mix_ds,
        max_pose_atoms,
    )
    np.testing.assert_array_equal(inds_neg, inds_pos)
    assert not np.all(inds_neg[0] == -1)
    with pytest.raises(IndexError):
        torsion_atom_indices(
            [ala, lys],
            [
                (0, 0, len(ala.torsions), "ala_oob"),
                (0, 1, 0, "lys0"),
                (0, 1, 1, "lys1"),
            ],
            mix_bt,
            mix_off,
            mix_irc,
            mix_ds,
            max_pose_atoms,
        )

    refined_db = evolve(pdb, residues=tuple(rts.residue_types[:2]))
    rts_a = ResidueTypeSet.from_database(refined_db)
    rts_b = ResidueTypeSet.from_database(refined_db)
    assert rts_a.residue_types[0] is not refined_db.residues[0]
    assert rts_a.residue_types[0] is not rts_b.residue_types[0]
    rts_a.residue_types[0].custom_tag = "isolated"
    assert not hasattr(rts_b.residue_types[0], "custom_tag")

    small_cache = WeakIdentityLRU(capacity=2)
    monkeypatch.setattr(restypes_mod, "_REFINED", small_cache)
    for raw in pdb.residues[:12]:
        cached_refined_from_raw(raw)
    assert len(small_cache) <= 2
    assert len(small_cache.__dict__.get("_by_id", {})) <= 2

    # Self-bond diagonal distance is 1 for both small and large paths; sparse chain matches exact distances.
    sb_small = _path_distance_from_bonds(
        4, np.array([[0, 0], [0, 1], [1, 0]], dtype=np.int32)
    )
    sb_large = _path_distance_from_bonds(
        80, np.array([[0, 0], [0, 1], [1, 0]], dtype=np.int32)
    )
    assert sb_small[0, 0] == 1 and sb_small[1, 1] == 0
    assert sb_large[0, 0] == 1 and sb_large[1, 1] == 0
    edges = np.column_stack([np.arange(127), np.arange(1, 128)])
    bi = np.vstack([edges, edges[:, ::-1]]).astype(np.int32)
    pd = _path_distance_from_bonds(128, bi)
    assert pd[0, 0] == 0 and pd[0, 1] == 1 and pd[0, 5] == 5 and pd[0, 6] == 6
