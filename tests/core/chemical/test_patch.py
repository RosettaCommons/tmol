"""Validate chemical patches and the exact diagnostics for invalid definitions."""

import dataclasses

import cattr
import numpy as np
from numpy.testing import assert_array_equal
import pytest
from attrs import evolve
from networkx.algorithms import isomorphism as iso

import tmol_core.chemical as ch
import tmol_core.chemical.atom_resolution as ar
import tmol_core.chemical.ideal_coords as ic_mod
import tmol_core.chemical.patching as pm
import tmol_core.chemical.restypes as rm
from tmol_core.chemical.packed import PackedBlockTypesData, PackedBlockTypesDeviceMixin
from tmol_core.extern.pysmiles import read_smiles

_PATCH_FIELDS = (
    "remove_atoms", "modify_atoms", "add_atoms", "add_atom_aliases",
    "add_connections", "add_bonds", "icoors",
)  # fmt: skip


def _a(name, atom_type="CH3"):
    return {"name": name, "atom_type": atom_type}


def _variant(name, display_name="bad", **fields):
    """Fill in unchanged fields and normalize the legacy two-atom bonds."""
    raw = {
        "name": name,
        "display_name": display_name,
        "pattern": "CC[SH]",
        **{k: [] for k in _PATCH_FIELDS},
        **fields,
    }
    return cattr.structure(ch._normalize_bond_tuples([raw])[0], ch.VariantType)


def _vt(name, display_name, pattern, **fields):
    """Construct a typed VariantType with empty-tuple defaults."""
    base = {k: () for k in (*_PATCH_FIELDS, "add_torsions", "add_chi_samples")}
    return ch.VariantType(
        name=name, display_name=display_name, pattern=pattern, **{**base, **fields}
    )


def _patched(db=None, **changes):
    base = ch.ChemicalDatabase.get_default() if db is None else db
    return pm.PatchedChemicalDatabase.from_chem_db(
        evolve(base, **changes) if changes else base
    )


def _res(residues, name):
    return next(r for r in residues if r.name == name)


def _atom(res, name):
    return next(a for a in res.atoms if a.name == name)


def _ic(name, **kw):
    return {"name": name, "phi": "80.0 deg", "theta": "60.0 deg", "d": 1.2, **kw}


def _i32(x):
    return np.array(x, dtype=np.int32)


def _assert_invalid(*lines, **changes):
    database = evolve(ch.ChemicalDatabase.get_default(), **changes)
    with pytest.raises(RuntimeError) as error:
        pm.PatchedChemicalDatabase.from_chem_db(database)
    assert str(error.value) == "\n".join(lines)


def _legacy_residue(name):
    """Match the original single-bond fixtures before introducing one error."""
    r = _res(ch.ChemicalDatabase.get_default().residues, name)
    p = r.properties
    return evolve(
        r,
        bonds=tuple((a, b, "SINGLE", False) for a, b, *_ in r.bonds),
        connections=tuple(evolve(c, type="SINGLE") for c in r.connections),
        properties=evolve(p, polymer=evolve(p.polymer, backbone_type="alpha")),
        rama_reference=None,
        one_letter_code=None,
    )


def test_uncommon_patching_options():
    patch = _variant(
        "TestAddConnection",
        "addconn",
        remove_atoms=["<H1>"],
        add_connections=[{"name": "thiol", "atom": "<S1>"}],
        icoors=[
            {
                "name": "thiol", "phi": "-180.0 deg", "theta": "84.011803 deg",
                "d": 1.329369, "parent": "<S1>", "grand_parent": "<C2>",
                "great_grand_parent": "<C1>",
            }  # fmt: skip
        ],
    )
    assert "CYS:addconn" in {r.name for r in _patched(variants=(patch,)).residues}

    patch = _variant(
        "TestOddConnection",
        "oddconn",
        remove_atoms=["<H1>"],
        add_atoms=[_a("CDX")],
        add_atom_aliases=[
            {"name": "CDX", "alt_name": "CB"},
            {"name": "CDX", "alt_name": "CX"},
        ],
        add_bonds=[["CDX", "<S1>"]],
        icoors=[{"name": "CDX", "source": "<H1>"}],
    )
    cys = _res(_patched(variants=(patch,)).residues, "CYS:oddconn")
    assert [a.alt_name for a in cys.atom_aliases if a.name == "CDX"] == ["CX"]


@pytest.mark.parametrize(
    ("patch", "expected_lines"),
    [
        (
            _variant(
                "TestDuplicateName",
                "dupl",
                add_atoms=[_a("HG", "Hpol")],
                add_bonds=[["HG", "<S1>"]],
                icoors=[{"name": "HG", "source": "<H1>"}],
            ),
            (
                "Bad raw residue: CYS:dupl",
                "Error: duplicated_atom_name; atoms may appear only once",
                "Offending atoms:",
                '    "HG" appears 2 times',
            ),
        ),
        (
            _variant(
                "TestIllegalBond",
                "illegal",
                remove_atoms=["<H1>"],
                add_atoms=[_a("HG2", "Hpol")],
                add_bonds=[["<H1>", "HG2"]],
                icoors=[{"name": "HG2", "source": "<H1>"}],
            ),
            (
                "Bad raw residue: CYS:illegal",
                "Error: illegal_bond; must be between declared atoms",
                "Offending atoms:",
                '    Undeclared atom "HG" in bond ("HG", "HG2")',
            ),
        ),
        (
            evolve(_variant("TestGonnaDropField", "drop"), modify_atoms=None),
            ("Bad patch: TestGonnaDropField", "Error: Undefined field: modify_atoms"),
        ),
        (
            evolve(
                _variant("TestGonnaDropField", "drop"),
                remove_atoms=None,
                modify_atoms=None,
            ),
            (
                "Bad patch: TestGonnaDropField",
                "Error: Undefined fields: remove_atoms, modify_atoms",
            ),
        ),
        (
            _variant("BadPatchRemoveAtoms", remove_atoms=["HG"]),
            (
                "Bad patch: BadPatchRemoveAtoms",
                'Error: remove_nonreference_atom; atoms listed with "remove_atoms" must begin with "<" and end with ">".',
                "Offending atoms: HG",
            ),
        ),
        (
            _variant("BadPatchModifyAtoms", modify_atoms=[_a("CB", "CAbb")]),
            (
                "Bad patch: BadPatchModifyAtoms",
                'Error: modify_nonreference_atom; atoms listed with "modify_atoms" must begin with "<" and end with ">".',
                "Offending atoms: CB",
            ),
        ),
        (
            _variant(
                "BadPatchAddAlias",
                add_atoms=[_a("XX")],
                add_atom_aliases=[{"name": "YY", "alt_name": "ZZ"}],
            ),
            (
                "Bad patch BadPatchAddAlias",
                'Error: illegal_add_alias. Added atom alias must refer to newly added atoms. Bad add_atom_aliases from: "YY" --> "ZZ"',
            ),
        ),
        (
            _variant("BadPatchBond", add_atoms=[_a("XX")], add_bonds=[["SG", "XX"]]),
            (
                "Bad patch BadPatchBond",
                'Error: illegal bond; first atom in each bond must be either atom reference (start with "<" and end with ">") or an added atom.',
                'Offending bonds: ("SG" "XX")',
            ),
        ),
        (
            _variant(
                "BadPatchICoor",
                add_atoms=[_a("XX"), _a("YY")],
                icoors=[
                    _ic(
                        "XX",
                        source="<H1>",
                        parent="<S1>",
                        grand_parent="<C1>",
                        great_grand_parent="CB",
                    ),
                    _ic("YY", parent="<S1>", grand_parent="<C1>"),
                    _ic(
                        "SG",
                        source="<H1>",
                        grand_parent="<C1>",
                        great_grand_parent="<C2>",
                    ),
                ],
            ),
            (
                "Bad patch BadPatchICoor",
                'Error: illegal_icoor; icoor atoms must be for either atom reference (start with "<" and end with ">") or an added atom / connection,',
                'and ancestor atoms may only be omitted (i.e. "None") if the "source" atom is provided',
                "Offending icoors:",
                '    Icoor for XX with atom reference "great_grand_parent" of "CB"',
                '    Icoor for YY with atom reference "great_grand_parent" of "None"',
                '    Icoor for SG with atom reference "name" of "SG"',
                'Where the added atom / connection list is: "XX", "YY"',
            ),
        ),
    ],
    ids=(
        "duplicate-atom illegal-bond-after-remove missing-single-field "
        "missing-multiple-fields remove-nonreference modify-nonreference "
        "illegal-add-alias illegal-bond-ref illegal-icoor"
    ).split(),
)
def test_patch_validation_diagnostics(patch, expected_lines):
    _assert_invalid(*expected_lines, variants=(patch,))


def test_raw_residue_validation_diagnostics():
    # Keep only backbone and down connection; psi still refers to up.
    gly, bb = _legacy_residue("GLY"), {"N", "CA", "C"}
    bad_tor = evolve(
        gly,
        name="IllegalTorsion",
        base_name="IllegalTorsion",
        name3="ILL",
        io_equiv_class="ILL",
        atoms=tuple(a for a in gly.atoms if a.name in bb),
        atom_aliases=(),
        bonds=tuple(b for b in gly.bonds if set(b[:2]) <= bb),
        connections=tuple(c for c in gly.connections if c.name == "down"),
        torsions=tuple(t for t in gly.torsions if t.name in {"phi", "psi"}),
        icoors=tuple(i for i in gly.icoors if i.name in bb | {"down"}),
    )
    _assert_invalid(
        "Bad raw residue: IllegalTorsion",
        "Error: illegal_torsion; Torsion atoms must be either previously-declared connections or previously-declared atoms",
        "Offending atom:",
        '    atom "up" of (N, CA, C, up) is not a declared connection',
        residues=(bad_tor,),
    )

    ala = _legacy_residue("ALA")
    bad_conn = evolve(
        ala,
        connections=tuple(
            evolve(c, atom="CX") if c.name == "up" else c for c in ala.connections
        ),
    )
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_connection; connection atom must be previously declared",
        "Offending connection:",
        '    connection "up" with undeclared atom "CX"',
        residues=(bad_conn,),
    )

    errs = {"CB": {"name": "CX"}, "HB2": {"grand_parent": "CY"}}
    bad_ic = evolve(
        ala, icoors=tuple(evolve(i, **errs.get(i.name, {})) for i in ala.icoors)
    )
    _assert_invalid(
        "Bad raw residue: ALA",
        "Error: illegal_icoor; must reference previoulsy-declared atoms or connections only.",
        "Offending icoors",
        '    icoor for CX: name atom "CX" undeclared',
        '    icoor for HB2: grand_parent atom "CY" undeclared',
        residues=(bad_ic,),
    )


def test_patch_vf2_tie_break_and_compiled_pattern_immutability():
    """Patch matching preserves NetworkX VF2 tie-break order and immutable cached patterns."""
    db = ch.ChemicalDatabase.get_default()
    gly = _res(db.residues, "GLY")
    ics = tuple(
        (
            evolve(ic, great_grand_parent="O")
            if ic.name == "HA3" and ic.great_grand_parent == "HA2"
            else ic
        )
        for ic in gly.icoors
    )
    gly_r = evolve(gly, bonds=tuple(reversed(gly.bonds)), icoors=ics)
    ca_mod = (evolve(_atom(gly, "CA"), name="<C1>"),)
    rg_nx = pm.RestypeGraphBuilder(
        {a.name: a.element for a in db.atom_types}
    ).from_raw_res(gly_r)

    def _m(x, y):
        return "element" not in y or "element" not in x or x["element"] == y["element"]

    def _pg(v):
        return _res(
            _patched(db, residues=(gly_r,), variants=(v,)).residues,
            f"GLY:{v.display_name}",
        )

    for pat in ("[H]C", "C[H]"):
        pg = read_smiles(pat, explicit_hydrogen=True, do_fill_valence=False)
        first = next(
            iso.GraphMatcher(rg_nx, pg, node_match=_m).subgraph_monomorphisms_iter()
        )
        eh = next(a for a, n in first.items() if pg.nodes[n]["name"] == "H1")
        eic = next(ic for ic in gly_r.icoors if ic.name == eh)

        p1 = _pg(
            _vt("stripH", "stripH", pat, remove_atoms=("<H1>",), modify_atoms=ca_mod)
        )
        assert [
            a.name for a in gly_r.atoms if a.name not in {x.name for x in p1.atoms}
        ] == [eh]

        ua = tuple(ch.UnresolvedAtom(atom=a) for a in ("<H1>", "<C1>", "C", "O"))
        p2 = _pg(
            _vt(
                "addTor",
                "addTor",
                pat,
                modify_atoms=ca_mod,
                add_torsions=(ch.Torsion("test_tor", *ua),),
            )
        )
        t = next(t for t in p2.torsions if t.name == "test_tor")
        assert [t.a.atom, t.b.atom, t.c.atom, t.d.atom] == [eh, "CA", "C", "O"]

        p3 = _pg(
            _vt(
                "addConn",
                "addConn",
                pat,
                add_connections=(ch.Connection(name="side", atom="<C1>"),),
                icoors=(ch.IcoorVariant(name="side", source="<H1>"),),
            )
        )
        ic_s = next(ic for ic in p3.icoors if ic.name == "side")
        attrs = ("d", "parent", "grand_parent", "great_grand_parent")
        assert tuple(getattr(ic_s, k) for k in attrs) == tuple(
            getattr(eic, k) for k in attrs
        )

    cp = pm._compiled_pattern("[H]C")
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        cp.nodes = ()
    for mp in (cp.names, cp.elements, cp.placeholders, cp.adj):
        with pytest.raises(TypeError):
            mp[0] = "X"

    bad_gly = evolve(
        gly, atoms=(evolve(gly.atoms[0], atom_type="CAb_typo"), *gly.atoms[1:])
    )
    ser_only = _vt(
        "serOnly",
        "serOnly",
        "[H]C",
        remove_atoms=("<H1>",),
        applies_to=ch.VariantScope(base_names=("SER",)),
    )
    for vs in ((), (ser_only,)):
        with pytest.raises(KeyError, match="CAb_typo"):
            _patched(db, residues=(bad_gly,), variants=vs)
        base_db = _patched(db, residues=(gly,), variants=vs)
        with pytest.raises(KeyError, match="CAb_typo"):
            base_db.with_added_residues((bad_gly,))


def test_patch_same_name_scoped_variants_and_retype_icoor_order():
    """Same-name scoped variants stay distinct and retype-only patches sort icoors."""
    db = ch.ChemicalDatabase.get_default()
    gly, ala = _res(db.residues, "GLY"), _res(db.residues, "ALA")

    def _sc(r, disp):
        return _vt(
            "same_name",
            disp,
            "NCC",
            modify_atoms=(evolve(_atom(r, "CA"), name="<C1>"),),
            applies_to=ch.VariantScope(base_names=(r.name,)),
        )

    vg, va = _sc(gly, "G_ONLY"), _sc(ala, "A_ONLY")
    nms = {
        r.name for r in _patched(db, residues=(gly, ala), variants=(vg, va)).residues
    }
    assert {"GLY:G_ONLY", "ALA:A_ONLY"} <= nms
    assert "GLY:A_ONLY" not in nms and "ALA:G_ONLY" not in nms

    ics = list(ala.icoors)
    ics[1] = evolve(ics[1], grand_parent="N", great_grand_parent="N")
    oi, ui = (next(i for i, ic in enumerate(ics) if ic.name == k) for k in ("O", "up"))
    ics[ui], ics[oi] = ics[oi], ics[ui]
    p_ala = _res(
        _patched(
            db, residues=(evolve(ala, icoors=tuple(ics)),), variants=(va,)
        ).residues,
        "ALA:A_ONLY",
    )
    pos = {ic.name: i for i, ic in enumerate(p_ala.icoors)}
    assert pos["up"] < pos["O"]


def test_ideal_coords_bit_exact_and_restypes_unshared_derived():
    """Batched ideal coords match sequential exactly; ResidueTypeSet isolates mutable derived fields."""
    pdb = _patched()
    items = [rm._icoors_arrays(r.icoors)[1:] for r in pdb.residues]
    for (anc, geom), coords in zip(
        items, ic_mod._build_coords_from_icoors_batch(items)
    ):
        assert_array_equal(coords, ic_mod._build_coords_sequential(anc, geom))

    anc_i8 = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0]], dtype=np.int8)
    g4 = np.array([[0, 0, 0], [0, 0, 1.5], [0, 1.1, 1.5], [0.8, 1.1, 1.5]], np.float64)
    ref_4 = ic_mod._build_coords_sequential(anc_i8, g4)
    batched = ic_mod._build_coords_from_icoors_batch([(anc_i8, g4)] * 40)
    assert len(batched) == 40
    assert_array_equal(batched[-1], ref_4)

    gly = _res(ch.ChemicalDatabase.get_default().residues, "GLY")
    nmc = evolve(
        gly.properties, polymer=evolve(gly.properties.polymer, mainchain_atoms=None)
    )
    rt0 = rm.refined_from_raw(evolve(gly, torsions=(), properties=nmc))
    assert rt0.n_torsions == 0 and rt0.is_torsion_mc.shape == (0,)
    with pytest.raises(TypeError):
        rm.refined_from_raw(evolve(gly, properties=nmc))

    anc_l = _i32([[0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 2, 1], [4, 3, 2]])
    g_l = np.array(
        [
            [0, 0, 0],
            [0, 0, 1.5],
            [0, 1e-6, 1.5],
            [0.5, 1e-6, 1.5],
            [1.2, 1e-6, 1.5],
            [-0.7, 1e-6, 1.5],
        ],
        dtype=np.float64,
    )
    assert_array_equal(
        ic_mod._build_coords_from_icoors_batch([(anc_l, g_l)])[0],
        ic_mod._build_coords_sequential(anc_l, g_l),
    )

    rts1 = rm.ResidueTypeSet.from_database(pdb)
    rts2 = rm.ResidueTypeSet.from_database(pdb)
    rt1, rt2 = rts1.residue_types[0], rts2.residue_types[0]
    for f in (
        "coord_dtype",
        "bond_indices",
        "connection_bond_types",
        "connection_bond_in_ring",
    ):
        assert getattr(rt1, f) is not getattr(rt2, f)
    rt1.bond_indices[0, 0] = 999
    assert rt2.bond_indices[0, 0] != 999


def test_chemical_regressions_validation_cache_uaid_and_path_distance(monkeypatch):
    """Cover patch validation, UAID broadcasting/width, cache bounds/isolation, and path distance."""
    bad = _vt(
        "bad_null_name",
        "bad",
        "[C]",
        icoors=(ch.IcoorVariant(None, "<C1>", 0.0, 0.0, 1.0, None, None, None),),
    )
    with pytest.raises(RuntimeError, match="illegal_icoor"):
        pm._validate_patch(bad)

    bt, off = _i32([[0, 0], [0, 0]]), _i32([[0, 150], [10, 160]])
    irc, ds = _i32([[[[1, 0]], [[0, 0]]], [[[1, 0]], [[0, 0]]]]), _i32([[[130, 1, 2]]])
    cases = (
        (_i32([-1, 0, 0]), 0, 0, 280, True),
        (
            _i32([-1, 0, 0]),
            np.array([0, 1]),
            np.array([0, 0]),
            [280, 290],
            [True, True],
        ),
        (np.array([[-1, 0, 0]], np.int8), np.array([0]), np.array([0]), [280], [True]),
        (_i32([[2, -1, -1]]), np.array([0]), np.array([1]), [152], [True]),
    )
    for uaid, poses, blocks, exp_idx, exp_ok in cases:
        _, idx, ok = ar.resolve_selected_uaids(uaid, poses, blocks, bt, off, irc, ds)
        if isinstance(exp_idx, int):
            assert isinstance(idx, np.integer) and idx.dtype == np.int64
            assert int(idx) == exp_idx and bool(ok) is exp_ok
        else:
            assert isinstance(idx, np.ndarray) and idx.dtype == np.int64
            assert idx.tolist() == exp_idx and ok.tolist() == exp_ok

    pdb = _patched()
    rts = rm.ResidueTypeSet.from_database(pdb)
    by = {r.name: r for r in rts.residue_types}
    ala, leu, lys = by["ALA"], by["LEU"], by["LYS"]
    assert isinstance(next(iter(leu.torsion_to_uaids.values())), list)

    class _NumpyMixin(PackedBlockTypesDeviceMixin):
        @classmethod
        def _to_device(cls, value, device):
            return np.asarray(value)

    n_arr, max_n = _i32([ala.n_atoms, leu.n_atoms]), max(ala.n_atoms, leu.n_atoms)
    assert_array_equal(
        _NumpyMixin.determine_real_atoms(max_n, n_arr, device="cpu"),
        PackedBlockTypesData.determine_real_atoms(max_n, n_arr),
    )
    assert_array_equal(
        _NumpyMixin.determine_h_atoms(pdb, max_n, n_arr, [ala, leu], device="cpu"),
        PackedBlockTypesData.determine_h_atoms(pdb, max_n, n_arr, [ala, leu]),
    )

    m_irc = np.full((1, 2, 2, 2), -1, dtype=np.int32)
    m_irc[0, 0, 1], m_irc[0, 1, 0] = [1, 0], [0, 1]
    m_args = (
        _i32([[0, 1]]),
        _i32([[0, ala.n_atoms]]),
        m_irc,
        np.zeros((2, 2, 3), np.int32),
        ala.n_atoms + lys.n_atoms,
    )
    i_neg = ar.torsion_atom_indices(
        [ala, lys],
        [(0, 0, -1, "ala_last"), (0, 1, 0, "lys0"), (0, 1, -1, "lys_last")],
        *m_args,
    )
    i_pos = ar.torsion_atom_indices(
        [ala, lys],
        [
            (0, 0, len(ala.torsions) - 1, "ala_last"),
            (0, 1, 0, "lys0"),
            (0, 1, len(lys.torsions) - 1, "lys_last"),
        ],
        *m_args,
    )
    assert_array_equal(i_neg, i_pos)
    assert not np.all(i_neg[0] == -1)
    with pytest.raises(IndexError):
        ar.torsion_atom_indices(
            [ala, lys],
            [
                (0, 0, len(ala.torsions), "ala_oob"),
                (0, 1, 0, "lys0"),
                (0, 1, 1, "lys1"),
            ],
            *m_args,
        )

    ref_db = evolve(pdb, residues=tuple(rts.residue_types[:2]))
    ra, rb = (rm.ResidueTypeSet.from_database(ref_db) for _ in range(2))
    assert (
        ra.residue_types[0] is not ref_db.residues[0]
        and ra.residue_types[0] is not rb.residue_types[0]
    )
    ra.residue_types[0].custom_tag = "isolated"
    assert not hasattr(rb.residue_types[0], "custom_tag")

    sc = rm.WeakIdentityLRU(capacity=2)
    monkeypatch.setattr(rm, "_REFINED", sc)
    for raw in pdb.residues[:12]:
        rm.cached_refined_from_raw(raw)
    assert len(sc) <= 2 and len(sc.__dict__.get("_by_id", {})) <= 2

    sb_in = _i32([[0, 0], [0, 1], [1, 0]])
    for n in (4, 80):
        sb = rm._path_distance_from_bonds(n, sb_in)
        assert sb[0, 0] == 1 and sb[1, 1] == 0
    ed = np.column_stack([np.arange(127), np.arange(1, 128)])
    pd = rm._path_distance_from_bonds(
        128, np.vstack([ed, ed[:, ::-1]]).astype(np.int32)
    )
    assert pd[0, 0] == 0 and pd[0, 1] == 1 and pd[0, 5] == 5 and pd[0, 6] == 6
