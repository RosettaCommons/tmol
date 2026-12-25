"""Terminal forms selected from supplied atoms and covalent connections."""

import numpy as np
import pytest
from atomworks.io.utils.ccd import atom_array_from_ccd_code

from tests.data import data_path
from tmol_core.chemical.default import (
    default_canonical_ordering,
    default_patched_chemical_database,
)
from tmol_core.io import atom_array_from_file
from tmol_core.io.input_termini import (
    EXPLICIT_TERMINI,
    _validate_connection_hydrogens,
    _with_stated_termini,
)


def test_supplied_terminus_does_not_remove_an_explicit_covalent_bond():
    structure = atom_array_from_file(
        data_path("sweep_regressions", "stated_terminus_5lh4.pdb")
    )
    c = np.flatnonzero((structure.res_id == 130) & (structure.atom_name == "C"))[0]
    n = np.flatnonzero((structure.res_id == 132) & (structure.atom_name == "N"))[0]
    structure.bonds.add_bond(int(c), int(n), 1)
    with pytest.raises(ValueError, match="Stated terminus.*ALA/N -- A:130:SER/C"):
        _with_stated_termini(structure, default_patched_chemical_database())


def test_nonterminal_hydrogens_do_not_close_polymer_connections():
    structure = atom_array_from_ccd_code("SER")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "OXT", "HXT"))]
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    if EXPLICIT_TERMINI in marked.get_annotation_categories():
        assert not marked.get_annotation(EXPLICIT_TERMINI).any()


@pytest.mark.parametrize("bonds_given", [False, True])
def test_stated_termini_use_database_residue_aliases(bonds_given):
    structure = atom_array_from_ccd_code("MSE")
    if not bonds_given:
        structure.bonds = None
    original = structure.copy()
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    assert (marked.get_annotation(EXPLICIT_TERMINI) == 3).all()
    np.testing.assert_array_equal(marked.res_name, original.res_name)
    np.testing.assert_array_equal(marked.coord, original.coord)
    if not bonds_given:
        assert structure.bonds is None
        assert marked.bonds is not None


def test_connection_hydrogen_capacity_includes_charged_terminal_forms():
    import biotite.structure as struc

    structure = atom_array_from_file(
        data_path("sweep_regressions", "stated_terminus_5lh4.pdb")
    )
    structure = structure[structure.res_id == 132]
    structure = _with_stated_termini(structure, default_patched_chemical_database())
    n = int(np.flatnonzero(structure.atom_name == "N")[0])
    hydrogen = structure[structure.atom_name == "H1"].copy()
    for count in (3, 4):
        hydrogen.atom_name[:] = f"addedH{count}"
        structure = struc.concatenate([structure, hydrogen])
        structure.bonds.add_bond(n, len(structure) - 1, struc.BondType.SINGLE)
        if count == 3:
            _validate_connection_hydrogens(
                structure, default_patched_chemical_database()
            )
        else:
            with pytest.raises(
                ValueError, match="supplied 4, database forms support at most 3"
            ):
                _validate_connection_hydrogens(
                    structure, default_patched_chemical_database()
                )


@pytest.mark.parametrize("renamed", ["hydrogen", "heavy_element", "heavy_parent"])
def test_terminal_name_requires_chemical_identity(renamed):
    structure = atom_array_from_ccd_code("SER")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "OXT", "HXT"))]
    if renamed == "hydrogen":
        structure.atom_name[structure.atom_name == "HG"] = "H3"
    elif renamed == "heavy_element":
        structure.atom_name[structure.atom_name == "CB"] = "OXT"
    else:
        structure.atom_name[structure.atom_name == "OG"] = "OXT"
    original = structure.copy()
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    if EXPLICIT_TERMINI in marked.get_annotation_categories():
        assert not marked.get_annotation(EXPLICIT_TERMINI).any()
    np.testing.assert_array_equal(marked.coord, original.coord)
    np.testing.assert_array_equal(marked.bonds.as_array(), original.bonds.as_array())


def test_terminal_oxygen_coordinated_to_metal_still_closes_port():
    import biotite.structure as struc

    structure = atom_array_from_ccd_code("ALA")
    structure = structure[~np.isin(structure.atom_name, ("H2", "H3", "HXT"))]
    metal = struc.AtomArray(1)
    metal.res_name[:] = "ZN"
    metal.atom_name[:] = "ZN"
    metal.element[:] = "ZN"
    metal.res_id[:] = 2
    metal.coord[:] = [10, 10, 10]
    structure = struc.concatenate([structure, metal])
    oxygen = int(np.flatnonzero(structure.atom_name == "OXT")[0])
    structure.bonds.add_bond(oxygen, len(structure) - 1, struc.BondType.COORDINATION)
    marked = _with_stated_termini(structure, default_patched_chemical_database())
    assert (marked.get_annotation(EXPLICIT_TERMINI)[:-1] == 2).all()
    np.testing.assert_array_equal(marked.bonds.as_array(), structure.bonds.as_array())


def test_pdb_explicit_connection_does_not_erase_supplied_terminus(tmp_path):
    source = data_path("sweep_regressions", "supplied_terminus_1hdq.pdb").read_text()
    serial = {
        (int(line[22:26]), line[12:16].strip()): int(line[6:11])
        for line in source.splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    }
    path = tmp_path / "contradiction.pdb"
    path.write_text(
        source.replace(
            "END\n", f"CONECT{serial[273, 'C']:5d}{serial[274, 'N']:5d}\nEND\n"
        )
    )
    with pytest.raises(ValueError, match="Stated terminus.*THR/N -- A:273:ASP/C"):
        atom_array_from_file(path)


_DNA = ("DA", "DC", "DG", "DT")
_NA_MAINCHAIN = ("P", "O5'", "C5'", "C4'", "C3'", "O3'")


@pytest.mark.parametrize("name3s", [_DNA, ("A", "C", "G", "U")])
def test_na_restypes_in_canonical_ordering(name3s):
    co = default_canonical_ordering()
    for name in name3s:
        assert name in co.restype_io_equiv_classes
        assert co.restypes_mainchain_atoms[name] == _NA_MAINCHAIN
        assert name in co.restypes_default_termini_mapping


def test_dna_five_prime_phosphate_is_not_required():
    co = default_canonical_ordering()
    for name in _DNA:
        assert co.restypes_mainchain_atoms[name][0] == "P"
        assert co.restypes_required_mainchain_atoms[name] == _NA_MAINCHAIN[1:]
    for name in ("ALA", "GLY", "PRO"):
        assert co.restypes_required_mainchain_atoms[name] == ("N", "CA", "C")


@pytest.mark.parametrize("trade_heavy", [False, True])
def test_terminal_selection_never_trades_a_supplied_atom(trade_heavy):
    """More hydrogen-name matches cannot compensate for losing a supplied oxygen."""
    from tmol_core.io.canonical_selection import canonical_atom_termini

    # Supplied atoms are O, H, H2, H3 and OXT. Reject a patch that drops O.
    absent = np.array(
        [[False, True, True, True, True], [trade_heavy, True, False, False, False]]
    )
    candidates = np.zeros((1, 4, 1, 1), np.int64)
    candidates[0, 3, 0, 0] = 1
    result = canonical_atom_termini(
        np.ones((1, 1, 5), bool),
        np.zeros((1, 1), np.int64),
        np.zeros((1, 1), np.int64),
        np.zeros((1, 1), np.int64),
        np.array([[[False, True]]]),
        np.ones((1, 1), bool),
        candidates,
        np.ones_like(candidates, bool),
        absent,
    )
    assert result.item() == (0 if trade_heavy else 3)


def test_incremental_termini_and_protonation_match_full_scan_for_custom_polymer():
    import attr
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.input_termini import (
        _connection_hydrogen_capacities,
        _terminal_chemistry,
    )
    from tmol_core.io.protonation_input import _database_forms
    from tmol_core.io.structure_context import _can_skip_pass2_termini

    base_chem = default_patched_chemical_database()
    ala = next(r for r in base_chem.residues if r.name == "ALA")
    custom_poly = attr.evolve(
        ala,
        name="XPL",
        base_name="XPL",
        name3="XPL",
        io_equiv_class="XPL",
    )
    nonpoly = next(r for r in base_chem.residues if not r.properties.polymer.is_polymer)
    custom_lig = attr.evolve(
        nonpoly,
        name="XLG",
        base_name="XLG",
        name3="XLG",
        io_equiv_class="XLG",
    )
    ext_poly = base_chem.with_added_residues([custom_poly, custom_lig])
    detached_poly = attr.evolve(ext_poly)
    assert not hasattr(detached_poly, "_parent_db")
    assert ext_poly == detached_poly

    assert _connection_hydrogen_capacities(ext_poly) == _connection_hydrogen_capacities(
        detached_poly
    )
    assert _terminal_chemistry(ext_poly, None) == _terminal_chemistry(
        detached_poly, None
    )
    assert _terminal_chemistry(
        ext_poly, CanonicalOrdering.from_chemdb(ext_poly)
    ) == _terminal_chemistry(detached_poly, None)
    assert _database_forms(ext_poly) == _database_forms(detached_poly)

    # Custom non-canonical polymer adds up/down connections -> must NOT skip Pass-2 termini.
    structure = atom_array_from_ccd_code("ALA")
    assert not _can_skip_pass2_termini(
        structure, base_chem, ext_poly, CanonicalOrdering.from_chemdb(ext_poly)
    )
    # Pure ligand without up/down connections -> safe to skip Pass-2 termini.
    ext_lig = base_chem.with_added_residues([custom_lig])
    assert _can_skip_pass2_termini(
        structure, base_chem, ext_lig, CanonicalOrdering.from_chemdb(ext_lig)
    )


def test_incremental_io_caches_guard_shadowing_and_parent_mutation():
    import attr
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.input_termini import (
        _connection_hydrogen_capacities,
        _terminal_chemistry,
    )
    from tmol_core.io.protonation_input import _database_forms
    from tmol_core.io.structure_context import _can_skip_pass2_termini

    base_chem = default_patched_chemical_database()
    structure = atom_array_from_ccd_code("ALA")
    nonpoly = next(r for r in base_chem.residues if not r.properties.polymer.is_polymer)
    custom_lig = attr.evolve(
        nonpoly,
        name="XL2",
        base_name="XL2",
        name3="XL2",
        io_equiv_class="XL2",
    )

    # 1. Appended atom type sharing a name with a parent atom type (different element).
    parent_c_type = next(a for a in base_chem.atom_types if a.element.upper() == "C")
    shadow_atom_type = attr.evolve(parent_c_type, element="H")
    ext_shadow_at = base_chem.with_added_residues(
        [custom_lig],
        atom_types=(*base_chem.atom_types, shadow_atom_type),
    )
    detached_shadow_at = attr.evolve(ext_shadow_at)
    assert _connection_hydrogen_capacities(
        ext_shadow_at
    ) == _connection_hydrogen_capacities(detached_shadow_at)
    assert _terminal_chemistry(ext_shadow_at, None) == _terminal_chemistry(
        detached_shadow_at, None
    )
    assert _database_forms(ext_shadow_at) == _database_forms(detached_shadow_at)
    assert not _can_skip_pass2_termini(
        structure,
        base_chem,
        ext_shadow_at,
        CanonicalOrdering.from_chemdb(ext_shadow_at),
    )

    # 2. Post-derivation mutation of parent residues list (in-place element replacement).
    mutable_parent = attr.evolve(base_chem, residues=list(base_chem.residues))
    ext_from_mutable = mutable_parent.with_added_residues([custom_lig])
    detached_mutable = attr.evolve(ext_from_mutable)
    # Replace an entry in place (keeps length identical) BEFORE warming parent caches.
    mutable_parent.residues[0] = custom_lig
    assert _connection_hydrogen_capacities(
        ext_from_mutable
    ) == _connection_hydrogen_capacities(detached_mutable)
    assert _terminal_chemistry(ext_from_mutable, None) == _terminal_chemistry(
        detached_mutable, None
    )
    assert _database_forms(ext_from_mutable) == _database_forms(detached_mutable)
    assert not _can_skip_pass2_termini(
        structure,
        mutable_parent,
        ext_from_mutable,
        CanonicalOrdering.from_chemdb(ext_from_mutable),
    )

    # 3. Appended residue shadowing a parent residue's name or base_name.
    ala = next(r for r in base_chem.residues if r.name == "ALA")
    shadow_base = attr.evolve(
        nonpoly,
        name="ALA_CUSTOM_LIG",
        base_name=ala.base_name,
        name3="ALC",
        io_equiv_class="ALC",
    )
    ext_shadow_base = base_chem.with_added_residues([shadow_base])
    detached_shadow_base = attr.evolve(ext_shadow_base)
    assert _connection_hydrogen_capacities(
        ext_shadow_base
    ) == _connection_hydrogen_capacities(detached_shadow_base)
    assert _terminal_chemistry(ext_shadow_base, None) == _terminal_chemistry(
        detached_shadow_base, None
    )
    assert _database_forms(ext_shadow_base) == _database_forms(detached_shadow_base)
    assert not _can_skip_pass2_termini(
        structure,
        base_chem,
        ext_shadow_base,
        CanonicalOrdering.from_chemdb(ext_shadow_base),
    )

    shadow_name = attr.evolve(
        nonpoly,
        name=ala.name,
        base_name="XSHD",
        name3="XSH",
        io_equiv_class="XSH",
    )
    ext_shadow_name = base_chem.with_added_residues([shadow_name])
    detached_shadow_name = attr.evolve(ext_shadow_name)
    assert _terminal_chemistry(ext_shadow_name, None) == _terminal_chemistry(
        detached_shadow_name, None
    )
    assert not _can_skip_pass2_termini(
        structure,
        base_chem,
        ext_shadow_name,
        CanonicalOrdering.from_chemdb(ext_shadow_name),
    )


def test_patched_chemical_database_pickle_roundtrip():
    import pickle
    import attr
    from tmol_core.io.input_termini import (
        _connection_hydrogen_capacities,
        _terminal_chemistry,
    )
    from tmol_core.io.protonation_input import _database_forms

    base_chem = default_patched_chemical_database()
    nonpoly = next(r for r in base_chem.residues if not r.properties.polymer.is_polymer)
    custom_lig = attr.evolve(
        nonpoly,
        name="XPK",
        base_name="XPK",
        name3="XPK",
        io_equiv_class="XPK",
    )
    ext = base_chem.with_added_residues([custom_lig])
    assert getattr(ext, "_parent_db", None) is not None
    assert getattr(ext, "_prefix_len", 0) == len(base_chem.residues)

    restored = pickle.loads(pickle.dumps(ext))
    assert restored == ext
    assert restored._parent_db is None
    assert restored._prefix_len == 0
    assert _connection_hydrogen_capacities(restored) == _connection_hydrogen_capacities(
        ext
    )
    assert _terminal_chemistry(restored, None) == _terminal_chemistry(ext, None)
    assert _database_forms(restored) == _database_forms(ext)


def test_parent_mutation_after_warming_and_empty_tail_patch_check():
    import attr
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.input_termini import (
        _connection_hydrogen_capacities,
        _terminal_chemistry,
        _validate_connection_hydrogens,
    )
    from tmol_core.io.protonation_input import _database_forms
    from tmol_core.io.structure_context import _can_skip_pass2_termini

    base_chem = default_patched_chemical_database()
    nonpoly = next(r for r in base_chem.residues if not r.properties.polymer.is_polymer)
    custom_lig = attr.evolve(
        nonpoly,
        name="XMW",
        base_name="XMW",
        name3="XMW",
        io_equiv_class="XMW",
    )

    # 1. Warm parent caches FIRST, mutate parent in-place, THEN derive child.
    # Child must not inherit stale pre-mutation parent cache state.
    mutable_parent = attr.evolve(
        base_chem,
        residues=list(base_chem.residues),
        atom_types=list(base_chem.atom_types),
    )
    structure = atom_array_from_ccd_code("ALA")
    _validate_connection_hydrogens(structure, mutable_parent)
    _with_stated_termini(structure, mutable_parent)
    _database_forms(mutable_parent)

    # Replace ALA residue entry in place (length unchanged) so parent caches are stale.
    ala_idx = next(i for i, r in enumerate(mutable_parent.residues) if r.name == "ALA")
    ala_res = mutable_parent.residues[ala_idx]
    stripped_ala = attr.evolve(
        ala_res,
        atoms=tuple(a for a in ala_res.atoms if a.name != "H"),
        bonds=tuple(b for b in ala_res.bonds if "H" not in b[:2]),
    )
    mutable_parent.residues[ala_idx] = stripped_ala

    child = mutable_parent.with_added_residues([custom_lig])
    detached_child = attr.evolve(child)
    assert _connection_hydrogen_capacities(child) == _connection_hydrogen_capacities(
        detached_child
    )
    assert _terminal_chemistry(child, None) == _terminal_chemistry(detached_child, None)
    assert _database_forms(child) == _database_forms(detached_child)

    # 2. _can_skip_pass2_termini must not return True on empty tail when
    # terminal/variant patches differ.
    empty_tail_child = base_chem.with_added_residues([])
    base_co = CanonicalOrdering.from_chemdb(base_chem)
    altered_co = attr.evolve(
        base_co,
        up_termini_patches=base_co.up_termini_patches | {"CustomUpPatch"},
    )
    assert not _can_skip_pass2_termini(
        structure, base_chem, empty_tail_child, altered_co
    )
    altered_variants_child = attr.evolve(
        empty_tail_child, variants=base_chem.variants[:-1]
    )
    altered_variants_child._parent_db = empty_tail_child._parent_db
    altered_variants_child._prefix_len = empty_tail_child._prefix_len
    assert not _can_skip_pass2_termini(
        structure, base_chem, altered_variants_child, None
    )
