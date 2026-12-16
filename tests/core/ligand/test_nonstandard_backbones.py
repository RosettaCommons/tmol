from __future__ import annotations
import logging
import numpy
import pytest
import biotite.structure as struc
import biotite.structure.info as info
from tmol_core.ligand._polymer_profile import _profile_for_atom_array

# code -> (what the backbone is, whether it is an unmodified alpha backbone,
#          the atoms that bond to the neighbouring residues)
#
# The connection atoms are what a structure supplies and a bare component does
# not. Gamma-glutamate is the case that needs them: it carries an intact alpha
# fragment, and only the fact that the chain runs through CD says the residue
# is not an alpha amino acid.
_BACKBONE_CLASSES: dict[str, tuple[str, bool, frozenset]] = {
    "MLE": ("N-methylated alpha (N-methylleucine)", False, frozenset({"N", "C"})),
    "SAR": (
        "peptoid, N-substituted glycine (sarcosine)",
        False,
        frozenset({"N", "C"}),
    ),
    "B3K": ("beta amino acid (beta-lysine)", False, frozenset({"N", "C"})),
    "FGA": (
        "gamma-linked peptide (gamma-D-glutamate)",
        False,
        frozenset({"N", "CD"}),
    ),
    "HAO": (
        "peptide-like, no amino-acid backbone at all",
        False,
        frozenset({"N", "C"}),
    ),
    "AC5": (
        "alpha, disubstituted at CA (aminocyclopentanecarboxylate)",
        True,
        frozenset({"N", "C"}),
    ),
    "HYP": (
        "alpha, ring closed onto N (hydroxyproline)",
        True,
        frozenset({"N", "C"}),
    ),
}


def _adjacency(atom_array):
    names = {i: str(n) for i, n in enumerate(atom_array.atom_name)}
    adj: dict[str, set[str]] = {}
    for i, j, _order in atom_array.bonds.as_array():
        adj.setdefault(names[i], set()).add(names[j])
        adj.setdefault(names[j], set()).add(names[i])
    return adj


def _leaving_group(atom_array, connection_atom: str) -> set[str]:
    """Atoms the CCD carries that a residue in a chain gives up at this atom.

    A component is defined as the free molecule, so each connection point still
    holds what the peptide bond would displace: a proton on the amine, a
    hydroxyl on the acid. Which one depends on the atom the chain leaves from,
    and gamma-glutamate makes that concrete -- it links through CD, so its
    alpha carboxyl keeps its OXT.
    """
    adj = _adjacency(atom_array)
    element = {str(n): str(e) for n, e in zip(atom_array.atom_name, atom_array.element)}
    neighbours = sorted(adj.get(connection_atom, ()))
    if element.get(connection_atom) == "N":
        protons = [n for n in neighbours if element.get(n) == "H"]
        return {protons[-1]} if protons else set()
    for neighbour in neighbours:
        if element.get(neighbour) != "O":
            continue
        protons = [n for n in adj.get(neighbour, ()) if element.get(n) == "H"]
        if protons:
            return {neighbour, *protons}
    return set()


def _connection_atoms(code: str) -> frozenset:
    return _BACKBONE_CLASSES[code][2]


def _residue(code: str):
    """A CCD component as it appears mid-chain, with its bond table."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped: set[str] = set()
    for connection_atom in _BACKBONE_CLASSES[code][2]:
        dropped |= _leaving_group(atom_array, connection_atom)
    keep = ~numpy.isin(atom_array.atom_name, sorted(dropped))
    return atom_array[keep]


def _heavy_only(atom_array):
    """Drop explicitly modeled hydrogens while preserving heavy topology."""
    return atom_array[~numpy.isin(atom_array.element, ("H", "D"))]


def test_every_class_is_reachable() -> None:
    """The fixtures come from the CCD, so they must actually be defined there."""
    for code in _BACKBONE_CLASSES:
        residue = _residue(code)
        assert residue.array_length() > 0, code
        assert residue.bonds is not None and residue.bonds.get_bond_count() > 0, code


def test_the_amide_nitrogen_rule_separates_proline_from_n_methyl() -> None:
    """The clause that keeps HYP as alpha and sends N-methyl to the ligand path.

    A substituent on the amide nitrogen is allowed only where it closes a ring
    back onto the mainchain, as proline's CD does.
    """

    def exocyclic_n_substituents(code):
        atom_array = _residue(code)
        adj = _adjacency(atom_array)
        element = {
            str(n): str(e) for n, e in zip(atom_array.atom_name, atom_array.element)
        }
        out = []
        for substituent in adj.get("N", ()):
            if element.get(substituent) == "H" or substituent == "CA":
                continue
            seen, stack, reaches = {"N"}, [substituent], False
            while stack:
                current = stack.pop()
                if current == "CA":
                    reaches = True
                    break
                if current in seen:
                    continue
                seen.add(current)
                stack.extend(adj.get(current, ()))
            if not reaches:
                out.append(substituent)
        return out

    assert exocyclic_n_substituents("HYP") == []
    assert exocyclic_n_substituents("AC5") == []
    assert exocyclic_n_substituents("MLE") == ["CN"]
    assert exocyclic_n_substituents("SAR") == ["CN"]


# code -> (the atom it is bonded through, the mainchain that should be found)
# code -> (the connection the structure shows, the mainchain inferred from it).
# FGA links through CD and ACB through CG, but at a terminus nothing says so:
# both carry an intact alpha backbone, which is what an unambiguous chemistry
# test finds and what a residue linked conventionally almost always uses.
_TERMINAL_CASES = {
    "SAR": ("C", ("N", "CA", "C")),
    "FGA": ("N", ("N", "CA", "C")),
    "ACB": ("N", ("N", "CA", "C")),
}


def _residue_bonded_only_at(code: str, connection_atom: str):
    """A component as it appears at a chain end: one connection open, one intact."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped = _leaving_group(atom_array, connection_atom)
    return atom_array[~numpy.isin(atom_array.atom_name, sorted(dropped))]


@pytest.mark.parametrize("code", sorted(_TERMINAL_CASES))
def test_a_terminal_residue_finds_its_other_end(code: str) -> None:
    """One connection does not say where the backbone stops; chemistry does.

    A single candidate for the other end settles it. Where more than one
    qualifies the conventional backbone wins, which is why gamma-glutamate and
    beta-aspartate resolve to their alpha backbones here: seen only at a
    terminus, nothing distinguishes the sidechain carbon they really link
    through. A copy of either in a chain is read correctly, from its bonds.
    """
    connection_atom, expected = _TERMINAL_CASES[code]
    residue = _residue_bonded_only_at(code, connection_atom)

    profile = _profile_for_atom_array(residue, frozenset({connection_atom}))
    assert profile is not None, f"{code} was refused"
    assert profile.mainchain_atoms == expected


def test_an_ambiguous_terminal_residue_is_reported_once(caplog) -> None:
    # an N-terminal ASN could continue through N or ND2; every load meets it
    from tmol_core.ligand._polymer_profile import (
        _warn_terminal_ambiguity,
        _completed_connection_atoms,
    )

    residue = _residue_bonded_only_at("ASN", "C")
    _warn_terminal_ambiguity.cache_clear()
    with caplog.at_level(logging.WARNING, logger="tmol_core.ligand._polymer_profile"):
        for _ in range(3):
            ends = _completed_connection_atoms(residue, frozenset({"C"}))
            assert ends == frozenset({"C", "N"})
    assert (
        sum("seen only at a chain terminus" in r.message for r in caplog.records) == 1
    )


def test_heavy_only_terminal_sar_is_a_polymer_but_b3k_stays_ambiguous() -> None:
    """Infer one supported amine endpoint without guessing between two."""
    sar = _heavy_only(_residue_bonded_only_at("SAR", "C"))
    profile = _profile_for_atom_array(sar, frozenset({"C"}))
    assert profile is not None
    assert profile.mainchain_atoms == ("N", "CA", "C")

    b3k = _heavy_only(_residue_bonded_only_at("B3K", "C"))
    assert _profile_for_atom_array(b3k, frozenset({"C"})) is None


def test_unsupported_heavy_only_nitrogen_is_not_a_cap() -> None:
    """A multiply bonded nitrogen is unknown, not evidence of saturation."""
    residue = _heavy_only(_residue_bonded_only_at("SAR", "C"))
    indices = {str(name): i for i, name in enumerate(residue.atom_name)}
    bonds = residue.bonds.as_array()
    edge = numpy.all(
        numpy.sort(bonds[:, :2], axis=1) == sorted((indices["N"], indices["CN"])),
        axis=1,
    )
    bonds[edge, 2] = int(struc.BondType.DOUBLE)
    residue.bonds = struc.BondList(len(residue), bonds)

    assert _profile_for_atom_array(residue, frozenset({"C"})) is None


@pytest.mark.parametrize(
    "code, connection_atom, leaving, is_cap",
    [
        # 5T4J's aldimine: the carbonyl oxygen itself leaves C4A
        ("PLP", "C4A", ("O4A", "H4A"), False),
        # an aldehyde carbon keeps its C=O and caps like an acyl group
        ("PLP", "C4A", ("H4A",), True),
        ("ACE", "C", ("H",), True),
    ],
)
def test_a_carbon_caps_a_chain_only_as_an_acyl_carbon(
    code: str, connection_atom: str, leaving: tuple[str, ...], is_cap: bool
) -> None:
    """A terminating carbon without C=O/C=S makes an attachment, not a peptide bond."""
    residue = info.residue(code)
    residue.res_name[:] = code
    residue = _heavy_only(residue[~numpy.isin(residue.atom_name, leaving)])

    profile = _profile_for_atom_array(residue, frozenset({connection_atom}))
    assert (profile is not None) == is_cap
    if is_cap:
        assert profile.up == ("up", connection_atom)


@pytest.mark.parametrize(
    "code, connections, expected",
    [
        ("B3K", frozenset({"N", "C"}), ("N", "CA", "CB", "C")),
        ("FGA", frozenset({"N", "CD"}), ("N", "CA", "CB", "CG", "CD")),
    ],
)
def test_heavy_only_internal_beta_and_gamma_use_observed_endpoints(
    code: str, connections: frozenset, expected: tuple[str, ...]
) -> None:
    """Observed internal connections define non-alpha backbone paths."""
    profile = _profile_for_atom_array(_heavy_only(_residue(code)), connections)
    assert profile is not None
    assert profile.mainchain_atoms == expected


@pytest.mark.parametrize("code", ["GLU", "ASP", "ASN", "GLN"])
def test_a_free_sidechain_acid_does_not_outrank_the_backbone(code: str) -> None:
    """The chain continues through the backbone, not through a sidechain acid.

    A residue at a C-terminus whose terminal hydroxyl was never modeled carries
    one oxygen on its backbone carbonyl, where a free sidechain carboxylate
    carries two -- so counting oxygens picks the sidechain and silently reads
    the backbone as a gamma or beta one. What separates them is the nitrogen an
    amide sidechain carbon carries and a backbone carbonyl does not.
    """
    residue = info.residue(code)
    residue.res_name[:] = code
    residue = residue[~numpy.isin(residue.atom_name, ["OXT", "HXT"])]

    profile = _profile_for_atom_array(residue, frozenset({"N"}))
    assert profile is not None, f"{code} was refused"
    assert profile.mainchain_atoms == ("N", "CA", "C")


def test_a_terminal_residue_is_completed_under_an_unknown_name() -> None:
    """The other end comes from chemistry, so the residue code cannot matter."""
    from tmol_core.ligand._polymer_profile import _completed_connection_atoms

    residue = _residue_bonded_only_at("SAR", "C")
    # a name no dictionary defines, so nothing is declared about it
    residue.res_name[:] = "X_"
    assert _completed_connection_atoms(residue, frozenset({"C"})) == frozenset(
        {"N", "C"}
    )


def _structure(stem: str):
    """A fixture as tmol reads it: bonded, and complete where the density was not."""
    from tmol_core.io import atom_array_from_file
    from tests.data import data_path

    return atom_array_from_file(data_path("ncaa_fixtures") / f"{stem}.cif")


# --------------------------------------------------------------------------- #
# where a residue's complete chemistry comes from
# --------------------------------------------------------------------------- #
# 3C3G resolves no sidechain for B3K, so a residue type built from its atoms
# alone would be a different, shorter molecule -- the pipeline protonates the
# truncation rather than leaving it open. What the residue actually is has to
# come from somewhere else, and there are three sources in decreasing
# authority: the file's own chem_comp_atom/chem_comp_bond, the component
# dictionary, and nothing at all.
_TRUNCATED = ("B3K", 25, 4)


def test_b3k_endpoint_inference_uses_complete_template_before_restoration(
    monkeypatch,
) -> None:
    """A missing sidechain amine remains an ambiguity after heavy restoration."""
    from tmol_core.io import cif as _cif
    from tmol_core.ligand import _polymer_profile

    template = info.residue("B3K")
    template.res_name[:] = "B3K"
    residue = _heavy_only(_residue_bonded_only_at("B3K", "C"))
    residue = residue[residue.atom_name != "NZ"]
    partner = struc.AtomArray(1)
    partner.atom_name[:] = "X"
    partner.element[:] = "C"
    partner.res_name[:] = "LNK"
    partner.chain_id[:] = residue.chain_id[0]
    partner.res_id[:] = int(residue.res_id[0]) + 1
    partner.coord[:] = residue.coord[0]
    structure = struc.concatenate([residue, partner])
    carbonyl = int(numpy.flatnonzero(structure.atom_name == "C")[0])
    structure.bonds.add_bond(carbonyl, len(residue), struc.BondType.SINGLE)

    inferred_from = []
    completed_connection_atoms = _polymer_profile._completed_connection_atoms

    def record_inference_source(atom_array, connection_atoms):
        inferred_from.append(frozenset(atom_array.atom_name))
        return completed_connection_atoms(atom_array, connection_atoms)

    monkeypatch.setattr(
        _polymer_profile, "_completed_connection_atoms", record_inference_source
    )
    restored = _cif._with_unresolved_atoms(structure, {"B3K": template})

    assert inferred_from and "NZ" in inferred_from[0]
    b3k = restored[restored.res_name == "B3K"]
    assert "NZ" in set(b3k.atom_name)
    assert completed_connection_atoms(b3k, frozenset({"C"})) == frozenset({"C"})


def test_declared_geometry_requires_observed_placement_anchors() -> None:
    """Complete a partial residue, but reject one with no resolved atoms."""
    from tmol_core.ligand._detect import _with_resolved_coordinates

    code = _TRUNCATED[0]
    template = _structure("beta_peptide_3c3g")._custom_ccd_registry[code].copy()

    partial = template.copy()
    partial._custom_ccd_registry = {code: template}
    partial.coord[-1] = numpy.nan
    resolved = _with_resolved_coordinates(partial, code)
    assert resolved is not None
    assert numpy.isfinite(resolved.coord).all()
    numpy.testing.assert_array_equal(resolved.coord[:-1], partial.coord[:-1])

    unresolved = template.copy()
    unresolved._custom_ccd_registry = {code: template}
    unresolved.coord[:] = numpy.nan
    assert _with_resolved_coordinates(unresolved, code) is None


def test_a_dictionary_entry_for_a_different_molecule_is_not_used(caplog) -> None:
    """A code invented for a residue usually names something else entirely.

    The dictionary defines tens of thousands of components, so completing by
    code alone would take atoms from an unrelated molecule -- X3K is a real
    entry, and not this residue. Refusing it as a description leaves nothing to
    say whether what was resolved is the whole residue, so the residue is taken
    as it stands and the doubt is reported.
    """
    from tmol_core.io.cif import _with_unresolved_atoms

    structure = _structure("beta_peptide_3c3g")
    structure.res_name[structure.res_name == _TRUNCATED[0]] = "X3K"

    with caplog.at_level(logging.WARNING, logger="tmol_core.io.cif"):
        taken_as_is = _with_unresolved_atoms(structure, {})

    assert taken_as_is.array_length() == structure.array_length()
    assert any("does not account for" in r.message for r in caplog.records)
