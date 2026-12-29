"""Preparation of noncanonical polymer residues."""

from __future__ import annotations

import itertools

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.core.ligand._components import UNDEFINED_CODE, first_residue, ncaa_structure
from tests.data import data_path
from tests.scientific.execution import assert_fd
from tmol_core.backend import get_backend
from tmol_core.ligand import LigandPreparationError
from tmol_core.ligand._polymer_profile import _alpha_profile
from tmol_core.ligand._preparation import (
    _ideal_coords_by_name,
    _prepare_polymer_residue,
)
from tmol_core.ligand._registry import _rebuild_canonical_ordering

pytestmark = pytest.mark.usefixtures("conformer_execution")

FIXTURE_DIR = data_path("ncaa_fixtures")
CAP_FIXTURE = "capped_peptide_ace_nme"
NH2_FIXTURE = "capped_peptide_ace_nh2"

_FIXTURES = {
    "phosphopeptide_5ema": ("SEP", -2.0, 3),
    "collagen_hyp_1bkv": ("HYP", 0.0, 4),
}
_CAPS = {
    "ACE": ("up", "C", {"C": "CObb", "O": "OCbb"}),
    "NME": ("down", "N", {"N": "Nbb"}),
}


def _alpha():
    return _alpha_profile(get_backend().ParameterDatabase.get_default().chemical)


def _prepare(stem: str, res_name: str, connection_atoms=None):
    param_db = get_backend().ParameterDatabase.get_default()
    residue = first_residue(ncaa_structure(stem), res_name)
    prep = _prepare_polymer_residue(
        residue,
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=connection_atoms,
    )
    return residue, prep


def _neighbors(restype, atom: str) -> set[str]:
    return {b if a == atom else a for a, b, *_ in restype.bonds if atom in (a, b)}


def _assert_alpha_amino_acid(residue: struc.AtomArray, prep) -> None:
    restype = prep.residue_type
    names = {a.name for a in restype.atoms}
    assert len(names) == len(restype.atoms), "duplicate atom names"
    assert names.isdisjoint(_alpha().cap_names)
    input_heavy = {
        str(n)
        for n, e in zip(residue.atom_name, residue.element)
        if str(e).strip().upper() != "H"
    }
    assert input_heavy <= names
    assert {c.name: c.atom for c in restype.connections} == {"down": "N", "up": "C"}

    polymer = restype.properties.polymer
    assert polymer.polymer_type == "amino_acid"
    assert polymer.backbone_type == "alpha_aa"
    assert polymer.sidechain_chirality == "l"
    assert tuple(polymer.mainchain_atoms) == _alpha().mainchain_atoms

    types = {a.name: a.atom_type for a in restype.atoms}
    assert types["CA"] == "CAbb" and types["C"] == "CObb" and types["O"] == "OCbb"
    assert types["N"] in _alpha().amide_n_types

    torsions = [t.name for t in restype.torsions]
    assert torsions[:3] == ["phi", "psi", "omega"]
    assert torsions[3:] == [f"chi{i + 1}" for i in range(len(torsions) - 3)]
    assert {ic.name for ic in restype.icoors} >= names

    charges = prep.partial_charges
    assert set(charges) == names
    net = sum(charges.values())
    assert net == pytest.approx(round(net), abs=1e-3)

    coords = _ideal_coords_by_name(restype)
    for a, b, *_ in restype.bonds:
        d = float(np.linalg.norm(coords[a] - coords[b]))
        assert 0.9 < d < 2.0, f"{a}-{b} bond length {d:.3f} A is not chemical"
    for a, b in itertools.combinations(sorted(names), 2):
        d = float(np.linalg.norm(coords[a] - coords[b]))
        assert d > 0.7, f"{a} and {b} are {d:.3f} A apart"


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_prepare_polymer_residue(stem: str) -> None:
    res_name, net_charge, n_chi = _FIXTURES[stem]
    residue, prep = _prepare(stem, res_name)
    restype = prep.residue_type
    assert restype.name == res_name
    _assert_alpha_amino_acid(residue, prep)
    assert sum(prep.partial_charges.values()) == pytest.approx(net_charge, abs=1e-3)
    assert sum(t.name.startswith("chi") for t in restype.torsions) == n_chi


def test_hydroxyproline_nitrogen_is_substituted() -> None:
    """HYP closes its sidechain onto N, which therefore carries no hydrogen."""
    _, prep = _prepare("collagen_hyp_1bkv", "HYP")
    restype = prep.residue_type
    types = {a.name: a.atom_type for a in restype.atoms}
    assert types["N"] == "Npro"
    assert not any(types[n].startswith("H") for n in _neighbors(restype, "N"))


def test_phosphoserine_sidechain_is_dianionic() -> None:
    """The phosphate is deprotonated at pH 7.4, so no hydrogen reaches it."""
    _, prep = _prepare("phosphopeptide_5ema", "SEP")
    restype = prep.residue_type
    assert {"CB", "OG", "P"} <= {a.name for a in restype.atoms}
    assert sum(n.startswith("O") for n in _neighbors(restype, "P")) == 4


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_prepare_ligands_routes_polymer_residues(
    default_database, api, stem: str
) -> None:
    res_name, net_charge, _ = _FIXTURES[stem]
    param_db, ordering = api.ligand.prepare_ligands(
        ncaa_structure(stem), param_db=default_database
    )
    restype = next(r for r in param_db.chemical.residues if r.name == res_name)
    assert {c.name for c in restype.connections} == {"down", "up"}
    charges = {
        p.atom: p.charge
        for p in param_db.scoring.elec.atom_charge_parameters
        if p.res == res_name
    }
    assert sum(charges.values()) == pytest.approx(net_charge, abs=1e-3)
    variants = {r.name for r in param_db.chemical.residues if r.base_name == res_name}
    assert {res_name, f"{res_name}:nterm", f"{res_name}:cterm"} <= variants
    assert res_name in ordering.restype_io_equiv_classes


def test_a_residue_seen_only_at_a_terminus_needs_no_ccd_entry(
    default_database, api
) -> None:
    structure = ncaa_structure("phosphopeptide_5ema")
    last = max(int(i) for i in structure.res_id[structure.res_name == "SEP"])
    term_only = structure[structure.res_id <= last].copy()
    term_only.res_name[term_only.res_name == "SEP"] = UNDEFINED_CODE
    prepared, _ = api.ligand.prepare_ligands(
        term_only, param_db=default_database, seed=1234
    )
    rt = next(r for r in prepared.chemical.residues if r.name == UNDEFINED_CODE)
    assert rt.properties.polymer.backbone_type == "alpha_aa"
    assert rt.properties.polymer.mainchain_atoms == ("N", "CA", "C")
    assert {c.name for c in rt.connections} == {"down", "up"}
    assert {f"{UNDEFINED_CODE}:nterm", f"{UNDEFINED_CODE}:cterm"} <= {
        r.name for r in prepared.chemical.residues if r.base_name == UNDEFINED_CODE
    }


def test_declared_type_routes_an_unrecognized_residue(default_database, api) -> None:
    from tmol_core.ligand._detect import _get_chem_comp_type

    assert _get_chem_comp_type(UNDEFINED_CODE) is None
    renamed = ncaa_structure("phosphopeptide_5ema").copy()
    renamed.res_name[renamed.res_name == "SEP"] = UNDEFINED_CODE
    declared_db, _ = api.ligand.prepare_ligands(
        renamed,
        param_db=default_database,
        chem_comp_types={UNDEFINED_CODE: "L-PEPTIDE LINKING"},
    )
    declared_rt = next(
        r for r in declared_db.chemical.residues if r.name == UNDEFINED_CODE
    )
    assert {c.name for c in declared_rt.connections} == {"down", "up"}
    assert declared_rt.properties.polymer.backbone_type == "alpha_aa"


def test_preparation_is_reproducible_under_a_fixed_seed(default_database, api) -> None:
    structure = ncaa_structure("phosphopeptide_5ema")

    def icoors(seed):
        db, _ = api.ligand.prepare_ligands(
            structure, param_db=default_database, seed=seed
        )
        res = next(r for r in db.chemical.residues if r.name == "SEP")
        return {i.name: (i.d, i.theta, i.phi) for i in res.icoors}

    assert icoors(1234) == icoors(1234)


def test_smiles_path_is_not_routed_to_the_polymer_path(default_database, api) -> None:
    smiles_db, _ = api.ligand.prepare_ligand_from_smiles(
        "N[C@@H](COP(=O)([O-])[O-])C(=O)[O-]",
        param_db=default_database,
        res_name="PSR",
        seed=1,
    )
    psr = next(r for r in smiles_db.chemical.residues if r.name == "PSR")
    assert psr.connections == ()
    assert psr.properties.polymer.is_polymer is False
    assert not {a.atom_type for a in psr.atoms} & {"Nbb", "CAbb", "CObb", "OCbb"}


@pytest.mark.parametrize("gap", [False, True])
def test_amide_hydrogen_uses_resolved_neighbors(api, backend, device, gap):
    structure = ncaa_structure("phosphopeptide_5ema")
    if gap:
        structure.coord[structure.res_id < 4] += 15
    pose = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=1234,
        optimize_hydrogens=False,
    )
    block = pose.block_type(0, 3)
    assert block.name == "SEP"
    prev = int(pose.inter_residue_connections[0, 3, block.down_connection_ind, 0])
    assert prev == (-1 if gap else 2)
    start = int(pose.block_coord_offset[0, 3])
    ca, n, h = [start + block.atom_to_idx[name] for name in ("CA", "N", "H")]
    xyz = backend.numpy(pose.coords)[0]
    u, v = xyz[ca] - xyz[n], xyz[h] - xyz[n]
    assert 105 < np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)) < 130
    if not gap:
        c = (
            int(pose.block_coord_offset[0, prev])
            + pose.block_type(0, prev).atom_to_idx["C"]
        )
        w = xyz[c] - xyz[n]
        bisector = u / np.linalg.norm(u) + w / np.linalg.norm(w)
        np.testing.assert_allclose(
            v / np.linalg.norm(v), -bisector / np.linalg.norm(bisector), atol=2e-5
        )
    if backend.requested_device == "mps":
        return
    builder = api.score.render_leaf_atom_module(pose)
    heavy = pose.coords[0, builder.source_heavy_to_packed]
    result, grad = backend.scorer_value_and_grad(lambda x: builder(x)[0, h], heavy)
    np.testing.assert_allclose(result, xyz[h], atol=2e-5)
    np.testing.assert_allclose(grad.sum(axis=0), 1, atol=2e-5)
    assert_fd(
        lambda x: builder(x)[0, h].sum(),
        heavy,
        grad,
        mask=np.isin(backend.numpy(builder.source_heavy_to_packed), [n, ca])[:, None],
        device=device,
        seed=17,
        step=0.005,
        rtol=0.005,
        atol=0.002,
    )


def test_polymer_residue_requires_a_bond_table(default_database) -> None:
    """Chemistry is read from bonds, so a bondless residue is refused."""
    cif = pdbx.CIFFile.read(str(FIXTURE_DIR / "phosphopeptide_5ema.cif"))
    bondless = pdbx.get_structure(cif, model=1, include_bonds=False)
    with pytest.raises(ValueError, match="bond table"):
        _prepare_polymer_residue(
            first_residue(bondless, "SEP"),
            _rebuild_canonical_ordering(default_database),
            default_database,
        )


def test_unsupported_backbone_is_refused_not_treated_as_a_ligand(
    default_database,
) -> None:
    """A declared polymer whose atoms match no profile fails loudly."""
    residue = first_residue(ncaa_structure("phosphopeptide_5ema"), "SEP")
    with pytest.raises(LigandPreparationError, match="no supported backbone"):
        _prepare_polymer_residue(
            residue[residue.atom_name != "C"],
            _rebuild_canonical_ordering(default_database),
            default_database,
        )


def test_a_linked_fragment_is_not_mistaken_for_a_cap(default_database) -> None:
    """Cap profiles match their whole atom set, not a subset of it."""
    from tmol_core.ligand._polymer_profile import _profile_for_atom_array

    residue = first_residue(ncaa_structure("phosphopeptide_5ema"), "SEP")
    assert {"N", "C"} <= set(residue.atom_name)
    chemdb = default_database.chemical
    assert _profile_for_atom_array(residue, chemdb=chemdb) is _alpha_profile(chemdb)
    fragment = residue[np.isin(residue.atom_name, ["N", "CA"])]
    assert _profile_for_atom_array(fragment, chemdb=chemdb) is None


@pytest.mark.parametrize("res_name", sorted(_CAPS))
def test_prepare_peptide_cap(res_name: str) -> None:
    """A cap prepares to a residue type with a single polymer connection."""
    conn_name, conn_atom, types = _CAPS[res_name]
    residue, prep = _prepare(CAP_FIXTURE, res_name, frozenset({conn_atom}))
    rt = prep.residue_type
    assert {c.name: c.atom for c in rt.connections} == {conn_name: conn_atom}
    heavy = {a.name for a in rt.atoms if not a.name.startswith("H")}
    assert heavy == {str(n) for n in residue.atom_name if not str(n).startswith("H")}
    assert {a.name: a.atom_type for a in rt.atoms if a.name in types} == types
    assert [t.name for t in rt.torsions] == []
    assert rt.properties.polymer.sidechain_chirality == "achiral"
    assert rt.properties.polymer.is_polymer
    methyl = "CH3" if res_name == "ACE" else "C"
    assert sum(n.startswith("H") for n in _neighbors(rt, methyl)) == 3
    coords = _ideal_coords_by_name(rt)
    assert set(coords) == {a.name for a in rt.atoms} | {conn_name}
    assert all(np.all(np.isfinite(xyz)) for xyz in coords.values())


def test_prepare_single_atom_cap() -> None:
    _, nh2_prep = _prepare(NH2_FIXTURE, "NH2", frozenset({"N"}))
    nh2 = nh2_prep.residue_type
    assert {c.name: c.atom for c in nh2.connections} == {"down": "N"}
    assert [a.name for a in nh2.atoms if not a.name.startswith("H")] == ["N"]
    assert nh2.properties.polymer.is_polymer
    assert (
        next(a.atom_type for a in nh2.atoms if a.name == "N") in _alpha().amide_n_types
    )
    assert sum(any(x.startswith("H") for x in b[:2]) for b in nh2.bonds) == 2
    nh2_coords = _ideal_coords_by_name(nh2)
    assert set(nh2_coords) == {a.name for a in nh2.atoms} | {"down"}
    assert all(np.all(np.isfinite(xyz)) for xyz in nh2_coords.values())


def test_peptide_cap_charges_balance_across_the_pair() -> None:
    nets = {}
    for res_name, (_, conn_atom, _) in _CAPS.items():
        _, prep = _prepare(CAP_FIXTURE, res_name, frozenset({conn_atom}))
        nets[res_name] = sum(prep.partial_charges.values())
    assert sum(nets.values()) == pytest.approx(0.0, abs=1e-4)
    assert all(abs(net) < 0.1 for net in nets.values()), nets


def test_prepare_ligands_routes_peptide_caps(default_database, api) -> None:
    param_db, ordering = api.ligand.prepare_ligands(
        ncaa_structure(CAP_FIXTURE), param_db=default_database
    )
    for res_name, (conn_name, conn_atom, _) in _CAPS.items():
        rt = next(r for r in param_db.chemical.residues if r.name == res_name)
        assert {c.name: c.atom for c in rt.connections} == {conn_name: conn_atom}
        assert res_name in ordering.restype_io_equiv_classes


def test_an_unlinked_cap_is_not_routed_to_the_polymer_path(default_database) -> None:
    from tmol_core.ligand._detect import _detect_nonstandard_residues
    from tmol_core.ligand._preparation import _routes_to_polymer_path

    canonical_ordering = _rebuild_canonical_ordering(default_database)
    detected = _detect_nonstandard_residues(
        ncaa_structure(CAP_FIXTURE), canonical_ordering
    )
    assert all(_routes_to_polymer_path(lig) for lig in detected)

    cif = pdbx.CIFFile.read(str(FIXTURE_DIR / f"{CAP_FIXTURE}.cif"))
    del cif[next(iter(cif.keys()))]["struct_conn"]
    unlinked = pdbx.get_structure(
        cif, model=1, include_bonds=True, extra_fields=["label_seq_id"]
    )
    unlinked.coord[np.isin(unlinked.res_name, sorted(_CAPS))] += 50.0
    for lig in _detect_nonstandard_residues(unlinked, canonical_ordering):
        assert not lig.covalently_linked, lig.res_name
        assert not _routes_to_polymer_path(lig), lig.res_name
