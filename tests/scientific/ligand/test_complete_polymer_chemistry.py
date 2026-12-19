"""Preparation accepts complete free termini and partially observed phosphates."""

import biotite.structure as struc
import biotite.structure.info as info
import numpy as np
import pytest

from tests.core.ligand._components import nucleotide
from tmol_core.ligand._polymer_profile import (
    _alpha_profile,
    _cap_residue,
    _complete_backbone_from_reference,
    _na_profile,
    _profile_for_atom_array,
)
from tmol_core.ligand import ligand_smiles_from_atom_array


@pytest.mark.parametrize("code", ["BAL", "ASP"])
def test_capping_replaces_terminal_hydroxyl_and_preserves_sidechain(
    default_database, code
):
    array = info.residue(code)
    profile = _profile_for_atom_array(array, {"N", "C"}, default_database.chemical)
    capped, _ = _cap_residue(array, profile)
    assert "OXT" not in capped.atom_name
    if code == "ASP":
        assert {"OD1", "OD2"} <= set(capped.atom_name)
    carbon = int(np.where(capped.atom_name == "C")[0][0])
    bonds = capped.bonds.as_array()
    assert sum(int(o) for i, j, o in bonds if carbon in (i, j)) == 4
    assert ligand_smiles_from_atom_array(capped, res_name=code)
    assert "OXT" in array.atom_name  # Source was not modified.


@pytest.mark.parametrize("substituted", [False, True])
def test_carbonyl_completion_uses_the_bond_order(default_database, substituted):
    """A C=S fills the same site as C=O. A terminal hydroxyl leaves it open."""
    profile = _alpha_profile(default_database.chemical)
    array = info.residue("ALA")[::-1]
    if substituted:
        oxygen = array.atom_name == "O"
        array.element[oxygen] = "S"
        array.atom_name[oxygen] = "X1"
    else:
        array = array[array.atom_name != "O"]
    completed = _complete_backbone_from_reference(array, profile, default_database)
    site = "X1" if substituted else "O"
    assert {"OXT", site} <= set(completed.atom_name)
    assert ("O" in completed.atom_name) == (not substituted)
    capped, _ = _cap_residue(completed, profile)
    assert "OXT" not in capped.atom_name
    c = int(np.flatnonzero(capped.atom_name == "C")[0])
    neighbors, orders = capped.bonds.get_bonds(c)
    assert sum(orders) == 4
    assert dict(zip(capped.atom_name[neighbors], orders))[site] == 2


@pytest.mark.parametrize(
    "code, kind, missing",
    [("DA", "dna", ("OP1", "OP2")), ("A", "rna", ("P", "OP1", "OP2", "O2'"))],
)
def test_missing_groups_follow_local_backbone_geometry(
    default_database, code, kind, missing
):
    profile = _na_profile(default_database.chemical, kind)
    array = nucleotide(code, drop=missing)
    array = array[array.element != "H"]
    array.res_name[:] = "X_"

    def complete(source):
        result = _complete_backbone_from_reference(source, profile, default_database)
        np.testing.assert_array_equal(result.coord[: len(source)], source.coord)
        return dict(zip(result.atom_name, result.coord))

    xyz = complete(array)
    for oxygen in ("OP1", "OP2"):
        assert 1.3 < np.linalg.norm(xyz[oxygen] - xyz["P"]) < 1.8
    assert 1.4 < np.linalg.norm(xyz["P"] - xyz["O5'"]) < 1.8
    if "O2'" in missing:
        assert 1.3 < np.linalg.norm(xyz["O2'"] - xyz["C2'"]) < 1.6

    # Moving the base must not move any of the reconstructed backbone.
    moved = array[::-1]
    moved.coord = moved.coord[:, [2, 0, 1]] + [7, -4, 1]
    moved.coord[moved.atom_name == "N9"] += [3, 0, 0]
    actual = complete(moved)
    for name in missing:
        np.testing.assert_allclose(
            actual[name], xyz[name][[2, 0, 1]] + [7, -4, 1], atol=1e-5
        )


@pytest.mark.parametrize(
    "code, missing, center", [("ALA", ["O"], "C"), ("DA", ["OP1", "OP2"], "P")]
)
def test_backbone_completion_accepts_numeric_reference_orders(
    default_database, code, missing, center
):
    import attr
    from tmol_core.chemical.restypes import _bond_type

    chem = default_database.chemical
    profile = _alpha_profile(chem) if code == "ALA" else _na_profile(chem, "dna")
    donor = next(r for r in chem.residues if r.name == profile.reference_restype)
    bonds = tuple(
        (b, a, int(_bond_type(order)), *extra) for a, b, order, *extra in donor.bonds
    )
    chem = attr.evolve(chem, residues=(attr.evolve(donor, bonds=bonds),))
    db = attr.evolve(default_database, chemical=chem)
    source = info.residue(code)
    source = source[~np.isin(source.atom_name, [*missing, "OP3"])]
    completed = _complete_backbone_from_reference(source, profile, db)
    index = int(np.flatnonzero(completed.atom_name == center)[0])
    neighbors, orders = completed.bonds.get_bonds(index)
    assert sorted(orders) == [1, 1, 2]
    # Where the missing sites are equivalent, preserve the donor's first choice.
    first = next(n for bond in bonds for n in bond[:2] if n in missing)
    assert dict(zip(completed.atom_name[neighbors], orders))[first] == 2


@pytest.mark.parametrize("missing", ["OP1", "OP2"])
def test_phosphate_completion_preserves_one_double_bond(default_database, missing):
    profile = _na_profile(default_database.chemical, "dna")
    array = info.residue("8OG")
    array = array[~np.isin(array.atom_name, ["OP3", missing])]
    # Either localized resonance form is valid; the observed oxygen is double.
    bonds = array.bonds.as_array()
    for edge in bonds:
        names = {str(array.atom_name[i]) for i in edge[:2]}
        if "P" in names and names & {"OP1", "OP2"}:
            edge[2] = 2
    from biotite.structure import BondList

    array.bonds = BondList(len(array), bonds)
    completed = _complete_backbone_from_reference(array, profile, default_database)
    phosphorus = int(np.where(completed.atom_name == "P")[0][0])
    orders = [int(o) for i, j, o in completed.bonds.as_array() if phosphorus in (i, j)]
    assert sorted(orders) == [1, 1, 2]
    capped, _ = _cap_residue(completed, profile)
    assert ligand_smiles_from_atom_array(capped, res_name="8OG")


def test_rebuilt_leaf_leaves_room_for_the_polymer_connection(default_database):
    profile = _na_profile(default_database.chemical, "dna")
    array = nucleotide("DA")
    array = array[array.element != "H"]
    # A free component can put a retained oxygen at the departing atom's site.
    capped, names = _cap_residue(array, profile)
    cap = names[profile.down_partner]
    array.atom_name[array.atom_name == "OP2"] = "X1"
    array.coord[array.atom_name == "X1"] = capped.coord[capped.atom_name == cap]
    original = array.coord.copy()
    observed, _ = _cap_residue(array, profile)
    np.testing.assert_array_equal(observed.coord[: len(array)], original)

    rebuilt, _ = _cap_residue(array, profile, rebuilt={"X1"})
    xyz = dict(zip(rebuilt.atom_name, rebuilt.coord))
    assert np.linalg.norm(xyz["X1"] - xyz[cap]) > 2.0
    for anchor in ("P", "O5'", "OP1"):
        assert np.linalg.norm(xyz["X1"] - xyz[anchor]) == pytest.approx(
            np.linalg.norm(xyz[cap] - xyz[anchor]), abs=1e-5
        )
    np.testing.assert_array_equal(array.coord, original)


def test_plp_enzyme_completion_preserves_residues_and_terminal_chemistry(
    api, backend, device, monkeypatch
):
    from tests.data import data_path
    from tests.scientific.execution import score_and_minimize
    from tests.scientific.pack import packing_driver
    from tmol_core.ligand._detect import _chem_comp_types_from_cif
    from tmol_core.ligand._registry import _applied_patch

    packing = packing_driver(backend)
    path = data_path("atomworks_regressions", "plp_enzyme_7mkv.cif")
    array = api.atom_array_from_file(path)
    starts = struc.get_residue_starts(array)
    terminal_arg = (array.chain_id == "B") & (array.res_id == 437)
    assert terminal_arg[starts].sum() == 1
    assert {"N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"} <= set(
        array.atom_name[terminal_arg]
    )
    context = api.io.build_context_from_atom_array(
        array,
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        chem_comp_types=_chem_comp_types_from_cif(path),
    )
    db = context.parameter_database
    base = next(r for r in db.chemical.residues if r.name == "LLP")
    terminal = next(r for r in db.chemical.residues if r.name == "LLP:cterm")
    patch = _applied_patch(db.chemical, base, terminal)
    assert patch.display_name == "cterm"
    assert patch.applies_to.matches(base)
    charges = {
        q.atom: q.charge
        for q in db.scoring.elec.atom_charge_parameters
        if q.res == "LLP:cterm"
    }
    assert np.isfinite(charges["OXT"])
    charges_for = backend.charge_lookup(db.scoring.elec)
    for residue in context.restype_set.residue_types:
        if residue.name.split(":")[0] == "LLP":
            assert np.isfinite(charges_for(residue)).all()
    pose = api.pose_stack_from_atom_array(
        array, device=device, context=context, optimize_hydrogens=False
    )
    score_and_minimize(pose, context)

    build = packing.build_rotamers
    counts = []

    def capture(*args, **kwargs):
        current, rotamers = build(*args, **kwargs)
        types = current.packed_block_types.active_block_types
        llp_blocks = [
            i
            for i, t in enumerate(current.block_type_ind[0].tolist())
            if t >= 0 and types[t].base_name == "LLP"
        ]
        assert llp_blocks
        counts.extend(rotamers.n_rots_for_block[0, llp_blocks].tolist())
        assert all(1 < count <= 1001 for count in counts)
        return current, rotamers

    monkeypatch.setattr(packing, "build_rotamers", capture)
    score = api.beta2016_score_function(device=device, param_db=db)

    def minimize(current, sfxn, **kwargs):
        return api.run_cart_min(current, sfxn, optimizer_kwargs={"max_iter": 25})

    relaxed = api.fast_relax(
        pose,
        score,
        minimizer=minimize,
        num_repeats=1,
        schedule=[1.0],
    )
    assert counts
    backend.assert_close(
        relaxed.inter_residue_connections, pose.inter_residue_connections
    )
    energy, grad = backend.score_and_grad(relaxed, score)
    assert np.isfinite(energy.sum()) and np.isfinite(grad).all()


@pytest.mark.parametrize(
    "replaced, element", [("OP1", "S"), ("OP2", "S"), ("OP2", "C")]
)
def test_substituted_phosphate_does_not_receive_a_fifth_neighbor(
    replaced, element, default_database
):
    array = nucleotide("8OG")
    substitute = array.atom_name == replaced
    array.atom_name[substitute] = "X1"
    array.element[substitute] = element
    profile = _profile_for_atom_array(array, {"P", "O3'"}, default_database.chemical)
    assert profile.down == ("down", "P")
    completed = _complete_backbone_from_reference(array, profile, default_database)
    assert replaced not in completed.atom_name
    capped, _ = _cap_residue(completed, profile)
    p = int(np.flatnonzero(capped.atom_name == "P")[0])
    neighbors, _ = capped.bonds.get_bonds(p)
    assert sorted(capped.element[neighbors]) == sorted(["O", "O", "O", element])


@pytest.mark.parametrize("code, sulfur, order", [("SRA", "S2P", 2), ("OKT", "S01", 1)])
def test_missing_oxygen_beside_a_phosphate_substitution(
    default_database, code, sulfur, order
):
    array = nucleotide(code, drop=("OP1",))
    profile = _profile_for_atom_array(array, {"P", "O3'"}, default_database.chemical)
    completed = _complete_backbone_from_reference(array, profile, default_database)
    capped, _ = _cap_residue(completed, profile)
    p = int(np.flatnonzero(capped.atom_name == "P")[0])
    neighbors, orders = capped.bonds.get_bonds(p)
    assert sorted(orders) == [1, 1, 1, 2]
    assert dict(zip(capped.atom_name[neighbors], orders))[sulfur] == order
    oxygen = int(np.flatnonzero(capped.atom_name == "OP1")[0])
    assert 1.3 < np.linalg.norm(capped.coord[oxygen] - capped.coord[p]) < 1.8


@pytest.mark.parametrize("code, sulfur", [("SRA", "S2P"), ("OKT", "S01")])
def test_terminal_phosphorothioate_releases_its_leaving_oxygen(
    default_database, conformer_execution, code, sulfur
):
    from tmol_core.ligand._preparation import _prepare_polymer_residue
    from tmol_core.ligand._registry import _rebuild_canonical_ordering

    residue = _prepare_polymer_residue(
        info.residue(code),
        _rebuild_canonical_ordering(default_database),
        default_database,
        connection_atoms={"O3'"},
        seed=0,
    ).residue_type
    neighbors = {b if a == "P" else a for a, b, *_ in residue.bonds if "P" in (a, b)}
    assert neighbors == {"O5'", "OP1", sulfur}
    assert ("down", "P") in {(c.name, c.atom) for c in residue.connections}


def test_patch_cannot_reassign_a_source_phosphate_oxygen(default_database):
    import attr
    from tmol_core.chemical import AtomAlias

    chem = default_database.chemical
    base = next(r for r in chem.residues if r.name == "RA")
    modified = attr.evolve(
        base,
        name="X_RA",
        atom_aliases=(*base.atom_aliases, AtomAlias(name="OP2", alt_name="OP3")),
    )
    patched = chem.with_added_residues([modified])
    variants = [r for r in patched.residues if r.name.startswith("X_RA")]
    assert any("na3prime" in rt.name for rt in variants)
    assert all("OP3" not in {a.name for a in rt.atoms} for rt in variants)
    assert any(r.name == "RA:na5primephos" for r in patched.residues)
