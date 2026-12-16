"""Protonation states in built poses and exported structures."""

import numpy
import pytest

from tmol_core.io import atom_array_from_file, protonation_input as protonation
from tests.data import data_path


def _hydrogens_on(pose, chain, number):
    """Block type, class and {heavy atom: hydrogens} of residue ``chain`` ``number``."""
    info, pbt = pose.pdb_info, pose.packed_block_types
    block = next(
        b
        for b in range(pose.max_n_blocks)
        if (str(info.chain_labels[0, b]), int(info.residue_labels[0, b]))
        == (chain, number)
    )
    index = int(pose.block_type_ind[0, block])
    bt, is_h = pbt.active_block_types[index], pbt.atom_is_hydrogen[index].tolist()
    got = {a.name: 0 for a, h in zip(bt.atoms, is_h) if not h}
    for a, b in numpy.asarray(bt.bond_indices).reshape(-1, 2):
        if is_h[b] and not is_h[a]:
            got[bt.atoms[a].name] += 1
    return bt.name, bt.io_equiv_class, got


@pytest.mark.parametrize(
    "fixture, residues",
    [
        ("metal_lysine_2r1w.cif.zst", [("B", 62)]),  # LYS NZ on Mg: a neutral amine
        ("metal_amine_terminus_3ppd.cif.zst", [("A", 1)]),  # GLY 1 amine on Zn
        ("cysteine_heme_1cch.cif.zst", [("A", 83)]),  # pyrroles of a Cys-bonded heme
        ("metal_phosphate_7bad.cif.zst", [("A", 103)]),  # PO4 O2 on Mg
        # a free PO4 and two on metals, each its own state
        ("per_copy_phosphate_6m8q.cif.zst", [("A", 504), ("A", 505), ("B", 504)]),
        ("polar_hydrogens_10gs.pdb.zst", [("A", 47), ("A", 71), ("A", 101)]),
    ],
    ids=[
        "2r1w_lys",
        "3ppd_nterm",
        "1cch_heme",
        "7bad_po4",
        "6m8q_po4s",
        "10gs_polar_h",
    ],
)
def test_residue_types_take_the_atomworks_state(
    api, fixture, residues, monkeypatch, device
):
    """Each residue's type carries the hydrogens AtomWorks gives each heavy atom.

    AtomWorks is asked about the whole input once, with the bonds and drawn
    hydrogens tmol hands it; a histidine tautomer it leaves free is summed.
    """

    placed, reference = protonation._placed_hydrogens, []

    def whole(model, heavy, ph, extra, *declared):
        if not reference:
            every = ~numpy.isin(model.element, ("H", "D")) & (model.res_name != "HOH")
            parent, *_, free = placed(model, every, ph, extra, *declared)
            count = numpy.bincount(parent, minlength=len(model))
            reference.append((model, count, set(free.tolist())))
        return placed(model, heavy, ph, extra, *declared)

    monkeypatch.setattr(protonation, "_placed_hydrogens", whole)
    protonation._STATES.clear()
    structure = atom_array_from_file(data_path("sweep_regressions", fixture))
    pose = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    model, count, free = reference[0]
    for chain, number in residues:
        name, equiv, got = _hydrogens_on(pose, chain, number)
        mine = numpy.flatnonzero(
            (model.chain_id == chain)
            & (model.res_id == number)
            & (model.res_name == equiv)
            & ~numpy.isin(model.element, ("H", "D"))
        )
        fixed = {str(model.atom_name[i]): int(count[i]) for i in mine if i not in free}
        assert {a: got[a] for a in fixed} == fixed, name
        ring = [i for i in mine if i in free]
        assert sum(got[str(model.atom_name[i])] for i in ring) == count[ring].sum()


@pytest.mark.parametrize(
    "fixture, chain, number, atom",
    [
        ("metal_lysine_2r1w.cif.zst", "B", 62, "NZ"),
        ("metal_amine_terminus_3ppd.cif.zst", "A", 1, "N"),
    ],
)
def test_neutral_amine_keeps_its_metal_connection(
    api, backend, fixture, chain, number, atom, device
):

    structure = atom_array_from_file(data_path("sweep_regressions", fixture))
    original = structure.copy()
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
        return_context=True,
    )
    assert _hydrogens_on(pose, chain, number)[2][atom] == 2
    exported = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
    if isinstance(exported, (list, tuple)) or hasattr(exported, "stack_depth"):
        exported = exported[0]
    donor = numpy.flatnonzero(
        (exported.chain_id == chain)
        & (exported.res_id == number)
        & (exported.atom_name == atom)
    ).item()
    coordination = exported.bonds.as_array()
    coordination = coordination[coordination[:, 2] == 8, :2]
    partners = [int(b if a == donor else a) for a, b in coordination if donor in (a, b)]
    assert partners and all(
        exported.element[i].upper() in {"MG", "ZN"} for i in partners
    )
    sfxn = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    energy, gradient = backend.score_and_grad(pose, sfxn)
    assert numpy.isfinite(energy).all() and numpy.isfinite(gradient).all()
    numpy.testing.assert_equal(structure.coord, original.coord)
    numpy.testing.assert_equal(structure.bonds.as_array(), original.bonds.as_array())
    for category in original.get_annotation_categories():
        numpy.testing.assert_equal(
            structure.get_annotation(category), original.get_annotation(category)
        )


@pytest.mark.parametrize(
    "fixture, chain, number, name",
    [
        ("unresolved_tyrosine_4ndz.cif.zst", "B", 171, "TYR"),  # ring not drawn
        ("plm_copies_8trb.cif.zst", "A", 607, "PLM"),  # every copy bonded
    ],
)
def test_residues_without_a_free_resolved_state_keep_their_type(
    api, fixture, chain, number, name, device
):
    """Unresolved atoms carry no state (4NDZ TYR B:171 was read as TYR_DEP), and
    only free ligand copies get state types (8TRB prepared unused PLM_ types)."""
    import re

    structure = atom_array_from_file(data_path("sweep_regressions", fixture))
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        return_context=True,
        optimize_hydrogens=False,
    )
    assert _hydrogens_on(pose, chain, number)[0].split(":")[0] == name
    state = re.compile(rf"{name}_[0-9A-F]{{6}}")
    residues = context.parameter_database.chemical.residues
    assert not any(state.match(r.name) for r in residues)


def test_a_capped_peptide_after_an_on_demand_terminus_builds(api, backend, device):
    """3PPD adds GLY's on-demand nterm_neutral to the database; 1J8Z, prepared next
    in that database, must not take it as a terminus template for its ACE cap."""
    import attr

    database = None
    for fixture in ("metal_amine_terminus_3ppd.cif.zst", "capped_peptide_1j8z.cif.zst"):
        pose, context = api.pose_stack_from_atom_array(
            atom_array_from_file(data_path("sweep_regressions", fixture)),
            device=device,
            prepare_ligands=True,
            ligand_seed=0,
            param_db=database,
            return_context=True,
            optimize_hydrogens=False,
        )
        database = context.parameter_database
        if pose.packed_block_types.chem_db is not database.chemical:
            database = attr.evolve(database, chemical=pose.packed_block_types.chem_db)
    assert numpy.isfinite(backend.numpy(pose.coords)).all()
