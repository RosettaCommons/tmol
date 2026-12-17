"""What a noncanonical residue takes from the rotamer library it borrows.

A residue with no library of its own is sampled from a canonical one, which
means more than reusing that library's chi values: it takes the library's chi
*definitions*, transferred through the correspondence the reference matcher
already found. Which bond each chi turns and which atoms it is measured
between both come from the reference, because a chi value is meaningless
without the frame it was measured in.

A nucleotide borrows the same way, from the base its own skeleton is closest
to, and its glycosidic chi is derived rather than transferred.
"""

from __future__ import annotations

import biotite.structure.info as info
import numpy
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.runtime import get_runtime
from tmol_core.ligand._preparation import _prepare_polymer_residue
from tmol_core.ligand._registry import _rebuild_canonical_ordering
from tests.data import data_path

FIXTURE_DIR = data_path("ncaa_fixtures")

# code -> (the library it should borrow, the atoms that bond to its neighbours)
#
# Diverse in what each one tests: HYP closes a ring onto the backbone, MLE
# substitutes the backbone nitrogen, B3K and BIL sit on beta backbones whose
# sidechain atom names do not line up with the library's, and BIL branches at
# the first sidechain atom.
_BORROWERS: dict[str, tuple[str, frozenset]] = {
    "HYP": ("PRO", frozenset({"N", "C"})),
    "MLE": ("LEU", frozenset({"N", "C"})),
    "B3K": ("LYS", frozenset({"N", "C"})),
    "BIL": ("ILE", frozenset({"N", "C"})),
}

# the borrowers whose own atom names match the library's, so the transferred
#    chi can be compared to it directly
_SAME_NAMES = ("HYP", "MLE")


def _chi(residue_type):
    """(name, (a, b, c, d)) for each chi, in order."""
    return [
        (t.name, (str(t.a.atom), str(t.b.atom), str(t.c.atom), str(t.d.atom)))
        for t in residue_type.torsions
        if t.name.startswith("chi")
    ]


def _leaving_group(atom_array, connection_atom):
    """The OXT/H a free component carries where a chain would continue."""
    bonds, _types = atom_array.bonds.get_all_bonds()
    names = atom_array.atom_name
    index = {n: i for i, n in enumerate(names)}
    if connection_atom not in index:
        return set()
    neighbours = [names[b] for b in bonds[index[connection_atom]] if b >= 0]
    for neighbour in neighbours:
        if not neighbour.startswith(("O", "H")):
            continue
        if neighbour == "O":
            continue
        protons = {
            names[b]
            for b in bonds[index[neighbour]]
            if b >= 0 and names[b].startswith("H")
        }
        if neighbour.startswith("O"):
            return {neighbour, *protons}
    return set()


def _prepared_component(code: str, param_db):
    """A CCD component prepared as it would sit mid-chain."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped: set[str] = set()
    for connection_atom in _BORROWERS[code][1]:
        dropped |= _leaving_group(atom_array, connection_atom)
    keep = ~numpy.isin(atom_array.atom_name, sorted(dropped))
    return _prepare_polymer_residue(
        atom_array[keep],
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=_BORROWERS[code][1],
    ).residue_type


@pytest.mark.parametrize("code", sorted(_BORROWERS))
@pytest.mark.usefixtures("conformer_execution")
def test_a_borrowed_library_brings_its_chi_definitions(
    default_database, code: str
) -> None:
    """The reference decides which bonds are chi and how they are measured."""
    reference_name, _connections = _BORROWERS[code]
    residue_type = _prepared_component(code, default_database)
    assert residue_type.dunbrack_reference == reference_name

    chi = _chi(residue_type)
    chemdb = default_database.chemical
    reference_chi = _chi(next(r for r in chemdb.residues if r.name == reference_name))
    assert len(chi) >= len(reference_chi)

    borrowed = chi[: len(reference_chi)]
    # chi are numbered from one, in order, with no gaps
    assert [name for name, _atoms in chi] == [f"chi{i + 1}" for i in range(len(chi))]
    # each chi walks one atom further out than the one before it: chi i+1 is
    #    measured from the three atoms chi i ended on
    for (_n, before), (_m, after) in zip(borrowed, borrowed[1:]):
        assert after[:3] == before[1:], f"{code}: {before} does not lead to {after}"
    # no bond is turned twice, which would undo whatever the first chi placed
    bonds = [frozenset(atoms[1:3]) for _name, atoms in chi]
    assert len(set(bonds)) == len(bonds), f"{code}: a bond carries two chi"

    if code in _SAME_NAMES:
        # the bond each chi turns and the atom it is measured from; the fourth
        #    atom picks between branch atoms whose labelling is not fixed
        assert [atoms[:3] for _n, atoms in borrowed] == [
            atoms[:3] for _n, atoms in reference_chi
        ]


def test_a_modified_nucleotide_borrows_the_base_it_resembles(
    default_database, api
) -> None:
    """Its glycosidic chi is derived from its own chemistry, not from a name.

    Pseudouridine is joined to the sugar through C5 rather than N1, so a chi
    read off the canonical uracil's atom names would turn the wrong bond.
    """
    from tmol_core.io import atom_array_from_file

    structure = atom_array_from_file(FIXTURE_DIR / "na_rna_psu_1bzt.cif")
    prepared, _canonical_ordering = api.ligand.prepare_ligands(
        structure, param_db=default_database
    )
    residue_type = next(r for r in prepared.chemical.residues if r.name == "PSU")

    assert residue_type.na_base_reference == "U"
    chi = _chi(residue_type)
    assert chi[0][1] == ("O4'", "C1'", "C5", "C4")
    # the sugar ring and the base are not sampled: their torsions belong to
    #    the nucleic acid term, which is calibrated on them as they are
    assert len(chi) == 2
    assert chi[1][1][1:3] == ("C2'", "O2'")


# code -> the fixture its structure comes from. RU is the canonical
# nucleotide sitting beside PSU in the same structure, and SEP an alpha
# noncanonical: both are controls for what a modified residue is compared to.
_STRUCTURES = {
    "HYP": "collagen_hyp_1bkv",
    "MLE": "nmethyl_peptide_6mvz",
    "B3K": "beta_peptide_3c3g",
    "BIL": "beta_peptide_3c3g",
    "SEP": "phosphopeptide_5ema",
    "PSU": "na_rna_psu_1bzt",
    "RU": "na_rna_psu_1bzt",
}

_NUCLEOTIDES = ("PSU", "RU")

# code -> how many rotamers one of these blocks should get.
#
# Below the library's own rotamer count, because the sampler drops the
# rotamers whose probability is under its cutoff -- 26 of lysine's 73 survive,
# 3 of isoleucine's 9. A borrowed library is read at a neutral backbone rather
# than the residue's own, so the count is a property of the library and the
# cutoff, not of the structure the residue came from. HYP is proline's two,
# both of which survive, times three hydroxyl means and three expansion offsets.
# The native sampler uses its buried state by default, including +/-20 degrees.
_EXPECTED_ROTAMERS = {
    "HYP": 2 * 3 * 3,
    "MLE": 4,
    "B3K": 26,
    "BIL": 3,
}


def _pose_with(code: str, backend):
    """A pose built from the fixture, and the block index of ``code``."""
    from tmol_core.io import atom_array_from_file

    structure = atom_array_from_file(FIXTURE_DIR / f"{_STRUCTURES[code]}.cif")
    poses, context = backend.api().pose_stack_from_atom_array(
        structure,
        device=backend.device,
        prepare_ligands=True,
        ligand_seed=20250828,
        return_context=True,
        optimize_hydrogens=False,
    )
    block_types = poses.packed_block_types.active_block_types
    indices = backend.numpy(poses.block_type_ind)
    for pose, block in numpy.argwhere(indices >= 0):
        if block_types[indices[pose, block]].base_name == code:
            return poses, context.parameter_database, (int(pose), int(block))
    pytest.fail(f"{code} is not in the built pose")


def _task(poses, db, *, include_current, nucleic):
    runtime = get_runtime()
    samplers = [runtime.dunbrack_sampler(db, device=poses.device), FixedAAChiSampler()]
    if include_current:
        samplers.append(IncludeCurrentSampler())
    if nucleic:
        samplers.append(runtime.na_sampler(db, device=poses.device))
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    for sampler in samplers:
        task.add_conformer_sampler(sampler)
    return task


def _rotamers(code, backend, *, include_current=False):
    poses, db, location = _pose_with(code, backend)
    task = _task(
        poses, db, include_current=include_current, nucleic=code in _NUCLEOTIDES
    )
    poses, rotamer_set = backend.api().pack.build_rotamers(
        poses,
        SetPackerTask.from_packer_task(task),
        db.chemical,
    )
    return poses, location, rotamer_set


@pytest.mark.parametrize("code", sorted(_STRUCTURES))
def test_the_packer_builds_rotamers_for_a_noncanonical(code: str, backend) -> None:
    """End to end: a residue no library describes still reaches the packer.

    Uses the sampler set a packing run assembles, IncludeCurrentSampler among
    them, so the input conformation is one of the rotamers offered.
    """

    _, (pose, block), rotamer_set = _rotamers(code, backend, include_current=True)
    assert rotamer_set is not None
    assert int(rotamer_set.n_rots_for_block[pose, block]) > 0


@pytest.mark.parametrize("code", sorted(_EXPECTED_ROTAMERS))
def test_a_borrowed_library_yields_its_own_number_of_rotamers(
    code: str, backend
) -> None:
    """Borrowing a library means sampling every rotamer that library defines."""

    poses, (pose, block), rotamer_set = _rotamers(code, backend)

    assert int(rotamer_set.n_rots_for_block[pose, block]) == _EXPECTED_ROTAMERS[code]


def _signed_volume(coords, stereocenter, amine, forward, tip):
    """Handedness of the sidechain at the atom that carries it."""
    center = coords[stereocenter]
    return float(
        numpy.dot(
            numpy.cross(coords[amine] - center, coords[forward] - center),
            coords[tip] - center,
        )
    )


@pytest.mark.parametrize("code", sorted(_EXPECTED_ROTAMERS))
def test_a_built_rotamer_keeps_its_sidechain_on_the_same_side(
    code: str, backend
) -> None:
    """A rotamer built from a borrowed library must not be the mirror image.

    Chirality is read as a signed volume rather than by naming atoms, so this
    holds for a backbone the canonical residues do not have.
    """

    poses, (pose, block), rotamer_set = _rotamers(code, backend)

    block_type = poses.packed_block_types.active_block_types[
        int(poses.block_type_ind[pose, block])
    ]
    chi1 = next(t for t in block_type.torsions if t.name == "chi1")
    mainchain = list(block_type.properties.polymer.mainchain_atoms)
    # chi1 turns the bond from the stereocenter to the first sidechain atom
    stereocenter = str(chi1.b.atom)
    index = mainchain.index(stereocenter)
    names = (stereocenter, mainchain[index - 1], mainchain[index + 1], str(chi1.c.atom))
    where = [block_type.atom_to_idx[n] for n in names]

    start = int(poses.block_coord_offset[pose, block])
    pose_coords = backend.numpy(poses.coords[pose])
    expected = _signed_volume(pose_coords, *[start + i for i in where])

    offsets = rotamer_set.coord_offset_for_rot
    first = int(rotamer_set.rot_offset_for_block[pose, block])
    n_rots = int(rotamer_set.n_rots_for_block[pose, block])
    coords = backend.numpy(rotamer_set.coords)
    for rot in range(first, first + n_rots):
        at = int(offsets[rot])
        built = _signed_volume(coords, *[at + i for i in where])
        assert built * expected > 0, f"{code}: rotamer {rot - first} is mirrored"


def test_hyp_count_contains_two_library_states_and_nine_hydroxyl_angles(backend):

    poses, db, (pose, block) = _pose_with("HYP", backend)
    dun_sampler = get_runtime().dunbrack_sampler(db, device=poses.device)
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(dun_sampler)
    task = SetPackerTask.from_packer_task(task)
    _counts, gbt, _atoms, chi = dun_sampler.sample_chi_for_poses(poses, task)
    selected = (task.cons_bt_pose[gbt] == pose) & (task.cons_bt_block[gbt] == block)
    angles = backend.numpy(chi[selected])
    assert angles.shape[0] == 18
    assert numpy.unique(angles[:, :3], axis=0).shape[0] == 2
    hydroxyl = sorted(float(a) % 360 for a in numpy.rad2deg(numpy.unique(angles[:, 3])))
    expected = sorted(
        (mean + offset) % 360 for mean in (60, 180, 300) for offset in (-20, 0, 20)
    )
    assert hydroxyl == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("stem", ["capped_peptide_ace_nme", "capped_peptide_ace_nh2"])
def test_pack_a_capped_structure(stem, api, backend, default_database):
    """Caps stay fixed as single-rotamer background while the peptide repacks."""
    pose, context = api.pose_stack_from_atom_array(
        api.atom_array_from_file(FIXTURE_DIR / f"{stem}.cif"),
        device=backend.device,
        prepare_ligands=True,
        param_db=default_database,
        return_context=True,
        optimize_hydrogens=False,
    )
    db = context.parameter_database
    score = api.beta2016_score_function(device=pose.device, param_db=db)
    task = _task(pose, db, include_current=True, nucleic=False)
    packed = api.pack_rotamers(pose, score, task, seed=11)
    numpy.testing.assert_array_equal(
        backend.numpy(pose.block_type_ind), backend.numpy(packed.block_type_ind)
    )
    assert numpy.isfinite(backend.numpy(packed.coords)).all()
