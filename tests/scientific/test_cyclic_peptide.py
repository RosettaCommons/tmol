"""A head-to-tail cyclic peptide has to close through both readers and survive relax.

SFTI-1 (PDB 1JBL) is 14 canonical residues joined C(14)-N(1), plus one
disulfide. The closing bond is the point: nothing distinguishes it from the
other thirteen peptide bonds chemically or geometrically, so a builder that
bonds residue i to i+1 by index leaves it out and caps both ends instead.

The CIF declares the bond in struct_conn; the PDB does not carry it into
tmol's parser at all, so the two readers have to arrive at the same answer by
different routes.
"""

import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.score import relax_protein, relax_score
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy

SEQUENCE = "GLY ARG CYS THR LYS SER ILE PRO PRO ILE CYS PHE PRO ASP".split()
DISULFIDE = (2, 10)

# a peptide bond, generously bounded; the deposited ones span 1.328-1.351
BOND_RANGE = (1.2, 1.5)

# enough to tell relax apart from a no-op, far below the drop it actually gets
MIN_RELAX_ENERGY_DROP = 1.0


def cyclic_pose(backend, reader="cif"):
    path = data_path(reader, f"cyclic_peptide_1jbl.{reader}")
    options = {"missing_density_distance_threshold": 0.0} if reader == "pdb" else {}
    return backend.api().pose_stack_from_file(
        path, device=backend.device, optimize_hydrogens=False, **options
    )


@pytest.fixture(params=["cif", "pdb"])
def ring(backend, request):
    return cyclic_pose(backend, request.param)


def block_types(pose):
    types = pose.packed_block_types.active_block_types
    return [types[i] for i in to_numpy(pose.block_type_ind64)[0]]


def peptide_bond_lengths(pose):
    """C(i)-N(i+1) for every i, wrapping the last residue onto the first."""
    offsets = to_numpy(pose.block_coord_offset)[0]
    types = block_types(pose)
    coords = to_numpy(pose.coords)[0]
    carbon, nitrogen = (
        coords[offsets + [bt.atom_to_idx[atom] for bt in types]] for atom in ("C", "N")
    )
    return np.linalg.norm(carbon - np.roll(nitrogen, -1, axis=0), axis=1)


def connections(pose):
    partners = to_numpy(pose.inter_residue_connections)[0, :, :, 0]
    return [
        {
            conn.name: row[i]
            for i, conn in enumerate(bt.connections)
            if conn.name in ("down", "up", "dslf")
        }
        for bt, row in zip(block_types(pose), partners, strict=True)
    ]


def test_cyclic_fixture_reads_intact(ring):
    types = block_types(ring)
    assert len(types) == len(SEQUENCE)
    assert [t.base_name for t in types] == [
        "CYD" if i in DISULFIDE else name for i, name in enumerate(SEQUENCE)
    ]
    partners = connections(ring)
    first, second = DISULFIDE
    assert partners[first]["dslf"] == second
    assert partners[second]["dslf"] == first


def test_cif_and_pdb_paths_agree(backend):
    cif, pdb = cyclic_pose(backend), cyclic_pose(backend, "pdb")
    assert [t.name for t in block_types(cif)] == [t.name for t in block_types(pdb)]
    assert connections(cif) == connections(pdb)


def test_cyclic_backbone_closes(ring):
    partners = connections(ring)
    assert partners[0]["down"] == len(SEQUENCE) - 1
    assert partners[-1]["up"] == 0


def test_cyclized_residues_take_no_terminus_variant(ring):
    for bt in block_types(ring):
        assert not {"nterm", "cterm"}.intersection(bt.name.split(":")[1:])


def _total_energy(sfxn, pose_stack):
    module = sfxn.render_whole_pose_scoring_module(pose_stack)
    return to_numpy(module(pose_stack.coords)).sum()


def test_relax_maintains_backbone_bonds(api, backend, default_database):
    """Every peptide bond, the closing one included, stays a peptide bond."""
    pose_stack = cyclic_pose(backend)
    before = peptide_bond_lengths(pose_stack)
    assert np.all((before > BOND_RANGE[0]) & (before < BOND_RANGE[1]))

    sfxn = relax_score(api, default_database, backend.device)
    start_energy = _total_energy(sfxn, pose_stack)
    move_map = api.MoveMap.from_pose_stack(pose_stack)
    move_map.move_all_jumps = True
    move_map.move_all_named_torsions = True

    relaxed = relax_protein(
        api, pose_stack, sfxn, minimizer=api.KinematicRelaxMinimizer(move_map=move_map)
    )

    after = peptide_bond_lengths(relaxed)
    assert np.all((after > BOND_RANGE[0]) & (after < BOND_RANGE[1])), after

    # relax accepts to best, so it cannot end worse than it started
    assert _total_energy(sfxn, relaxed) < start_energy - MIN_RELAX_ENERGY_DROP


def test_closure_block_pair_energy_is_upper_triangular(default_database, backend):
    """The closing bond's omega and rama land at [0, 13]."""
    pose = cyclic_pose(backend)
    scorer = backend.term_renderer(
        "backbone_torsion", default_database, pose, block_pairs=True
    )()
    scores = to_numpy(scorer(pose.coords)).sum(axis=0)[0]
    last = len(SEQUENCE) - 1
    assert scores[0, last] != 0.0
    assert scores[last, 0] == 0.0


def test_closure_rotamer_pairs_reach_the_packer(api, backend, default_database):
    """The packer drops any rotamer pair given outside the upper triangle."""
    pose = cyclic_pose(backend)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=pose.device)
    )
    task.add_conformer_sampler(FixedAAChiSampler())
    pose, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )
    scorer = backend.term_renderer(
        "backbone_torsion", default_database, pose, rotamers=rotamers
    )()
    _, indices = backend.sparse_scores(scorer, rotamers.coords, split=True)
    first, second = indices[-2:]
    assert np.all(first <= second)
    blocks = to_numpy(rotamers.block_ind_for_rot)
    assert np.any((blocks[first] == 0) & (blocks[second] == len(SEQUENCE) - 1))
