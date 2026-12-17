"""Nucleotide identities, coordinates and termini through PDB and Biotite I/O."""

import numpy as np
import pytest

from tests.scientific.pose import block_type_names
from tmol_core.chemical.default import default_canonical_ordering
from tmol_core.runtime import to_numpy

DNA = {"DA", "DC", "DG", "DT"}
PDB_INPUTS = pytest.mark.parametrize(
    "fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"]
)
BIOTITE_INPUTS = pytest.mark.parametrize(
    "fixture", ["biotite_dna", "biotite_protein_dna"]
)


def _atom_keys(records):
    """Resolve aliases to the same canonical atom name before comparing records."""
    co = default_canonical_ordering()
    for chain, number, residue, name in records:
        indices = co.restypes_atom_index_mapping[residue]
        assert name in indices, (residue, name)
        canonical = co.restypes_ordered_atom_names[residue][indices[name]]
        yield chain, int(number), residue, canonical


def _atoms(structure):
    records = zip(
        structure.chain_id,
        structure.res_id,
        structure.res_name,
        structure.atom_name,
        strict=True,
    )
    return dict(zip(_atom_keys(records), structure.coord, strict=True))


def _names(pose):
    return [name for name in block_type_names(pose) if name is not None]


def _bases(pose):
    return [name.partition(":")[0] for name in _names(pose)]


@PDB_INPUTS
def test_na_pose_stack_round_trip(fixture, request, backend):
    pdb = request.getfixturevalue(fixture)
    pose = backend.canonical_pdb_pose(pdb)
    before = _atom_keys(backend.pdb_atom_ids(pdb))
    after = _atom_keys(backend.pdb_atom_ids(backend.pdb_text(pose)))
    assert set(after) == set(before)


@PDB_INPUTS
def test_na_pose_stack_coords_are_all_resolved(fixture, request, backend):
    pose = backend.canonical_pdb_pose(request.getfixturevalue(fixture))
    coords = to_numpy(pose.coords)[0]
    for b, t in enumerate(to_numpy(pose.block_type_ind)[0]):
        if t < 0:
            continue
        start = int(pose.block_coord_offset[0, b])
        count = int(pose.packed_block_types.n_atoms[t])
        assert np.isfinite(coords[start : start + count]).all(), (
            b,
            pose.block_type(0, b).name,
        )


def test_dna_termini_block_types(dna_pdb, backend):
    names = _names(backend.canonical_pdb_pose(dna_pdb))
    assert names[0].endswith(":na5prime")
    assert names[-1].endswith(":na3prime")
    assert all(n.partition(":")[0] in DNA for n in names)


def test_rna_termini_block_types(rna_pdb, backend):
    names = _names(backend.canonical_pdb_pose(rna_pdb))
    assert len(names) == 42
    assert names[0].endswith(":na5prime")
    assert names[-1].endswith(":na3prime")
    assert {n.partition(":")[0] for n in names} == {"RA", "RC", "RG", "RU"}


def test_rna_ribose_is_not_deoxy(rna_pdb, backend):
    pose = backend.canonical_pdb_pose(rna_pdb)
    for i in set(pose.block_type_ind[0].tolist()) - {-1}:
        names = {at.name for at in pose.packed_block_types.active_block_types[i].atoms}
        assert {"O2'", "HO2'", "H2'"} <= names
        assert "H2''" not in names


def test_protein_dna_chain_composition(protein_dna_pdb, backend):
    bases = _bases(backend.canonical_pdb_pose(protein_dna_pdb))
    assert sum(n in DNA for n in bases) == 40
    assert any(n not in DNA for n in bases)


@BIOTITE_INPUTS
def test_dna_biotite_round_trip(fixture, request, api, build_pose):
    structure = request.getfixturevalue(fixture)
    out = api.atom_array_from_pose_stack(build_pose(structure))
    assert set(_atoms(out)) == set(_atoms(structure))


@BIOTITE_INPUTS
def test_dna_biotite_coords_preserved(fixture, request, api, build_pose):
    structure = request.getfixturevalue(fixture)
    before = _atoms(structure)
    after = _atoms(api.atom_array_from_pose_stack(build_pose(structure)))
    assert before.keys() <= after.keys()
    np.testing.assert_allclose(
        list(before.values()), [after[k] for k in before], atol=1e-3, equal_nan=False
    )


@BIOTITE_INPUTS
def test_dna_biotite_scores_are_finite(fixture, request, api, device, build_pose):
    pose = build_pose(request.getfixturevalue(fixture))
    score = api.beta2016_score_function(device=device)
    scores = score.render_whole_pose_scoring_module(pose).unweighted_scores(pose.coords)
    assert np.isfinite(to_numpy(scores)).all()


def test_dna_biotite_keeps_all_nucleotides(biotite_dna, build_pose):
    bases = _bases(build_pose(biotite_dna))
    assert len(bases) == 24
    assert set(bases) <= DNA
