"""Atom37 routing, missing coordinates and differentiable pose construction."""

import biotite.structure as struc
import biotite.structure.io
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.io.atom37 import atomized_atom37, first_residues
from tests.scientific.pose import real_coords
from tmol_core.io import atom_array_from_file
from tmol_core.io.atom37 import Atom37MappingError
from tmol_core.runtime import to_numpy


@pytest.fixture
def residue(biotite_1ubq, api, device):
    atoms, xyz = atomized_atom37(first_residues(biotite_1ubq, 1))
    return atoms, xyz, api.io.build_context_from_atom_array(atoms, device=device)


@pytest.fixture
def build(backend, residue, adapter):
    atoms, xyz, context = residue

    def construct(structure=atoms):
        builder = (
            backend.api().io.prepare_atom37_pose_builder(structure, context)
            if adapter == "prepared"
            else None
        )
        return backend.atom37_pose(
            backend.array(xyz.copy()), structure, context, builder=builder
        )

    return construct


def _same_coords(a, b):
    np.testing.assert_allclose(
        to_numpy(a.coords), to_numpy(b.coords), rtol=1.3e-6, atol=1e-5, equal_nan=False
    )


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
def test_atom37_mapped_coordinates_are_reference_independent(residue, build):
    atoms, _, _ = residue
    unresolved = atoms.copy()
    unresolved.coord[:] = np.nan
    expected, _ = build()
    actual, pullback = build(unresolved)
    assert actual.max_n_blocks == 1
    _same_coords(actual, expected)
    assert np.count_nonzero(pullback()) > 0


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize(
    ("triplet", "message"),
    [
        ([np.nan, 1.0, 2.0], "partial NaN"),
        ([np.inf, 1.0, 2.0], "contains infinity"),
    ],
)
def test_atom37_rejects_malformed_mapped_triplets(residue, build, triplet, message):
    _, xyz, _ = residue
    xyz[0, 0, 1] = triplet
    with pytest.raises(Atom37MappingError, match=message):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_required_mainchain_missing_from_both_sources_errors(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    nitrogen = np.flatnonzero(atoms.atom_name == "N")[0]
    if reference_missing:
        atoms.coord[nitrogen] = np.nan
    xyz[:, nitrogen, 1] = np.nan
    with pytest.raises(
        Atom37MappingError, match="Required mainchain.*Atom37/Biotite.*never fall back"
    ):
        build()


@pytest.mark.parametrize("adapter", ["direct", "prepared"])
@pytest.mark.parametrize("reference_missing", [False, True])
def test_atom37_missing_leaf_completion_is_deterministic_and_differentiable(
    residue, build, reference_missing
):
    atoms, xyz, _ = residue
    oxygen = np.flatnonzero(atoms.atom_name == "O")[0]
    atoms.coord[oxygen] = np.nan if reference_missing else 100.0
    xyz[:, oxygen, 1] = np.nan
    first, pullback = build()
    second, _ = build()
    _same_coords(first, second)
    target = (
        int(first.block_coord_offset[0, 0]) + first.block_type(0, 0).atom_to_idx["O"]
    )
    rebuilt = to_numpy(first.coords)[0, target]
    assert np.isfinite(rebuilt).all()
    if not reference_missing:
        assert not np.all(rebuilt == 100)
    weights = np.zeros(first.coords.shape, np.float32)
    weights[0, target] = 1
    grad = pullback(weights)
    assert np.count_nonzero(grad) > 0
    assert np.count_nonzero(grad[:, oxygen, 1]) == 0


@pytest.mark.parametrize("filename", ["1ubq.pdb", "1bna.pdb", "3zp8.pdb"])
def test_atom37_pose_supports_protein_dna_and_rna(api, backend, device, filename):
    source = biotite.structure.io.load_structure(data_path("pdb", filename), model=1)
    assert isinstance(source, struc.AtomArray)
    atoms, xyz = atomized_atom37(first_residues(source, 2), device, n_poses=2)
    context = api.io.build_context_from_atom_array(atoms, device=device)
    pose, pullback = backend.atom37_pose(xyz, atoms, context, optimize=True)
    assert pose.n_poses == 2
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    assert np.count_nonzero(pullback()) > 0


def test_pose_stack_from_biotite_accepts_atom37_directly(residue, backend, build_pose):
    atoms, xyz, context = residue
    pose = build_pose(atoms, context=context, atom37_coords=backend.array(xyz))
    assert pose.n_poses == 1
    assert np.isfinite(real_coords(pose)).all()


def test_atom37_pose_can_return_atom_mapping(residue, api, backend):
    atoms, xyz, context = residue
    pose, details = api.io.pose_stack_from_atom37_and_topology(
        backend.array(xyz),
        atoms,
        context,
        optimize_hydrogens=False,
        return_atom_mapping=True,
    )
    n_real = int(pose.real_atoms.sum())
    assert details["can_atom_mapping"].shape[0] == n_real
    assert details["ps_atom_mapping"].shape[0] == n_real


def test_atom37_gradients_survive_hydrogen_optimization(residue, backend):
    atoms, xyz, context = residue
    _, pullback = backend.atom37_pose(backend.array(xyz), atoms, context, optimize=True)
    assert np.count_nonzero(pullback()) > 0


def test_geometric_gap_drops_bond_inferred_from_consecutive_numbering(
    tmp_path, backend
):
    """Renumbering after a deletion must not reconnect the resulting geometry gap."""
    lines = []
    for line in data_path("pdb", "1ubq.pdb").read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        resnum = int(line[22:26])
        if resnum > 10 or resnum == 5:
            continue
        if resnum > 5:
            line = f"{line[:22]}{resnum - 1:4d}{line[26:]}"
        lines.append(line)
    path = tmp_path / "ubq_gap.pdb"
    path.write_text("\n".join(lines + ["END"]) + "\n")

    fields = backend.canonical_form(atom_array_from_file(path))
    gaps = to_numpy(fields["res_not_connected"])
    assert gaps[0, 3, 1] and gaps[0, 4, 0]
    bonds = to_numpy(fields["covalent_bonds"])
    assert not np.any((np.sort(bonds[:, [1, 3]], axis=1) == [3, 4]).all(axis=1))
