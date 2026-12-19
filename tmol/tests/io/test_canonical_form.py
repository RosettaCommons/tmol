import numpy
import pandas
import torch
from tests.data import data_path
from tmol.io._canonical import (
    _canonical_form_from_pose_stack,
    _default_packed_block_types,
    _parse_pdb,
    _default_canonical_ordering,
    _canonical_form_from_pdb,
    _canonical_form_from_atom_records,
    _select_atom_records_res_subset,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form


def test_canonical_form_ignores_unrecognized_ligands(torch_device):
    lines = data_path("pdb", "byo_sam.pdb").read_text().splitlines(keepends=True)
    ordering = _default_canonical_ordering()
    form = _canonical_form_from_pdb(ordering, lines, torch_device)

    assert (
        form.chain_id.device
        == form.res_types.device
        == form.coords.device
        == torch_device
    )
    assert form.chain_id.shape == form.res_types.shape == (1, 3)
    assert form.coords.shape == (1, 3, ordering.max_n_canonical_atoms, 3)


def test_concatenate_pdb_atom_records_dataframes(disulfide_pdb):
    atom_records = _parse_pdb(disulfide_pdb)
    ar = pandas.concat(
        (
            _select_atom_records_res_subset(atom_records, 2, 3),
            _select_atom_records_res_subset(atom_records, 21, 22),
        )
    )
    co = _default_canonical_ordering()
    _canonical_form_from_atom_records(co, ar, torch.device("cpu"))


def test_canonical_form_from_pdb_keeps_one_alternate_per_group(torch_device):
    """1EJG writes PRO/SER A:22 and LEU/ILE A:25 as altlocs A/B of one position; a
    later alternate no longer overwrites an earlier one atom by atom."""
    import zstandard

    from tmol.tests.data import data_path

    packed = data_path("sweep_regressions", "microheterogeneity_1ejg.pdb.zst")
    lines = zstandard.ZstdDecompressor().decompress(
        packed.read_bytes(), max_output_size=1 << 26
    )
    lines = lines.decode()
    records = _parse_pdb(lines)
    co = _default_canonical_ordering()
    cf = _canonical_form_from_pdb(co, lines, torch_device)
    atoms = "\n".join(
        line for line in lines.splitlines() if line.startswith(("ATOM", "HETATM"))
    )
    shifted = "\n".join(
        line[:16] + line[16].translate(str.maketrans("AB", "BC")) + line[17:]
        for line in atoms.splitlines()
    )
    ensemble = f"MODEL        1\n{atoms}\nENDMDL\nMODEL        2\n{shifted}\nENDMDL\n"
    models = _canonical_form_from_pdb(co, ensemble, torch_device)
    assert models.coords.shape[0] == 2
    for model in range(2):
        torch.testing.assert_close(models.coords[model], cf.coords[0], equal_nan=True)
    for resi in (22, 25):
        kept = records[(records.resi == resi) & (records.location == "A")]
        res = list(cf.res_labels[0]).index(resi)
        name = co.restype_io_equiv_classes[int(cf.res_types[0, res])]
        index = co.restypes_atom_index_mapping[name]
        assert set(kept.resn) == {name}
        placed = [index[a] for a in kept.atomn if a in index]
        numpy.testing.assert_allclose(
            cf.coords[0, res, placed].cpu().numpy(),
            kept[kept.atomn.isin(list(index))][["x", "y", "z"]].to_numpy(),
            atol=1e-3,
        )


_PERTUZUMAB_DISULFIDES = [
    (0, 22, 87),
    (0, 133, 193),
    (0, 213, 435),
    (0, 235, 309),
    (0, 359, 415),
]


def _check_deconstruction(restored, device, disulfides, gaps):
    for field in ("chain_id", "res_types", "coords", "res_not_connected"):
        assert getattr(restored, field).device == device, field
    numpy.testing.assert_equal(
        restored.disulfides.cpu().numpy(),
        numpy.asarray(disulfides, dtype=numpy.int64).reshape(-1, 3),
    )
    numpy.testing.assert_equal(restored.res_not_connected.cpu().numpy(), gaps)


def _check_pdb_round_trip(
    pdb, device, disulfides=(), *, gaps=None, allow_missing=False
):
    co = _default_canonical_ordering()
    original = _canonical_form_from_pdb(co, pdb, device)
    # Snapshot before construction to check that the caller's inputs survive.
    chains = original.chain_id.cpu().numpy().copy()
    types = original.res_types.cpu().numpy().copy()
    coords = original.coords.cpu().numpy().copy()
    labels = original.chain_labels.copy()
    pbt = _default_packed_block_types(device)
    if gaps is None:
        gaps = numpy.zeros((*chains.shape, 2), dtype=bool)
        pose = _pose_stack_from_canonical_form(co, pbt, *original)
        restored = _canonical_form_from_pose_stack(co, pose)
    else:
        original.res_not_connected = torch.tensor(gaps, device=device)
        pose, details = _pose_stack_from_canonical_form(
            co, pbt, *original, return_chain_ind=True
        )
        restored = _canonical_form_from_pose_stack(co, pose, details["chain_ind"])

    _check_deconstruction(restored, device, disulfides, gaps)
    for result in (original, restored):
        numpy.testing.assert_equal(result.chain_id.cpu().numpy(), chains)
        numpy.testing.assert_equal(result.res_types.cpu().numpy(), types)
        numpy.testing.assert_equal(result.chain_labels, labels)
    numpy.testing.assert_equal(original.coords.cpu().numpy(), coords)
    actual = restored.coords.cpu().numpy()
    if allow_missing:
        # The antibody structures can acquire atoms that were absent in the PDB.
        present = ~numpy.isnan(coords).any(axis=-1)
        assert numpy.isfinite(coords[present]).all()
        numpy.testing.assert_equal(actual[present], coords[present])
    else:
        numpy.testing.assert_equal(actual, coords)


def test_canonical_form_from_ubq_pose(ubq_pdb, torch_device):
    _check_pdb_round_trip(ubq_pdb, torch_device)


def test_canonical_form_from_pertuzumab_pose(pertuzumab_pdb, torch_device):
    _check_pdb_round_trip(
        pertuzumab_pdb, torch_device, _PERTUZUMAB_DISULFIDES, allow_missing=True
    )


def test_canonical_form_from_pertuzumab_and_antigen_pose(
    pertuzumab_and_nearby_erbb2_pdb_and_segments, torch_device
):
    pdb, gaps = pertuzumab_and_nearby_erbb2_pdb_and_segments
    _check_pdb_round_trip(
        pdb,
        torch_device,
        [*_PERTUZUMAB_DISULFIDES, (0, 447, 466), (0, 475, 481), (0, 484, 488)],
        gaps=gaps,
        allow_missing=True,
    )


def test_canonical_form_from_jagged_ubq_pose(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    chains = torch.full((2, 6), -1, dtype=torch.int32, device=torch_device)
    types = torch.full_like(chains, -1)
    coords = torch.full(
        (2, 6, co.max_n_canonical_atoms, 3), numpy.nan, device=torch_device
    )
    gaps = torch.zeros((2, 6, 2), dtype=torch.bool, device=torch_device)
    numbers = numpy.zeros((2, 6), dtype=int)
    codes = numpy.full((2, 6), "", dtype=object)
    labels = numpy.full((2, 6), "", dtype=object)
    for row, (length, lines) in enumerate(((4, 75), (6, 113))):
        part = _canonical_form_from_pdb(co, ubq_pdb[: 81 * lines], torch_device)
        chains[row, :length] = part.chain_id
        types[row, :length] = part.res_types
        coords[row, :length] = part.coords
        numbers[row, :length] = part.res_labels
        codes[row, :length] = part.residue_insertion_codes
        labels[row, :length] = part.chain_labels
        gaps[row, length - 1, 1] = True  # Exclude OXT at the two cuts.

    pose = _pose_stack_from_canonical_form(
        co,
        _default_packed_block_types(torch_device),
        chain_id=chains,
        res_types=types,
        coords=coords,
        res_labels=numbers,
        res_ins_codes=codes,
        chain_labels=labels,
        res_not_connected=gaps,
    )
    restored = _canonical_form_from_pose_stack(co, pose)
    _check_deconstruction(restored, torch_device, (), gaps.cpu().numpy())
    numpy.testing.assert_equal(restored.chain_id.cpu().numpy(), chains.cpu().numpy())
    numpy.testing.assert_equal(restored.res_types.cpu().numpy(), types.cpu().numpy())
    numpy.testing.assert_equal(restored.coords.cpu().numpy(), coords.cpu().numpy())
    numpy.testing.assert_equal(restored.res_labels, numbers)
    numpy.testing.assert_equal(restored.residue_insertion_codes, codes)
    numpy.testing.assert_equal(restored.chain_labels, labels)


def test_round_trip_deconstruction(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    canonical_form = _canonical_form_from_pdb(co, ubq_pdb, torch_device)
    canonical_form.residue_insertion_codes[0, 0] = "A"
    pbt = _default_packed_block_types(torch_device)
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    restored_canonical_form = _canonical_form_from_pose_stack(co, pose_stack)

    pose_stack_reconstructed = _pose_stack_from_canonical_form(
        co, pbt, **restored_canonical_form.as_dict()
    )

    numpy.testing.assert_equal(
        pose_stack.coords.cpu().numpy(), pose_stack_reconstructed.coords.cpu().numpy()
    )
    numpy.testing.assert_equal(
        pose_stack.block_type_ind.cpu().numpy(),
        pose_stack_reconstructed.block_type_ind.cpu().numpy(),
    )
    numpy.testing.assert_equal(
        pose_stack_reconstructed.pdb_info.residue_insertion_codes,
        canonical_form.residue_insertion_codes,
    )
