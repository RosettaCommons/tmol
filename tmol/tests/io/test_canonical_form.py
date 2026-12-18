import numpy
import pandas
import torch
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


def test_canonical_form_w_unk(torch_device):
    sam_pdb_lines = [
        "ATOM      1  N   MET B   1     -31.268  39.117  48.475  1.00 77.09           N\n",
        "ATOM      2  CA  MET B   1     -31.028  38.597  49.816  1.00 67.70           C\n",
        "ATOM      3  C   MET B   1     -29.543  38.428  50.141  1.00 73.35           C\n",
        "ATOM      4  O   MET B   1     -28.694  38.339  49.250  1.00 72.27           O\n",
        "ATOM      5  CB  MET B   1     -31.735  37.257  50.001  1.00 63.36           C\n",
        "ATOM      6  CG  MET B   1     -33.079  37.365  50.691  1.00 77.42           C\n",
        "ATOM      7  SD  MET B   1     -33.100  36.341  52.169  1.00 96.87           S\n",
        "ATOM      8  CE  MET B   1     -31.711  37.023  53.081  1.00 65.46           C\n",
        "ATOM      9  N   GLU B   2     -29.240  38.380  51.436  1.00 69.51           N\n",
        "ATOM     10  CA  GLU B   2     -27.881  38.092  51.867  1.00 62.90           C\n",
        "ATOM     11  C   GLU B   2     -27.547  36.614  51.710  1.00 58.48           C\n",
        "ATOM     12  O   GLU B   2     -26.386  36.265  51.469  1.00 56.03           O\n",
        "ATOM     13  CB  GLU B   2     -27.697  38.532  53.318  1.00 67.66           C\n",
        "ATOM     14  CG  GLU B   2     -26.255  38.725  53.729  1.00 85.07           C\n",
        "ATOM     15  CD  GLU B   2     -26.124  39.192  55.168  1.00102.46           C\n",
        "ATOM     16  OE1 GLU B   2     -25.106  38.856  55.814  1.00103.40           O\n",
        "ATOM     17  OE2 GLU B   2     -27.044  39.888  55.654  1.00110.47           O\n",
        "ATOM     18  N   THR B   3     -28.546  35.740  51.830  1.00 52.42           N\n",
        "ATOM     19  CA  THR B   3     -28.306  34.311  51.663  1.00 53.32           C\n",
        "ATOM     20  C   THR B   3     -27.868  33.979  50.238  1.00 56.91           C\n",
        "ATOM     21  O   THR B   3     -26.918  33.212  50.040  1.00 57.45           O\n",
        "ATOM     22  CB  THR B   3     -29.564  33.527  52.049  1.00 61.79           C\n",
        "ATOM     23  OG1 THR B   3     -29.752  33.594  53.468  1.00 65.60           O\n",
        "ATOM     24  CG2 THR B   3     -29.439  32.078  51.644  1.00 57.63           C\n",
        "HETATM 6157  N1  BYO B 401     -22.332  15.716  15.427  0.96 68.18           N\n",
        "HETATM 6158  O1  BYO B 401     -24.679  19.014  15.247  0.96 77.46           O\n",
        "HETATM 6159  O2  BYO B 401     -22.168  16.008  17.686  0.96 89.97           O\n",
        "HETATM 6160  N   SAM B 402     -11.973  14.831  12.839  1.00 43.01           N\n",
        "HETATM 6161  CA  SAM B 402     -12.317  16.240  12.957  1.00 49.99           C\n",
        "HETATM 6162  C   SAM B 402     -11.843  16.832  14.280  1.00 57.71           C\n",
        "HETATM 6163  O   SAM B 402     -11.215  17.890  14.322  1.00 69.08           O\n",
        "HETATM 6164  OXT SAM B 402     -12.068  16.268  15.351  1.00 50.47           O\n",
        "HETATM 6165  CB  SAM B 402     -13.826  16.408  12.825  1.00 59.35           C\n",
        "HETATM 6166  CG  SAM B 402     -14.273  17.046  11.515  1.00 62.73           C\n",
        "HETATM 6167  SD  SAM B 402     -16.057  16.955  11.204  1.00 72.80           S\n",
        "HETATM 6168  CE  SAM B 402     -16.756  16.414  12.789  1.00 65.06           C\n",
        "HETATM 6169  C5' SAM B 402     -16.141  15.460  10.178  1.00 50.86           C\n",
        "HETATM 6170  C4' SAM B 402     -15.126  15.534   9.037  1.00 54.58           C\n",
        "HETATM 6171  O4' SAM B 402     -15.212  14.390   8.207  1.00 51.23           O\n",
        "HETATM 6172  C3' SAM B 402     -15.399  16.749   8.160  1.00 56.20           C\n",
        "HETATM 6173  O3' SAM B 402     -14.222  17.499   8.048  1.00 53.00           O\n",
        "HETATM 6174  C2' SAM B 402     -15.777  16.207   6.801  1.00 53.40           C\n",
        "HETATM 6175  O2' SAM B 402     -15.172  16.912   5.751  1.00 49.57           O\n",
        "HETATM 6176  C1' SAM B 402     -15.190  14.819   6.855  1.00 52.80           C\n",
        "HETATM 6177  N9  SAM B 402     -15.895  13.904   5.967  1.00 50.26           N\n",
        "HETATM 6178  C8  SAM B 402     -17.243  13.755   5.774  1.00 52.22           C\n",
        "HETATM 6179  N7  SAM B 402     -17.412  12.780   4.854  1.00 51.55           N\n",
        "HETATM 6180  C5  SAM B 402     -16.191  12.321   4.470  1.00 53.98           C\n",
        "HETATM 6181  C6  SAM B 402     -15.776  11.347   3.575  1.00 50.97           C\n",
        "HETATM 6182  N6  SAM B 402     -16.670  10.646   2.891  1.00 49.66           N\n",
        "HETATM 6183  N1  SAM B 402     -14.420  11.117   3.412  1.00 51.75           N\n",
        "HETATM 6184  C2  SAM B 402     -13.481  11.837   4.123  1.00 48.76           C\n",
        "HETATM 6185  N3  SAM B 402     -13.902  12.803   5.006  1.00 46.34           N\n",
        "HETATM 6186  C4  SAM B 402     -15.231  13.034   5.166  1.00 53.49           C\n",
    ]
    can_ord = _default_canonical_ordering()
    co = _canonical_form_from_pdb(can_ord, sam_pdb_lines, torch_device)
    (
        chain_id,
        res_types,
        coords,
    ) = (
        co.chain_id,
        co.res_types,
        co.coords,
    )
    def_co = _default_canonical_ordering()

    assert chain_id.device == torch_device
    assert res_types.device == torch_device
    assert coords.device == torch_device

    # three and not four residues because the SAM is ignored
    assert chain_id.shape == (1, 3)
    assert res_types.shape == (1, 3)
    assert coords.shape == (1, 3, def_co.max_n_canonical_atoms, 3)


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
