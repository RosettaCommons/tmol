"""Shared public contract for unknown-residue handling across PyTorch and JAX."""

import logging
import warnings

import pytest

from tests.scientific.pose import block_type_names

# BYO (B:401) and SAM (B:402) fixture matching tmol/tests/io/test_canonical_form.py
_BYO_SAM_PDB = "".join(
    [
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
)

_ONLY_UNKNOWN_PDB = "".join(
    [
        "HETATM 6157  N1  BYO B 401     -22.332  15.716  15.427  0.96 68.18           N\n",
        "HETATM 6158  O1  BYO B 401     -24.679  19.014  15.247  0.96 77.46           O\n",
        "HETATM 6159  O2  BYO B 401     -22.168  16.008  17.686  0.96 89.97           O\n",
    ]
)

_SOLVENT_ONLY_EXTRA = (
    "HETATM 7001  O   HOH B 501       0.000   0.000   0.000  1.00 20.00           O\n"
    "HETATM 7002  O   WAT B 502       3.000   0.000   0.000  1.00 20.00           O\n"
    "HETATM 7003  O   DOD B 503       6.000   0.000   0.000  1.00 20.00           O\n"
)

_PROTEIN_ONLY_PDB = "".join(_BYO_SAM_PDB.splitlines(keepends=True)[:24])


def _omitted_warnings(caught):
    return [
        str(item.message)
        for item in caught
        if issubclass(item.category, UserWarning)
        and "Omitting unrecognized residues" in str(item.message)
    ]


def _assert_reported_byo_sam(caught, caplog):
    msgs = _omitted_warnings(caught)
    assert len(msgs) == 1
    assert "BYO (B:401)" in msgs[0]
    assert "SAM (B:402)" in msgs[0]
    log_lines = [r.getMessage() for r in caplog.records]
    assert any("Unrecognized 3lc BYO" in line and "B:401" in line for line in log_lines)
    assert any("Unrecognized 3lc SAM" in line and "B:402" in line for line in log_lines)


def _res_types_shape(canonical):
    res_types = (
        canonical["res_types"] if isinstance(canonical, dict) else canonical.res_types
    )
    return tuple(res_types.shape)


@pytest.mark.parametrize(
    "reader",
    [
        "pose_stack_from_file",
        "pose_stack_from_atom_array",
        "canonical_form_from_biotite",
    ],
)
def test_public_readers_drop_and_report_unknown_residues_by_default(
    backend, caplog, reader
):
    """Default unknown_residues='drop' omits BYO/SAM and names both in warnings and logs."""
    api = backend.api()
    atoms = api.atom_array_from_file(_BYO_SAM_PDB, file_format="pdb")

    with caplog.at_level(logging.WARNING, logger="tmol_core.io.structure_context"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if reader == "pose_stack_from_file":
                out = api.pose_stack_from_file(
                    _BYO_SAM_PDB,
                    file_format="pdb",
                    device=backend.device,
                    optimize_hydrogens=False,
                )
            elif reader == "pose_stack_from_atom_array":
                out = api.pose_stack_from_atom_array(
                    atoms, device=backend.device, optimize_hydrogens=False
                )
            else:
                kwargs = (
                    {"device": backend.device} if backend.framework == "torch" else {}
                )
                out = api.io.canonical_form_from_biotite(atoms, **kwargs)

    _assert_reported_byo_sam(caught, caplog)
    if reader == "canonical_form_from_biotite":
        assert _res_types_shape(out) == (1, 3)
    else:
        assert block_type_names(out) == ["MET:nterm", "GLU", "THR:cterm"]


@pytest.mark.parametrize(
    "reader",
    [
        "pose_stack_from_file",
        "pose_stack_from_atom_array",
        "canonical_form_from_biotite",
    ],
)
def test_public_readers_raise_on_unknown_residues_when_strict(backend, reader):
    """unknown_residues='raise' fails with ValueError naming every omitted residue."""
    api = backend.api()
    atoms = api.atom_array_from_file(_BYO_SAM_PDB, file_format="pdb")

    with pytest.raises(ValueError, match=r"BYO \(B:401\).*SAM \(B:402\)"):
        if reader == "pose_stack_from_file":
            api.pose_stack_from_file(
                _BYO_SAM_PDB,
                file_format="pdb",
                device=backend.device,
                optimize_hydrogens=False,
                unknown_residues="raise",
            )
        elif reader == "pose_stack_from_atom_array":
            api.pose_stack_from_atom_array(
                atoms,
                device=backend.device,
                optimize_hydrogens=False,
                unknown_residues="raise",
            )
        else:
            kwargs = {"device": backend.device} if backend.framework == "torch" else {}
            api.io.canonical_form_from_biotite(
                atoms, unknown_residues="raise", **kwargs
            )


def test_unknown_residues_retains_ligands_when_parameters_available(backend, caplog):
    """Prepared or supplied BYO/SAM parameters keep all 5 residues without warnings."""
    api = backend.api()
    atoms = api.atom_array_from_file(_BYO_SAM_PDB, file_format="pdb")

    with caplog.at_level(logging.WARNING, logger="tmol_core.io.structure_context"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pose, context = api.pose_stack_from_file(
                _BYO_SAM_PDB,
                file_format="pdb",
                device=backend.device,
                prepare_ligands=True,
                optimize_hydrogens=False,
                unknown_residues="raise",
                return_context=True,
            )
            reused = api.pose_stack_from_atom_array(
                atoms,
                context=context,
                device=backend.device,
                optimize_hydrogens=False,
                unknown_residues="raise",
            )
            cf_kwargs = (
                {"device": backend.device} if backend.framework == "torch" else {}
            )
            cf = api.io.canonical_form_from_biotite(
                atoms,
                canonical_ordering=context.canonical_ordering,
                unknown_residues="raise",
                **cf_kwargs,
            )

    expected = ["MET:nterm", "GLU", "THR:cterm", "BYO", "SAM"]
    assert block_type_names(pose) == expected
    assert block_type_names(reused) == expected
    assert _res_types_shape(cf) == (1, 5)
    assert _omitted_warnings(caught) == []
    assert not any("Unrecognized 3lc" in r.getMessage() for r in caplog.records)


def test_solvent_silently_dropped_and_negative_cases(backend):
    """Water is dropped silently even under strict mode; invalid policies and empty results fail."""
    api = backend.api()
    water_pdb = _PROTEIN_ONLY_PDB + _SOLVENT_ONLY_EXTRA

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pose = api.pose_stack_from_file(
            water_pdb,
            file_format="pdb",
            device=backend.device,
            optimize_hydrogens=False,
            unknown_residues="raise",
        )
    assert block_type_names(pose) == ["MET:nterm", "GLU", "THR:cterm"]
    assert _omitted_warnings(caught) == []

    with pytest.raises(ValueError, match="unknown_residues must be one of"):
        api.pose_stack_from_file(
            _BYO_SAM_PDB,
            file_format="pdb",
            device=backend.device,
            optimize_hydrogens=False,
            unknown_residues="ignore",
        )

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="No supported residues remain"):
            api.pose_stack_from_file(
                _ONLY_UNKNOWN_PDB,
                file_format="pdb",
                device=backend.device,
                optimize_hydrogens=False,
                unknown_residues="drop",
            )


@pytest.mark.jax_only
@pytest.mark.parametrize(
    "reader",
    ["pose_stack_from_pdb", "canonical_form_from_pdb", "pose_stack_from_biotite"],
)
def test_jax_canonical_readers_follow_unknown_residue_contract(caplog, reader):
    """JAX-specific canonical PDB/Biotite readers match the shared unknown_residues contract."""
    import tmol_jax as tj

    atoms = tj.atom_array_from_file(_BYO_SAM_PDB, file_format="pdb")

    with caplog.at_level(logging.WARNING, logger="tmol_core.io.structure_context"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if reader == "pose_stack_from_pdb":
                out = tj.pose_stack_from_pdb(_BYO_SAM_PDB)
            elif reader == "canonical_form_from_pdb":
                out = tj.io.canonical_form_from_pdb(_BYO_SAM_PDB)
            else:
                out = tj.io.pose_stack_from_biotite(atoms)

    _assert_reported_byo_sam(caught, caplog)
    if reader == "canonical_form_from_pdb":
        assert _res_types_shape(out) == (1, 3)
    else:
        assert block_type_names(out) == ["MET:nterm", "GLU", "THR:cterm"]

    with pytest.raises(ValueError, match=r"BYO \(B:401\).*SAM \(B:402\)"):
        if reader == "pose_stack_from_pdb":
            tj.pose_stack_from_pdb(_BYO_SAM_PDB, unknown_residues="raise")
        elif reader == "canonical_form_from_pdb":
            tj.io.canonical_form_from_pdb(_BYO_SAM_PDB, unknown_residues="raise")
        else:
            tj.io.pose_stack_from_biotite(atoms, unknown_residues="raise")

    prepared_pose, context = tj.pose_stack_from_file(
        _BYO_SAM_PDB,
        file_format="pdb",
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )
    complete_atoms = tj.atom_array_from_pose_stack(
        prepared_pose, context.canonical_ordering
    )
    complete_pdb = tj.file_from_pose_stack(prepared_pose, file_format="pdb")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if reader == "pose_stack_from_pdb":
            out = tj.pose_stack_from_pdb(
                complete_pdb,
                canonical_ordering=context.canonical_ordering,
                packed_block_types=context.packed_block_types,
                unknown_residues="raise",
            )
            assert block_type_names(out) == [
                "MET:nterm",
                "GLU",
                "THR:cterm",
                "BYO",
                "SAM",
            ]
        elif reader == "canonical_form_from_pdb":
            out = tj.io.canonical_form_from_pdb(
                _BYO_SAM_PDB,
                canonical_ordering=context.canonical_ordering,
                unknown_residues="raise",
            )
            assert _res_types_shape(out) == (1, 5)
        else:
            out = tj.io.pose_stack_from_biotite(
                complete_atoms,
                canonical_ordering=context.canonical_ordering,
                packed_block_types=context.packed_block_types,
                unknown_residues="raise",
            )
            assert block_type_names(out) == [
                "MET:nterm",
                "GLU",
                "THR:cterm",
                "BYO",
                "SAM",
            ]
    assert _omitted_warnings(caught) == []
