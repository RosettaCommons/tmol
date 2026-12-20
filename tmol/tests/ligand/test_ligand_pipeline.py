"""Integration tests for the ligand preparation pipeline.

Tests the full pipeline from CIF structure with ligands through detection,
SMILES perception, protonation, 3D generation, atom typing, residue
building, and database registration. Includes ground truth regression tests
against reference pipeline outputs.
"""

from pathlib import Path
from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest
import torch

from tmol.tests.data import data_path
from tmol.io._pose_stack_from_biotite import _canonical_ordering_for_biotite
from tmol.ligand._detect import (
    _chem_comp_types_from_cif,
    _dimorphite_protonate_smiles,
    _residue_names_with_cross_residue_bonds,
    _detect_nonstandard_residues,
)
from tmol.ligand import FAILURE_LOGGER_NAME, prepare_ligands
from tmol.ligand._preparation import _prepare_ligand_via_smiles
from tmol.ligand._registry import _inject_ligand_preparations

PLI_CIF_INPUT_DIR = data_path("protein_ligand_test", "cif_inputs")
PLI_DATA_DIR = data_path("protein_ligand_test")


def test_nitric_oxide_is_not_converted_to_nitroxyl(torch_device):
    """1KOI NO has no hydrogen; its radical cannot be filled with an H to prepare it."""
    from tmol import atom_array_from_file, pose_stack_from_atom_array
    from tmol.ligand import LigandPreparationError

    array = atom_array_from_file(
        data_path("sweep_regressions", "nitric_oxide_1koi.cif.zst")
    )
    with pytest.raises(LigandPreparationError, match=r"\[N:1\]=\[O:2\]"):
        pose_stack_from_atom_array(
            array,
            device=torch_device,
            prepare_ligands=True,
            strict_ligands=True,
            optimize_hydrogens=False,
        )


class TestDetectFromCIF:
    """Verify detection of non-standard residues in real CIF files."""

    @pytest.fixture
    def canonical_ordering(self):
        return _canonical_ordering_for_biotite()

    def test_no_ligands_in_ubq(self, biotite_1ubq, canonical_ordering) -> None:
        """A pure-protein structure yields no non-standard residues."""
        assert len(_detect_nonstandard_residues(biotite_1ubq, canonical_ordering)) == 0

    def test_known_residues_skip_connectivity_scan(
        self, monkeypatch, biotite_1ubq, canonical_ordering
    ) -> None:
        """Known structures do not need the spatial connectivity pass."""
        monkeypatch.setattr(
            "tmol.ligand._detect._residue_names_with_cross_residue_bonds",
            lambda _: pytest.fail("connectivity scan should be skipped"),
        )
        assert _detect_nonstandard_residues(biotite_1ubq, canonical_ordering) == []

    def test_detects_i4b_in_184l(self, cif_184l_with_i4b, canonical_ordering) -> None:
        """The I4B ligand in 184L is detected, and the file calls it a ligand."""
        ligands = _detect_nonstandard_residues(cif_184l_with_i4b, canonical_ordering)
        i4b = {lig.res_name: lig for lig in ligands}.get("I4B")
        assert i4b is not None
        # not in a polymer entity: the file leaves its label_seq_id unset
        assert i4b.in_polymer_entity is False
        assert i4b.coords.shape == (len(i4b.atom_names), 3)

    def test_detects_pse_with_partial_occupancy(
        self, cif_1a25_with_pse, canonical_ordering
    ) -> None:
        """The partial-occupancy PSE ligand is still detected."""
        ligands = _detect_nonstandard_residues(cif_1a25_with_pse, canonical_ordering)
        assert any(lig.res_name == "PSE" for lig in ligands)


class TestFullPipeline:
    """End-to-end: CIF -> detect -> prepare -> register -> verify."""

    @pytest.fixture
    def param_db(self):
        from tmol import ParameterDatabase

        return ParameterDatabase.get_default()

    def test_hem_metal_ligand_skipped(self, cif_155c_with_hem, param_db) -> None:
        """HEM contains Fe; metal ligands are unsupported and skipped when lenient."""
        param_db, new_co = prepare_ligands(
            cif_155c_with_hem, param_db=param_db, strict_ligands=False
        )

        assert "HEM" not in {r.name for r in param_db.chemical.residues}

    def test_hem_metal_ligand_raises_when_strict(
        self, cif_155c_with_hem, param_db
    ) -> None:
        """The strict default raises rather than silently dropping a ligand.

        This fixture carries unsupported residues (HEM contains Fe; UNK is a
        polymer-linking residue covalently attached to the chain), so strict
        mode raises on the first one encountered instead of dropping it.
        """
        from tmol.ligand import LigandPreparationError

        with pytest.raises(LigandPreparationError, match="not supported"):
            prepare_ligands(cif_155c_with_hem, param_db=param_db)

    def test_strict_error_describes_failed_residue(
        self, cif_155c_with_hem, param_db, caplog
    ) -> None:
        """The strict error names the failed residue and stage, not just a message.

        The same record is logged on the failure logger before the error is
        raised, so a handler there sees strict failures as well as lenient skips.
        """
        import logging

        from tmol.ligand import LigandPreparationError, LigandPreparationFailure

        with caplog.at_level(logging.DEBUG, logger=FAILURE_LOGGER_NAME):
            with pytest.raises(LigandPreparationError) as raised:
                prepare_ligands(cif_155c_with_hem, param_db=param_db)

        logged = [
            record
            for record in caplog.records
            if getattr(record, "ligand_failure", None) is not None
        ]
        assert [record.ligand_failure for record in logged] == list(
            raised.value.failures
        )
        assert logged[0].ligand_failure is raised.value.failures[0]
        assert logged[0].levelno == logging.DEBUG

        (failure,) = raised.value.failures
        assert isinstance(failure, LigandPreparationFailure)
        assert failure.res_name in str(raised.value)
        assert failure.stage == "unsupported"
        assert failure.message in str(raised.value)

    def test_lenient_skips_attach_failures_to_log_records(
        self, cif_155c_with_hem, param_db, caplog
    ) -> None:
        """Each lenient skip is recorded on the failure logger for handlers."""
        import logging

        with caplog.at_level(logging.DEBUG, logger=FAILURE_LOGGER_NAME):
            prepare_ligands(cif_155c_with_hem, param_db=param_db, strict_ligands=False)

        failures = [
            record.ligand_failure
            for record in caplog.records
            if hasattr(record, "ligand_failure")
        ]
        by_name = {failure.res_name: failure for failure in failures}
        assert "HEM" in by_name
        assert by_name["HEM"].stage == "unsupported"
        assert "metal" in by_name["HEM"].message
        # heavy atoms as the file gives them; hydrogens are added at the pH
        assert by_name["HEM"].formula.startswith("C34H")
        assert by_name["HEM"].formula.endswith("FeN4O4")
        hem = cif_155c_with_hem[cif_155c_with_hem.res_name == "HEM"]
        first_hem = next(struc.residue_iter(hem))
        hydrogens = int(by_name["HEM"].formula[4 : by_name["HEM"].formula.index("Fe")])
        assert by_name["HEM"].n_atoms == first_hem.array_length() + hydrogens
        assert by_name["HEM"].smiles
        assert by_name["HEM"].component_definition == "ccd"
        assert by_name["HEM"].has_bond_orders
        assert by_name["HEM"].net_charge == sum(
            charge for _, charge in by_name["HEM"].formal_charges
        )
        assert by_name["HEM"].connections == ()
        assert by_name["HEM"].step is None  # rejected before preparation ran
        for failure in failures:
            assert failure.stage in {
                "unsupported",
                "preparation",
                "connection",
                "fragment",
                "database",
                "params",
            }

    def test_failure_names_the_step_that_raised(
        self, cif_1a25_with_pse, param_db, caplog
    ) -> None:
        """A ligand without bond orders fails at the bond-order step."""
        import logging

        from tmol.io._protonation import _database_forms, _with_atomworks_hydrogens

        # protonate as the loaders do first: AtomWorks refuses unstated orders
        array = _with_atomworks_hydrogens(
            cif_1a25_with_pse, ph=7.4, forms=_database_forms(param_db.chemical)
        )
        bonds = array.bonds.as_array()
        in_pse = array.res_name[bonds[:, 0]] == "PSE"
        bonds[in_pse, 2] = struc.BondType.ANY
        array.bonds = struc.BondList(array.array_length(), bonds)

        with caplog.at_level(logging.DEBUG, logger=FAILURE_LOGGER_NAME):
            prepare_ligands(array, param_db=param_db, strict_ligands=False)

        (failure,) = [
            record.ligand_failure
            for record in caplog.records
            if getattr(record, "ligand_failure", None) is not None
            and record.ligand_failure.res_name == "PSE"
        ]
        assert failure.stage == "preparation"
        assert failure.step == "bond_orders"
        assert failure.has_bond_orders is False
        assert "bond orders" in failure.message

    def test_failure_lists_bonds_to_other_residues(self) -> None:
        """Connections name the partner residue and atom of each crossing bond."""
        from tmol import atom_array_from_file
        from tmol.ligand._preparation import _failure

        ubiquitin = atom_array_from_file(data_path("cif", "1UBQ.cif"))
        failure = _failure("MET", "connection", "unprepared", structure=ubiquitin)

        assert failure.connections == (("C", "GLN", "N"),)
        assert failure.component_definition == "input"

    def test_innermost_step_survives_reraising(self) -> None:
        """A step tag on the original error is found through ``raise ... from``."""
        from tmol.ligand._preparation import _failed_step, _step

        with pytest.raises(RuntimeError) as raised:
            try:
                with _step("residue_build"):
                    with _step("atom_typing"):
                        raise ValueError("no type for atom C1")
            except ValueError as err:
                raise RuntimeError("wrapped") from err

        assert _failed_step(raised.value) == "atom_typing"

    def test_failures_are_silent_and_free_by_default(
        self, cif_155c_with_hem, param_db, caplog, monkeypatch
    ) -> None:
        """With the failure logger disabled, lenient loads neither log nor build records.

        Users see only the usual skip warnings, without the chemistry lookups
        a record costs.
        """
        import logging

        from tmol.ligand import _preparation

        def no_records(*args, **kwargs):
            raise AssertionError("built a failure record nobody listens for")

        monkeypatch.setattr(_preparation, "_failure", no_records)
        with caplog.at_level(logging.WARNING):
            prepare_ligands(cif_155c_with_hem, param_db=param_db, strict_ligands=False)

        assert not logging.getLogger(FAILURE_LOGGER_NAME).isEnabledFor(logging.DEBUG)
        assert not any(hasattr(record, "ligand_failure") for record in caplog.records)
        assert any("Skipping HEM" in record.getMessage() for record in caplog.records)

    def test_inherited_debug_does_not_record_failures(
        self, cif_155c_with_hem, param_db, caplog, monkeypatch
    ) -> None:
        """Only the failure logger's own level enables records, not a global DEBUG."""
        import logging

        from tmol.ligand import _preparation

        def no_records(*args, **kwargs):
            raise AssertionError("built a failure record nobody asked for")

        monkeypatch.setattr(_preparation, "_failure", no_records)
        caplog.set_level(logging.DEBUG)  # the root logger, as basicConfig sets it
        assert logging.getLogger(FAILURE_LOGGER_NAME).level == logging.NOTSET

        prepare_ligands(cif_155c_with_hem, param_db=param_db, strict_ligands=False)

    @pytest.mark.parametrize("strict", [False, True])
    def test_raising_handler_does_not_change_the_outcome(
        self, cif_155c_with_hem, param_db, caplog, monkeypatch, strict
    ) -> None:
        """A failing handler is reported, and loading skips or raises as usual."""
        import logging

        from tmol.ligand import LigandPreparationError, _preparation

        class Broken(logging.Handler):
            def emit(self, record):
                raise OSError("disk full")

        failure_logger = logging.getLogger(FAILURE_LOGGER_NAME)
        caplog.set_level(logging.DEBUG, logger=FAILURE_LOGGER_NAME)
        monkeypatch.setattr(failure_logger, "handlers", [Broken()])
        monkeypatch.setattr(_preparation, "_handler_error_reported", False)

        if strict:
            with pytest.raises(LigandPreparationError, match="not supported") as raised:
                prepare_ligands(cif_155c_with_hem, param_db=param_db)
            assert raised.value.failures
        else:
            param_db, _ = prepare_ligands(
                cif_155c_with_hem, param_db=param_db, strict_ligands=False
            )
            assert "HEM" not in {r.name for r in param_db.chemical.residues}
        assert _preparation._handler_error_reported

    @pytest.mark.parametrize("strict", [False, True])
    def test_conflicting_params_files_are_recorded(
        self, param_db, caplog, tmp_path, strict
    ) -> None:
        """Two params files that disagree about a residue fail at the params stage."""
        import logging

        from tmol import atom_array_from_file
        from tmol.ligand import LigandPreparationError
        from tmol.ligand._registry import ParamsConflictError

        source = PLI_DATA_DIR / "ace.xtal-lig.mmff94.tmol"
        first = tmp_path / "first.tmol"
        second = tmp_path / "second.tmol"
        text = source.read_text()
        first.write_text(text)
        changed = "{res: LG1, atom: O1, charge: -0.32}"
        second.write_text(
            text.replace("{res: LG1, atom: O1, charge: -0.57}", changed, 1)
        )
        assert changed in second.read_text()
        array = atom_array_from_file(PLI_DATA_DIR / "ace.tmol.nomin.cif")

        with caplog.at_level(logging.DEBUG, logger=FAILURE_LOGGER_NAME):
            with pytest.raises(LigandPreparationError) as raised:
                prepare_ligands(
                    array,
                    param_db=param_db,
                    params_files=[str(first), str(second)],
                    strict_ligands=strict,
                )

        assert isinstance(raised.value.__cause__, ParamsConflictError)
        (failure,) = raised.value.failures
        assert (failure.res_name, failure.stage) == ("LG1", "params")
        assert "first.tmol" in failure.message and "second.tmol" in failure.message
        logged = [
            record.ligand_failure
            for record in caplog.records
            if hasattr(record, "ligand_failure")
        ]
        assert logged == [failure]

    def test_failure_survives_pickling(self) -> None:
        """Failures cross process boundaries, as in multiprocessing pipelines."""
        import pickle

        from tmol.ligand import LigandPreparationError, LigandPreparationFailure

        failure = LigandPreparationFailure(
            res_name="LIG",
            stage="preparation",
            message="ligand preparation failed (boom)",
            cause=ValueError("boom"),
        )
        error = pickle.loads(
            pickle.dumps(LigandPreparationError("LIG: boom", failures=(failure,)))
        )

        assert str(error) == "LIG: boom"
        assert error.failures == (failure,)
        assert isinstance(error.failures[0].cause, ValueError)

    def test_pse_partial_occupancy(self, cif_1a25_with_pse, param_db) -> None:
        """Ligand with partial occupancy (PSE, 0.56) still prepares."""
        param_db, new_co = prepare_ligands(cif_1a25_with_pse, param_db=param_db)

        assert "PSE" in {r.name for r in param_db.chemical.residues}

    def test_inject_ligand_preparations_is_idempotent(
        self, cif_184l_with_i4b, param_db
    ) -> None:
        """Re-injecting an already-registered ligand preparation is a no-op."""
        ligands = _detect_nonstandard_residues(
            cif_184l_with_i4b, _canonical_ordering_for_biotite()
        )
        i4b = next(ligand for ligand in ligands if ligand.res_name == "I4B")
        prep = _prepare_ligand_via_smiles(i4b, ph=7.4)

        n_before = len(param_db.chemical.residues)
        extended_db = _inject_ligand_preparations(param_db, [prep])
        assert len(extended_db.chemical.residues) > n_before
        assert any(r.name == "I4B" for r in extended_db.chemical.residues)

        # Re-injecting the same preparation is a no-op (residue already
        # registered) — same number of residues, same database identity.
        again = _inject_ligand_preparations(extended_db, [prep])
        assert len(again.chemical.residues) == len(extended_db.chemical.residues)

    def test_ubq_passes_through_unchanged(self, biotite_1ubq, param_db) -> None:
        """A ligand-free structure leaves the parameter database unchanged."""
        n_before = len(param_db.chemical.residues)
        param_db, _ = prepare_ligands(biotite_1ubq, param_db=param_db)
        assert len(param_db.chemical.residues) == n_before


class TestLigandScoringData:
    """Verify that scoring databases are correctly populated for ligands."""

    def test_ljlk_halogen_params_exist(self) -> None:
        """All halogen types (aromatic and non-aromatic) have LJLK params."""
        from tmol import ParameterDatabase

        param_db = ParameterDatabase.get_default()
        ljlk_names = {p.name for p in param_db.scoring.ljlk.atom_type_parameters}
        for halogen in ["F", "Cl", "Br", "I", "FR", "ClR", "BrR", "IR"]:
            assert halogen in ljlk_names, f"Missing LJLK params for {halogen}"


def test_prepare_ligands_missing_ligand_atom_fails(
    cif_184l_with_i4b, torch_device
) -> None:
    """Ligands with missing atoms are unsupported; loading must fail."""
    import numpy

    from tmol import ParameterDatabase
    from tmol import pose_stack_from_atom_array
    from tmol.ligand import LigandPreparationError

    bt = cif_184l_with_i4b.copy()
    ligand_atoms = numpy.nonzero(bt.res_name == "I4B")[0]
    if ligand_atoms.shape[0] == 0:
        pytest.skip("Could not find I4B ligand atoms to remove")

    keep_mask = numpy.ones(bt.array_length(), dtype=bool)
    keep_mask[ligand_atoms[0]] = False
    bt_ligand_missing = bt[keep_mask]

    with pytest.raises(
        LigandPreparationError, match="I4B.*missing declared heavy atoms: C1"
    ):
        pose_stack_from_atom_array(
            bt_ligand_missing,
            device=torch_device,
            prepare_ligands=True,
            param_db=ParameterDatabase.get_default(),
            optimize_hydrogens=False,
        )


def test_ddg_from_cif_complex_with_onthefly_ligand_prep(
    cif_1a25_with_pse, torch_device
) -> None:
    """End-to-end protein-ligand ddG straight from a CIF complex.

    Exercises the path a user hits when they only have a structure (a biotite
    AtomArray loaded from a CIF whose ligand carries explicit bond orders via a
    ``_chem_comp_bond`` block) and no preprocessed ``.tmol``/``.params`` file:
    ``pose_stack_from_atom_array(prepare_ligands=True)`` generates the ligand
    parameters on the fly, and ``calculate_block_pair_ddg`` then scores the
    protein-ligand interface. The score function must be built from the
    ligand-extended parameter database returned in the build context, otherwise
    the freshly minted ligand block type has no scoring parameters.
    """
    from tmol import pose_stack_from_atom_array
    from tmol import beta2016_score_function
    from tmol.ops import calculate_block_pair_ddg

    pose_stack, context = pose_stack_from_atom_array(
        cif_1a25_with_pse,
        device=torch_device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )

    # Locate the ligand (PSE) block(s) from the pose's block types rather than
    # assuming a fixed position in the pose.
    pbt = pose_stack.packed_block_types
    block_type_ind = pose_stack.block_type_ind[0]
    n_blocks = pose_stack.max_n_blocks

    ligand_mask = torch.zeros((1, n_blocks), dtype=torch.bool, device=torch_device)
    block_names = []
    for block_idx in range(n_blocks):
        bt_ind = int(block_type_ind[block_idx])
        if bt_ind < 0:
            continue
        name = pbt.active_block_types[bt_ind].name3
        block_names.append(name)
        if name == "PSE":
            ligand_mask[0, block_idx] = True

    assert (
        "PSE" in block_names
    ), f"ligand PSE not found among pose blocks: {block_names}"
    assert ligand_mask.any(), "no PSE ligand block was masked"

    sfxn = beta2016_score_function(
        device=torch_device, param_db=context.parameter_database
    )
    ddg = calculate_block_pair_ddg(
        pose_stack,
        ligand_mask,
        sfxn=sfxn,
        minimize=False,
        pack=False,
        param_db=context.parameter_database,
    )

    assert torch.isfinite(ddg).all(), f"non-finite ddG from on-the-fly path: {ddg}"


class TestParamsRoundtrip:
    """Write a prepared ligand to .params and read it back."""


def test_collect_new_atom_types_strict_mode_errors(default_database) -> None:
    """Strict atom typing raises on an unknown element mapping."""
    from tmol.ligand._registry import _collect_new_atom_types

    residue = SimpleNamespace(
        name="UNK",
        atoms=(SimpleNamespace(name="X1", atom_type="ZZZ"),),
    )
    with pytest.raises(ValueError, match="Unknown element mapping"):
        _collect_new_atom_types(
            default_database.chemical,
            residue,
            atom_type_elements={},
            strict_atom_types=True,
        )


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("CC(=O)ON", "CC(=O)ON"),
        # the cases Frank added to the rule inventory
        ("CN(C)C=C", "C=CN(C)C"),
        ("CN(C)N=O", "CN(C)N=O"),
        ("COP(=O)(S)OC", "COP(=O)([S-])OC"),
        ("[O-]S([O-])(=O)=O", "O=S(=O)([O-])[O-]"),
        ("OP(O)(O)=O", "O=P([O-])([O-])O"),
    ],
)
def test_ligand_smiles_are_protonated_at_ph_7_4(smiles, expected) -> None:
    assert _dimorphite_protonate_smiles(smiles, ph=7.4) == expected


def test_prepare_ligand_from_cif_helper_loads_reference_fixture() -> None:
    """The CIF helper prepares a ligand and registers it under its CIF name, L_1."""
    from tmol import ParameterDatabase
    from tmol.ligand import prepare_ligand_from_cif

    cif_path = PLI_CIF_INPUT_DIR / "ada.ligand.cif"
    param_db, _ = prepare_ligand_from_cif(
        str(cif_path),
        param_db=ParameterDatabase.get_default(),
    )
    assert any(rt.name == "L_1" for rt in param_db.chemical.residues)


def _residue_atoms(res_id, res_name, names_coords, chain_id="A"):
    """Build a list of biotite Atoms for one residue.

    ``names_coords`` is an iterable of ``(atom_name, element, (x, y, z))``.
    """
    return [
        struc.Atom(
            np.asarray(coord, dtype=np.float32),
            chain_id=chain_id,
            res_id=res_id,
            res_name=res_name,
            atom_name=atom_name,
            element=element,
        )
        for atom_name, element, coord in names_coords
    ]


class TestCovalentDetection:
    """Unit tests for ``_residue_names_with_cross_residue_bonds``."""

    def test_nonpolymer_ligand_close_contact_not_flagged(self) -> None:
        """A non-polymer ligand near a protein atom is not flagged covalent.

        Regression for binding-pocket ligands (e.g. Yanjing's B;N) whose tight
        protein contacts / clashes in unminimized models fall below a covalent
        distance but must not be misread as covalently linked.
        """
        atoms = _residue_atoms(
            1,
            "ALA",
            [
                ("N", "N", (0.0, 0.0, 0.0)),
                ("CA", "C", (1.5, 0.0, 0.0)),
                ("C", "C", (2.5, 1.0, 0.0)),
            ],
        ) + _residue_atoms(
            2,
            "LIG",
            [("C1", "C", (2.6, 0.0, 0.0))],  # ~1.1 A from ALA CA, no explicit bond
        )
        arr = struc.array(atoms)

        linked = _residue_names_with_cross_residue_bonds(arr)
        assert "LIG" not in linked

    def test_explicit_cross_residue_bond_is_flagged(self) -> None:
        """An explicit bond between residues is honored for any residue type."""
        atoms = _residue_atoms(
            1,
            "ALA",
            [("C", "C", (0.0, 0.0, 0.0))],
        ) + _residue_atoms(
            2,
            "LIG",
            [("C1", "C", (5.0, 0.0, 0.0))],  # far away; only the bond connects them
        )
        arr = struc.array(atoms)
        arr.bonds = struc.BondList(arr.array_length(), np.array([[0, 1, 1]]))

        linked = _residue_names_with_cross_residue_bonds(arr)
        assert "LIG" in linked

    _GLYCAN_CIF = data_path("ligand_cif_fixtures") / "glycan_nag_pair.cif"

    def _glycan(self):
        """The glycan fixture, as its atoms and the types it declares."""
        import biotite.structure.io.pdbx as pdbx

        atoms = pdbx.get_structure(
            pdbx.CIFFile.read(str(self._GLYCAN_CIF)),
            model=1,
            include_bonds=True,
            extra_fields=["label_seq_id"],
        )
        return atoms, _chem_comp_types_from_cif(self._GLYCAN_CIF)

    def test_polymer_contacts_require_an_explicit_bond(self) -> None:
        """A linking component type does not make a close contact covalent."""
        atoms, declared = self._glycan()
        assert declared == {"NAG": "D-SACCHARIDE, BETA LINKING"}
        assert _residue_names_with_cross_residue_bonds(atoms) == frozenset()
        starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
        first = next(
            i for i in range(starts[0], starts[1]) if atoms.atom_name[i] == "C1"
        )
        second = next(
            i for i in range(starts[1], starts[2]) if atoms.atom_name[i] == "O4"
        )
        atoms.bonds.add_bond(first, second, struc.BondType.SINGLE)
        assert _residue_names_with_cross_residue_bonds(atoms) == frozenset({"NAG"})
        atoms.coord[:] = 0
        assert _residue_names_with_cross_residue_bonds(atoms) == frozenset({"NAG"})


_YANJING_BTN_DIR = Path(
    "/home/yanjing/beta_barrels/codebase/foundry-dev/structures/default_dgpo/all_samples"
)


@pytest.mark.parametrize(
    "filename",
    [
        "9c9e8b02__BTN_10_generated.cif",
        "9c9e8b02__BTN_12_generated.cif",
        "9c9e8b02__BTN_26_generated.cif",
    ],
)
def test_btn_close_contact_ligand_not_dropped_as_covalent(filename) -> None:
    """Real Yanjing complexes with tight B;N-protein contacts stay as ligands.

    These files have the ligand heavy atoms within ~1.0-1.6 A of a protein atom
    (clashes in unminimized generated models). They used to be discarded as
    covalently linked, leaving the ligand out of the pose and ddG meaningless.
    """

    cif_path = _YANJING_BTN_DIR / filename
    try:
        available = cif_path.exists()
    except OSError:  # directory exists but belongs to another user
        available = False
    if not available:
        pytest.skip(f"Yanjing dataset not available: {cif_path}")

    from tmol import atom_array_from_file

    arr = atom_array_from_file(cif_path)

    ligands = _detect_nonstandard_residues(arr, _canonical_ordering_for_biotite())
    btn = next((lig for lig in ligands if lig.res_name == "B;N"), None)
    assert btn is not None, "B;N ligand was not detected"
    assert not btn.covalently_linked
