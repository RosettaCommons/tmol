"""Build and round-trip Biotite structures through either frontend."""

import biotite.structure as struc
from biotite.structure.io.pdbx import CIFFile, set_structure
import numpy as np
import pytest

from tests.data import data_path, load_structure
from tests.scientific.io import assert_finite_score
from tests.scientific.io.hydrogens import his68_as_his_d, hydrogen_mask
from tests.scientific.pose import block_type_names, real_coords
from tmol_core.io import atom_array_from_file
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from tmol_core.ligand import nonstandard_residue_info_from_mol2
from tmol_core.runtime import to_numpy

_CI_CIF_CODES = [
    "1UBQ",  # small, clean protein
    "1R21",  # NMR ensemble (multi-model)
    "1BL8",  # missing sidechains
    "6H9V",  # OXT edge case
    "3N0I",  # OXT edge case, multi-chain
    "6C4C",  # non-standard hydrogen naming
    "3AA0",  # Crash on export with mismatch of CO and PBT n-atoms
]


@pytest.mark.parametrize("pdb_code", _CI_CIF_CODES)
def test_load_score_roundtrip_cif(api, device, build_pose, pdb_code, tmp_path):
    """Load a local CIF, build a pose, score and re-export the first model."""
    atoms = load_structure("cif", f"{pdb_code}.cif")
    pose = build_pose(atoms[0] if isinstance(atoms, struc.AtomArrayStack) else atoms)
    sfxn = api.beta2016_score_function(device=device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    assert np.isfinite(to_numpy(scorer.unweighted_scores(pose.coords))).all()
    api.file_from_pose_stack(pose, tmp_path / f"{pdb_code}_roundtrip.cif")


def _write_cif(atoms, tmp_path):
    cif = CIFFile()
    set_structure(cif, atoms)
    path = tmp_path / "roundtrip.cif"
    cif.write(path)
    return path


@pytest.mark.parametrize("hydrogen_offset", [0.0, 0.173])
def test_default_cif_roundtrip_preserves_authored_hydrogens_and_score(
    api, backend, device, build_pose, biotite_1ubq, tmp_path, hydrogen_offset
):
    starts = struc.get_residue_starts(biotite_1ubq)
    initial = build_pose(biotite_1ubq[: starts[3]])
    authored = api.atom_array_from_pose_stack(initial)
    hydrogens = authored.element == "H"
    assert hydrogens.any()
    authored.coord[hydrogens] += np.array(
        [hydrogen_offset, -0.119 * bool(hydrogen_offset), 0.087 * bool(hydrogen_offset)]
    )
    authored.coord[:] = np.round(authored.coord, 3)

    before = build_pose(authored)
    before_array = api.atom_array_from_pose_stack(before)
    np.testing.assert_array_equal(before_array.atom_name, authored.atom_name)
    np.testing.assert_array_equal(before_array.coord, authored.coord)

    path = _write_cif(before_array, tmp_path)
    parsed = atom_array_from_file(path)
    after = api.pose_stack_from_file(path, device=device, optimize_hydrogens=False)
    after_array = api.atom_array_from_pose_stack(after)

    np.testing.assert_array_equal(parsed.atom_name, before_array.atom_name)
    np.testing.assert_array_equal(after_array.atom_name, before_array.atom_name)
    np.testing.assert_array_equal(after_array.element, before_array.element)
    np.testing.assert_allclose(after_array.coord, before_array.coord, atol=5e-4)
    np.testing.assert_allclose(
        to_numpy(after.coords),
        to_numpy(before.coords),
        rtol=0,
        atol=5e-4,
        equal_nan=False,
        strict=True,
    )

    sfxn = api.beta2016_score_function(device=device)
    before_score, before_grad = backend.score_and_grad(before, sfxn)
    after_score, after_grad = backend.score_and_grad(after, sfxn)
    np.testing.assert_allclose(
        after_score, before_score, rtol=1e-6, atol=1e-6, equal_nan=False, strict=True
    )
    np.testing.assert_allclose(
        after_grad, before_grad, rtol=1e-5, atol=1e-5, equal_nan=False, strict=True
    )


def test_default_cif_roundtrip_preserves_histidine_tautomer_hydrogen(
    api, device, build_pose, tmp_path
):
    from biotite.structure import info

    authored = info.residue("HIS")
    authored.chain_id[:] = "A"
    authored.res_id[:] = 1
    authored = authored[authored.atom_name != "HE2"]
    hd1 = authored.atom_name == "HD1"
    assert hd1.sum() == 1
    authored.coord[hd1] += np.array([0.173, -0.119, 0.087])
    authored.coord[:] = np.round(authored.coord, 3)

    before = build_pose(authored)
    before_array = api.atom_array_from_pose_stack(before)
    assert "HD1" in before_array.atom_name
    assert "HE2" not in before_array.atom_name
    np.testing.assert_array_equal(
        before_array.coord[before_array.atom_name == "HD1"], authored.coord[hd1]
    )

    path = _write_cif(before_array, tmp_path)
    after = api.pose_stack_from_file(path, device=device, optimize_hydrogens=False)
    after_array = api.atom_array_from_pose_stack(after)
    assert "HD1" in after_array.atom_name
    assert "HE2" not in after_array.atom_name
    np.testing.assert_allclose(
        after_array.coord[after_array.atom_name == "HD1"],
        before_array.coord[before_array.atom_name == "HD1"],
        atol=5e-4,
    )


@pytest.mark.parametrize(
    "path",
    [
        ("metal_fixtures", "zn_tetrahedral_3ks3.cif.zst"),
        ("cif", "155c__1__1.A__1.B.cif"),
    ],
    ids=["3ks3_zinc", "155c_heme"],
)
def test_an_excised_residue_leaves_the_others_their_residue_metadata(
    path, backend, build_context
):
    """Residue annotations and metal origins move with the surviving residues."""
    structure = atom_array_from_file(data_path(*path))
    # The bonded ACE cap requires ligand preparation.
    structure = structure[~np.isin(structure.res_name, ("HOH", "ACE"))]
    context = build_context(structure)
    fields = backend.canonical_form(
        structure, canonical_ordering=context.canonical_ordering
    )
    fields["res_types"][0, 5] = -1
    fields.pop("res_name", None)  # derive names from the edited residue types
    bonds = to_numpy(fields["covalent_bonds"])
    fields["covalent_bonds"] = backend.array(bonds[(bonds[:, [1, 3]] != 5).all(1)])
    info = backend.canonical_pose(fields, context).pdb_info
    for name, source in (
        ("chain_labels", fields["chain_labels"]),
        ("residue_labels", fields.get("res_labels", fields.get("res_num"))),
        ("residue_annotations", fields.get("residue_annotations")),
        ("metal_origins", fields.get("metal_origins")),
    ):
        if source is not None:
            expected = np.delete(source[0], 5)
            np.testing.assert_array_equal(
                getattr(info, name)[0, : len(expected)], expected
            )


def test_return_block_has_missing_atoms_is_honoured(biotite_1ubq, build_pose):
    pose, extra = build_pose(biotite_1ubq, return_block_has_missing_atoms=True)
    assert list(extra) == ["block_has_missing_atoms"]
    missing = extra["block_has_missing_atoms"]
    assert missing.shape == pose.block_type_ind.shape
    assert missing.device == pose.device
    alone = build_pose(biotite_1ubq, return_block_has_missing_atoms=False)
    assert isinstance(alone, type(pose))


def test_build_flips_and_maps_atoms(biotite_1ubq, backend, build_pose, build_context):
    structure = his68_as_his_d(biotite_1ubq)
    context = build_context(structure)
    fields = backend.canonical_form(
        structure, canonical_ordering=context.canonical_ordering
    )
    for optimize in (False, True):
        pose, details = build_pose(
            structure,
            context=context,
            optimize_hydrogens=optimize,
            backprop_compatible_rebuild=True,
            return_atom_mapping=True,
            packer_seed=0,
        )
        assert block_type_names(pose)[67] == ("HIS" if optimize else "HIS_D")
        # Follow each input atom through the change of histidine tautomer.
        can = tuple(to_numpy(details["can_atom_mapping"]).T)
        ps = tuple(to_numpy(details["ps_atom_mapping"]).T)
        np.testing.assert_array_equal(can[0], ps[0])
        assert pose.coords.device == backend.device
        if backend.framework == "torch":
            assert fields["coords"].device == pose.device
        source = to_numpy(fields["coords"])[can]
        target = to_numpy(pose.coords)[ps]
        types = to_numpy(pose.block_type_ind)[can[:2]]
        atoms = ps[1] - to_numpy(pose.block_coord_offset)[can[:2]]
        pbt = pose.packed_block_types
        heavy = to_numpy(pbt.atom_is_hydrogen)[types, atoms] == 0
        nhq = np.array(
            [
                bt.base_name.split("_")[0] in ("ASN", "GLN", "HIS")
                for bt in pbt.active_block_types
            ]
        )[types]
        kept = heavy & ~nhq & np.isfinite(source).all(-1)
        assert kept.any()
        np.testing.assert_array_equal(target[kept], source[kept], strict=True)
        moved = np.linalg.norm(target - source, axis=-1) > 0.5
        assert (heavy & moved).any() == optimize


def _energy(score, pose):
    assert np.isfinite(real_coords(pose)).all()
    return to_numpy(score.render_whole_pose_scoring_module(pose)(pose.coords)).sum()


def test_loader_minimizes_optimized_hydrogens_on_request(api, biotite_1ubq, device):
    score = api.beta2016_score_function(device=device)
    sampled = api.pose_stack_from_atom_array(biotite_1ubq, device=device, packer_seed=0)
    minimized = api.pose_stack_from_atom_array(
        biotite_1ubq, device=device, packer_seed=0, optH_minimize=True
    )
    assert _energy(score, minimized) < _energy(score, sampled)


def test_loader_optimizes_input_hydrogens_as_master(
    api, backend, biotite_1ubq, build_pose, device
):
    from tmol_core.pack.input_completion import prepare_input_completion_task

    # Compare the loader with an explicit optH pack scored with the full beta2016.
    given = build_pose(biotite_1ubq)
    score = api.beta2016_score_function(device=device)
    task = prepare_input_completion_task(
        given,
        given.block_type_ind < 0,
        opth=api.pack.OptHSampler(flip_NHQ=True),
        has_missing_atoms=False,
    )
    packed = api.pack_rotamers(given, score, task, seed=0)
    loaded = api.pose_stack_from_atom_array(biotite_1ubq, device=device, packer_seed=0)
    backend.assert_close(loaded.block_type_ind, packed.block_type_ind)
    real = loaded.real_atoms
    backend.assert_close(real, packed.real_atoms)
    backend.assert_close(loaded.coords[real], packed.coords[real], atol=1e-3)
    hydrogen = hydrogen_mask(given)
    shift = np.linalg.norm(real_coords(loaded) - real_coords(given), axis=-1)
    assert (shift[hydrogen] > 0.1).any()
    assert (shift[~hydrogen] > 0.5).any()
    assert _energy(score, loaded) < _energy(score, given)


def test_file_load_raises_on_missing_heavy_atoms_only_for_backprop(
    biotite_1ubq, api, device
):
    # Only the packer can rebuild the distal atoms of Gln2.
    structure = biotite_1ubq[
        ~(
            (biotite_1ubq.res_id == 2)
            & np.isin(biotite_1ubq.atom_name, ["CD", "OE1", "NE2"])
        )
    ]
    pose = api.pose_stack_from_atom_array(structure, device=device, packer_seed=0)
    assert np.isfinite(real_coords(pose)).all()
    with pytest.raises(ValueError, match=r"(?s)missing heavy atoms.*bt=GLN"):
        api.pose_stack_from_atom_array(
            structure, device=device, backprop_compatible_rebuild=True
        )


def test_canonical_form_from_biotite_smoke(biotite_1r21, backend):
    backend.canonical_form(biotite_1r21)


@pytest.mark.jax_only
def test_direct_canonical_reader_keeps_incomplete_primary_alternate(api):
    """Direct mapping accepts incomplete backbones without changing the source."""
    atoms = struc.AtomArray(2)
    atoms.res_name[:] = "ALA"
    atoms.atom_name[:] = " CA "
    atoms.element[:] = "C"
    atoms.coord[:] = [[1, 2, 3], [4, 5, 6]]
    atoms.set_annotation("altloc_id", np.array(["A", "B"]))
    fields = api.io.canonical_form_from_biotite(struc.stack([atoms, atoms]))
    assert fields["res_types"].shape == (2, 1)
    assert fields["res_num"].dtype == np.int32
    assert fields["atom_b_factor"] is fields["atom_occupancy"] is None
    np.testing.assert_array_equal(
        fields["coords"][fields["atom_is_present"]], [[1, 2, 3], [1, 2, 3]]
    )
    assert atoms.atom_name[0] == " CA "
    atoms.atom_name[0], atoms.element[0] = "HX", "H"
    with pytest.raises(ValueError, match="ALA atom HX"):
        api.io.canonical_form_from_biotite(atoms)


@pytest.mark.jax_only
def test_canonical_reader_rejects_residue_number_overflow(api, biotite_1ubq):
    atoms = biotite_1ubq[biotite_1ubq.res_id == 1]
    atoms.res_id[:] = 2**31
    with pytest.raises(ValueError, match="residue numbers must fit in int32"):
        api.io.canonical_form_from_biotite(atoms)


def test_canonical_form_multipose_metadata_propagation(
    biotite_1r21, backend, canonical_defaults
):
    from tmol_core.io.structure_export import atom_array_from_canonical_fields

    co = canonical_defaults[0]()
    fields = backend.canonical_form(biotite_1r21)
    depth = biotite_1r21.stack_depth()
    for name in ("atom_b_factor", "atom_occupancy"):
        values = fields[name]
        assert values is not None
        assert values.shape[0] == depth
        assert float(values[1].sum()) > 0.0

    fields["res_ins_codes"][:, 0] = "A"
    fields["chain_labels"][:] = "long_author_chain"
    first_type = co.restype_io_equiv_classes[int(fields["res_types"][0, 0])]
    missing = co.restypes_atom_index_mapping[first_type]["CB"]
    fields["coords"][0, 0, missing] = np.nan
    if backend.framework == "torch":
        fields["coords"].requires_grad_()
    else:
        fields["coords"] = backend.array(fields["coords"])
    restored = atom_array_from_canonical_fields(fields, co)
    assert restored.stack_depth() == depth
    assert set(restored.chain_id) == {"long_author_chain"}
    assert restored.ins_code[0] == "A"
    missing_row = np.flatnonzero(
        (restored.res_id == restored.res_id[0]) & (restored.atom_name == "CB")
    )[0]
    assert np.isnan(restored.coord[0, missing_row]).all()
    coords = to_numpy(fields["coords"])
    np.testing.assert_array_equal(restored.coord[1, missing_row], coords[1, 0, missing])
    canonical = backend.canonical_form(restored, canonical_ordering=co)
    for name in ("res_ins_codes", "chain_labels"):
        np.testing.assert_array_equal(canonical[name], fields[name])
    if backend.framework == "torch":
        backend.module.testing.assert_close(
            canonical["coords"], fields["coords"], equal_nan=True
        )
    else:
        np.testing.assert_array_equal(canonical["coords"], coords, strict=True)

    # AtomArrayStack shares annotations across all models.
    for name in ("atom_b_factor", "atom_occupancy"):
        changed = fields[name].copy()
        changed[1, 0, 0] += 1
        with pytest.raises(ValueError, match="different metadata"):
            atom_array_from_canonical_fields({**fields, name: changed}, co)
    empty = dict(fields, coords=backend.array(np.full_like(coords, np.nan)))
    empty_array = atom_array_from_canonical_fields(empty, co)
    assert empty_array.array_length() == 0
    empty_canonical = backend.canonical_form(empty_array, canonical_ordering=co)
    assert empty_canonical["res_types"].shape == (depth, 0)


@pytest.mark.parametrize("n_models", [1, 3, 23])
def test_pose_stack_from_and_to_biotite_multiple_poses(
    biotite_1r21, api, backend, build_pose, n_models
):
    source = biotite_1r21[:n_models]
    canonical = backend.canonical_form(source)
    single = backend.canonical_form(source[0])
    np.testing.assert_allclose(
        to_numpy(canonical["coords"][0]),
        to_numpy(single["coords"][0]),
        rtol=1.3e-6,
        atol=1e-5,
        strict=True,
        equal_nan=True,
    )
    pose = build_pose(source)
    restored = api.atom_array_from_pose_stack(pose)
    assert (1 if restored.coord.ndim == 2 else len(restored.coord)) == n_models
    assert_finite_score(backend, pose)


def test_pose_stack_from_biotite_1ubq_err_smoke(build_pose, biotite_1ubq_err):
    # The input contains a residue with an unrecognized name.
    starts = struc.get_residue_starts(biotite_1ubq_err)
    build_pose(biotite_1ubq_err[starts[-5] : starts[-1]])


def test_pose_stack_from_biotite_1ubq_cif_smoke(build_pose, biotite_1ubq_cif):
    build_pose(biotite_1ubq_cif)


def test_pose_stack_from_and_to_biotite_1ubq_smoke(api, build_pose, biotite_1ubq):
    api.atom_array_from_pose_stack(build_pose(biotite_1ubq))


def test_pose_stack_from_and_to_biotite_1ubq_defaults_absent_metadata(
    api, build_pose, biotite_1ubq
):
    biotite_1ubq.del_annotation("occupancy")
    biotite_1ubq.del_annotation("b_factor")
    restored = api.atom_array_from_pose_stack(build_pose(biotite_1ubq))
    np.testing.assert_array_equal(restored.occupancy, DEFAULT_ATOM_OCCUPANCY)
    np.testing.assert_array_equal(restored.b_factor, DEFAULT_ATOM_B_FACTOR)


def test_pose_stack_from_and_to_biotite_1ubq_keeps_explicit_occupancy(
    api, build_pose, biotite_1ubq
):
    biotite_1ubq.occupancy[:] = 0.5
    biotite_1ubq.occupancy[biotite_1ubq.res_id == 1] = 0.0
    restored = api.atom_array_from_pose_stack(build_pose(biotite_1ubq))
    heavy = restored.element != "H"
    first = restored.res_id == 1
    np.testing.assert_array_equal(restored.occupancy[heavy & first], 0.0)
    np.testing.assert_array_equal(restored.occupancy[heavy & ~first], 0.5)


def test_pose_stack_from_biotite_1ubq_slice_smoke(build_pose, biotite_1ubq):
    starts = struc.get_residue_starts(biotite_1ubq)
    build_pose(biotite_1ubq[: starts[30]])


def test_pose_stack_from_biotite_n_term_smoke(build_pose, biotite_1r21):
    starts = struc.get_residue_starts(biotite_1r21)
    build_pose(biotite_1r21[0, : starts[3]])


def test_pose_stack_from_biotite_c_term_smoke(build_pose, biotite_1r21):
    starts = struc.get_residue_starts(biotite_1r21)
    build_pose(biotite_1r21[0, starts[-5] : starts[-1]])


def test_pose_stack_from_biotite_his_d_smoke(build_pose, biotite_1r21):
    starts = struc.get_residue_starts(biotite_1r21)
    build_pose(biotite_1r21[0, starts[52] : starts[55]])


def test_pose_stack_from_biotite_missing_sidechain_smoke(api, build_pose, biotite_1bl8):
    api.atom_array_from_pose_stack(build_pose(biotite_1bl8))


def test_pose_stack_from_biotite_missing_single_sidechain_smoke(
    api, build_pose, biotite_1bl8
):
    starts = struc.get_residue_starts(biotite_1bl8)
    api.atom_array_from_pose_stack(build_pose(biotite_1bl8[: starts[6]]))


def test_ligand_build_from_mol2_bond_orders(build_pose, default_database):
    """The mol2 carboxylate bond orders must not produce hydroxyl hydrogens."""
    mol2_path = data_path("protein_ligand_test", "ace.lig.mol2")
    atoms = nonstandard_residue_info_from_mol2(
        str(mol2_path), res_name="LG1"
    ).atom_array
    pose, context = build_pose(
        atoms, prepare_ligands=True, param_db=default_database, return_context=True
    )
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()

    chem = context.parameter_database.chemical
    lg1 = next(rt for rt in chem.residues if rt.name == "LG1")
    element = {at.name: at.element for at in chem.atom_types}
    elements = {a.name: element[a.atom_type] for a in lg1.atoms}
    for a, b, *_ in lg1.bonds:
        assert {elements[a], elements[b]} != {"H", "O"}, (a, b)


@pytest.mark.parametrize("stem", ["capped_peptide_ace_nme", "capped_peptide_ace_nh2"])
def test_a_capped_peptide_builds_a_pose_stack(stem, build_pose, default_database):
    """A terminal cap is a whole residue type with no terminus patch."""
    structure = atom_array_from_file(data_path("ncaa_fixtures", f"{stem}.cif"))
    pose = build_pose(structure, prepare_ligands=True, param_db=default_database)
    assert pose.n_poses == 1
    assert int(pose.max_n_blocks) == 3
    names = [name for name in block_type_names(pose) if name is not None]
    assert names[0] == "ACE"
    assert names[-1] == ("NME" if stem.endswith("nme") else "NH2")


def test_an_amide_cap_places_its_hydrogens_in_the_amide_plane(
    api, build_pose, default_database
):
    """NH2's hydrogens have no in-residue reference. The partner supplies it."""
    structure = atom_array_from_file(
        data_path("ncaa_fixtures", "capped_peptide_ace_nh2.cif")
    )
    pose, context = build_pose(
        structure, prepare_ligands=True, param_db=default_database, return_context=True
    )
    arr = api.atom_array_from_pose_stack(pose, context.canonical_ordering)

    def coord(resid, name):
        return arr.coord[(arr.res_id == resid) & (arr.atom_name == name)][0]

    last = max(arr.res_id)
    N, H1, H2 = (coord(last, n) for n in ("N", "H1", "H2"))
    C, CA = (coord(last - 1, n) for n in ("C", "CA"))

    assert np.linalg.norm(N - H1) == pytest.approx(1.02, abs=0.05)
    assert np.linalg.norm(N - H2) == pytest.approx(1.02, abs=0.05)
    for a, b, c in ((H1, N, H2), (C, N, H1), (C, N, H2)):
        assert np.degrees(struc.angle(a, b, c)) == pytest.approx(120.0, abs=1.0)

    # trans and cis to the partner's own substituent: what makes it planar
    assert abs(np.degrees(struc.dihedral(CA, C, N, H1))) == pytest.approx(
        180.0, abs=1.0
    )
    assert abs(np.degrees(struc.dihedral(CA, C, N, H2))) == pytest.approx(0.0, abs=1.0)


def test_nothing_buildable_is_refused_with_the_reason(build_pose):
    """A CA-only trace and an empty structure leave no residue to build."""
    trace = atom_array_from_file(
        data_path("sweep_regressions", "ca_trace_1a1d.cif.zst")
    )
    with pytest.raises(ValueError, match="3 polymer residues lack mainchain atoms"):
        build_pose(trace)
    with pytest.raises(ValueError, match="no recognized residues"):
        build_pose(trace[:0], prepare_ligands=True)


@pytest.mark.parametrize(
    "source", ["distant", "unresolved", "no_bond_table", "conflict"]
)
def test_disulfide_input_authority_through_scoring(source, build_pose, backend):
    from biotite.structure.info import residue

    first = residue("CYS")
    first = first[first.element != "H"]
    first.chain_id[:] = "A"
    second = first.copy()
    second.chain_id[:] = "B"
    second.coord += 15
    array = first + second
    sulfur = np.flatnonzero(array.atom_name == "SG")
    array.bonds.add_bond(*sulfur, struc.BondType.SINGLE)
    if source == "unresolved":
        array.coord[sulfur[1]] = np.nan
    elif source == "no_bond_table":
        array.bonds = None
        array.coord[sulfur[1]] = array.coord[sulfur[0]] + [2.03, 0, 0]
    elif source == "conflict":
        # 1Y1W declares CYS I:75–78 and I:78–103 simultaneously. Reject
        # the shared SG before writing nonreciprocal connection tensors.
        third = first.copy()
        third.chain_id[:] = "C"
        third.coord += 30
        array = array + third
        sulfurs = np.flatnonzero(array.atom_name == "SG")
        array.bonds.add_bond(*sulfurs[1:], struc.BondType.SINGLE)
        with pytest.raises(ValueError, match="only one declared disulfide"):
            build_pose(array)
        return
    pose = build_pose(array)
    assert int((pose.inter_residue_connections[..., 0] >= 0).sum()) == 2
    palette = pose.packed_block_types.active_block_types
    types = [palette[i] for i in pose.block_type_ind[0].tolist()]
    assert all(bt.base_name == "CYD" and "HG" not in bt.atom_to_idx for bt in types)
    assert_finite_score(backend, pose)


def test_ligand_proton_chi_samples_build_finite_coords(api, device):
    """Ligand proton-chi samples build finite coords and round-trip renamed elements."""
    from atomworks.io.utils.io_utils import read_any

    cif_path = data_path("protein_ligand_test", "cif_inputs", "ace.ligand.cif.zst")
    bt_struct = struc.io.pdbx.get_structure(
        read_any(cif_path), model=1, include_bonds=True, extra_fields=["partial_charge"]
    )
    if isinstance(bt_struct, struc.AtomArrayStack):
        bt_struct = bt_struct[0]

    carbon = np.flatnonzero((bt_struct.res_name == "LG1") & (bt_struct.element == "C"))[
        0
    ]
    assert "QZ" not in bt_struct.atom_name
    bt_struct.atom_name[carbon] = "QZ"

    pose_stack, context = api.pose_stack_from_atom_array(
        bt_struct,
        device=device,
        prepare_ligands=True,
        param_db=api.ParameterDatabase.get_default(),
        return_context=True,
        optimize_hydrogens=False,
    )
    assert np.isfinite(real_coords(pose_stack)).all()
    lg1 = next(
        rt for rt in context.parameter_database.chemical.residues if rt.name == "LG1"
    )
    assert lg1.torsions
    assert lg1.chi_samples
    exported = api.atom_array_from_pose_stack(pose_stack, context.canonical_ordering)
    assert exported.element[exported.atom_name == "QZ"].tolist() == ["C"]
    rebuilt = api.pose_stack_from_atom_array(
        exported,
        device=device,
        context=context,
        optimize_hydrogens=False,
        ligand_hydrogens="input",
    )
    np.testing.assert_allclose(
        to_numpy(rebuilt.coords), to_numpy(pose_stack.coords), rtol=0, atol=0
    )
