"""The protonation state tmol takes from AtomWorks for the residues it builds."""

import re
import subprocess
import sys
import tracemalloc

import biotite.structure as struc
import numpy as np
import pytest
from atomworks.io.utils.atom_array_plus import AtomArrayPlusStack
from atomworks.io.utils.ccd import atom_array_from_ccd_code

from tests.data import data_path
from tmol_core.chemical import DEPROTONATED_VAR_IND
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.io import (
    atom_array_from_file,
    protonation_input as pi,
    structure_context as sc,
)


@pytest.fixture(autouse=True)
def _isolated_states():
    saved = list(pi._STATES.items())
    pi._STATES.clear()
    try:
        yield
    finally:
        pi._STATES.clear()
        pi._STATES.update(saved)


def _fresh_forms():
    return pi._database_forms(default_patched_chemical_database())


def _heavy(*parts, drop_water=False):
    s = atom_array_from_file(data_path(*parts))
    mask = (s.element != "H") & (s.res_name != "HOH" if drop_water else True)
    return s[mask]


def _cysteine_on_zinc(distance):
    cys = atom_array_from_ccd_code("CYS")
    cys = cys[(cys.element != "H") & (cys.atom_name != "OXT")]
    zinc = atom_array_from_ccd_code("ZN")
    zinc.res_id[:] = 2
    sg, cb = (cys.coord[cys.atom_name == n][0] for n in ("SG", "CB"))
    zinc.coord[0] = sg + distance * (sg - cb) / np.linalg.norm(sg - cb)
    site = struc.concatenate([cys, zinc])
    site.set_annotation("charge", np.r_[np.zeros(len(cys), int), 2])
    site.bonds = struc.connect_via_residue_names(site)
    return site, np.array([[len(cys), np.flatnonzero(cys.atom_name == "SG")[0]]])


@pytest.mark.parametrize(
    "path",
    [
        ("cif", "3N0I.cif"),
        ("metal_fixtures", "zn_tetrahedral_3ks3.cif.zst"),
        ("metal_fixtures", "cua_ba3_2cua.cif.zst"),
    ],
    ids=["3n0i", "3ks3_zinc", "2cua_copper"],
)
def test_states_by_context_match_the_whole_structure(path, monkeypatch):
    """A residue's state read from its bonded context is the whole structure's."""
    monkeypatch.setattr(pi, "_STATE_CAPACITY", 1)
    forms = _fresh_forms()
    marked = pi._with_atomworks_hydrogens(
        _heavy(*path), forms=forms, residue_names=list(forms)
    )
    variant = marked.get_annotation(pi.PROTONATION_VARIANT)
    starts = struc.get_residue_starts(marked, add_exclusive_stop=True)
    ss = pi._disulfides(marked)
    extra = np.r_[
        pi._polymer_gap_links(marked, starts, {}), np.c_[ss, np.ones(len(ss), int)]
    ]
    parent, _, (charged, charge), _, free = pi._placed_hydrogens(
        marked, marked.res_name != "HOH", 7.4, extra
    )
    count = np.bincount(parent, minlength=len(marked))
    count[free] = -1
    count[~np.isfinite(marked.coord).all(axis=-1)] = -1
    charges = np.zeros(len(marked), dtype=int)
    charges[charged] = charge

    checked = 0
    for a, b in zip(starts[:-1], starts[1:]):
        name = marked.res_name[a]
        if name in forms and forms[name][0]:
            state = {
                str(marked.atom_name[i]): (int(count[i]), int(charges[i]))
                for i in range(a, b)
            }
            assert variant[a] == pi._variant(forms[name], state)
            checked += 1
    assert checked > 10


@pytest.mark.parametrize("lengths", [(2.3, 3.6), (3.6, 2.3)], ids=["near", "far"])
def test_a_cached_state_follows_the_metal_bond_length(lengths):
    """A thiolate on a bonded zinc, a thiol past AtomWorks' reach, in either order."""
    forms = _fresh_forms()
    for d in lengths:
        site, coord = _cysteine_on_zinc(d)
        marked = pi._with_atomworks_hydrogens(site, coordination=coord, forms=forms)
        assert marked.get_annotation(pi.PROTONATION_VARIANT)[0] == (
            DEPROTONATED_VAR_IND if d < 3 else 0
        )


def test_a_ligand_numbered_after_its_chain_is_not_bonded_to_it():
    """3T14 FAD 500 follows MET 418 in chain A; its pyrophosphate stays a dianion."""
    p = pi._with_atomworks_hydrogens(
        _heavy(
            "atomworks_regressions", "sulfur_attachments_3t14.cif.zst", drop_water=True
        )
    )
    mask = (p.res_name == "FAD") & np.isin(p.atom_name, ("O1A", "O2A", "O1P", "O2P"))
    assert p.charge[mask].sum() == -2


def test_free_nucleotides_of_one_chain_are_not_linked():
    """Two AMP ligands of one chain and entity (8gpb) are no dinucleotide: each O3' is a hydroxyl."""
    p = pi._with_atomworks_hydrogens(
        _heavy("sweep_regressions", "free_nucleotides_8gpb.cif.zst")
    )
    for o3 in np.flatnonzero(p.atom_name == "O3'"):
        assert sorted(p.element[p.bonds.get_bonds(o3)[0]]) == ["C", "H"]


def test_a_heme_split_from_its_iron_keeps_the_porphyrin_dianion():
    """155C HEM's Fe becomes an ion residue; NA and NC stay anionic, not radicals."""
    from tmol_core.io.structure_context import _with_input_hydrogens

    heavy = _heavy("cif", "155c__1__1.A__1.B.cif", drop_water=True)
    p = _with_input_hydrogens(
        heavy, 7.4, None, default_patched_chemical_database(), True
    )
    heme = p[p.res_name == "HEM"]
    assert heme.charge[np.isin(heme.atom_name, ("NA", "NB", "NC", "ND"))].sum() == -2


@pytest.mark.parametrize("lengths", [(2.3, 3.6), (3.6, 2.3)])
@pytest.mark.parametrize("warm_cache", [False, True])
def test_ensembles_reject_model_dependent_protonation(lengths, warm_cache):
    """One stack cannot describe both a zinc thiolate and a free thiol."""
    forms = _fresh_forms()
    models = [_cysteine_on_zinc(d)[0] for d in lengths]
    _, coord = _cysteine_on_zinc(lengths[0])
    if warm_cache:
        for m in models:
            pi._with_atomworks_hydrogens(m, coordination=coord, forms=forms)
    with pytest.raises(ValueError, match="protonates the models.*differently"):
        pi._with_atomworks_hydrogens(
            struc.stack(models), coordination=coord, forms=forms
        )


def test_ensembles_preserve_metadata_coordinates_and_cached_states(monkeypatch):
    model, coord = _cysteine_on_zinc(2.3)
    stack = struc.stack([model, model.copy()])
    stack.box = np.array([np.eye(3) * 20, np.eye(3) * 21])
    stack._custom_ccd_registry = {}
    forms = _fresh_forms()
    placed, calls = pi._placed_hydrogens, []

    def counted(*args, **kwargs):
        calls.append(None)
        return placed(*args, **kwargs)

    monkeypatch.setattr(pi, "_placed_hydrogens", counted)
    for _ in range(2):
        m = pi._with_atomworks_hydrogens(stack, coordination=coord, forms=forms)
        assert m.get_annotation(pi.PROTONATION_VARIANT)[0] == 4
        np.testing.assert_array_equal(m.coord, stack.coord)
        np.testing.assert_array_equal(m.box, stack.box)
        assert (
            m.bonds == stack.bonds
            and m._custom_ccd_registry is stack._custom_ccd_registry
        )
    assert len(calls) == 1


def test_an_unchanged_protonated_ensemble_retains_identity():
    model = atom_array_from_ccd_code("ALA")
    stack = struc.stack([model, model.copy()])
    assert pi._with_atomworks_hydrogens(stack) is stack


def _one_atom_residues(res_names, elements):
    n = len(res_names)
    arr = struc.AtomArray(n)
    arr.chain_id = np.full(n, "A")
    arr.res_id = np.arange(1, n + 1)
    arr.ins_code = np.full(n, "")
    arr.res_name = res_names
    arr.atom_name = np.full(n, "O")
    arr.element = elements
    arr.coord = np.zeros((n, 3), dtype=np.float32)
    return arr


def _with_zero_stride_res_name(arr, name):
    m = len(arr)
    view = np.broadcast_to(np.array([name], dtype=arr.res_name.dtype), (m, m))
    arr.res_name = view
    assert arr.res_name.strides == (0, 0)
    assert np.shares_memory(arr.res_name, view)
    return arr


def _o1_case(name: str):
    if name == "lacking":
        big = _with_zero_stride_res_name(
            _one_atom_residues(np.full(1024, "HOH", dtype="<U5"), np.full(1024, "O")),
            "HOH",
        )
        return lambda: pi._residues_lacking_hydrogens(big)
    if name.startswith("el_"):
        n = 256
        arr = _one_atom_residues(np.full(n, "ALA"), np.full((n, 1), "C"))
        arr.bonds = struc.BondList(n)
    else:
        m = 2048
        arr = _with_zero_stride_res_name(
            _one_atom_residues(np.full(m, "MSE", dtype="<U5"), np.full(m, "C")), "MSE"
        )
        arr.bonds = struc.BondList(m)
    op = name.removeprefix("el_")
    if op == "norm_ids":
        return lambda: sc._normalize_input_identifiers(arr, {"MSE": "MET"})
    if op == "chelated":
        return lambda: sc._chelated_metals(arr, {"ZN": "ZN"})
    if op == "chem_norm":
        return lambda: sc._with_input_chemistry_normalized(arr, {"ZN": "ZN"})
    if op == "supported":
        return lambda: sc._supported_residues(arr, None, np.arange(len(arr)), "drop")
    if op == "filter_stack":
        stack = struc.AtomArrayStack(1, len(arr))
        stack.coord[0] = arr.coord
        for cat in arr.get_annotation_categories():
            stack._annot[cat] = arr.get_annotation(cat)
        stack.bonds = arr.bonds
        return lambda: sc._filter_supported_atoms_and_connectivity(stack, None)
    if op in ("plus_stack_3d", "plus_stack_2d"):
        base = _one_atom_residues(
            np.full(len(arr), "MSE", dtype="<U5"), np.full(len(arr), "C")
        )
        base.bonds = arr.bonds
        stack = AtomArrayPlusStack.from_atom_array_stack(struc.stack([base]))
        key = "element" if name.startswith("el_") else "res_name"
        bad = arr.get_annotation(key)
        if op == "plus_stack_3d":
            stack.set_per_stack_annotation(key, np.broadcast_to(bad, (1, *bad.shape)))
        else:
            stack._annot_per_stack[key] = bad
        return lambda: sc._filter_supported_atoms_and_connectivity(stack, None)
    raise ValueError(f"Unknown case: {name}")


def _assert_o1_cases_direct(cases: list[tuple[str, str]], limit: int) -> None:
    for case, match in cases:
        fn = _o1_case(case)
        tracemalloc.start()
        try:
            cur_before, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            err = None
            try:
                fn()
            except ValueError as exc:
                err = exc
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert err is not None and re.search(match, str(err)), (case, err)
        assert peak - cur_before < limit, (case, peak - cur_before)


def _assert_o1_value_errors(
    cases: list[tuple[str, str]], *, limit: int = 50_000
) -> None:
    if not tracemalloc.is_tracing():
        _assert_o1_cases_direct(cases, limit)
        return
    for case, match in cases:
        with pytest.raises(ValueError, match=match):
            _o1_case(case)()
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['jax'] = None\n"
        "from tests.core.io import test_protonation as tp\n"
        f"tp._assert_o1_cases_direct({cases!r}, {limit!r})\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("bad_field", ["res_name", "element"])
def test_residues_lacking_hydrogens_rejects_2d_annotations(bad_field):
    n = 256
    rnames = np.full((n, 1) if bad_field == "res_name" else n, "HOH")
    elems = np.full((n, 1) if bad_field == "element" else n, "O")
    arr = _one_atom_residues(rnames, elems)
    with pytest.raises(ValueError, match=f"1D {bad_field} required"):
        pi._residues_lacking_hydrogens(arr)

    _assert_o1_value_errors([("lacking", "1D res_name required")])

    valid = _one_atom_residues(
        np.array(["HOH", "ALA", "ZN"]), np.array(["O", "C", "ZN"])
    )
    starts, lacking = pi._residues_lacking_hydrogens(valid)
    np.testing.assert_array_equal(starts, [0, 1, 2, 3])
    assert lacking.shape == (3,)
    np.testing.assert_array_equal(lacking, [False, True, False])


def test_structure_context_direct_paths_reject_2d_annotations_o1():
    ops = (
        "norm_ids",
        "chelated",
        "chem_norm",
        "supported",
        "filter_stack",
        "plus_stack_3d",
        "plus_stack_2d",
    )
    _assert_o1_value_errors(
        [
            (case, match)
            for op in ops
            for case, match in (
                (op, "1D res_name required"),
                (f"el_{op}", "1D element required"),
            )
        ]
    )


def test_multimodel_stereo_respects_per_stack_annotations():
    arr = struc.AtomArray(5)
    arr.chain_id = np.full(5, "A")
    arr.res_id = np.ones(5, dtype=int)
    arr.ins_code = np.full(5, "")
    arr.res_name = np.full(5, "LIG")
    arr.atom_name = np.array(["C1", "F1", "CL1", "O1", "O2"])
    arr.element = np.array(["C", "F", "CL", "O", "O"])
    arr.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.35, 0.0, 0.0],
            [-0.45, 1.27, 0.0],
            [-0.45, -0.64, 1.10],
            [-0.45, -0.64, -1.10],
        ],
        dtype=np.float32,
    )
    arr.set_annotation("charge", np.array([0, 0, 0, -1, 0], dtype=int))
    arr.bonds = struc.BondList(
        5, np.array([[0, 1, 1], [0, 2, 1], [0, 3, 1], [0, 4, 1]])
    )
    stack = AtomArrayPlusStack.from_atom_array_stack(struc.stack([arr, arr.copy()]))
    stack.to_per_stack_annotation("charge")
    sc._validate_multimodel_ligand_stereochemistry(stack, {"LIG"})
    stack.get_per_stack_annotation("charge")[1, 3] = 0
    with pytest.raises(ValueError, match="inconsistent ligand stereochemistry"):
        sc._validate_multimodel_ligand_stereochemistry(stack, {"LIG"})


def test_charges_without_chelates_avoids_uint32_overflow():
    n = 65_538
    out = []
    for offset in (0, 65_535):
        state = struc.AtomArray(n)
        state.element = np.full(n, "C", dtype="<U2")
        state.element[offset : offset + 3] = ["C", "O", "ZN"]
        state.set_annotation("charge", np.zeros(n, dtype=np.int8))
        state.bonds = struc.BondList(
            n,
            np.array(
                [
                    [offset, offset + 1, int(struc.BondType.SINGLE)],
                    [offset + 1, offset + 2, int(struc.BondType.SINGLE)],
                ],
                dtype=np.uint32,
            ),
        )
        hydrogens = np.zeros(n, dtype=np.int64)
        chelates = np.array([[offset + 1, offset + 2]], dtype=np.int64)
        charges = pi._charges_without_chelates(state, hydrogens, chelates)
        out.append(charges[offset : offset + 3])
    np.testing.assert_array_equal(out[0], [0, -1, 0])
    np.testing.assert_array_equal(out[1], out[0])


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint64])
@pytest.mark.parametrize("pattern", ["reversed", "two_triples"])
def test_charges_without_chelates_duplicate_patterns_and_uint64(dtype, pattern):
    n = 12
    state = struc.AtomArray(n)
    state.element = np.full(n, "C", dtype="<U2")
    state.element[:6] = ["C", "O", "ZN", "C", "O", "ZN"]
    state.set_annotation("charge", np.zeros(n, dtype=np.int8))
    state.bonds = struc.BondList(
        n, np.array([[0, 1, 1], [1, 2, 1], [3, 4, 1], [4, 5, 1]], dtype=np.int32)
    )
    hydrogens = np.zeros(n, dtype=np.int64)
    if pattern == "reversed":
        chelates = np.tile(np.array([[1, 2], [2, 1]], dtype=dtype), (256, 1))
        expected = [0, -1, 0, 0, 0, 0]
    else:
        chelates = np.tile(np.array([[1, 2], [4, 5]], dtype=dtype), (256, 1))
        expected = [0, -1, 0, 0, -1, 0]
    charges = pi._charges_without_chelates(state, hydrogens, chelates)
    np.testing.assert_array_equal(charges[:6], expected)
    for alt in (np.asfortranarray(chelates), chelates[::-1]):
        np.testing.assert_array_equal(
            pi._charges_without_chelates(state, hydrogens, alt)[:6], expected
        )


@pytest.mark.parametrize("dtype", [np.complex64, "timedelta64[D]"])
def test_charges_without_chelates_rejects_non_integer_dtypes(dtype):
    state = struc.AtomArray(6)
    state.element = np.array(["C", "O", "ZN", "C", "O", "ZN"], dtype="<U2")
    state.set_annotation("charge", np.zeros(6, dtype=np.int8))
    state.bonds = struc.BondList(
        6, np.array([[0, 1, 1], [1, 2, 1], [3, 4, 1], [4, 5, 1]], dtype=np.int32)
    )
    with pytest.raises(IndexError):
        pi._charges_without_chelates(
            state, np.zeros(6, dtype=np.int64), np.array([[1, 2]], dtype=dtype)
        )


@pytest.mark.parametrize(
    ("n", "dtype"),
    [
        (3_037_000_501, np.uint32),
        (3_037_000_501, np.int64),
        (5_000_000_000, np.int64),
        (5_000_000_000, np.uint64),
        (5_000_000_000, ">u8"),
    ],
)
def test_unique_chelate_keys_no_packed_key_overflow(n, dtype):
    x = np.array([[n - 2, n - 1]], dtype=dtype)
    ck, donors, *_ = pi._unique_chelate_keys(x, n)
    assert donors.tolist() == [n - 2, n - 1]
    assert ck.tolist() == [(n - 2) * n + (n - 1)]


@pytest.mark.parametrize("dtype", [">u8", "<u8"])
def test_charges_without_chelates_non_native_uint64(dtype):
    state = struc.AtomArray(3)
    state.element = np.array(["C", "O", "ZN"], dtype="<U2")
    state.set_annotation("charge", np.zeros(3, dtype=np.int8))
    state.bonds = struc.BondList(3, np.array([[0, 1, 1], [1, 2, 1]], dtype=np.int32))
    charges = pi._charges_without_chelates(
        state, np.zeros(3, dtype=np.int64), np.array([[1, 2]], dtype=dtype)
    )
    assert charges.tolist() == [0, -1, 0]
