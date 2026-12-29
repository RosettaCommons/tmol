"""Regression and edge-case tests for canonical atom mapping and neutral termini."""

from collections.abc import Mapping
import mmap
import tempfile
import tracemalloc
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from tmol_core.chemical import NEUTRAL_TERMINUS_VAR_BASE
from tmol_core.chemical.default import default_canonical_ordering
import tmol_core.io.canonical_atom_mapping as cam
from tmol_core.io.canonical_atom_mapping import (
    _build_call_lut,
    map_atoms_to_canonical,
    map_neutral_terminal_hydrogens,
)


def _reference_map_atoms(co, atom_res_inds, res_names, atom_names, elements):
    mapping_by_res = co.restypes_atom_index_mapping
    valid, valid_inds, seen = [], [], {}
    for res_idx, resname, atname, elem in zip(
        atom_res_inds, res_names, atom_names, elements
    ):
        idx = mapping_by_res.get(resname, {}).get(atname, -1)
        if idx >= 0:
            key = (int(res_idx), int(idx))
            assert key not in seen
            seen[key] = True
            valid.append(True)
            valid_inds.append(int(idx))
        else:
            assert str(elem).strip().upper() in ("H", "D")
            valid.append(False)
    mask = np.array(valid, dtype=bool)
    return mask, np.array(valid_inds, dtype=np.int64), np.asarray(atom_res_inds)[mask]


def _assert_tuple_equal(got, expected):
    for actual, gold in zip(got, expected, strict=True):
        assert_array_equal(actual, gold, strict=True)


def _assert_map_result(got, mask, inds, res):
    _assert_tuple_equal(
        got,
        (
            np.asarray(mask, dtype=bool),
            np.asarray(inds, dtype=np.int64),
            res if isinstance(res, np.ndarray) else np.asarray(res, dtype=np.int64),
        ),
    )


def _measure_peak(fn):
    tracemalloc.start()
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def _assert_maps_to(co, args, mask, inds, res):
    _assert_map_result(map_atoms_to_canonical(co, *args), mask, inds, res)


def _assert_bounded_map(fn, mask, inds, res, max_peak):
    got, peak = _measure_peak(fn)
    _assert_map_result(got, mask, inds, res)
    assert peak < max_peak


def _as_array(values, dtype):
    return values if isinstance(values, np.ndarray) else np.array(values, dtype=dtype)


def _fake_co(mapping):
    return SimpleNamespace(restypes_atom_index_mapping=mapping)


def _ala_indices(co, *names):
    ala = co.restypes_atom_index_mapping["ALA"]
    return tuple(ala[name] for name in names)


def _ala_arrays(res_inds, atom_names, elements, res_names=None):
    return (
        _as_array(res_inds, np.int64),
        np.full(len(res_inds), "ALA", dtype="U4") if res_names is None else res_names,
        _as_array(atom_names, "U4"),
        _as_array(elements, "U2"),
    )


def _repeated_ala(count, *, res_inds=None, elements=None):
    return (
        np.arange(count, dtype=np.int64) if res_inds is None else res_inds,
        np.full(count, "ALA", dtype="U4"),
        np.full(count, "CA", dtype="U4"),
        np.full(count, "C", dtype="U2") if elements is None else elements,
    )


def _neutral_h_args(
    res_ids,
    atoms,
    valid_inds,
    *,
    res_names=None,
    variants=None,
    mask=None,
    copy_valid=True,
):
    count = len(res_ids)
    valid = (
        valid_inds.copy()
        if copy_valid and isinstance(valid_inds, np.ndarray)
        else _as_array(valid_inds, np.int64)
    )
    return (
        _as_array(res_ids, np.int64),
        np.full(count, "ALA", dtype="U4") if res_names is None else res_names,
        _as_array(atoms, "U4"),
        (
            np.full(count, NEUTRAL_TERMINUS_VAR_BASE, dtype=np.int64)
            if variants is None
            else variants
        ),
        np.ones(count, dtype=bool) if mask is None else mask,
        valid,
    )


def _assert_neutral_h(
    co,
    res_ids,
    atoms,
    valid_inds,
    expected,
    *,
    res_names=None,
    variants=None,
    mask=None,
):
    got = map_neutral_terminal_hydrogens(
        co,
        *_neutral_h_args(
            res_ids,
            atoms,
            valid_inds,
            res_names=res_names,
            variants=variants,
            mask=mask,
        ),
    )
    assert_array_equal(got, np.asarray(expected, dtype=np.int64), strict=True)


def test_map_atoms_to_canonical_matches_reference_on_multichain_and_long_names():
    co = default_canonical_ordering()
    aas = ["ALA", "ARG", "CYS", "GLY", "HIS", "PRO", "TRP"]
    rows = []
    for res_idx in range(60):
        aa = aas[res_idx % len(aas)]
        seen_idx = set()
        for atom_name, idx in co.restypes_atom_index_mapping[aa].items():
            if idx not in seen_idx:
                seen_idx.add(idx)
                elem = "H" if atom_name.startswith("H") else atom_name[0]
                rows.append((res_idx, aa, atom_name, elem))
        rows.append((res_idx, aa, "H_EXTRA", "H"))

    res_inds, res_names, atom_names, elements = zip(*rows)
    args = (
        np.array(res_inds, dtype=np.intp),
        np.array(res_names, dtype="U5"),
        np.array(atom_names, dtype="U8"),
        np.array(elements, dtype="U2"),
    )
    _assert_tuple_equal(
        map_atoms_to_canonical(co, *args), _reference_map_atoms(co, *args)
    )

    # Empty input preserves dtypes and shapes.
    e_mask, e_inds, e_res = map_atoms_to_canonical(
        co, *(np.zeros(0, dtype=dtype) for dtype in (np.int32, "U3", "U4", "U2"))
    )
    assert e_mask.shape == e_inds.shape == e_res.shape == (0,)
    assert (e_mask.dtype, e_inds.dtype, e_res.dtype) == (bool, np.int64, np.int32)

    # Noncanonical/ligand mapping with >8-char and non-ASCII names falls back cleanly.
    custom_co = _fake_co(
        {"LIG_LONG_NAME": {"ATOM_LONG_01": 0, "ATOM_LONG_02": 1, "C_α": 2}}
    )
    _assert_maps_to(
        custom_co,
        (
            np.array([0, 0, 0, 0], dtype=np.int64),
            np.array(["LIG_LONG_NAME"] * 4),
            np.array(["ATOM_LONG_01", "ATOM_LONG_02", "C_α", "H_DROP"]),
            np.array(["C", "N", "C", "H"]),
        ),
        [True, True, True, False],
        [0, 1, 2],
        [0, 0, 0],
    )


@pytest.mark.parametrize(
    "res_inds,atom_names,elements,match",
    [
        (
            [0, 0, 0],
            ["CA", "CA", "BAD_HEAVY"],
            ["C", "C", "C"],
            "Multiple input atoms map to canonical atom",
        ),
        (
            [0, 0],
            ["CA", "XYZ"],
            ["C", "C"],
            "Heavy atoms are absent from the selected chemical definitions",
        ),
        (
            [0, 100_000_000, 100_000_000],
            ["CA", "N", "N"],
            ["C", "N", "N"],
            "residue index 100000000",
        ),
    ],
)
def test_map_atoms_to_canonical_errors_and_precedence(
    res_inds, atom_names, elements, match
):
    co = default_canonical_ordering()
    args = (
        np.array(res_inds, dtype=np.int64),
        np.array(["ALA"] * len(res_inds)),
        np.array(atom_names),
        np.array(elements),
    )
    with pytest.raises(ValueError, match=match):
        map_atoms_to_canonical(co, *args)


@pytest.mark.parametrize("sorted_residues", [True, False])
def test_map_neutral_terminal_hydrogens_matches_semantics(sorted_residues):
    co = default_canonical_ordering()
    h_idx, h1_idx = _ala_indices(co, "H", "H1")
    atom_res_inds = np.array([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=np.int64)
    res_names = np.array(["ALA"] * 10, dtype="U5")
    atom_names = np.array(
        ["H_BAD", "N", "H", "N", "H", "H1", "N", "H", "N", "H"], dtype="U6"
    )
    variants = np.array(
        [NEUTRAL_TERMINUS_VAR_BASE] * 6 + [0, 0] + [NEUTRAL_TERMINUS_VAR_BASE] * 2,
        dtype=np.int64,
    )
    elements = np.array(["H", "N", "H", "N", "H", "H", "N", "H", "N", "H"], dtype="U2")

    if not sorted_residues:
        perm = np.array([8, 9, 0, 1, 2, 6, 7, 3, 4, 5])
        atom_res_inds, res_names, atom_names, variants, elements = (
            arr[perm]
            for arr in (atom_res_inds, res_names, atom_names, variants, elements)
        )

    mask, valid_inds, valid_res = map_atoms_to_canonical(
        co, atom_res_inds, res_names, atom_names, elements
    )
    got = map_neutral_terminal_hydrogens(
        co, atom_res_inds, res_names, atom_names, variants, mask, valid_inds.copy()
    )
    h_positions = np.flatnonzero(atom_names[mask] == "H")
    by_res = {int(valid_res[pos]): int(got[pos]) for pos in h_positions}
    assert by_res == {0: h1_idx, 1: h_idx, 2: h_idx, 3: h1_idx}


def test_map_atoms_to_canonical_inner_dict_mutation_not_stale():
    """Mutating inner restype dicts between calls must immediately take effect."""
    co = _fake_co({"ALA": {"N": 0, "CA": 1, "C": 2}})
    args = _ala_arrays([0, 0], ["N", "CA"], ["N", "C"])
    _assert_maps_to(co, args, [True, True], [0, 1], [0, 0])

    co.restypes_atom_index_mapping["ALA"]["CA"] = 0
    with pytest.raises(
        ValueError, match="Multiple input atoms map to canonical atom 0"
    ):
        map_atoms_to_canonical(co, *args)

    del co.restypes_atom_index_mapping["ALA"]["CA"]
    co.restypes_atom_index_mapping["ALA"]["CB"] = 3
    with pytest.raises(ValueError, match="Heavy atoms are absent.*CA"):
        map_atoms_to_canonical(co, *args)

    res_inds, res_names, _, elements = args
    _assert_maps_to(
        co,
        (res_inds, res_names, np.array(["N", "CB"], dtype="U4"), elements),
        [True, True],
        [0, 3],
        [0, 0],
    )


def test_map_neutral_terminal_hydrogens_broadcast_variants():
    """Scalar and length-1 broadcast variants remap all matching neutral H atoms."""
    co = default_canonical_ordering()
    n_idx, h1_idx = _ala_indices(co, "N", "H1")
    args = _ala_arrays([4, 4, 7, 7], ["N", "H", "N", "H"], ["N", "H", "N", "H"])
    atom_res_inds, res_names, atom_names, _ = args
    mask, valid_inds, _ = map_atoms_to_canonical(co, *args)
    expected = [n_idx, h1_idx, n_idx, h1_idx]
    for variants in (
        np.array([NEUTRAL_TERMINUS_VAR_BASE], dtype=np.int64),
        np.int64(NEUTRAL_TERMINUS_VAR_BASE),
    ):
        got = map_neutral_terminal_hydrogens(
            co, atom_res_inds, res_names, atom_names, variants, mask, valid_inds.copy()
        )
        assert_array_equal(got, np.array(expected, dtype=np.int64), strict=True)


def test_map_atoms_to_canonical_uint64_and_large_sparse_residue_indices():
    """uint64 and sparse residue indices > 2**63 work without promotion or overflow."""
    co = default_canonical_ordering()
    ca_idx, n_idx = _ala_indices(co, "CA", "N")
    big = np.uint64(2**63 + 17)

    for res_inds, atoms, elems, exp_inds in (
        (np.array([0, 1], dtype=np.uint64), ["CA", "CA"], ["C", "C"], [ca_idx, ca_idx]),
        (
            np.array([np.uint64(0), big, big], dtype=np.uint64),
            ["CA", "N", "CA"],
            ["C", "N", "C"],
            [ca_idx, n_idx, ca_idx],
        ),
        (
            np.array([-(2**62), 2**62], dtype=np.int64),
            ["CA", "CA"],
            ["C", "C"],
            [ca_idx, ca_idx],
        ),
    ):
        _assert_maps_to(
            co,
            _ala_arrays(res_inds, atoms, elems),
            [True] * len(atoms),
            exp_inds,
            res_inds,
        )

    u64_sparse = np.array([np.uint64(0), big, big], dtype=np.uint64)
    dup_args = _ala_arrays(u64_sparse, ["CA", "N", "N"], ["C", "N", "N"])
    with pytest.raises(ValueError, match=f"residue index {int(big)}"):
        map_atoms_to_canonical(co, *dup_args)


@pytest.mark.parametrize(
    "res_inds,res_names,atom_names,atom_dtype,elements,expected",
    [
        ([0, 1], ["ALA"] * 2, ["CA"], "U4", ["C", "C"], ([True, False], ["CA"], [0])),
        ([0], ["ALA"], ["CA", "N"], "U4", ["C", "N"], ([True], ["CA"], [0])),
        ([0, 1], ["ALA"] * 2, [], "U4", ["C", "C"], ([False, False], [], [])),
        ([0], ["ALA"] * 2, ["CA", "N"], "U4", ["C", "N"], IndexError),
        ([0, 0, 0], ["ALA"] * 3, ["UNMAPPED", "CA", "CA"], "U8", [], IndexError),
    ],
)
def test_map_atoms_to_canonical_mismatched_array_lengths_match_baseline(
    res_inds, res_names, atom_names, atom_dtype, elements, expected
):
    """Mismatched input lengths follow baseline zip() length semantics."""
    co = default_canonical_ordering()
    args = (
        np.array(res_inds, dtype=np.int64),
        np.array(res_names, dtype="U4"),
        np.array(atom_names, dtype=atom_dtype),
        np.array(elements, dtype="U2"),
    )
    if expected is IndexError:
        with pytest.raises(IndexError):
            map_atoms_to_canonical(co, *args)
    else:
        exp_mask, exp_atoms, exp_res = expected
        _assert_maps_to(co, args, exp_mask, _ala_indices(co, *exp_atoms), exp_res)


def test_map_atoms_to_canonical_numpy_string_dtype():
    """NumPy 2 StringDType arrays for atom_names / res_names match Unicode behavior."""
    co = default_canonical_ordering()
    str_dt = np.dtypes.StringDType()
    res_inds, res_names_u, atom_names_u, elements = _ala_arrays(
        [0, 0, 0, 0], ["N", "CA", "C", "O"], ["N", "C", "C", "O"]
    )
    ref = map_atoms_to_canonical(co, res_inds, res_names_u, atom_names_u, elements)
    atom_names_s = np.array(["N", "CA", "C", "O"], dtype=str_dt)
    res_names_s = np.array(["ALA"] * 4, dtype=str_dt)
    for res_arr in (res_names_u, res_names_s):
        _assert_tuple_equal(
            map_atoms_to_canonical(co, res_inds, res_arr, atom_names_s, elements), ref
        )


def test_map_neutral_terminal_hydrogens_string_residue_ids():
    """Unsorted string residue IDs preserve exact types without int() coercion."""
    co = default_canonical_ordering()
    valid_inds = np.array(_ala_indices(co, "H", "H1", "N"), dtype=np.int64)
    _assert_neutral_h(
        co,
        np.array(["2", "2", "1"], dtype="U4"),
        ["H", "H1", "N"],
        valid_inds,
        valid_inds,
        variants=np.array([NEUTRAL_TERMINUS_VAR_BASE], dtype=np.int64),
    )


def test_map_atoms_to_canonical_large_custom_restype_table_bounds_memory():
    """Large restype*atom tables fall back to sparse path without dense LUT spike."""
    n_res = 2048
    mapping_by_res = {f"R{i:04d}": {f"A{i:04d}": 0} for i in range(n_res)}
    res_inds = np.arange(n_res, dtype=np.int64)
    res_names = np.array([f"R{i:04d}" for i in range(n_res)], dtype="U6")
    atom_names = np.array([f"A{i:04d}" for i in range(n_res)], dtype="U6")
    elements = np.full(n_res, "C", dtype="U2")

    co = _fake_co(mapping_by_res)
    assert _build_call_lut(mapping_by_res, res_names.tolist()) is None
    _assert_bounded_map(
        lambda: map_atoms_to_canonical(co, res_inds, res_names, atom_names, elements),
        np.ones(n_res, dtype=bool),
        np.zeros(n_res, dtype=np.int64),
        res_inds,
        5_000_000,
    )


def test_map_atoms_to_canonical_masked_array_matches_baseline():
    """MaskedArray inputs must honor masks via baseline fallback, not raw data."""
    co = default_canonical_ordering()
    res_inds, res_names, masked_atom, heavy_elem = _ala_arrays(
        [0], np.ma.array(["CA"], mask=[True]), ["C"]
    )
    with pytest.raises(ValueError, match="ALA at residue index 0: None"):
        map_atoms_to_canonical(co, res_inds, res_names, masked_atom, heavy_elem)
    _assert_maps_to(
        co,
        (res_inds, res_names, masked_atom, np.array(["H"], dtype="U2")),
        [False],
        [],
        [],
    )


def test_map_atoms_to_canonical_long_and_nul_keys_fallback_safely():
    """Keys >16 chars or with NUL bytes bypass packed Unicode LUT without huge alloc."""
    long_key = "X" * 1024
    co_long = _fake_co({"ALA": {"CA": 0, long_key: 1}})
    assert _build_call_lut(co_long.restypes_atom_index_mapping, ["ALA"]) is None

    n_atoms = 10_000
    res_inds = np.arange(n_atoms, dtype=np.int64)
    _assert_bounded_map(
        lambda: map_atoms_to_canonical(
            co_long, *_repeated_ala(n_atoms, res_inds=res_inds)
        ),
        np.ones(n_atoms, dtype=bool),
        np.zeros(n_atoms, dtype=np.int64),
        res_inds,
        5_000_000,
    )
    _assert_maps_to(
        co_long,
        _ala_arrays([0, 1], np.array(["CA", long_key], dtype="U1024"), ["C", "C"]),
        [True, True],
        [0, 1],
        [0, 1],
    )

    co_nul = _fake_co({"ALA": {"CA\x00": 0}})
    assert _build_call_lut(co_nul.restypes_atom_index_mapping, ["ALA"]) is None
    nul_args = _ala_arrays([0], ["CA"], ["C"])
    with pytest.raises(ValueError, match="ALA at residue index 0: CA"):
        map_atoms_to_canonical(co_nul, *nul_args)


def test_map_atoms_to_canonical_wide_elements_bypass_fast_path(monkeypatch):
    """Wide Unicode elements fall back before any codepoint scan on ordinary mappings."""
    co = default_canonical_ordering()
    count = 128
    wide_elems = np.full(count, "C", dtype="U4096")
    assert not cam._is_native_valid_unicode(
        wide_elems, max_itemsize=cam._MAX_FAST_U_ITEMSIZE
    )

    called = []
    orig_baseline = cam._map_atoms_to_canonical_baseline
    monkeypatch.setattr(
        cam,
        "_map_atoms_to_canonical_baseline",
        lambda *args, **kwargs: (called.append(True), orig_baseline(*args, **kwargs))[
            1
        ],
    )
    wide_args = _repeated_ala(count, elements=wide_elems)
    (ca_idx,) = _ala_indices(co, "CA")
    _assert_maps_to(
        co,
        wide_args,
        np.ones(count, dtype=bool),
        np.full(count, ca_idx, dtype=np.int64),
        wide_args[0],
    )
    assert called


def test_map_neutral_terminal_hydrogens_masked_stringdtype_and_structured():
    """MaskedArray, StringDType(na_object=None), and structured res IDs use baseline."""
    co = default_canonical_ordering()
    h_idx, h1_idx, n_idx = _ala_indices(co, "H", "H1", "N")
    res_names = np.array(["ALA"] * 3, dtype="U4")
    variants = np.full(3, NEUTRAL_TERMINUS_VAR_BASE, dtype=np.int64)
    mask = np.array([True, True, True], dtype=bool)
    na_dt = np.dtypes.StringDType(na_object=None)
    struct_dt = np.dtype([("c", "U1"), ("r", "i4")])
    for res_ids, atoms, inds, expected in (
        (
            [0, 0, 1],
            np.ma.array(["H", "N", "N"], mask=[True, False, False]),
            [h_idx, h1_idx, n_idx],
            [h_idx, h1_idx, n_idx],
        ),
        (
            np.array(["1", None, "2"], dtype=na_dt),
            np.array(["H", None, "H"], dtype=na_dt),
            [h_idx, n_idx, h_idx],
            [h1_idx, n_idx, h1_idx],
        ),
        (
            np.array([("A", 1), ("A", 1), ("B", 1)], dtype=struct_dt),
            ["H", "H1", "H"],
            [h_idx, h1_idx, h_idx],
            [h_idx, h1_idx, h1_idx],
        ),
    ):
        _assert_neutral_h(
            co,
            res_ids,
            atoms,
            inds,
            expected,
            res_names=res_names,
            variants=variants,
            mask=mask,
        )


def test_map_atoms_to_canonical_custom_mapping_bool_and_150k_dict():
    """Non-dict Mappings, bool values, and 150k-key dicts bypass LUT cleanly."""

    class _CaseInsensitiveMap(Mapping):
        def __init__(self, data):
            self._data = {k.upper(): v for k, v in data.items()}

        def __getitem__(self, key):
            return self._data[key.upper()]

        def __iter__(self):
            return iter(self._data)

        def __len__(self):
            return len(self._data)

    for mapping in (
        {"ALA": _CaseInsensitiveMap({"ca": 1})},
        _CaseInsensitiveMap({"ala": {"CA": 1}}),
        {"ALA": {"CA": True}},
    ):
        assert _build_call_lut(mapping, ["ALA"]) is None
        _assert_maps_to(
            _fake_co(mapping), _ala_arrays([0], ["CA"], ["C"]), [True], [1], [0]
        )

    big_co = _fake_co({"ALA": {f"A{i}": i for i in range(150_000)}})
    assert _build_call_lut(big_co.restypes_atom_index_mapping, ["ALA"]) is None
    _assert_bounded_map(
        lambda: map_atoms_to_canonical(big_co, *_ala_arrays([0], ["A42"], ["C"])),
        [True],
        [42],
        [0],
        1_000_000,
    )


def test_map_atoms_and_neutral_h_strict_ndarray_timedelta_and_list_variants():
    """chararray, timedelta64, U1024 neutral-H, and list variants match baseline."""
    co = default_canonical_ordering()
    ca_idx, h_idx, h1_idx, n_idx = _ala_indices(co, "CA", "H", "H1", "N")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        char_res = np.char.array(["ALA ", "ALA"])
        char_at = np.char.array(["CA", "N"])
        char_nh_at = np.char.array(["H ", "N"])

    char_args = _ala_arrays([0, 0], char_at, ["C", "N"], res_names=char_res)
    with pytest.raises(ValueError, match="ALA  at residue index 0: CA"):
        map_atoms_to_canonical(co, *char_args)

    _assert_neutral_h(co, [0, 0], char_nh_at, [h_idx, n_idx], [h1_idx, n_idx])

    td_res = np.array([0, 1], dtype="timedelta64[D]")
    _assert_maps_to(
        co,
        _ala_arrays(td_res, ["CA", "CA"], ["C", "C"]),
        [True, True],
        [ca_idx, ca_idx],
        td_res,
    )

    n_atoms = 10_000
    wide_at = np.full(n_atoms, "N", dtype="U1024")
    wide_at[0] = "H"
    wide_inds = np.full(n_atoms, n_idx, dtype=np.int64)
    wide_inds[0] = h_idx
    got_wide, peak = _measure_peak(
        lambda: map_neutral_terminal_hydrogens(
            co, *_neutral_h_args(np.arange(n_atoms, dtype=np.int64), wide_at, wide_inds)
        )
    )
    assert int(got_wide[0]) == h1_idx and peak < 5_000_000

    list_var_args = _neutral_h_args(
        [0], ["H"], [h_idx], variants=[NEUTRAL_TERMINUS_VAR_BASE]
    )
    with pytest.raises(TypeError):
        map_neutral_terminal_hydrogens(co, *list_var_args)

    overlay_names = np.array([67], dtype="<u4").view(np.dtype((">U1", [("x", "<u4")])))
    co_overlay = _fake_co({"A": {"C": 7}})
    overlay_args = (np.array([0]), np.array(["A"]), overlay_names, np.array(["C"]))
    with pytest.raises(SystemError):
        map_atoms_to_canonical(co_overlay, *overlay_args)

    co_alias = _fake_co({"A": {"H": 3, "H1": 2}, "B": {"H": 4, "H1": 5}})
    with tempfile.TemporaryFile() as tmp:
        tmp.write(np.array([1, 2, 3, 4, 5], dtype=np.int64).tobytes())
        tmp.flush()
        mm1, mm2 = mmap.mmap(tmp.fileno(), 0), mmap.mmap(tmp.fileno(), 0)
        try:
            x = np.frombuffer(mm1, dtype=np.int64)
            y = np.frombuffer(mm2, dtype=np.int64)
            res = map_neutral_terminal_hydrogens(
                co_alias,
                *_neutral_h_args(
                    x[:3],
                    np.array(["H", "H", "H1"], dtype="U2"),
                    y[2:],
                    res_names=np.array(["A", "B", "B"], dtype="U1"),
                    copy_valid=False,
                ),
            )
            assert res.tolist() == [2, 4, 5]
            del res, x, y
        finally:
            mm1.close()
            mm2.close()
