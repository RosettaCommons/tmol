"""Native histidine naming and canonical disulfide and cycle selection."""

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.io.canonical_ordering import histidine_atom_indices
from tmol_core.runtime import to_numpy

# 5T0Y, chain L, residue 209, with hydrogens added by Reduce.
_HIS = {
    "N": (-100.575, 9.344, 3.020),
    "CA": (-100.536, 9.519, 1.572),
    "C": (-101.554, 8.594, 0.912),
    "O": (-102.310, 7.913, 1.602),
    "CB": (-99.131, 9.245, 1.036),
    "CG": (-98.079, 10.138, 1.617),
    "ND1": (-97.637, 11.279, 0.982),
    "CD2": (-97.384, 10.061, 2.776),
    "CE1": (-96.714, 11.864, 1.724),
    "NE2": (-96.541, 11.145, 2.818),
    "H": (-100.653, 8.526, 3.272),
    "HA": (-100.764, 10.438, 1.360),
    "HB2": (-98.898, 8.322, 1.220),
    "HB3": (-99.136, 9.349, 0.072),
    "HD1": (-97.918, 11.565, 0.221),
    "HD2": (-97.463, 9.398, 3.423),
    "HE1": (-96.263, 12.649, 1.512),
    "HE2": (-95.990, 11.326, 3.453),
}


def _histidine(backend, co, coords, present):
    types = backend.array([[co.his_inds.his_co_aa_inds[0]]], np.int32)
    variants = backend.array([[0]], np.int32)
    if backend.framework == "torch":
        from tmol.io.details._canonical_details import _resolve_his_tautomerization

        return _resolve_his_tautomerization(co, types, variants, coords, present)

    from tmol_jax._ffi import encode_i64, read_i64
    from tmol_jax.io._native import histidine_coordinates, histidine_state

    zero = backend.array(encode_i64([0]))
    args = (
        coords,
        types,
        variants,
        zero,
        zero,
        present,
        backend.array(histidine_atom_indices(co.his_inds)),
    )
    # The coordinate adapter consumes the remapping and omits the decision codes.
    _, _, state = histidine_state(*args)
    return read_i64(state), *histidine_coordinates(*args)


@pytest.mark.parametrize(
    "proton,aliases,resolution,variant",
    [
        ("HD1", {}, "HD1", 1),
        ("HE2", {}, "HE2", 0),
        ("HD1", {"HD1": "HN"}, "HD1", 1),
        ("HE2", {"HE2": "HN"}, "HE2", 0),
        ("HD1", {"HD1": "HN", "ND1": "NH", "NE2": "NN"}, "NH_is_ND1", 1),
        ("HE2", {"HE2": "HN", "ND1": "NN", "NE2": "NH"}, "NN_is_ND1", 0),
    ],
    ids=["HD1", "HE2", "HD1_as_HN", "HE2_as_HN", "ND1_as_NH", "NE2_as_NH"],
)
def test_resolve_his(backend, canonical_defaults, proton, aliases, resolution, variant):
    co = canonical_defaults[0]()
    index = co.restypes_ordered_atom_names["HIS"].index
    coords = np.zeros((1, 1, co.max_n_canonical_atoms, 3), np.float32)
    present = np.zeros(coords.shape[:3], bool)
    for name, xyz in _HIS.items():
        if name in ("HD1", "HE2") and name != proton:
            continue
        slot = index(aliases.get(name, name))
        coords[0, 0, slot] = xyz
        present[0, 0, slot] = True
    state, variants, resolved, mask = _histidine(
        backend, co, backend.array(coords), backend.array(present)
    )
    # Native state numbers follow HisTautomerResolution in params_types.hh.
    states = {"HD1": 1, "HE2": 2, "NH_is_ND1": 3, "NN_is_ND1": 4}
    if backend.framework == "torch":
        from tmol.io.details import _canonical_details as his

        assert (
            his.HisTautomerResolution["his_taut_" + resolution].value
            == states[resolution]
        )
        assert variant == (
            his.his_taut_variant_ND1_protonated
            if proton == "HD1"
            else his.his_taut_variant_NE2_protonated
        )
    np.testing.assert_equal(to_numpy(state), np.array([[states[resolution]]], np.int32))
    np.testing.assert_equal(to_numpy(variants), np.array([[variant]], np.int32))
    expected = coords.copy()
    expected_mask = present.copy()
    for name, supplied in aliases.items():
        expected[0, 0, index(name)] = coords[0, 0, index(supplied)]
        expected_mask[0, 0, index(name)] = True
    np.testing.assert_equal(to_numpy(resolved), expected)
    np.testing.assert_equal(to_numpy(mask), expected_mask)


def _disulfides(backend, context, types, coords, declared=None, search=True):
    co = context.canonical_ordering
    if backend.framework == "torch":
        from tmol.io.details._canonical_details import _find_disulfides

        return _find_disulfides(co, types, coords, declared, search)
    from tmol_jax.io._completion import resolve_input_variants

    fields = dict(find_additional_disulfides=search)
    if declared is not None:
        fields["disulfides"] = declared
    _, pairs, variants, *_ = resolve_input_variants(
        co,
        context.packed_block_types,
        fields,
        types,
        coords,
        np.isfinite(coords).all(-1),
        np.empty((0, 5), np.int32),
    )
    return pairs, variants


def test_find_disulfide_pairs(backend, canonical_defaults):
    ordering, packed = canonical_defaults
    co = ordering()
    context = SimpleNamespace(
        canonical_ordering=co, packed_block_types=packed(backend.device)
    )
    coords = np.zeros((1, 4, co.max_n_canonical_atoms, 3), np.float32)
    types = np.full((1, 4), co.cys_inds.cys_co_aa_inds[0], np.int32)
    names = "N CA C O CB SG H HA HB2 HB3".split()
    slots = [co.restypes_ordered_atom_names["CYS"].index(name) for name in names]
    coords[0][:, slots] = [
        [
            [-60.489, -22.492, -9.505],
            [-60.175, -22.416, -8.082],
            [-58.707, -22.056, -7.882],
            [-57.818, -22.854, -8.180],
            [-60.494, -23.741, -7.387],
            [-60.229, -23.740, -5.597],
            [-59.879, -22.870, -9.979],
            [-60.724, -21.722, -7.685],
            [-61.420, -23.970, -7.564],
            [-59.948, -24.439, -7.782],
        ],
        [
            [-64.451, -25.696, -3.612],
            [-63.153, -26.354, -3.688],
            [-62.485, -26.357, -2.317],
            [-62.596, -25.392, -1.561],
            [-62.254, -25.670, -4.721],
            [-61.805, -23.962, -4.330],
            [-64.416, -24.837, -3.620],
            [-63.291, -27.272, -3.971],
            [-61.441, -26.190, -4.817],
            [-62.703, -25.684, -5.581],
        ],
        [
            [-73.572, -35.750, 16.917],
            [-73.371, -36.324, 15.590],
            [-73.263, -37.844, 15.674],
            [-72.168, -38.391, 15.810],
            [-72.119, -35.735, 14.933],
            [-71.884, -36.185, 13.193],
            [-73.206, -36.198, 17.554],
            [-74.140, -36.101, 15.042],
            [-72.159, -34.768, 15.001],
            [-71.341, -36.022, 15.435],
        ],
        [
            [-71.413, -31.922, 10.130],
            [-70.357, -32.833, 10.549],
            [-70.083, -33.823, 9.420],
            [-71.011, -34.345, 8.800],
            [-70.729, -33.562, 11.846],
            [-72.042, -34.800, 11.712],
            [-72.142, -32.309, 9.887],
            [-69.552, -32.324, 10.734],
            [-69.933, -33.996, 12.191],
            [-70.999, -32.900, 12.502],
        ],
    ]
    if backend.framework == "torch":
        types, coords = backend.array(types), backend.array(coords)
    found, variants = _disulfides(backend, context, types, coords)
    np.testing.assert_equal(to_numpy(found), np.array([[0, 0, 1], [0, 2, 3]], np.int32))
    np.testing.assert_equal(to_numpy(variants), np.ones((1, 4), np.int32))


# Two intra-chain disulfides per chain and one between chains.
_PAIRS = [(0, 22, 87), (0, 133, 193), (0, 213, 435), (0, 235, 309), (0, 359, 415)]


@pytest.mark.parametrize(
    "provided,search,expected",
    [
        (None, True, [0, 1, 2, 3, 4]),
        ([0, 1, 3, 4], True, [0, 1, 3, 4, 2]),
        ([0, 1, 3, 4], False, [0, 1, 3, 4]),
        ([0, 2, 1, 3, 4], True, [0, 2, 1, 3, 4]),
    ],
    ids=[
        "in_pdb",
        "w_some_provided",
        "w_some_provided_but_rest_skipped",
        "w_all_provided",
    ],
)
def test_find_disulf(backend, pertuzumab_pdb, provided, search, expected):
    fields, context = backend.canonical_pdb_input(pertuzumab_pdb)
    declared = None
    if provided is not None:
        declared = np.array([_PAIRS[i] for i in provided], np.int64)
        if backend.framework == "torch":
            declared = backend.array(declared)
    found, variants = _disulfides(
        backend, context, fields["res_types"], fields["coords"], declared, search
    )
    if backend.framework == "torch" and provided == expected:
        assert found is declared
    gold = np.array(
        [_PAIRS[i] for i in expected], np.int32 if provided is None else np.int64
    )
    np.testing.assert_equal(to_numpy(found), gold)
    expected_variants = np.zeros_like(to_numpy(fields["res_types"]))
    expected_variants[gold[:, 0], gold[:, 1]] = 1
    expected_variants[gold[:, 0], gold[:, 2]] = 1
    np.testing.assert_equal(to_numpy(variants), expected_variants)


def test_find_disulf_w_no_cys(backend, ubq_pdb):
    fields, context = backend.canonical_pdb_input(ubq_pdb)
    pairs, _ = _disulfides(backend, context, fields["res_types"], fields["coords"])
    assert pairs.shape == (0, 3)
    assert to_numpy(pairs).dtype == (
        np.int64 if backend.framework == "torch" else np.int32
    )


@pytest.fixture
def polymer():
    # A three-residue polymer followed by a ligand and padding in each pose.
    chains = np.array([[0, 0, 0, 0, -1]] * 2, np.int32)
    types = np.array([[0, 0, 0, 1, -1]] * 2, np.int32)
    coords = np.full((2, 5, 2, 3), np.nan, np.float32)
    coords[:, 0, 0] = 0
    coords[:, 2, 1] = [1.33, 0, 0]
    return chains, types, coords


def _closures(backend, polymer, explicit=None, search=True):
    chains, types, coords = polymer
    ports = np.array([[0, 1], [-1, -1]], np.int32)
    if backend.framework == "torch":
        from tmol.io.details._canonical_details import _find_cyclic_closures

        co = SimpleNamespace(
            polymer_conn_inds=SimpleNamespace(
                up_atom_for_co_restype=ports[:, 1], down_atom_for_co_restype=ports[:, 0]
            )
        )
        return _find_cyclic_closures(
            co,
            backend.array(chains),
            backend.array(types),
            backend.array(coords),
            explicit,
            search,
        )

    from tmol_jax.io._completion import _cyclic_closures

    fields = dict(cyclic_bonds=explicit, find_additional_cyclic_closures=search)
    return _cyclic_closures(fields, types, chains, coords, ports)


def _assert_closures(backend, result):
    expected = [[0, 2, 0], [1, 2, 0]]
    if backend.framework == "torch":
        backend.assert_close(result, backend.array(expected, np.int64))
    else:
        np.testing.assert_array_equal(result, np.array(expected, np.int32), strict=True)


def test_closes_each_polymer_before_trailing_ligand(backend, polymer):
    _assert_closures(backend, _closures(backend, polymer))


@pytest.mark.parametrize("change", ["nan", "far", "different_chain", "single"])
def test_does_not_infer_invalid_closures(change, backend, polymer):
    chains, types, coords = polymer
    if change == "nan":
        coords[:, 2, 1] = np.nan
    elif change == "far":
        coords[:, 2, 1] = 10
    elif change == "different_chain":
        chains[:, 2] = 1
    else:
        types[:, 1:3] = 1
    assert _closures(backend, polymer).shape == (0, 3)


def test_explicit_rows_survive_disable_and_are_not_duplicated(backend, polymer):
    explicit = np.array([[0, 2, 0]], np.int64)
    if backend.framework == "torch":
        explicit = backend.array(explicit)
    disabled = _closures(backend, polymer, explicit, False)
    if backend.framework == "torch":
        assert disabled is explicit
    else:
        np.testing.assert_array_equal(disabled, explicit.astype(np.int32), strict=True)
    _assert_closures(backend, _closures(backend, polymer, explicit))


def test_empty_batch(backend, polymer):
    empty = tuple(field[:, :0] for field in polymer)
    assert _closures(backend, empty).shape == (0, 3)
