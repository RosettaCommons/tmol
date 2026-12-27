"""Check rotamer export against Biotite's scalar atom constructor."""

from types import SimpleNamespace

import biotite.structure as struc
import numpy as np
import pytest

from tmol_core.chemical.restypes import _get_element_from_atom_name
from tmol_core.pack.rotamer_set import atom_array_from_rotamers


def _type(name, *atoms):
    return SimpleNamespace(name3=name, atoms=[SimpleNamespace(name=a) for a in atoms])


TYPES = (
    _type("CUSTOM_RES", "CA", "Cl12", "H_LONG", "1HB"),
    _type("X", "O"),
    _type("EMPTY"),
)


def _scalar(coords, types, blocks, offsets):
    atoms, models = [], []
    for i, block in enumerate(blocks):
        start = int(offsets[i])
        bt = TYPES[int(types[i])]
        res_id = int(block) + 1
        for j, atom in enumerate(bt.atoms):
            atoms.append(
                struc.Atom(
                    coords[start + j],
                    chain_id="A",
                    res_id=res_id,
                    res_name=bt.name3,
                    atom_name=atom.name,
                    element=_get_element_from_atom_name(atom.name),
                )
            )
            models.append(i)
    result = struc.array(atoms)
    result.set_annotation("model", np.array(models, dtype=np.int32))
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_atom_export_preserves_models_and_all_annotations(dtype):
    coords = np.arange(90, dtype=dtype).reshape(15, 6)[:, ::2]
    args = (coords, [1, 0, 2, 1, 0, 99], [4, 2, 0, 4, 7], [8, 3, 99, -1, 1])
    args = (coords, *(np.array(col, dtype=np.int32) for col in args[1:]))
    got, expected = atom_array_from_rotamers(TYPES, *args), _scalar(*args)
    np.testing.assert_array_equal(got.coord, expected.coord, strict=True)
    assert not np.shares_memory(got.coord, coords)
    assert got.get_annotation_categories() == expected.get_annotation_categories()
    for field in expected.get_annotation_categories():
        np.testing.assert_array_equal(
            got.get_annotation(field), expected.get_annotation(field), strict=True
        )


@pytest.mark.parametrize(
    "shape,types,blocks,offsets",
    [
        ((0, 3), [], [], []),
        ((0, 3), [2], [0], [0]),
        ((1, 3), [1], [0, 1], [0, 0]),
        ((1, 3), [1], [0], []),
        ((1, 3), [3], [0], [0]),
        ((1, 3), [1], [0], [1]),
        ((2, 2), [1], [0], [0]),
        ((1, 3), [1], [2**63 - 1], [0]),
        (None, [1], [0], [0]),
    ],
)
def test_atom_export_rejects_invalid_inputs_as_scalar(shape, types, blocks, offsets):
    args = (
        None if shape is None else np.zeros(shape),
        *(np.asarray(a, dtype=np.int64) for a in (types, blocks, offsets)),
    )
    with pytest.raises((ValueError, IndexError, OverflowError, TypeError)) as ref:
        _scalar(*args)
    with pytest.raises(type(ref.value)) as exc:
        atom_array_from_rotamers(TYPES, *args)
    assert str(exc.value) == str(ref.value)
