import types

import numpy
import pytest
import torch

from tests.core.io.metal import IONS, VERTICES, place
from tmol.io.details._canonical_details import _place_site_virtuals
from tmol_core.chemical import _metal_table
from tmol_core.io.metal_detection import _assign_one


def test_site_virtuals_point_at_the_donors_that_took_their_vertices(
    default_restype_set,
):
    (zinc,) = [
        rt for rt in default_restype_set.residue_types if rt.name == "ZN_tetrahedral"
    ]
    site = zinc.metal_sites[0]
    pbt = types.SimpleNamespace(active_block_types=[zinc])

    # a zinc away from the origin with three donors on tetrahedral directions,
    # rotated so the fan cannot be right by accident
    metal = numpy.array([3.0, -1.0, 2.0])
    angle = numpy.radians(37.0)
    turn = numpy.array(
        [
            [numpy.cos(angle), -numpy.sin(angle), 0.0],
            [numpy.sin(angle), numpy.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    tetrahedron = numpy.asarray(VERTICES["tetrahedral"])
    directions = tetrahedron[:3] @ turn.T
    donors = metal + place(directions, 2.03)
    got = _assign_one(
        metal,
        IONS["Zn", 2],
        donors,
        ["N"] * 3,
        _metal_table(),
        geometry="tetrahedral",
    )

    n_atoms = len(zinc.atoms)
    block_coords = torch.zeros((1, 1, n_atoms, 3), dtype=torch.float32)
    block_coords[0, 0, zinc.atom_to_idx[site.metal_atom]] = torch.tensor(metal)
    missing = torch.ones((1, 1, n_atoms), dtype=torch.bool)
    missing[0, 0, zinc.atom_to_idx[site.metal_atom]] = False

    block_types = torch.zeros((1, 1), dtype=torch.int64)
    coords, missing = _place_site_virtuals(
        pbt, block_types, block_coords, missing, [((0, 0), got)]
    )
    assert not missing.any(), "every virtual is placed"

    virts = coords[0, 0, [zinc.atom_to_idx[v] for v in site.site_virts]].numpy()
    fan = virts - metal

    def cosine(a, b):
        return a @ b / numpy.linalg.norm(a) / numpy.linalg.norm(b)

    for donor, vertex in zip(directions, got.vertex_for_donor):
        assert cosine(fan[vertex], donor) == pytest.approx(1.0, abs=1e-5)
    # the open site takes the fourth tetrahedral direction
    (open_vertex,) = set(range(4)) - set(got.vertex_for_donor)
    expected = tetrahedron[3] @ turn.T
    assert cosine(fan[open_vertex], expected) == pytest.approx(1.0, abs=1e-5)
