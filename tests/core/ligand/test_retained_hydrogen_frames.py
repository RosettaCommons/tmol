"""Removing a leaving atom preserves every retained atom's ideal geometry."""

import attr
import numpy as np
import pytest

from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.ideal_coords import full_ideal_coords
from tmol_core.chemical.icoor_tree import _signed_dihedral_angle, _vertex_angle
from tmol_core.chemical.patching import _update_icoor
from tmol_core.ligand._conjugation_patches import _retained_atom_frames


@pytest.mark.parametrize("references", [("OG1", "CA"), ("CA", "OG1")])
def test_reframing_preserves_every_retained_ideal_coordinate(references):
    chemical = default_patched_chemical_database()
    base = next(rt for rt in chemical.residues if rt.name == "THR")
    original = full_ideal_coords(base)
    parent, grandparent, greatgrandparent = (original[n] for n in ("CB", *references))
    target = original["HB"]
    # The same physical hydrogen represented using the departing hydroxyl.
    base = attr.evolve(
        base,
        icoors=tuple(
            (
                attr.evolve(
                    ic,
                    parent="CB",
                    grand_parent=references[0],
                    great_grand_parent=references[1],
                    d=float(np.linalg.norm(target - parent)),
                    theta=float(np.pi - _vertex_angle(target, parent, grandparent)),
                    phi=-_signed_dihedral_angle(
                        target, parent, grandparent, greatgrandparent
                    ),
                )
                if ic.name == "HB"
                else ic
            )
            for ic in base.icoors
        ),
    )
    gone = {"OG1", "HG1"}
    changes = _retained_atom_frames(base, gone, chemical)
    affected = {
        ic.name
        for ic in base.icoors
        if ic.name not in gone
        and {ic.parent, ic.grand_parent, ic.great_grand_parent} & gone
    }
    assert {ic.name for ic in changes} == {f"<{n}>" for n in affected}
    assert "HB" in affected
    for change in changes:
        original_ic = next(ic for ic in base.icoors if f"<{ic.name}>" == change.name)
        assert change.parent == f"<{original_ic.parent}>"
        assert not {change.grand_parent, change.great_grand_parent} & {
            f"<{n}>" for n in gone
        }
    updated = _update_icoor(
        base.icoors,
        changes,
        tuple(f"<{n}>" for n in gone),
        {f"<{ic.name}>": ic.name for ic in base.icoors},
    )
    rebuilt = full_ideal_coords(attr.evolve(base, icoors=updated))
    for name in original.keys() - gone:
        # The native ideal-coordinate builder stores each intermediate in
        # float32; reframing adds a round trip through that representation.
        np.testing.assert_allclose(rebuilt[name], original[name], rtol=0, atol=1e-6)
