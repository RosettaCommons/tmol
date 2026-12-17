from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from tmol_core.chemical import GEOMETRY_SITE_COUNT, Connection, MetalSite
from tmol_core.chemical.patching import _validate_raw_residue_metal_sites


def test_free_site_count_subtracts_internal_satisfiers():
    # a heme iron: octahedral, four porphyrin nitrogens, two axial sites free
    heme = MetalSite(
        metal_atom="FE",
        geometry="octahedral",
        internal_satisfiers=("NA", "NB", "NC", "ND"),
        site_virts=("V1", "V2"),
    )
    assert heme.n_free_sites == 2

    # a free ion satisfies nothing internally
    zinc = MetalSite(metal_atom="ZN", geometry="tetrahedral")
    assert zinc.n_free_sites == 4


def test_untemplated_geometry_has_no_free_site_count():
    # Ca/Na/K restrain metal-ligand distances only, so occupancy comes from the
    # structure and there is no vertex budget to report
    calcium = MetalSite(metal_atom="CA", geometry="irregular")
    assert calcium.n_free_sites is None
    assert GEOMETRY_SITE_COUNT["irregular"] is None


def test_unknown_geometry_is_rejected():
    import cattr

    from tmol_core.chemical import CoordinationGeometry

    with pytest.raises(ValueError):
        cattr.structure("octahedral-ish", CoordinationGeometry)


def fake_residue(
    metal_sites, atoms=("FE", "NA", "V1"), virtual=("V1",), connections=()
):
    return SimpleNamespace(
        name="TST",
        atoms=tuple(SimpleNamespace(name=name) for name in atoms),
        properties=SimpleNamespace(virtual=tuple(virtual)),
        metal_sites=tuple(metal_sites),
        connections=tuple(connections),
    )


LINKED = dict(geometry="linear", site_virts=("V1",), site_connections=("site1",))


@pytest.mark.parametrize(
    "site, connections, match",
    [
        (dict(geometry="octahedral", internal_satisfiers=("NZ",)), (), "does not have"),
        (dict(geometry="octahedral", site_virts=("NA",)), (), "not virtual"),
        (
            LINKED,
            (Connection(name="site1", atom="FE"),),
            "non-kinematic connection on FE",
        ),
        (
            LINKED,
            (Connection(name="site1", atom="NA", kinematic=False),),
            "non-kinematic connection on FE",
        ),
        (dict(geometry="linear", site_virts=("V1",)), (), "site connection"),
        (
            dict(
                geometry="linear", internal_satisfiers=("NA", "FE"), site_virts=("V1",)
            ),
            (),
            "but names",
        ),
        # many donors on an irregular ion is the normal case, not an error
        (dict(geometry="irregular", internal_satisfiers=("NA", "V1")), (), None),
    ],
)
def test_metal_site_validation(site, connections, match):
    res = fake_residue([MetalSite(metal_atom="FE", **site)], connections=connections)
    with pytest.raises(RuntimeError, match=match) if match else nullcontext():
        _validate_raw_residue_metal_sites(res, {a.name for a in res.atoms})
