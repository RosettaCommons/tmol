"""Nominal ion charges obey Coulomb energies and bonded-pair exclusions."""

import attr
import numpy as np
import pytest

from tests.data import data_path
from .elec import assert_elec, coulomb


def ion_pose(backend, residue_names):
    lines = [
        f"HETATM{i:5d} {name:>4s} {name:>3s} {chr(65 + i)}   1    "
        f"{3.1 * (i - 1):8.3f}{0.:8.3f}{0.:8.3f}  1.00  0.00          {name:>2s}"
        for i, name in enumerate(residue_names, 1)
    ]
    return backend.api().pose_stack_from_file(
        "\n".join(lines + ["END"]) + "\n",
        device=backend.device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def assert_ion_energy(backend, pose, database, pair=None):
    def reference(coords):
        if pair is None:
            return coords.sum() * 0
        a, b, q = pair
        return coulomb(
            backend.xp,
            coords[0, a] - coords[0, b],
            q,
            database.scoring.elec.global_parameters,
        )

    with backend.double_precision():
        module = backend.term_renderer("elec", database, pose)()
        coords = backend.array(backend.numpy(pose.coords), np.float64)
        assert_elec(backend, lambda x: module(x).sum(), coords, reference)


@pytest.mark.parametrize("ion", ["CA", "MG"])
def test_lone_ion_has_no_electrostatic_self_energy(default_database, backend, ion):
    # Magnesium includes virtual coordination sites. Calcium is a single atom.
    assert_ion_energy(backend, ion_pose(backend, [ion]), default_database)


@pytest.mark.parametrize("ion, charge", [("NA", 1.0), ("CA", 2.0), ("MG", 2.0)])
def test_free_ions_coulomb_energy_and_gradient(default_database, backend, ion, charge):
    pose = ion_pose(backend, [ion, "CA"])
    second = int(pose.block_coord_offset[0, 1])
    assert_ion_energy(backend, pose, default_database, (0, second, charge * 2.0))


def test_coordinated_donor_exclusion_changes_when_link_is_removed(
    default_database, backend, api, device
):
    structure = api.atom_array_from_file(
        data_path("metal_fixtures", "ca_irregular_2fvy.cif.zst")
    )
    structure = structure[
        ((structure.res_name == "ASP") & (structure.res_id == 134))
        | ((structure.res_name == "CA") & (structure.res_id == 311))
    ]
    bound = api.pose_stack_from_atom_array(
        structure, device=device, optimize_hydrogens=False
    )
    assert bound.max_n_blocks == 2
    unbound = api.redetect_metal_coordination(
        bound, drop_existing=True, only_donor_blocks=[]
    )
    # Isolate the calcium/donor pair without changing either charge. All other
    # atoms remain present; their electrostatic contributions are set to zero.
    selected = {("CA_irregular", "CA"), ("ASP", "OD1")}
    rows = default_database.scoring.elec.atom_charge_parameters
    donor_charge = next(
        row.charge for row in rows if (row.res, row.atom) == ("ASP", "OD1")
    )
    elec = attr.evolve(
        default_database.scoring.elec,
        atom_charge_parameters=tuple(
            row if (row.res, row.atom) in selected else attr.evolve(row, charge=0.0)
            for row in rows
        ),
        atom_cp_reps_parameters=(),
    )
    database = attr.evolve(
        default_database, scoring=attr.evolve(default_database.scoring, elec=elec)
    )
    # Coordination is represented as a direct connection, so fa_elec excludes
    # its donor pair; the separate metal term supplies that interaction.
    assert_ion_energy(backend, bound, database)
    donor = unbound.block_type(0, 0).atom_to_idx["OD1"]
    metal = int(unbound.block_coord_offset[0, 1])
    assert_ion_energy(
        backend,
        unbound,
        database,
        (donor, metal, 2.0 * float(np.float32(donor_charge))),
    )
