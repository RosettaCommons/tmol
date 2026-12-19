"""Independent energy and force checks at polymer junctions."""

from functools import partial

import attr
import numpy as np
import pytest

from tests.core.ligand._components import internal_residue, terminal_residue
from tests.data import data_path
from tmol_core.database.cartbonded import AngleGroup, ConnectionCartRes, LengthGroup
from tmol_core.database.context import _inject_residue_params
from tmol_core.io.extended import create_pose_stack_from_sequences
from tmol_core.ligand import load_params_file, write_params_file
from tmol_core.ligand._polymer_profile import _cap_polymer_profile
from tmol_core.ligand._preparation import _prepare_polymer_residue
from tmol_core.ligand._registry import (
    _inject_ligand_preparations,
    _rebuild_canonical_ordering,
)
from tmol_core.runtime import to_numpy
from . import pdb_pose, perturb_coords
from .cartbonded import check_gradients, connection_reference

_check = partial(check_gradients, energy_tol=2e-6, grad_tol=2e-5)


def _distorted_coords(pose):
    return (
        np.random.default_rng(19).standard_normal(pose.coords.shape).astype(np.float32)
    )


def _reload(database, prep, path):
    write_params_file(prep, path)
    loaded = load_params_file(path)
    assert loaded[0].residue_type.atoms == prep.residue_type.atoms
    return _inject_ligand_preparations(database, loaded)


def _gamma(database, nitrogen):
    array = internal_residue("FGA")
    array.atom_name[array.atom_name == "N"] = nitrogen
    return _prepare_polymer_residue(
        array,
        _rebuild_canonical_ordering(database),
        database,
        connection_atoms={nitrogen, "CD"},
        seed=20260909,
    )


def _hydrogens_by_parent(bt, elements):
    """Match hydrogens by parent name and rank under that parent."""
    names = {a.name for a in bt.atoms if elements[a.atom_type] == "H"}
    parents = {}
    for a, b, *_ in bt.bonds:
        for h, heavy in ((a, b), (b, a)):
            if h in names:
                parents.setdefault(heavy, []).append(h)
    return {
        (heavy, rank): h
        for heavy, hs in parents.items()
        for rank, h in enumerate(sorted(hs))
    }


def _renamed_reference(backend, pose, database, elements):
    prep = _gamma(database, "N")
    original = _inject_ligand_preparations(database, [prep])
    reference = create_pose_stack_from_sequences(
        "X[FGA]X[FGA]", param_db=original, device=pose.device, termini=False
    )
    indices = []
    for block in range(2):
        bt = reference.block_type(0, block)
        target = pose.block_type(0, block)
        renamed_h = _hydrogens_by_parent(target, elements)
        names = {"N": "NX"}
        names.update(
            {
                h: renamed_h[(names.get(heavy, heavy), rank)]
                for (heavy, rank), h in _hydrogens_by_parent(bt, elements).items()
            }
        )
        offset = int(pose.block_coord_offset[0, block])
        for atom in bt.atoms:
            indices.append(offset + target.atom_to_idx[names.get(atom.name, atom.name)])
    module = backend.term_renderer(
        "cartbonded", original, reference, block_pairs=True
    )()
    return lambda x: module(x[:, indices])[:, 0, 0, 1]


@pytest.mark.parametrize("junction", ["fixture", "renamed", "supplied"])
@pytest.mark.usefixtures("conformer_execution")
def test_gamma_junction_length_angle_energy_and_gradient(
    api, backend, device, default_database, tmp_path, junction
):
    nitrogen = "N" if junction == "fixture" else "NX"
    if junction == "fixture":
        pose, context = api.pose_stack_from_file(
            data_path("ncaa_fixtures", "gamma_peptide_1gac.cif"),
            device=device,
            prepare_ligands=True,
            ligand_seed=20260909,
            optimize_hydrogens=False,
            return_context=True,
        )
        database = context.parameter_database
        coords = pose.coords
    else:
        database = _reload(
            default_database,
            _gamma(default_database, nitrogen),
            tmp_path / "junction.tmol",
        )
        if junction == "supplied":
            rows = database.scoring.cartbonded.residue_params["FGA"]
            rows = attr.evolve(
                rows,
                length_parameters=(
                    *rows.length_parameters,
                    LengthGroup("CD", "+NX", x0=1.41, K=401.0),
                ),
            )
            database = _inject_residue_params(
                database, residue_types=[], cartbonded_params={"FGA": rows}
            )
        pose = create_pose_stack_from_sequences(
            "X[FGA]X[FGA]",
            param_db=database,
            device=device,
            termini=False,
        )
        coords = _distorted_coords(pose)

    left = next(
        i for i in range(pose.max_n_blocks) if pose.block_type(0, i).base_name == "FGA"
    )
    up = pose.block_type(0, left).up_connection_ind
    right = int(pose.inter_residue_connections[0, left, up, 0])
    assert right > left
    bt = pose.block_type(0, right)
    assert bt.base_name != "PRO"
    elements = {a.name: a.element for a in database.chemical.atom_types}
    hydrogen = _hydrogens_by_parent(bt, elements)[nitrogen, 0]

    x0, stiffness = (1.41, 401.0) if junction == "supplied" else (1.32868, 369.445)
    n = "+" + nitrogen
    record = ConnectionCartRes(
        block_type1="",
        connection1="up",
        block_type2="",
        connection2="down",
        length_parameters=(LengthGroup("CD", n, x0=x0, K=stiffness),),
        angle_parameters=(
            AngleGroup("CG", "CD", n, x0=2.02807, K=160.0),
            AngleGroup("OE1", "CD", n, x0=2.14676, K=170.864),
            AngleGroup("CD", n, "+CA", x0=2.12407, K=96.53),
            AngleGroup("CD", n, "+" + hydrogen, x0=2.07956, K=76.432),
        ),
    )
    module = backend.term_renderer("cartbonded", database, pose, block_pairs=True)()

    def terms(x):
        return module(x)[:, 0, left, right]

    with backend.double_precision():
        coords = perturb_coords(backend, coords, 0.07)
        if junction == "renamed":
            # Include proper and improper torsions and their multiplicities.
            original = _renamed_reference(backend, pose, default_database, elements)
            _check(backend, coords, terms, original)
        expected = _check(
            backend,
            coords,
            lambda x: terms(x)[:2],
            lambda x: connection_reference(backend, pose, x, record, (left, right)),
            weights=[0.7, 1.9],
        )
    assert expected.sum() > 0.01


@pytest.mark.parametrize(
    "cap,connection,sequence",
    [
        ("MYR", "C1", "X[MYR]G"),
        ("DIY", "N1", "EX[DIY]"),
        ("4SO", "CAH", "X[4SO]G"),
        ("NH2", "N", "GX[NH2]"),
        ("ACE", "C", "X[ACE]G"),
        ("NME", "N", "GX[NME]"),
    ],
)
@pytest.mark.usefixtures("conformer_execution")
def test_cap_junction_forces(
    backend, device, default_database, tmp_path, cap, connection, sequence
):
    """Common caps and caps in 3EPC/1A1E/6Q9T retain peptide restoring forces."""
    database = default_database
    source = terminal_residue(cap, connection)
    prep = _prepare_polymer_residue(
        source,
        _rebuild_canonical_ordering(database),
        database,
        connection_atoms={connection},
        profile=_cap_polymer_profile(source, connection, database.chemical),
        seed=20260909,
    )
    assert set(source.atom_name[source.element != "H"]) <= {
        atom.name for atom in prep.residue_type.atoms
    }
    database = _reload(database, prep, tmp_path / "cap.tmol")
    pose = create_pose_stack_from_sequences(
        sequence, param_db=database, device=device, termini=False
    )
    if cap == "NH2":
        c, n, before, oxygen, after, last = "C", "+N", "CA", "O", "+H1", "+H2"
        after_x0, after_k = 2.07956, 76.432
        last_x0, last_k = after_x0, after_k
    elif cap in ("MYR", "4SO", "ACE"):
        c, before, oxygen = {
            "MYR": ("C1", "C2", "O1"),
            "4SO": ("CAH", "CAI", "OAB"),
            "ACE": ("C", "CH3", "O"),
        }[cap]
        n, after, last = "+N", "+CA", "+H"
        last_x0, last_k = 2.07956, 76.432
    elif cap == "NME":
        c, n, before, oxygen, after, last = "C", "+N", "CA", "O", "+C", "+H"
        last_x0, last_k = 2.07956, 76.432
    else:
        c, n, before, oxygen, after, last = "C", "+N1", "CA", "O", "+C2", "+C6"
        last_x0, last_k = 1.9548, 125.184
    if cap != "NH2":
        after_x0, after_k = 2.12407, 96.53
    record = ConnectionCartRes(
        block_type1="",
        connection1="up",
        block_type2="",
        connection2="down",
        length_parameters=(LengthGroup(c, n, x0=1.32868, K=369.445),),
        angle_parameters=tuple(
            AngleGroup(a, b, d, x0=x0, K=k)
            for a, b, d, x0, k in (
                (before, c, n, 2.02807, 160.0),
                (oxygen, c, n, 2.14676, 170.864),
                (c, n, after, after_x0, after_k),
                (c, n, last, last_x0, last_k),
            )
        ),
    )
    module = backend.term_renderer("cartbonded", database, pose, block_pairs=True)()
    with backend.double_precision():
        coords = backend.array(_distorted_coords(pose), np.float64)
        assert float(module(coords)[3, 0, 0, 1]) > 1e-6  # Cross-junction planarity.
        expected = _check(
            backend,
            coords,
            lambda x: module(x)[:2, 0, 0, 1],
            lambda x: connection_reference(backend, pose, x, record),
        )
    assert (expected > 0.01).all()


@pytest.mark.parametrize("resnums", [[(0, 4)], [(17, 20)]])
def test_peptide_bond_improper_energy_and_gradient(
    ubq_pdb, default_database, backend, resnums
):
    pose = pdb_pose(backend, ubq_pdb, *resnums)
    module = backend.term_renderer(
        "cartbonded", default_database, pose, block_pairs=True
    )()
    xp = backend.xp
    n = pose.max_n_blocks
    weights = 0.3 + np.arange(n * n, dtype=np.float32).reshape(n, n)
    np.fill_diagonal(weights, 0)
    weights = backend.array(weights)
    offsets = to_numpy(pose.block_coord_offset[0])

    def improper(k2, a, b, c, d):
        # The wildcard potential is 2 k2 sin(phi)^2. Compute plane normals
        # independently of the library's dihedral routines.
        first = xp.linalg.cross(b - a, c - b)
        second = xp.linalg.cross(c - b, d - c)
        cosine = first.dot(second) / (xp.linalg.norm(first) * xp.linalg.norm(second))
        return 2 * k2 * (1 - cosine**2)

    def reference(x):
        def xyz(i, name):
            return x[0, offsets[i] + pose.block_type(0, i).atom_to_idx[name]]

        total = 0.0
        for left in range(n - 1):
            right = left + 1
            c, nitrogen = xyz(left, "C"), xyz(right, "N")
            energy = improper(9.667, xyz(left, "CA"), nitrogen, c, xyz(left, "O"))
            if pose.block_type(0, right).base_name == "PRO":
                energy = energy + improper(
                    11.534, xyz(right, "CD"), c, nitrogen, xyz(right, "CA")
                )
            else:
                energy = energy + improper(
                    10.458, xyz(right, "CA"), c, nitrogen, xyz(right, "H")
                )
            total = total + weights[left, right] * energy
        return total

    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.17)
        # Omega scores the peptide bond, so no proper Cartesian torsion spans it.
        assert not to_numpy(module(coords)[2, 0] * weights).any()
        expected = _check(
            backend, coords, lambda x: (module(x)[3, 0] * weights).sum(), reference
        )
    assert expected > 0.01
