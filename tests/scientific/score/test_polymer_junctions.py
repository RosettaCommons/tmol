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
_CAP_ATOMS = {
    "MYR": ("C1", "+N", "C2", "O1", "+CA", "+H"),
    "4SO": ("CAH", "+N", "CAI", "OAB", "+CA", "+H"),
    "ACE": ("C", "+N", "CH3", "O", "+CA", "+H"),
    "NME": ("C", "+N", "CA", "O", "+C", "+H"),
    "NH2": ("C", "+N", "CA", "O", "+H1", "+H2"),
    "DIY": ("C", "+N1", "CA", "O", "+C2", "+C6"),
}


def _distorted(pose):
    return (
        np.random.default_rng(19).standard_normal(pose.coords.shape).astype(np.float32)
    )


def _cb(backend, db, pose):
    return backend.term_renderer("cartbonded", db, pose, block_pairs=True)()


def _seq_pose(seq, db, dev):
    return create_pose_stack_from_sequences(seq, param_db=db, device=dev, termini=False)


def _record(atoms, x0=1.32868, k=369.445, ap=(2.12407, 96.53), lp=(2.07956, 76.432)):
    c, n, pre, ox, aft, lst = atoms
    ang = (
        (pre, c, n, 2.02807, 160.0),
        (ox, c, n, 2.14676, 170.864),
        (c, n, aft, *ap),
        (c, n, lst, *lp),
    )
    return ConnectionCartRes(
        "",
        "up",
        "",
        "down",
        (LengthGroup(c, n, x0=x0, K=k),),
        tuple(AngleGroup(*a) for a in ang),
    )


def _prep_residue(db, arr, conn_atoms, **kw):
    return _prepare_polymer_residue(
        arr,
        _rebuild_canonical_ordering(db),
        db,
        connection_atoms=conn_atoms,
        seed=20260909,
        **kw,
    )


def _reload(db, prep, path):
    write_params_file(prep, path)
    loaded = load_params_file(path)
    assert loaded[0].residue_type.atoms == prep.residue_type.atoms
    return _inject_ligand_preparations(db, loaded)


def _gamma(db, nitrogen):
    arr = internal_residue("FGA")
    arr.atom_name[arr.atom_name == "N"] = nitrogen
    return _prep_residue(db, arr, {nitrogen, "CD"})


def _hydrogens_by_parent(bt, elements):
    """Match hydrogens by parent name and rank under that parent."""
    names = {a.name for a in bt.atoms if elements[a.atom_type] == "H"}
    parents = {}
    for a, b, *_ in bt.bonds:
        for h, heavy in ((a, b), (b, a)):
            if h in names:
                parents.setdefault(heavy, []).append(h)
    return {(p, i): h for p, hs in parents.items() for i, h in enumerate(sorted(hs))}


def _renamed_reference(backend, pose, db, elements):
    orig = _inject_ligand_preparations(db, [_gamma(db, "N")])
    ref = _seq_pose("X[FGA]X[FGA]", orig, pose.device)
    idx = []
    for blk in range(2):
        bt, tgt = ref.block_type(0, blk), pose.block_type(0, blk)
        ren, nm = _hydrogens_by_parent(tgt, elements), {"N": "NX"}
        for (p, r), h in _hydrogens_by_parent(bt, elements).items():
            nm[h] = ren[(nm.get(p, p), r)]
        off = int(pose.block_coord_offset[0, blk])
        idx.extend(off + tgt.atom_to_idx[nm.get(a.name, a.name)] for a in bt.atoms)
    mod = _cb(backend, orig, ref)
    return lambda x: mod(x[:, idx])[:, 0, 0, 1]


@pytest.mark.parametrize("junction", ["fixture", "renamed", "supplied"])
@pytest.mark.usefixtures("conformer_execution")
def test_gamma_junction_length_angle_energy_and_gradient(
    api, backend, device, default_database, tmp_path, junction
):
    n_atom = "N" if junction == "fixture" else "NX"
    if junction == "fixture":
        pose, ctx = api.pose_stack_from_file(
            data_path("ncaa_fixtures", "gamma_peptide_1gac.cif"),
            device=device,
            prepare_ligands=True,
            ligand_seed=20260909,
            optimize_hydrogens=False,
            return_context=True,
        )
        db, coords = ctx.parameter_database, pose.coords
    else:
        db = _reload(
            default_database,
            _gamma(default_database, n_atom),
            tmp_path / "junction.tmol",
        )
        if junction == "supplied":
            rows = db.scoring.cartbonded.residue_params["FGA"]
            lps = (*rows.length_parameters, LengthGroup("CD", "+NX", x0=1.41, K=401.0))
            rows = attr.evolve(rows, length_parameters=lps)
            db = _inject_residue_params(
                db, residue_types=[], cartbonded_params={"FGA": rows}
            )
        pose = _seq_pose("X[FGA]X[FGA]", db, device)
        coords = _distorted(pose)

    left = next(
        i for i in range(pose.max_n_blocks) if pose.block_type(0, i).base_name == "FGA"
    )
    up = pose.block_type(0, left).up_connection_ind
    right = int(pose.inter_residue_connections[0, left, up, 0])
    bt = pose.block_type(0, right)
    assert right > left and bt.base_name != "PRO"
    elems = {a.name: a.element for a in db.chemical.atom_types}
    h = _hydrogens_by_parent(bt, elems)[n_atom, 0]
    x0, k = (1.41, 401.0) if junction == "supplied" else (1.32868, 369.445)
    rec = _record(("CD", "+" + n_atom, "CG", "OE1", "+CA", "+" + h), x0=x0, k=k)
    mod = _cb(backend, db, pose)

    def terms(x):
        return mod(x)[:, 0, left, right]

    with backend.double_precision():
        coords = perturb_coords(backend, coords, 0.07)
        if junction == "renamed":
            # Include proper and improper torsions and their multiplicities.
            _check(
                backend,
                coords,
                terms,
                _renamed_reference(backend, pose, default_database, elems),
            )
        expected = _check(
            backend,
            coords,
            lambda x: terms(x)[:2],
            lambda x: connection_reference(backend, pose, x, rec, (left, right)),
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
    db, src = default_database, terminal_residue(cap, connection)
    prof = _cap_polymer_profile(src, connection, db.chemical)
    prep = _prep_residue(db, src, {connection}, profile=prof)
    assert set(src.atom_name[src.element != "H"]) <= {
        a.name for a in prep.residue_type.atoms
    }
    db = _reload(db, prep, tmp_path / "cap.tmol")
    pose = _seq_pose(sequence, db, device)
    rec = _record(
        _CAP_ATOMS[cap],
        ap=(2.07956, 76.432) if cap == "NH2" else (2.12407, 96.53),
        lp=(1.9548, 125.184) if cap == "DIY" else (2.07956, 76.432),
    )
    mod = _cb(backend, db, pose)
    with backend.double_precision():
        coords = backend.array(_distorted(pose), np.float64)
        assert float(mod(coords)[3, 0, 0, 1]) > 1e-6  # Cross-junction planarity.
        expected = _check(
            backend,
            coords,
            lambda x: mod(x)[:2, 0, 0, 1],
            lambda x: connection_reference(backend, pose, x, rec),
        )
    assert (expected > 0.01).all()


@pytest.mark.parametrize("resnums", [[(0, 4)], [(17, 20)]])
def test_peptide_bond_improper_energy_and_gradient(
    ubq_pdb, default_database, backend, resnums
):
    pose = pdb_pose(backend, ubq_pdb, *resnums)
    mod, xp, n = _cb(backend, default_database, pose), backend.xp, pose.max_n_blocks
    w = 0.3 + np.arange(n * n, dtype=np.float32).reshape(n, n)
    np.fill_diagonal(w, 0)
    w, offsets = backend.array(w), to_numpy(pose.block_coord_offset[0])

    def improper(k2, a, b, c, d):
        # Independent plane-normal formula for the wildcard 2 k2 sin(phi)^2 potential.
        f, s = xp.linalg.cross(b - a, c - b), xp.linalg.cross(c - b, d - c)
        cos = f.dot(s) / (xp.linalg.norm(f) * xp.linalg.norm(s))
        return 2 * k2 * (1 - cos**2)

    def ref(x):
        def xyz(i, name):
            return x[0, offsets[i] + pose.block_type(0, i).atom_to_idx[name]]

        total = 0.0
        for i in range(n - 1):
            j = i + 1
            c, nit = xyz(i, "C"), xyz(j, "N")
            pro = pose.block_type(0, j).base_name == "PRO"
            k, a1, a4 = (11.534, "CD", "CA") if pro else (10.458, "CA", "H")
            e1 = improper(9.667, xyz(i, "CA"), nit, c, xyz(i, "O"))
            e2 = improper(k, xyz(j, a1), c, nit, xyz(j, a4))
            total = total + w[i, j] * (e1 + e2)
        return total

    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.17)
        # Omega scores the peptide bond, so no proper Cartesian torsion spans it.
        assert not to_numpy(mod(coords)[2, 0] * w).any()
        expected = _check(backend, coords, lambda x: (mod(x)[3, 0] * w).sum(), ref)
    assert expected > 0.01
