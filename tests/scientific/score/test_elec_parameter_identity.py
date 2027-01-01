"""Reusing charge tables must preserve old modules and respect new parameters."""

import attr
import numpy as np
import pytest

from tmol_core.database.elec import CountPairReps
from tmol_core.runtime import to_numpy
from . import repack_rotamers, switched_modules
from .elec import assert_coulomb_result, assert_elec, coulomb, isolated_charge_database


def _databases(database, change):
    base = isolated_charge_database(database, 0.5)
    if change == "override":
        return base, base
    if change == "charge":
        return base, isolated_charge_database(database, 0.75)
    sc = base.scoring
    if change == "globals":
        gp = attr.evolve(sc.elec.global_parameters, elec_sigmoidal_die_S=0.63)
        mod = attr.evolve(sc.elec, global_parameters=gp)
    else:
        mod = attr.evolve(
            sc.elec, atom_cp_reps_parameters=(CountPairReps("ALA:nterm", "CB", "CA"),)
        )
    after = attr.evolve(base, scoring=attr.evolve(sc, elec=mod))
    if change == "ligand_mask":
        gb = attr.evolve(sc.genbonded, rosetta_typed=frozenset())
        return after, attr.evolve(
            after, scoring=attr.evolve(after.scoring, genbonded=gb)
        )
    return base, after


@pytest.mark.parametrize("changed_first", [False, True])
@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize(
    "change", ["charge", "override", "representative", "ligand_mask", "globals"]
)
def test_charge_database_reuse_energy_and_gradient(
    api,
    backend,
    default_database,
    device,
    changed_first,
    block_pairs,
    change,
    monkeypatch,
):
    pose = api.extended_pose_stack_from_sequences(["AA", "AAA"], device=device)
    dbs = _databases(default_database, change)
    if change == "override":
        bt = pose.block_type(0, 0)
        overrides = {atom.name: 0.0 for atom in bt.atoms}
        monkeypatch.setattr(bt, "elec_partial_charges", overrides, raising=False)

    def setup(i):
        render = backend.term_renderer("elec", dbs[i], pose, block_pairs=block_pairs)
        if change != "override":
            return render

        def with_override():
            overrides["CB"] = 0.75 if i else 0.5
            return render()

        return with_override

    coords, pairs = to_numpy(pose.coords).astype(np.float64), []
    for pi, row in enumerate(to_numpy(pose.block_type_ind)):
        last = np.flatnonzero(row >= 0)[-1]
        a, b = [
            int(pose.block_coord_offset[pi, i])
            + pose.block_type(pi, i).atom_to_idx["CB"]
            for i in (0, last)
        ]
        coords[pi, b] = coords[pi, a] + [3.1, 0.7, 0.2]
        assert 1.85 < np.linalg.norm(coords[pi, a] - coords[pi, b]) < 4.5
        pairs.append((pi, last, a, b))
    with backend.double_precision():
        coords, n, q2 = (
            backend.array(coords),
            pose.max_n_blocks,
            float(np.float32(-0.4)),
        )
        w = 1 + 0.1 * backend.xp.arange(
            pose.n_poses * n * n, dtype=backend.xp.float32, device=device
        ).reshape(pose.n_poses, n, n)
        for mod, st in switched_modules(setup, changed_first):
            q = 0.75 if change in ("charge", "override") and st else 0.5
            scaled = (change == "representative" and st) or (
                change == "ligand_mask" and not st
            )
            params = dbs[st].scoring.elec.global_parameters

            def reference(x):
                return sum(
                    (0.2 if last == 1 and scaled else 1.0)
                    * coulomb(backend.xp, x[pi, a] - x[pi, b], q * q2, params)
                    * (w[pi, 0, last] if block_pairs else 1)
                    for pi, last, a, b in pairs
                )

            def score(x):
                return (mod(x) * w).sum() if block_pairs else mod(x).sum()

            assert_elec(backend, score, coords, reference)
        if change == "override":
            del overrides["CB"]
            with pytest.raises(KeyError, match="ALA:nterm,CB"):
                backend.term_renderer("elec", dbs[0], pose)()


@pytest.mark.parametrize("changed_first", [False, True])
def test_charge_reuse_rotamer_energies_and_gradients(
    api, backend, default_database, device, changed_first
):
    pose = api.extended_pose_stack_from_sequences(["KK", "KKK"], device=device)
    pose, rots = repack_rotamers(api, pose, default_database)
    qs = (0.75, 0.5) if changed_first else (0.5, 0.75)
    # Both terms are set up before the first render, unlike the pose case.
    first, second = [
        backend.term_renderer(
            "elec",
            isolated_charge_database(default_database, q, "LYS", "NZ"),
            pose,
            rotamers=rots,
        )
        for q in qs
    ]
    coords = to_numpy(rots.coords).astype(np.float64)
    types = pose.packed_block_types.active_block_types
    nz_idx, term = [], []
    for ri, ti in enumerate(to_numpy(rots.block_type_ind_for_rot)):
        bt = types[ti]
        nz = int(rots.coord_offset_for_rot[ri]) + bt.atom_to_idx["NZ"]
        end = 1 if "nterm" in bt.name else -1 if "cterm" in bt.name else 0
        nz_idx.append(nz)
        term.append(end)
        coords[nz] = [0.0 if end == 1 else 3.1, 0.01 * (ri % 7), 0.02 * (ri % 3)]
    nz_idx, term = np.asarray(nz_idx), np.asarray(term)
    assert (term == 1).sum() > 2 and (term == -1).sum() > 2
    cnts = to_numpy(rots.n_rots_for_block)
    exp_cnt = sum(cnts[pi, 0] * cnts[pi, last] for pi, last in enumerate((1, 2)))
    params, q2 = default_database.scoring.elec.global_parameters, float(
        np.float32(-0.4)
    )

    with backend.double_precision():
        coords = backend.array(coords)
        for mod, q in zip((first(), second(), first()), (*qs, qs[0]), strict=True):
            act, idx, grad, w = backend.rotamer_value_and_grad(
                mod, coords, weight_end=1.3
            )
            r1, r2 = idx[1:3]
            sel = term[r1] * term[r2] == -1
            assert sel.sum() == exp_cnt
            a, b = nz_idx[r1[sel]], nz_idx[r2[sel]]
            vals, ref_g = backend.scorer_value_and_grad(
                lambda x: coulomb(backend.xp, x[a] - x[b], q * q2, params),
                coords,
                weights=backend.array(w[0, sel], np.float64),
            )
            exp = np.zeros_like(act)
            exp[0, sel] = vals
            assert_coulomb_result(act, grad, exp, ref_g)


def test_terminal_conjugate_charge_bundle_energy_gradient(
    tmp_path, api, backend, device, default_database
):
    from dataclasses import replace
    import biotite.structure as struc
    import networkx as nx
    from tmol_core.ligand import load_params_file, write_params_file
    from tmol_core.ligand._registry import _inject_ligand_preparations
    from tests.data import data_path
    from tests.scientific.pack.groups import pose_bonds

    arr = api.atom_array_from_file(
        data_path("covalent_fixtures", "lys_biotin_1bdo.cif")
    )
    a, b = next(
        (int(u), int(v))
        for u, v, _ in arr.bonds.as_array()
        if {str(arr.atom_name[u]), str(arr.atom_name[v])} == {"NZ", "C11"}
    )
    arr = arr[struc.get_residue_masks(arr, [a, b]).any(axis=0)]
    path = tmp_path / "terminal-conjugate.tmol"
    prepared, _ = api.ligand.prepare_ligands(
        arr, seed=20250828, params_output=str(path)
    )
    pose = api.pose_stack_from_atom_array(
        arr, device=device, param_db=prepared, optimize_hydrogens=False
    )
    pbt = pose.packed_block_types.active_block_types
    types = [pbt[t] for t in pose.block_type_ind[0].tolist()]
    assert len(types) == 2
    lys, btn = types
    assert {"nterm", "cterm", "conj_NZ"} <= set(lys.name.split(":"))
    starts = pose.block_coord_offset[0].tolist()
    nz, g = starts[0] + lys.atom_to_idx["NZ"], nx.Graph(pose_bonds(pose))
    far = max(
        btn.atoms,
        key=lambda x: nx.shortest_path_length(
            g, nz, starts[1] + btn.atom_to_idx[x.name]
        ),
    )
    other = starts[1] + btn.atom_to_idx[far.name]
    assert nx.shortest_path_length(g, nz, other) > 5
    qs = {bt.name: {atom.name: 0.0 for atom in bt.atoms} for bt in types}
    qs[lys.name]["NZ"], qs[btn.name][far.name] = 0.75, -0.5
    preps = load_params_file(path)
    repl = {p.residue_type.name for p in preps if p.baseline_sha256 is not None}
    preps = [
        (
            replace(p, partial_charges=qs.get(p.residue_type.name, p.partial_charges))
            if p.residue_type.name in repl
            else p
        )
        for p in preps
    ]
    preps[0] = replace(
        preps[0],
        variant_partial_charges={
            **(preps[0].variant_partial_charges or {}),
            **{k: v for k, v in qs.items() if k not in repl},
        },
    )
    write_params_file(preps, path)
    restored = load_params_file(path)
    db = _inject_ligand_preparations(default_database, restored)
    dbs = [db, _inject_ligand_preparations(db, restored)]
    assert dbs[1] is db
    coords = to_numpy(pose.coords).astype(np.float64)
    coords[0, other] = coords[0, nz] + [3.1, 0.7, 0.2]
    params = db.scoring.elec.global_parameters

    with backend.double_precision():
        coords = backend.array(coords)
        for cur_db in dbs:
            mod = backend.term_renderer("elec", cur_db, pose)()
            assert_elec(
                backend,
                lambda x: mod(x).sum(),
                coords,
                lambda x: coulomb(backend.xp, x[0, nz] - x[0, other], -0.375, params),
            )
