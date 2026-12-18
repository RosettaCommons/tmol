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
    scoring = base.scoring
    elec = scoring.elec
    if change == "globals":
        params = attr.evolve(elec.global_parameters, elec_sigmoidal_die_S=0.63)
        modified = attr.evolve(elec, global_parameters=params)
    else:
        modified = attr.evolve(
            elec, atom_cp_reps_parameters=(CountPairReps("ALA:nterm", "CB", "CA"),)
        )
    after = attr.evolve(base, scoring=attr.evolve(scoring, elec=modified))
    if change == "ligand_mask":
        genbonded = attr.evolve(scoring.genbonded, rosetta_typed=frozenset())
        return after, attr.evolve(
            after, scoring=attr.evolve(after.scoring, genbonded=genbonded)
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
    databases = _databases(default_database, change)

    if change == "override":
        bt = pose.block_type(0, 0)
        overrides = {atom.name: 0.0 for atom in bt.atoms}
        monkeypatch.setattr(bt, "elec_partial_charges", overrides, raising=False)

    def setup(i):
        render = backend.term_renderer(
            "elec", databases[i], pose, block_pairs=block_pairs
        )
        if change != "override":
            return render

        def with_override():
            overrides["CB"] = 0.75 if i else 0.5
            return render()

        return with_override

    coords = to_numpy(pose.coords).astype(np.float64)
    pairs = []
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
        coords = backend.array(coords)
        n = pose.max_n_blocks
        weights = 1 + 0.1 * backend.xp.arange(
            pose.n_poses * n * n, dtype=backend.xp.float32, device=device
        ).reshape(pose.n_poses, n, n)
        for module, state in switched_modules(setup, changed_first):
            q = 0.75 if change in ("charge", "override") and state else 0.5
            scaled = (change == "representative" and state) or (
                change == "ligand_mask" and not state
            )
            params = databases[state].scoring.elec.global_parameters

            def reference(x):
                return sum(
                    (0.2 if last == 1 and scaled else 1.0)
                    * coulomb(
                        backend.xp,
                        x[pi, a] - x[pi, b],
                        q * float(np.float32(-0.4)),
                        params,
                    )
                    * (weights[pi, 0, last] if block_pairs else 1)
                    for pi, last, a, b in pairs
                )

            def score(x):
                values = module(x)
                return (values * weights).sum() if block_pairs else values.sum()

            assert_elec(backend, score, coords, reference)
        if change == "override":
            del overrides["CB"]
            with pytest.raises(KeyError, match="ALA:nterm,CB"):
                backend.term_renderer("elec", databases[0], pose)()


@pytest.mark.parametrize("changed_first", [False, True])
def test_charge_reuse_rotamer_energies_and_gradients(
    api, backend, default_database, device, changed_first
):
    pose = api.extended_pose_stack_from_sequences(["KK", "KKK"], device=device)
    pose, rotamers = repack_rotamers(api, pose, default_database)
    charges = (0.75, 0.5) if changed_first else (0.5, 0.75)
    # Both terms are set up before the first render, unlike the pose case.
    first, second = [
        backend.term_renderer(
            "elec",
            isolated_charge_database(default_database, q, "LYS", "NZ"),
            pose,
            rotamers=rotamers,
        )
        for q in charges
    ]
    coords = to_numpy(rotamers.coords).astype(np.float64)
    types = pose.packed_block_types.active_block_types
    nz_indices, terminal = [], []
    for ri, ti in enumerate(to_numpy(rotamers.block_type_ind_for_rot)):
        bt = types[ti]
        nz = int(rotamers.coord_offset_for_rot[ri]) + bt.atom_to_idx["NZ"]
        end = 1 if "nterm" in bt.name else -1 if "cterm" in bt.name else 0
        nz_indices.append(nz)
        terminal.append(end)
        coords[nz] = [0.0 if end == 1 else 3.1, 0.01 * (ri % 7), 0.02 * (ri % 3)]
    nz_indices, terminal = np.asarray(nz_indices), np.asarray(terminal)
    assert (terminal == 1).sum() > 2 and (terminal == -1).sum() > 2
    counts = to_numpy(rotamers.n_rots_for_block)
    expected_count = sum(
        counts[pi, 0] * counts[pi, last] for pi, last in enumerate((1, 2))
    )

    with backend.double_precision():
        coords = backend.array(coords)
        for module, q in zip(
            (first(), second(), first()), (*charges, charges[0]), strict=True
        ):
            actual, indices, grad, weights = backend.rotamer_value_and_grad(
                module, coords, weight_end=1.3
            )
            r1, r2 = indices[1:3]
            selected = terminal[r1] * terminal[r2] == -1
            assert selected.sum() == expected_count
            a, b = nz_indices[r1[selected]], nz_indices[r2[selected]]

            def reference(x):
                return coulomb(
                    backend.xp,
                    x[a] - x[b],
                    q * float(np.float32(-0.4)),
                    default_database.scoring.elec.global_parameters,
                )

            values, ref_grad = backend.scorer_value_and_grad(
                reference,
                coords,
                weights=backend.array(weights[0, selected], np.float64),
            )
            expected = np.zeros_like(actual)
            expected[0, selected] = values
            assert_coulomb_result(actual, grad, expected, ref_grad)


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

    array = api.atom_array_from_file(
        data_path("covalent_fixtures", "lys_biotin_1bdo.cif")
    )
    a, b = next(
        (int(a), int(b))
        for a, b, _ in array.bonds.as_array()
        if {str(array.atom_name[a]), str(array.atom_name[b])} == {"NZ", "C11"}
    )
    array = array[struc.get_residue_masks(array, [a, b]).any(axis=0)]
    path = tmp_path / "terminal-conjugate.tmol"
    prepared, _ = api.ligand.prepare_ligands(
        array, seed=20250828, params_output=str(path)
    )
    pose = api.pose_stack_from_atom_array(
        array, device=device, param_db=prepared, optimize_hydrogens=False
    )
    types = [
        pose.packed_block_types.active_block_types[t]
        for t in pose.block_type_ind[0].tolist()
    ]
    assert len(types) == 2
    lys, btn = types
    assert {"nterm", "cterm", "conj_NZ"} <= set(lys.name.split(":"))
    starts = pose.block_coord_offset[0].tolist()
    nz = starts[0] + lys.atom_to_idx["NZ"]
    graph = nx.Graph(pose_bonds(pose))
    far = max(
        btn.atoms,
        key=lambda atom: nx.shortest_path_length(
            graph, nz, starts[1] + btn.atom_to_idx[atom.name]
        ),
    )
    other = starts[1] + btn.atom_to_idx[far.name]
    assert nx.shortest_path_length(graph, nz, other) > 5
    charges = {bt.name: {a.name: 0.0 for a in bt.atoms} for bt in types}
    charges[lys.name]["NZ"] = 0.75
    charges[btn.name][far.name] = -0.5
    preps = load_params_file(path)
    replacement_names = {
        p.residue_type.name for p in preps if p.baseline_sha256 is not None
    }
    preps = [
        (
            replace(
                p, partial_charges=charges.get(p.residue_type.name, p.partial_charges)
            )
            if p.residue_type.name in replacement_names
            else p
        )
        for p in preps
    ]
    preps[0] = replace(
        preps[0],
        variant_partial_charges={
            **(preps[0].variant_partial_charges or {}),
            **{name: q for name, q in charges.items() if name not in replacement_names},
        },
    )
    write_params_file(preps, path)
    restored = load_params_file(path)
    database = _inject_ligand_preparations(default_database, restored)
    databases = [database, _inject_ligand_preparations(database, restored)]
    assert databases[1] is database
    coords = to_numpy(pose.coords).astype(np.float64)
    coords[0, other] = coords[0, nz] + [3.1, 0.7, 0.2]

    def reference(x):
        return coulomb(
            backend.xp,
            x[0, nz] - x[0, other],
            -0.375,
            database.scoring.elec.global_parameters,
        )

    with backend.double_precision():
        coords = backend.array(coords)
        for db in databases:
            module = backend.term_renderer("elec", db, pose)()
            assert_elec(backend, lambda x: module(x).sum(), coords, reference)
