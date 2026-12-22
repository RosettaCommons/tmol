"""Generic torsion energies, derivatives and parameter ownership on both frontends."""

from functools import partial

import attr
import numpy as np
import pytest

from tests.core.ligand._components import ncaa_structure
from tests.data import data_path
from tests.scientific.ligand.preparation import conjugate_array
from tests.scientific.pack.groups import group_task
from tmol_core.chemical.restypes import BondType
from tmol_core.pack.task import SetPackerTask
from tmol_core.runtime import to_numpy
from tmol_core.cache import _latest_annotation
from tmol_core.scoring.genbonded import GenBondedPreparation, GenBondedPackedData
from . import pdb_pose, perturb_coords, repack_rotamers, scaled_genbonded, single_term

_CONFORMER_SEED = 20250828

NCAA_FIXTURES = {
    "alpha_aa": "collagen_hyp_1bkv",
    "nonstandard_aa": "beta_peptide_3c3g",
    "dna": "na_dna_5mc_1d17",
    "nonstandard_na": "na_dna_ttd_1ttd",
}


def test_canonical_protein_scores_no_gen_torsions(ubq_pdb, default_database, backend):
    pose = pdb_pose(backend, ubq_pdb)
    score = single_term(backend.api(), default_database, backend.device, "genbonded")
    for render in (
        score.render_whole_pose_scoring_module,
        score.render_block_pair_scoring_module,
    ):
        scorer = render(pose)
        assert float(scorer(pose.coords).sum()) == 0
        values, grad = backend.scorer_value_and_grad(scorer, pose.coords)
        np.testing.assert_array_equal(values, 0)
        np.testing.assert_array_equal(grad, 0)


def _check_axis(backend, score, coords, gradient, atom, axis, eps, rtol, atol):
    shift = np.zeros(coords.shape, dtype=np.float64)
    shift[0, atom, axis] = eps
    delta = backend.array(shift)
    numeric = float((score(coords + delta) - score(coords - delta)).sum()) / (2 * eps)
    assert numeric == pytest.approx(gradient[0, atom, axis], abs=atol, rel=rtol), (
        atom,
        axis,
    )


@pytest.mark.parametrize("backbone_class", sorted(NCAA_FIXTURES))
def test_gradcheck_on_noncanonical_backbones(
    api, backend, device, default_database, backbone_class
):
    structure = ncaa_structure(NCAA_FIXTURES[backbone_class])
    database, _ = api.ligand.prepare_ligands(
        structure, param_db=default_database, seed=_CONFORMER_SEED
    )
    pose = api.pose_stack_from_atom_array(
        structure, device=device, param_db=database, optimize_hydrogens=False
    )
    score = single_term(
        api, database, device, "genbonded"
    ).render_whole_pose_scoring_module(pose)
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        values, grad = backend.scorer_value_and_grad(score, coords)
        assert np.isfinite(grad).all() and values.sum() != 0
        for atom in range(0, coords.shape[1], max(1, coords.shape[1] // 8)):
            for axis in np.flatnonzero(grad[0, atom]):
                _check_axis(backend, score, coords, grad, atom, axis, 1e-4, 1e-3, 1e-3)


def test_gen_torsions_gradient_is_consistent_through_an_sp_centre(api, backend, device):
    """The terminal alkyne in 7E9I J0C has a linear centre with a singular torsion."""
    structure = api.atom_array_from_file(
        data_path("sweep_regressions", "terminal_alkyne_7e9i.cif.zst")
    )
    pose, context = api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=_CONFORMER_SEED,
        return_context=True,
        optimize_hydrogens=False,
    )
    score = single_term(
        api, context.parameter_database, device, "genbonded"
    ).render_whole_pose_scoring_module(pose)
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        _, grad = backend.scorer_value_and_grad(score, coords)
        assert np.isfinite(grad).all()
        direction = -grad / np.linalg.norm(grad)
        eps = 1e-3
        shift = backend.array(eps * direction)
        numeric = float((score(coords + shift) - score(coords - shift)).sum()) / (
            2 * eps
        )
        assert numeric == pytest.approx(float((grad * direction).sum()), rel=1e-3)


def _attached_amide(api, default_database, device, generic_center, references):
    array = conjugate_array("biotin")
    database, _ = api.ligand.prepare_ligands(
        array, param_db=default_database, seed=_CONFORMER_SEED
    )
    changed = []
    for rt in database.chemical.residues:
        if rt.base_name != "LYS" or not any(c.atom == "NZ" for c in rt.connections):
            changed.append(rt)
            continue
        atoms = tuple(
            attr.evolve(
                a,
                atom_type=(
                    ("Nad" if generic_center else "Nbb")
                    if a.name == "NZ"
                    else a.atom_type
                ),
                genbonded_type=(
                    {"NZ": "Nad", "CE": "CS2", "HZ1": "HN"}.get(a.name)
                    if references
                    else None
                ),
            )
            for a in rt.atoms
        )
        changed.append(attr.evolve(rt, atoms=atoms))
    gen = database.scoring.genbonded
    database = attr.evolve(
        database,
        chemical=attr.evolve(database.chemical, residues=tuple(changed)),
        scoring=attr.evolve(
            database.scoring,
            genbonded=attr.evolve(
                gen,
                torsions=(),
                impropers=tuple(
                    p for p in gen.impropers if p.atoms == ("Nad", "CDp", "CS2", "HN")
                ),
            ),
        ),
    )
    pose = api.pose_stack_from_atom_array(
        array, device=device, param_db=database, optimize_hydrogens=False
    )
    return pose, database


def _attachment(pose):
    blocks = [pose.block_type(0, i) for i in range(pose.max_n_blocks)]
    first, port = next(
        (i, j)
        for i, block in enumerate(blocks)
        if block.base_name == "LYS"
        for j, connection in enumerate(block.connections)
        if connection.atom == "NZ"
    )
    second = int(pose.inter_residue_connections[0, first, port, 0])
    local, remote = blocks[first].atom_to_idx, blocks[second].atom_to_idx
    # C11, CE, HZ1 are the neighbors in the scoring contract.
    assert remote["C11"] < local["CE"] < local["HZ1"]
    return first, second, (local["NZ"], remote["C11"], local["CE"], local["HZ1"])


def _improper(xp, x, local, remote, atoms):
    n, carbon, ce, h = atoms
    a, b, c, d = x[local + n], x[remote + carbon], x[local + ce], x[local + h]
    return 80 * _plane_angle(xp, a, b, c, d) ** 2


def _plane_angle(xp, a, b, c, d):
    first = xp.linalg.cross(b - a, c - b)
    second = xp.linalg.cross(c - b, d - c)
    denom = ((first * first).sum(-1) * (second * second).sum(-1)) ** 0.5
    return xp.acos((first * second).sum(-1) / denom)


def _assert_close(actual, expected, *, rtol=2e-6):
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=2e-5, equal_nan=False, strict=True
    )


@pytest.mark.parametrize("generic_center", [False, True])
@pytest.mark.parametrize("references", [False, True])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_attached_amide_reference_energy_and_gradient(
    api, backend, default_database, device, generic_center, references, block_pairs
):
    pose, database = _attached_amide(
        api, default_database, device, generic_center, references
    )
    module = backend.term_renderer(
        "genbonded", database, pose, block_pairs=block_pairs
    )()
    first, second, atoms = _attachment(pose)
    offsets = to_numpy(pose.block_coord_offset[0])
    local, remote = int(offsets[first]), int(offsets[second])
    hydrogen = local + atoms[3]
    coords = to_numpy(pose.coords).astype(np.float64)
    coords[0, hydrogen] += [0.4, -0.3, 0.2]
    with backend.double_precision():
        coords = backend.array(coords)
        n = pose.max_n_blocks
        # Asymmetric weights exercise the block-pair backward path.
        weights = (
            0.4 + np.arange(n * n, dtype=np.float32).reshape(n, n)
            if block_pairs
            else 1.0
        )
        w = backend.array(weights, np.float64)

        def score(x):
            return (module(x) * w).sum()

        total, gradient = backend.scorer_value_and_grad(score, coords)
        if not (generic_center and references):
            assert total == 0.0 and np.count_nonzero(gradient) == 0
            return
        assert total > 0.1 and np.isfinite(gradient).all()

        def reference(x):
            value = _improper(backend.xp, x[0], local, remote, atoms)
            return (
                value * w[min(first, second), max(first, second)]
                if block_pairs
                else value
            )

        expected, ref_grad = backend.scorer_value_and_grad(reference, coords)
        np.testing.assert_allclose(
            total, expected, rtol=1e-7, atol=1e-7, strict=True, equal_nan=False
        )
        _assert_close(gradient, ref_grad)
        for axis in range(3):
            _check_axis(
                backend, score, coords, gradient, hydrogen, axis, 1e-5, 2e-6, 2e-5
            )


@pytest.mark.parametrize("generic_center", [False, True])
def test_rotamer_attachment_improper_reference(
    api, backend, default_database, device, generic_center
):
    pose, database = _attached_amide(
        api, default_database, device, generic_center, True
    )
    task, _ = group_task(pose, database)
    task.set_chi_sample_budget(1024, 512)
    pose, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), database.chemical
    )
    module = backend.term_renderer("genbonded", database, pose, rotamers=rotamers)()
    first, second, atoms = _attachment(pose)
    blocks = to_numpy(rotamers.block_ind_for_rot)
    offsets = to_numpy(rotamers.coord_offset_for_rot)

    def cross(indices):
        return (blocks[indices[1]] == first) & (blocks[indices[2]] == second)

    def pair_weights(indices, shape):
        mask = cross(indices)
        count = int(mask.sum())
        assert count > 1
        weights = np.zeros(shape, dtype=np.float32)
        weights[0, mask] = 0.3 + np.arange(count, dtype=np.float32) / count
        return weights

    with backend.double_precision():
        coords = perturb_coords(backend, rotamers.coords, 0.13)
        values, indices, grad, weights = backend.rotamer_value_and_grad(
            module, coords, pair_weights=pair_weights
        )
        mask = cross(indices)
        local, remote = (
            backend.array(offsets[row[mask]], np.int64) for row in indices[1:3]
        )

        def reference(x):
            return int(generic_center) * _improper(backend.xp, x, local, remote, atoms)

        expected, ref_grad = backend.scorer_value_and_grad(
            reference, coords, weights=backend.array(weights[0, mask], np.float64)
        )
        _assert_close(values[0, mask], expected)
        _assert_close(grad, ref_grad)


def _check_scaled(first, second, factor):
    assert np.abs(first[0]).sum() > 1
    for actual, expected in zip(second, first, strict=True):
        np.testing.assert_allclose(
            actual,
            expected * factor,
            rtol=1e-6,
            atol=1e-6,
            strict=True,
            equal_nan=False,
        )


def test_rotamer_database_scaling_and_module_snapshot(
    api, backend, default_database, device
):
    pose = api.extended_pose_stack_from_sequences(["KK"], device=device)
    pose, rotamers = repack_rotamers(api, pose, default_database, budget=None)
    assert int(to_numpy(rotamers.n_rots_for_block).min()) > 1
    modules = [
        backend.term_renderer(
            "genbonded", scaled_genbonded(default_database, f), pose, rotamers=rotamers
        )()
        for f in (1.0, 2.0)
    ]

    def weights(indices, shape):
        return 0.1 + (np.arange(np.prod(shape), dtype=np.float32) % 7).reshape(shape)

    with backend.double_precision():
        coords = backend.array(to_numpy(rotamers.coords), np.float64)
        (first, i, grad, _), (second, j, scaled_grad, _) = [
            backend.rotamer_value_and_grad(m, coords, pair_weights=weights)
            for m in modules
        ]
    np.testing.assert_array_equal(i, j)
    _check_scaled((first, grad), (second, scaled_grad), 2.0)


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_database_scaling_on_reused_pose(
    api, backend, default_database, device, block_pairs, reverse
):
    pose = api.extended_pose_stack_from_sequences(["KK", "KKK"], device=device)
    factors = (2.0, 1.0) if reverse else (1.0, 2.0)
    renders = [
        backend.term_renderer(
            "genbonded",
            scaled_genbonded(default_database, f),
            pose,
            block_pairs=block_pairs,
        )
        for f in factors
    ]
    modules = [render() for render in renders]
    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.17)
        shape = modules[0](coords).shape
        weights = backend.array(
            0.2 + np.arange(np.prod(shape), dtype=np.float32).reshape(shape), np.float64
        )
        outputs = [
            backend.scorer_value_and_grad(module, coords, weights=weights)
            for module in modules
        ]
        _check_scaled(*outputs, factors[1] / factors[0])
        # Each term must retain its snapshot after rendering the other database.
        for render, module, (expected, _) in zip(
            renders, modules, outputs, strict=True
        ):
            for scorer in (render(), module):
                np.testing.assert_allclose(
                    to_numpy(scorer(coords)),
                    expected,
                    rtol=1e-7,
                    atol=1e-7,
                    strict=True,
                    equal_nan=False,
                )


@pytest.mark.parametrize("reference", ["missing_type", "HN", "C*", ""])
def test_invalid_reference_is_rejected(
    default_database, api, backend, device, reference
):
    from tests.core.database import lysine

    chemical = default_database.chemical
    bt = lysine(chemical, {"CE": reference})
    types = api.chemical.ResidueTypeSet.from_restype_list(chemical, [bt])
    pbt = api.PackedBlockTypes.from_restype_list(chemical, types, [bt], device=device)
    if backend.framework == "torch":
        from tmol.score import GenBondedEnergyTerm

        term = GenBondedEnergyTerm(default_database, device=device)
        prepare = partial(term.setup_packed_block_types, pbt)
    else:
        from tmol_jax.score.terms import GenBondedEnergyTerm

        term = GenBondedEnergyTerm(default_database)
        pose = api.extended_pose_stack_from_sequences("K", device=device)
        prepare = partial(term.setup_for_pose_stack, pose, pbt, include_empty=True)
    for _ in range(2):
        with pytest.raises(ValueError, match="LYS atom CE: invalid genbonded_type"):
            prepare()
        assert _latest_annotation(pbt, "_genbonded_annotation") is None


def _without_local_paths(backend, database, pose, module, coords, ports, monkeypatch):
    """Disable only the 3+1 paths, retaining 2+2, partner paths and impropers."""

    def disable(bins):
        for index, port in ports:
            bins[index, port, 1:] = 0

    if backend.framework == "torch":
        # The rendered module must follow edits to live packed annotations.
        tables = _latest_annotation(pose.packed_block_types, "_genbonded_annotation")
        bins = tables[GenBondedPackedData._fields.index("connection_bond_bins")]
        original = bins.clone()
        try:
            disable(bins)
            return backend.scorer_value_and_grad(module, coords)
        finally:
            bins.copy_(original)

    # JAX snapshots the palette. Build a fresh one with the same exclusions.
    prepare = GenBondedPreparation.prepare_packed

    def without_paths(self, *args, **kwargs):
        packed = prepare(self, *args, **kwargs)
        disable(packed.connection_bond_bins)
        return packed

    monkeypatch.setattr(GenBondedPreparation, "prepare_packed", without_paths)
    baseline = backend.term_renderer(
        "genbonded", attr.evolve(database), pose, block_pairs=True
    )()
    return backend.scorer_value_and_grad(baseline, coords)


@pytest.mark.parametrize(
    "fixture,residue,starts,axis,order",
    [
        ("nglycan_tree_1ax2", "ASN", ("CB", "OD1"), ("CG", "ND2"), BondType.AROMATIC),
        (
            "oglycan_sia_1g1s",
            "THR",
            ("CA", "CG2", "HB"),
            ("CB", "OG1"),
            BondType.SINGLE,
        ),
        ("lys_biotin_1bdo", "LYS", ("CD", "HE2", "HE3"), ("CE", "NZ"), BondType.SINGLE),
        (
            "peptide_inhibitor_7zv5",
            "CYS",
            ("CA", "HB2", "HB3"),
            ("CB", "SG"),
            BondType.SINGLE,
        ),
    ],
)
def test_conjugate_torsions(
    api, backend, device, monkeypatch, fixture, residue, starts, axis, order
):
    """Check added 3+1 paths against independent database lookups and autodiff."""
    pose, ctx = api.pose_stack_from_file(
        data_path("covalent_fixtures", fixture + ".cif"),
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        ligand_seed=2701,
        return_context=True,
    )
    database = ctx.parameter_database
    module = backend.term_renderer("genbonded", database, pose, block_pairs=True)()
    indices = to_numpy(pose.block_type_ind)[0]
    types = [pose.packed_block_types.active_block_types[i] for i in indices]
    offsets = to_numpy(pose.block_coord_offset)[0]
    connections = to_numpy(pose.inter_residue_connections)[0]
    ports, paths = set(), []
    for i, bt in enumerate(types):
        if bt.base_name != residue:
            continue
        for ci, conn in enumerate(bt.connections):
            if conn.atom != axis[1]:
                continue
            j, cj = connections[i, ci]
            assert j >= 0
            ports.add((int(indices[i]), ci))
            partner = types[j]
            remote = partner.atom_to_idx[partner.connections[cj].atom]
            for start in starts:
                local = [bt.atom_to_idx[name] for name in (start, *axis)]
                atoms = [bt.atoms[k] for k in local] + [partner.atoms[remote]]
                refs = [
                    a.atom_type if a.genbonded_type is None else a.genbonded_type
                    for a in atoms
                ]
                row = database.scoring.genbonded.find_torsion_params(
                    *refs, int(order), False
                )
                if residue == "ASN":
                    assert row.k2 < 0 and row.k1 == row.k3 == row.k4 == 0
                quad = [int(offsets[i]) + k for k in local] + [int(offsets[j]) + remote]
                paths.append((quad, row))
    assert paths

    def reference(x):
        xp = backend.xp
        energy = 0
        for quad, row in paths:
            theta = _plane_angle(xp, *(x[0, k] for k in quad))
            energy = energy + row.offset
            for n, k in enumerate((row.k1, row.k2, row.k3, row.k4), 1):
                energy = energy + abs(k) + k * xp.cos(n * theta)
        return energy

    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.1)
        expected, expected_grad = backend.scorer_value_and_grad(reference, coords)
        assert abs(expected) > 1e-5
        actual, grad = backend.scorer_value_and_grad(module, coords)
        baseline, base_grad = _without_local_paths(
            backend, database, pose, module, coords, ports, monkeypatch
        )
        _assert_close(actual.sum() - baseline.sum(), expected, rtol=2e-5)
        _assert_close(grad - base_grad, expected_grad, rtol=2e-5)

        if residue == "ASN":
            # The explicit Cartesian connection contributes lengths and angles only.
            cart = backend.term_renderer(
                "cartbonded", database, pose, block_pairs=True
            )()
            pairs = to_numpy(cart(coords))[2, 0]
            assert np.count_nonzero(pairs - np.diag(pairs.diagonal())) == 0
