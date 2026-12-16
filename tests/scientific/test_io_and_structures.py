"""Parametrized IO, Atom37/AtomWorks, ligand fragmentation, and weird-molecule tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from tmol_core.backend import get_backend

from .execution import assert_fd
from .molecules import fragment_fixture

DATA = Path(__file__).resolve().parents[2] / "tmol/tests/data"

WEIRD_MOLECULES = (
    "pdb/1ubq.pdb",
    "pdb/1bna.pdb",
    "pdb/cyclic_peptide_1jbl.pdb",
    "disulfide/6dmz_3_47_ld.cif",
    "metal_fixtures/zn_tetrahedral_3ks3.cif.zst",
    "metal_fixtures/ca_irregular_2fvy.cif.zst",
    "metal_fixtures/sf4_ferredoxin_1fdn.cif.zst",
    "metal_fixtures/heme_myoglobin_5yce.cif.zst",
    "metal_fixtures/mg_rna_aptamer_7eoh.cif.zst",
    "covalent_fixtures/lactam_cyclic_7ag5.cif.zst",
    "covalent_fixtures/nglycan_tree_1ax2.cif",
    "covalent_fixtures/lys_biotin_1bdo.cif",
    "atomworks_regressions/acetylated_peptide_1j8z.cif",
    "atomworks_regressions/af3_cyclic_peptide_7ubd.cif",
    "atomworks_regressions/macrocycle_1xvk.cif",
    "atomworks_regressions/isopeptide_2rm9.cif.zst",
    "atomworks_regressions/missing_proline_ring_7no8.cif",
    "atomworks_regressions/missing_ribose_oxygen_6dp5.cif",
    "atomworks_regressions/modified_components_6q9t.cif",
    "atomworks_regressions/plp_enzyme_7mkv.cif",
    "atomworks_regressions/triphosphate_rna_4gxy.cif",
    "atomworks_regressions/terminal_nucleotide_145d.cif",
    "atomworks_regressions/repeated_glycans_6mub.cif.zst",
    "atomworks_regressions/chromophore_3nez.cif.zst",
    "atomworks_regressions/sulfur_attachments_3t14.cif.zst",
)


@pytest.mark.parametrize(
    "relpath", WEIRD_MOLECULES, ids=lambda p: Path(p).stem.split(".")[0]
)
def test_weird_molecule_load_score_and_gradient(backend, relpath):
    """Load diverse crystallographic/edge-case structures and verify finite beta2016 value+grad."""
    path = DATA / relpath
    if not path.exists():
        pytest.skip(f"fixture absent: {relpath}")
    mod = backend.api()
    pose, ctx = mod.pose_stack_from_file(
        str(path), device=backend.device, prepare_ligands=True, return_context=True
    )
    sfxn = mod.beta2016_score_function(ctx.parameter_database, device=backend.device)
    val, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(val).all() and np.isfinite(grad).all()


@pytest.mark.parametrize("fmt", ["pdb", "cif"])
def test_written_pose_reads_back(backend, fmt, tmp_path):
    api = backend.api()
    ubq_pdb = (DATA / "pdb/1ubq.pdb").read_text()
    # Chains C and D of the HER2–pertuzumab complex.
    complex_pdb = (DATA / "pdb/1s78.pdb").read_text()
    pertuzumab_pdb = "".join(
        line
        for line in complex_pdb.splitlines(keepends=True)
        if line[21:22] in ("C", "D")
    )
    for pdb in (ubq_pdb, pertuzumab_pdb):
        ps = api.pose_stack_from_file(pdb, optimize_hydrogens=False)
        path = api.file_from_pose_stack(ps, tmp_path / f"out.{fmt}")
        text = api.file_from_pose_stack(ps, file_format=fmt)
        # the text route writes the same structure (the header carries a timestamp)
        from_text = api.atom_array_from_file(text, fmt)
        from_path = api.atom_array_from_file(path)
        np.testing.assert_array_equal(from_text.atom_name, from_path.atom_name)
        np.testing.assert_array_equal(from_text.coord, from_path.coord)
        ps2 = api.pose_stack_from_file(path, optimize_hydrogens=False)

        np.testing.assert_array_equal(
            backend.numpy(ps.inter_residue_connections),
            backend.numpy(ps2.inter_residue_connections),
        )
        # PDB keeps three decimals
        np.testing.assert_allclose(
            backend.numpy(ps.coords), backend.numpy(ps2.coords), atol=1e-3, rtol=0
        )
        np.testing.assert_equal(ps.pdb_info.chain_labels, ps2.pdb_info.chain_labels)
        np.testing.assert_equal(ps.pdb_info.residue_labels, ps2.pdb_info.residue_labels)


def test_ligand_hydrogens_mode_is_validated():
    api = get_backend()
    with pytest.raises(ValueError, match="ligand_hydrogens must be one of"):
        api.pose_stack_from_atom_array(
            api.atom_array_from_file(DATA / "protein_ligand_test/ace.lig.mol2"),
            prepare_ligands=True,
            ligand_hydrogens="trust",
        )


def test_input_ligand_hydrogens_are_kept_only_on_their_parents():
    api = get_backend()
    source = api.atom_array_from_file(DATA / "protein_ligand_test/ace.lig.mol2")
    is_h = source.element == "H"
    supplied = dict(zip(source.atom_name[is_h], source.coord[is_h]))

    def build(array, mode):
        pose, context = api.pose_stack_from_atom_array(
            array,
            prepare_ligands=True,
            ligand_hydrogens=mode,
            return_context=True,
        )
        atoms = api.atom_array_from_pose_stack(pose, context.canonical_ordering)
        hydrogens = atoms.element == "H"
        return dict(zip(atoms.atom_name[hydrogens], atoms.coord[hydrogens]))

    kept = build(source, "input")
    shared = sorted(set(kept) & set(supplied))
    assert shared
    for name in shared:
        np.testing.assert_allclose(kept[name], supplied[name], atol=1e-3)

    rebuilt = build(source, "names")
    assert any(
        not np.allclose(rebuilt[name], supplied[name], atol=1e-3)
        for name in shared
        if name in rebuilt
    )

    # push one hydrogen out along its bond, far from bond length
    moved_name = shared[0]
    moved = source.copy()
    h = np.flatnonzero((moved.atom_name == moved_name) & is_h)[0]
    parent = moved.bonds.get_bonds(h)[0][0]
    bond = moved.coord[h] - moved.coord[parent]
    moved.coord[h] = moved.coord[parent] + 2.5 * bond / np.linalg.norm(bond)
    displaced = build(moved, "input")
    assert not np.allclose(displaced[moved_name], moved.coord[h], atol=1e-3)
    for name in shared[1:]:
        np.testing.assert_allclose(displaced[name], supplied[name], atol=1e-3)


@pytest.mark.jax_only
def test_jax_pdb_string_roundtrip():
    """Exercise the JAX in-memory PDB reader and writer."""
    import tmol_jax as tj
    from tmol_jax.io.structure import write_pose_stack_pdb

    pose = tj.pose_stack_from_file(
        str(DATA / "pdb/1ubq.pdb"), residue_start=0, residue_end=10
    )
    buf = io.StringIO()
    write_pose_stack_pdb(pose, buf)
    assert "ATOM" in buf.getvalue()
    reloaded = tj.pose_stack_from_pdb(buf.getvalue())
    assert reloaded.block_type_ind.shape == pose.block_type_ind.shape
    sfxn = tj.beta2016_score_function()
    np.testing.assert_allclose(
        np.asarray(sfxn.render_whole_pose_scoring_module(reloaded)(reloaded.coords)),
        np.asarray(sfxn.render_whole_pose_scoring_module(pose)(pose.coords)),
        rtol=1e-2,
        atol=5e-2,
    )


def test_ligand_fragmentation(backend):
    mod = backend.api()
    raw_atoms, annotated, params = fragment_fixture()
    for expect_split, atoms in ((True, annotated), (False, raw_atoms)):
        p, ctx = mod.pose_stack_from_atom_array(
            atoms,
            ligand_params_files=[str(params)],
            prepare_ligands=True,
            return_context=True,
        )
        if expect_split:
            assert p.split_block_mapping is not None
            recombined = mod.recombine_fragmented_ligands(atoms, p)
            assert len(recombined) == len(atoms)
        score = mod.beta2016_score_function(ctx.parameter_database)
        v, g = backend.score_and_grad(p, score)
        assert np.isfinite(v).all() and np.isfinite(g).all()


@pytest.mark.parametrize("atom37", [False, True])
def test_explicit_polymer_breaks(backend, atom37):
    """Cut only the requested bond, even when poses share an input topology."""
    from tmol_core.io.structure_io import load_sliced_atom_array
    from tmol_core.runtime import get_runtime

    runtime = get_runtime(backend.framework)
    atoms = load_sliced_atom_array(DATA / "pdb/1ubq.pdb", residue_end=5)
    mask = np.zeros((2 if atom37 else 1, 5, 2), dtype=bool)
    mask[0, 1, 1] = mask[0, 2, 0] = True
    coords = None
    if atom37:
        atoms.set_annotation("token_id", np.arange(len(atoms)))
        atoms.set_annotation("atom37_slot", np.ones(len(atoms), dtype=np.int64))
        coords = np.full((2, len(atoms), 37, 3), np.nan, np.float32)
        coords[:, :, 1] = atoms.coord
        coords = runtime.from_numpy(coords, device=backend.device)

    pose = backend.api().pose_stack_from_atom_array(
        atoms,
        device=backend.device,
        optimize_hydrogens=False,
        res_not_connected=runtime.from_numpy(mask, device=backend.device),
        atom37_coords=coords,
    )
    neighbors = backend.numpy(pose.inter_residue_connections)[..., 0]
    assert 2 not in neighbors[0, 1] and 1 not in neighbors[0, 2]
    assert 0 in neighbors[0, 1] and 3 in neighbors[0, 2]
    if atom37:
        assert 2 in neighbors[1, 1] and 1 in neighbors[1, 2]


@pytest.mark.parametrize("opt_h", (False, True))
@pytest.mark.jax_only
def test_atom37_atomworks_roundtrip_and_ad(backend, opt_h):
    """Test AtomWorks/Atom37 eager + prepared construction and finite-diff AD."""
    import jax
    import jax.numpy as jnp
    import tmol_jax as tj
    from tmol_jax.io.atom37 import (
        atomworks_from_pose_stack,
        pose_stack_from_canonical_aa_atom37,
        prepare_canonical_aa_atom37_builder,
    )

    pose = tj.pose_stack_from_file(
        str(DATA / "pdb/1ubq.pdb"), residue_start=0, residue_end=8
    )
    atom37, res_type, chain_iid = atomworks_from_pose_stack(pose)
    assert atom37.shape == (1, 8, 37, 3)
    eager = pose_stack_from_canonical_aa_atom37(
        atom37, res_type, chain_iid, optimize_hydrogens=opt_h, packer_seed=7
    )
    bound = prepare_canonical_aa_atom37_builder(
        res_type, chain_iid, device=backend.device
    ).prepare(atom37, opt_h=opt_h, seed=7)
    prepared = bound(atom37)
    np.testing.assert_allclose(
        np.asarray(prepared.coords), np.asarray(eager.coords), rtol=1e-5, atol=1e-4
    )

    scorer = tj.beta2016_score_function().render_whole_pose_scoring_module(prepared)
    loss = lambda x37: scorer(bound.coordinates(x37)).sum()  # noqa: E731
    val, grad = jax.value_and_grad(loss)(atom37)
    grad_np, fmask = np.asarray(grad), np.isfinite(np.asarray(atom37)).all(axis=-1)
    assert (
        np.isfinite(float(val))
        and np.isfinite(grad_np[fmask]).all()
        and np.linalg.norm(grad_np[fmask]) > 1e-2
    )
    assert_fd(
        loss,
        atom37,
        grad,
        seed=123,
        step=1e-3,
        device=backend.device,
        mask=np.broadcast_to(fmask[..., None], grad_np.shape),
    )

    damaged = np.array(atom37, copy=True)
    damaged[0, 1, 5:, :] = np.nan
    rebuilt = pose_stack_from_canonical_aa_atom37(
        jnp.asarray(damaged),
        res_type,
        chain_iid,
        backprop_compatible_rebuild=False,
        optimize_hydrogens=False,
        packer_seed=3,
    )
    assert np.isfinite(np.asarray(rebuilt.coords)).all()
