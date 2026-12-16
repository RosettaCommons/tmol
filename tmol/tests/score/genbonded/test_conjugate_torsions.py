"""Compare the additional 3+1 paths to independent database lookups."""

import attr
import pytest
import torch

from tmol import pose_stack_from_file
from tmol.score import CartBondedEnergyTerm, GenBondedEnergyTerm
from tmol.tests.data import data_path
from tmol_core.chemical.restypes import BondType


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
def test_conjugate_torsions(torch_device, fixture, residue, starts, axis, order):
    pose, ctx = pose_stack_from_file(
        data_path("covalent_fixtures", fixture + ".cif"),
        device=torch_device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )
    pbt = pose.packed_block_types
    database = ctx.parameter_database
    term = GenBondedEnergyTerm(database, device=torch_device)
    term.setup_packed_block_types(pbt)
    term.setup_poses(pose)
    module = term.render_block_pair_scoring_module(pose)
    coords = pose.coords.double().clone()
    coords += 0.1 * torch.sin(
        torch.arange(coords.numel(), device=torch_device)
    ).reshape_as(coords)
    coords.requires_grad_(True)
    indices = pose.block_type_ind[0].tolist()
    types = [pbt.active_block_types[i] for i in indices]

    def point(i, atom):
        return coords[0, int(pose.block_coord_offset[0, i]) + atom]

    expected = coords.new_zeros(())
    bins = pbt.genbonded_connection_bond_bins
    disabled = bins.clone()
    for i, bt in enumerate(types):
        for ci, conn in enumerate(bt.connections):
            if bt.base_name != residue or conn.atom != axis[1]:
                continue
            j, cj = pose.inter_residue_connections[0, i, ci].tolist()
            assert j >= 0
            disabled[indices[i], ci, 1:] = 0
            partner = types[j]
            remote = partner.atom_to_idx[partner.connections[cj].atom]
            for start in starts:
                local = [bt.atom_to_idx[name] for name in (start, *axis)]
                refs = [term.get_atom_chem_type(bt, x) for x in local]
                refs.append(term.get_atom_chem_type(partner, remote))
                row = database.scoring.genbonded.find_torsion_params(
                    *refs, int(order), False
                )
                if residue == "ASN":
                    assert row.k2 < 0 and row.k1 == row.k3 == row.k4 == 0
                a, b, c = (point(i, x) for x in local)
                d = point(j, remote)
                n1 = torch.linalg.cross(b - a, c - b)
                n2 = torch.linalg.cross(c - b, d - c)
                theta = torch.acos(n1.dot(n2) / (n1.norm() * n2.norm()))
                expected = expected + row.offset
                for n, k in enumerate((row.k1, row.k2, row.k3, row.k4), 1):
                    expected = expected + abs(k) + k * torch.cos(n * theta)

    assert expected.detach().abs() > 1e-5
    # Remove only the local three-atom paths, leaving the 2+2, ligand-side
    # paths and impropers in both scores.
    actual = module(coords).sum()
    grad = torch.autograd.grad(actual, coords)[0]
    original = bins.clone()
    try:
        bins.copy_(disabled)
        baseline = module(coords).sum()
        grad -= torch.autograd.grad(baseline, coords)[0]
    finally:
        bins.copy_(original)
    torch.testing.assert_close(actual - baseline, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        grad, torch.autograd.grad(expected, coords)[0], atol=2e-5, rtol=2e-5
    )

    if residue == "ASN":
        # The explicit Cartesian connection contributes lengths and angles only.
        cart = CartBondedEnergyTerm(database, device=torch_device)
        cart.setup_packed_block_types(pbt)
        cart.setup_poses(pose)
        pairs = cart.render_block_pair_scoring_module(pose)(coords)[2, 0]
        assert torch.count_nonzero(pairs - pairs.diagonal().diag()) == 0


def test_scored_axes_exclude_sampling_only_chis(default_database):
    from tmol.tests.score.genbonded.test_generic_type_references import _lysine

    term = GenBondedEnergyTerm(default_database, device=torch.device("cpu"))
    block = _lysine(default_database, {})
    claimed = term._claimed_local_bonds(block)

    def axis(a, b):
        return frozenset((block.atom_to_idx[a], block.atom_to_idx[b]))

    assert axis("N", "CA") in claimed
    assert axis("CA", "C") in claimed
    assert axis("CD", "CE") in claimed  # Dunbrack chi4
    assert axis("CE", "NZ") not in claimed


def test_isopeptide_chi_follows_dunbrack_lookup():
    """2RM9 GLU chi3 has one generic central atom after attachment to Lys."""
    device = torch.device("cpu")
    pose, ctx = pose_stack_from_file(
        data_path("atomworks_regressions", "isopeptide_2rm9.cif.zst"),
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        ligand_seed=2701,
        return_context=True,
    )
    pbt = pose.packed_block_types
    index, glu = next(
        (i, bt)
        for i, bt in enumerate(pbt.active_block_types)
        if bt.base_name == "GLU" and "conj_CD" in bt.connection_to_cidx
    )
    conn = glu.connection_to_cidx["conj_CD"]
    axis = {glu.atom_to_idx["CG"], glu.atom_to_idx["CD"]}
    paths = [
        i + 1
        for i, (a, b, c) in enumerate(glu.atom_paths_from_conn[conn])
        if c >= 0 and {a, b} == axis
    ]
    assert len(paths) == 3
    db = ctx.parameter_database
    dun = db.scoring.dun
    no_glu = attr.evolve(
        dun, dun_lookup=tuple(r for r in dun.dun_lookup if r.residue_name != "GLU")
    )
    # Reuse the same residue and packed annotations with and without a library.
    for lookup, expected in ((dun, 0), (no_glu, 3), (dun, 0)):
        params = attr.evolve(db, scoring=attr.evolve(db.scoring, dun=lookup))
        term = GenBondedEnergyTerm(params, device=device)
        term.setup_packed_block_types(pbt)
        local = glu.genbonded_intra_subgraphs
        assert sum(tag == 0 and {j, k} == axis for tag, _, j, k, _ in local) == expected
        bins = pbt.genbonded_connection_bond_bins[index, conn]
        assert bins[0] != 0  # CD–NZ itself remains a generic amide torsion.
        assert int(torch.count_nonzero(bins[paths])) == expected
