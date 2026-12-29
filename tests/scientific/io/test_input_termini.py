"""Supplied terminal atoms and names survive pose construction."""

import numpy as np
import pytest

from tmol_core.io import atom_array_from_file
from tmol_core.io.input_termini import EXPLICIT_TERMINI, _with_stated_termini
from tests.data import data_path
from .hydrogens import hydrogens_on

_eq, _close = np.testing.assert_array_equal, np.testing.assert_allclose


def _sweep(name):
    return atom_array_from_file(data_path("sweep_regressions", name))


def _bt(pose, blk):
    return pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, blk])]


def _pose(api, s, device, **kw):
    return api.pose_stack_from_atom_array(
        s, device=device, optimize_hydrogens=False, **kw
    )


def _assert_block_coords(backend, pose, blk, ref):
    bt, off = _bt(pose, blk), int(pose.block_coord_offset[0, blk])
    actual = pose.coords[0, [off + bt.atom_to_idx[n] for n in ref.atom_name]]
    _close(backend.numpy(actual), ref.coord, atol=1e-5)


@pytest.mark.parametrize(
    "source,chain,residue",
    [
        ("2f9b", "L", 142),
        ("2f9b", "T", 109),
        ("2f9b", "T", 155),
        ("2f9b", "T", 205),
        ("5myx", "B", 217),
        ("3t0x", "A", 107),
        ("3t0x", "B", 106),
    ],
)
@pytest.mark.parametrize("rename_hydrogen", [False, True])
def test_declared_aldehyde_does_not_become_a_carboxylate(
    api, source, chain, residue, rename_hydrogen, device
):
    """PDBbind explicitly caps these carbonyls with C-H, not carboxylate OXT."""
    from biotite.structure.io.pdb import PDBFile

    path = data_path("sweep_regressions", f"terminal_aldehyde_{source}.pdb")
    s = PDBFile.read(path).get_structure(model=1, include_bonds=True)
    s = s[(s.chain_id == chain) & (s.res_id == residue)]
    h, c = (
        np.flatnonzero(s.atom_name == "HXT")[0],
        np.flatnonzero(s.atom_name == "C")[0],
    )
    assert s.bonds.get_bonds(int(h))[0].tolist() == [c]
    assert np.linalg.norm(s.coord[c] - s.coord[h]) == pytest.approx(1.09, abs=0.002)
    assert "OXT" not in s.atom_name
    if rename_hydrogen:
        s.atom_name[h] = "Hcarbon"
    orig = s.copy()
    msg = (
        rf"Unsupported terminal hydrogen count at {chain}:{residue}:\w+/C: "
        "supplied 1, database forms support at most 0"
    )
    with pytest.raises(ValueError, match=msg):
        _pose(api, s, device)
    _eq(s.coord, orig.coord)
    _eq(s.atom_name, orig.atom_name)
    _eq(s.bonds.as_array(), orig.bonds.as_array())


@pytest.mark.parametrize("bondless_consecutive", [False, True])
def test_supplied_neutral_terminus_breaks_a_short_gap(
    default_database, api, backend, device, bondless_consecutive
):
    s, res = _sweep("stated_terminus_5lh4.pdb"), 132
    if bondless_consecutive:
        s.bonds, res = None, 131
        s.res_id[s.res_id == 132] = res
    orig = s.copy()
    pose = _pose(api, s, device)
    assert hydrogens_on(pose, "A", res)[2]["N"] == 2
    assert (pose.inter_residue_connections[0, 0, :, 0] < 0).all()
    assert (pose.inter_residue_connections[0, 1, :, 0] < 0).all()
    _assert_block_coords(
        backend, pose, 1, s[(s.res_id == res) & np.isfinite(s.coord).all(-1)]
    )
    _eq(s.coord, orig.coord)
    if orig.bonds is None:
        assert s.bonds is None
    else:
        _eq(s.bonds.as_array(), orig.bonds.as_array())
    backend.assert_ligand_minimizes(pose, default_database)


@pytest.mark.parametrize("fixture,residue", [("2gyi", 65), ("1hdq", 274)])
def test_pdb_reader_preserves_supplied_short_gap_termini(
    default_database, api, backend, device, fixture, residue
):
    s = _sweep(f"supplied_terminus_{fixture}.pdb")
    term = s[(s.res_id == residue) & np.isfinite(s.coord).all(-1)]
    assert {"H1", "H2"} <= set(term.atom_name)
    # Preceding residue is an unsupported aldehyde; score the neutral amine alone.
    bonds = s.bonds.as_array()
    assert (s.res_id[bonds[:, 0]] == s.res_id[bonds[:, 1]]).all()
    with pytest.raises(ValueError, match="Unsupported terminal hydrogen count"):
        _pose(api, s, device)
    pose = _pose(api, term, device)
    assert hydrogens_on(pose, "A", residue)[2]["N"] == 2
    assert (pose.inter_residue_connections[0, :, :, 0] < 0).all()
    _assert_block_coords(backend, pose, 0, term)
    backend.assert_ligand_minimizes(pose, default_database)


def test_generated_polymer_terminal_names_respect_supplied_parents(
    api, backend, device
):
    s = _sweep("terminal_name_collision_1a8i.pdb")
    pose, ctx = _pose(
        api, s, device, prepare_ligands=True, ligand_seed=0, return_context=True
    )
    h_counts = hydrogens_on(pose, "A", 680)[2]
    assert h_counts["O3"] == 1 and h_counts["N"] == 1
    assert (pose.inter_residue_connections[0, 1, :2, 0] >= 0).all()
    actual = api.atom_array_from_pose_stack(pose, ctx.canonical_ordering)
    for mode in ("given", "partial", "absent"):
        orig = s.copy()
        h = int(np.flatnonzero((orig.res_id == 680) & (orig.atom_name == "H3"))[0])
        o = int(np.flatnonzero((orig.res_id == 680) & (orig.atom_name == "O3"))[0])
        if mode == "partial":
            orig.bonds.remove_bond(h, o)
        elif mode == "absent":
            orig.bonds = None
        mk = _with_stated_termini(
            orig, ctx.parameter_database.chemical, ctx.canonical_ordering
        )
        if EXPLICIT_TERMINI in mk.get_annotation_categories():
            assert not mk.get_annotation(EXPLICIT_TERMINI)[mk.res_id == 680].any()
        assert mk.bonds.get_bonds(h)[0].tolist() == [o]
        _eq(mk.coord, orig.coord)
    # Known generated names can explicitly retain the supplied O3-H coordinate.
    named = s.copy()
    o3_h = (named.res_id == 680) & (named.atom_name == "H3")
    named.atom_name[o3_h] = "HO3"
    ret = _pose(api, named, device, context=ctx, ligand_hydrogens="input")
    ret_atoms = api.atom_array_from_pose_stack(ret, ctx.canonical_ordering)
    act_h = ret_atoms[(ret_atoms.res_id == 680) & (ret_atoms.atom_name == "HO3")]
    _close(act_h.coord, named.coord[o3_h], atol=1e-5)
    for res in (679, 680, 681):
        src, dst = (
            s[(s.res_id == res) & (s.element != "H")],
            actual[actual.res_id == res],
        )
        by_name = dict(zip(dst.atom_name, dst.coord))
        _close([by_name[n] for n in src.atom_name], src.coord, atol=1e-5)
    backend.assert_ligand_minimizes(pose, ctx.parameter_database)


def test_pocket_terminal_oxygen_survives_unrelated_hydrogen_name(api, backend, device):
    s = _sweep("terminal_pocket_2jdm.pdb")
    pose, ctx = _pose(
        api, s, device, prepare_ligands=True, ligand_seed=0, return_context=True
    )
    bt = _bt(pose, 0)
    assert "OXT" in bt.atom_to_idx
    assert not {"up", "down"} & {c.name for c in bt.connections}
    src = s[(s.res_name == "GLY") & (s.res_id == s.res_id[0]) & (s.element != "H")]
    assert len(src) == 5
    _assert_block_coords(backend, pose, 0, src)
    # Cropped pocket's default amino-terminus convention is unchanged.
    ch, res = str(pose.pdb_info.chain_labels[0, 0]), int(
        pose.pdb_info.residue_labels[0, 0]
    )
    assert hydrogens_on(pose, ch, res)[2]["N"] == 3
    backend.assert_ligand_minimizes(pose, ctx.parameter_database)


@pytest.mark.parametrize("cap", ["nh2", "nme"])
def test_capped_peptide_builds_bonds_scores_and_gradients(cap, api, backend, device):
    xp = backend.xp
    pose, ctx = api.pose_stack_from_file(
        data_path("ncaa_fixtures") / f"capped_peptide_ace_{cap}.cif",
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        return_context=True,
    )
    types = [_bt(pose, i) for i in range(pose.block_type_ind.shape[1])]
    assert [t.name for t in types] == ["ACE", "ALA", cap.upper()]
    assert types[0].down_connection_ind == -1 and types[2].up_connection_ind == -1
    for left in range(2):
        right = left + 1
        up, dn = types[left].up_connection_ind, types[right].down_connection_ind
        assert pose.inter_residue_connections[0, left, up].tolist() == [right, dn]
        assert pose.inter_residue_connections[0, right, dn].tolist() == [left, up]
    assert "OXT" not in types[1].atom_to_idx

    def xyz(blk, name):
        return pose.coords[
            0, int(pose.block_coord_offset[0, blk]) + types[blk].atom_to_idx[name]
        ]

    elems = {a.name: a.element for a in ctx.parameter_database.chemical.atom_types}
    elem = {a.name: elems[a.atom_type] for a in types[2].atoms}
    nbrs = {b for a, b, *_ in types[2].bonds if a == "N"} | {
        a for a, b, *_ in types[2].bonds if b == "N"
    }
    hs = sorted(n for n in nbrs if elem[n] == "H")
    cs = sorted(n for n in nbrs if elem[n] == "C")
    assert len(hs) == (2 if cap == "nh2" else 1)
    n_pos, c_pos = xyz(2, "N"), xyz(1, "C")
    third = xyz(2, cs[0]) if cs else xyz(1, "CA")
    normal = xp.linalg.cross(c_pos - n_pos, third - n_pos)
    normal = normal / xp.linalg.norm(normal)
    for h_name in hs:
        vec = xyz(2, h_name) - n_pos
        assert 0.95 < float(xp.linalg.norm(vec)) < 1.1
        assert abs(float(vec.dot(normal))) < 0.02
    sfxn = api.beta2016_score_function(device=device, param_db=ctx.parameter_database)
    val, grad = backend.score_and_grad(pose, sfxn)
    assert np.isfinite(val).all() and np.isfinite(grad).all()
