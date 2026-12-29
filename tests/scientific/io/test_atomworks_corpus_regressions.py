"""Run AtomWorks construction and minimization regressions on both frontends."""

import collections
import json

import attr
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import tests.scientific.io as sio
from tests.core.io.atomworks import assert_metal_bonds_are_coordination
from tests.data import data_path
from tests.scientific.execution import score_and_minimize
from tests.scientific.ligand.preparation import residue_charges
from tests.scientific.pose import assert_all_source_connections
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import to_numpy

DATA = data_path("atomworks_regressions")


def _load(name):
    return atom_array_from_file(DATA / name)


def _prep_ctx(build_context, array, seed=20260909):
    return build_context(array, prepare_ligands=True, ligand_seed=seed)


def _pose_file(api, path, device, **kw):
    return api.pose_stack_from_file(
        path,
        device=device,
        prepare_ligands=True,
        ligand_seed=20260909,
        optimize_hydrogens=False,
        **kw,
    )


def _reorder(array, order):
    st = struc.get_residue_starts(array, add_exclusive_stop=True)
    return array[np.concatenate([np.arange(st[i], st[i + 1]) for i in order])]


def _finite(array):
    return np.isfinite(array.coord).all(axis=-1)


def _hand(pts, c, nbrs):
    return np.linalg.det(pts[nbrs] - pts[c])


def _hv_nbrs(bt, is_h, a):
    return sorted({b for x, b in bt.bond_indices if x == a and not bool(is_h[b])})


def _assert_obs(coords, bt, off, res, *, heavy=False, atol=None, unique=False):
    obs = res[_finite(res) & (~np.isin(res.element, ("H", "D")) if heavy else True)]
    if unique:
        assert len(set(obs.atom_name)) == len(obs)
    idx = [off + bt.atom_to_idx[str(n)] for n in obs.atom_name]
    if atol is None:
        assert_array_equal(coords[idx], obs.coord)
    else:
        assert_allclose(coords[idx], obs.coord, atol=atol)


def _strip_mw(array, elements=("ZN", "NA", "MG", "CA")):
    metal = np.isin(np.char.upper(array.element), elements)
    assert_metal_bonds_are_coordination(array, metal)
    return array[~metal & (array.res_name != "HOH")]


def _assert_stiff(recs):
    assert recs
    assert all(p.K == 300 for r in recs for p in r.length_parameters)
    assert all(p.K == 80 for r in recs for p in r.angle_parameters)


def _types(pose):
    bts = pose.packed_block_types.active_block_types
    return [bts[int(i)] for i in pose.block_type_ind[0].tolist() if i >= 0]


@pytest.mark.parametrize("pdb,sugar,count", [("1en2", "NAG", 4), ("4ndz", "GLC", 10)])
def test_terminal_and_linked_glycans_construct_score_and_minimize(
    pdb, sugar, count, build_context, build_pose, backend
):
    arr = _strip_mw(_load(f"terminal_and_linked_glycans_{pdb}.cif.zst"))
    sup = arr.coord.copy()
    ctx = _prep_ctx(build_context, arr)
    db = ctx.parameter_database
    rmap = {r.name: r for r in db.chemical.residues}
    bq = sum(residue_charges(db, rmap[sugar]).values())
    assert "O1" in {a.name for a in rmap[sugar].atoms}
    _assert_stiff(db.scoring.cartbonded.connection_params)
    pose = build_pose(arr, context=ctx, find_additional_disulfides=False)
    assert_array_equal(arr.coord, sup)

    st = struc.get_residue_starts(arr, add_exclusive_stop=True)
    ret, partial = [], 0
    for a, b in zip(st[:-1], st[1:]):
        obs = set(arr.atom_name[a:b][_finite(arr[a:b])])
        no_c = not arr.hetero[a] and "C" not in obs
        partial += bool(obs) and no_c
        ret.extend([not no_c] * (b - a))
    ret = np.asarray(ret)
    assert partial == (0 if pdb == "1en2" else 5) and not arr.hetero[~ret].any()
    assert_all_source_connections(pose, arr[ret])

    glycans, term, stereo = 0, 0, []
    coords, pbt = to_numpy(pose.coords)[0], pose.packed_block_types
    for bi, res in enumerate(struc.residue_iter(arr[ret])):
        if res.res_name[0] != sugar:
            continue
        ti = int(pose.block_type_ind[0, bi])
        bt, off = pbt.active_block_types[ti], int(pose.block_coord_offset[0, bi])
        _assert_obs(coords, bt, off, res, heavy=True)
        glycans += 1
        ho1 = "O1" in res.atom_name
        term += ho1
        assert ("O1" in bt.atom_to_idx) == ho1 and (
            "conj_C1" in bt.connection_to_cidx
        ) != ho1
        rt = rmap[bt.name]
        assert sum(residue_charges(db, rt).values()) == pytest.approx(bq, abs=1e-8)
        nms = {a.name for a in rt.atoms} | {c.name for c in rt.connections}
        assert all(
            {ic.parent, ic.grand_parent, ic.great_grand_parent} <= nms
            for ic in rt.icoors
            if ic.name in nms
        )
        ideal, xyz = bt.ideal_coords[bt.at_to_icoor_ind], coords[off : off + bt.n_atoms]
        for c in ("C1", "C2", "C3", "C4", "C5"):
            ai = bt.atom_to_idx[c]
            hv = _hv_nbrs(bt, pbt.atom_is_hydrogen[ti], ai)
            if len(hv) == 3:
                h = _hand(ideal, ai, hv)
                stereo.append((off + ai, np.asarray(hv) + off, h))
                assert h * _hand(xyz, ai, hv) > 0
    assert glycans == count and term == (1 if pdb == "1en2" else 5)
    _, mp = score_and_minimize(
        pose, ctx, max_iter=100 if backend.requested_device == "cuda" else 10
    )
    xyz = to_numpy(mp.coords)[0]
    assert all(h * _hand(xyz, c, n) > 0 for c, n, h in stereo)


def test_decreasing_water_author_ids_preserve_full_input(build_context, build_pose):
    arr = _load("decreasing_water_author_ids_5xnl.cif.zst")
    assert int(_finite(arr).sum()) == 98986
    hoh = arr[arr.res_name == "HOH"]
    assert len(hoh) == struc.get_residue_count(hoh) == 1076
    prot = arr[(arr.chain_id == "A") & struc.filter_amino_acids(arr)]
    assert struc.get_residue_count(prot) > 300
    ctx = build_context(prot)
    score_and_minimize(build_pose(prot, context=ctx), ctx)


def test_a_ligand_whose_only_hydrogens_a_metal_displaces_is_prepared_without_them(
    build_context, build_pose
):
    """5XNL's BCT D 401 binds the non-heme Fe through O2 and O3: a carbonate."""
    arr = _load("decreasing_water_author_ids_5xnl.cif.zst")
    fe = np.flatnonzero((arr.res_name == "FE2") & (arr.chain_id == "A"))
    rp = struc.get_all_residue_positions(arr)
    site = arr[np.isin(rp, rp[np.linalg.norm(arr.coord - arr.coord[fe], axis=1) < 3.0])]
    site = site[np.char.upper(site.element) != "H"]
    pose = build_pose(site, context=_prep_ctx(build_context, site, seed=20260928))
    (carb,) = [bt for bt in _types(pose) if bt.name.startswith("BCT")]
    assert [a.name for a in carb.atoms if a.name.startswith("H")] == []


def test_af3_cyclic_peptide_resolves_leaving_atoms_and_minimizes(
    build_context, build_pose
):
    path = DATA / "af3_cyclic_peptide_7ubd.cif"
    arr, site = atom_array_from_file(path), pdbx.CIFFile.read(path).block["atom_site"]
    ret = {
        (str(c), int(r), str(n)): x
        for c, r, n, x in zip(arr.chain_id, arr.res_id, arr.atom_name, arr.coord)
    }
    obs = np.stack([site[f"Cartn_{k}"].as_array(float) for k in "xyz"], axis=1)
    for c, r, n, exp in zip(
        site["auth_asym_id"].as_array(str),
        site["auth_seq_id"].as_array(int),
        site["label_atom_id"].as_array(str),
        obs,
    ):
        if n != "OXT":
            assert_allclose(ret[c, r, n], exp, atol=1e-6)
    ctx = _prep_ctx(build_context, arr)
    pose = build_pose(arr, context=ctx)
    assert int((pose.block_type_ind >= 0).sum()) == 8
    assert all("OXT" not in bt.atom_to_idx for bt in _types(pose))
    assert int((pose.inter_residue_connections[..., 0] >= 0).sum()) == 16
    assert_all_source_connections(pose, arr)
    score_and_minimize(pose, ctx)


@pytest.mark.parametrize("assembly_id", [None, "1", "2", "copies"])
def test_terminal_nucleoside_keeps_its_backbone_and_minimizes(
    assembly_id, tmp_path, build_pose, backend, api, device
):
    path = DATA / "terminal_nucleotide_145d.cif"
    if assembly_id == "copies":
        cif = pdbx.CIFFile.read(path)
        ops = cif.block["pdbx_struct_oper_list"]
        cols = {k: np.repeat(ops[k].as_array(str), 2) for k in ops}
        cols["id"], cols["vector[1]"] = ["1", "2"], ["0", "40"]
        cif.block["pdbx_struct_oper_list"] = pdbx.CIFCategory(cols)
        cif.block["pdbx_struct_assembly_gen"] = pdbx.CIFCategory(
            {
                "assembly_id": ["copies"],
                "oper_expression": ["(1,2)"],
                "asym_id_list": ["A"],
            }
        )
        path = tmp_path / "copies.cif"
        cif.write(path)
    pose, ctx = _pose_file(
        api, path, device, assembly_id=assembly_id, return_context=True
    )
    blks, ts = (24 if assembly_id is None else 12), _types(pose)
    assert (
        int((pose.block_type_ind >= 0).sum()) == blks and ts[0].name == "MCY:na5prime"
    )
    assert all(bt.properties.polymer.backbone_type == "dna" for bt in ts)
    assert int((pose.inter_residue_connections[..., 0] >= 0).sum()) == blks // 6 * 10
    assert not any("conj_" in bt.name for bt in ts)
    arr = atom_array_from_file(path, assembly_id=assembly_id)
    arr = arr[arr.res_name != "HOH"]
    assert_all_source_connections(pose, arr)
    if assembly_id == "copies":
        sio.assert_same_pose(
            build_pose(
                atom_array_from_file(path, assembly_id=assembly_id), context=ctx
            ),
            pose,
        )
        a1, a2 = arr[arr.chain_iid == "A_1"], arr[arr.chain_iid == "A_2"]
        assert_array_equal(a1.atom_name, a2.atom_name)
        assert_allclose(a2.coord, a1.coord + [40, 0, 0], atol=1e-5)
        arr.chain_id = np.array([n.split("_")[0] for n in arr.chain_iid])
        orig = arr.chain_id.copy()
        can = backend.canonical_form(arr, canonical_ordering=ctx.canonical_ordering)
        assert np.unique(to_numpy(can["chain_id"])).size == 2
        direct = build_pose(arr, context=ctx)
        assert_array_equal(arr.chain_id, orig)
        sio.assert_same_pose(direct, pose)
    _, mp = score_and_minimize(
        pose,
        ctx,
        max_iter=600 if assembly_id is None else 100,
        fixed_iterations=assembly_id is None,
    )
    offs, xyz = pose.block_coord_offset[0].tolist(), to_numpy(mp.coords)[0]
    for b, row in enumerate(pose.inter_residue_connections[0].tolist()):
        for c, (p, pt) in enumerate(row):
            if p > b:
                i = offs[b] + int(ts[b].ordered_connection_atoms[c])
                j = offs[p] + int(ts[p].ordered_connection_atoms[pt])
                assert 1.3 < float(np.linalg.norm(xyz[i] - xyz[j])) < 2.0


def test_macrocycle_preserves_every_bond_across_residue_order(
    build_context, build_pose
):
    arr = _load("macrocycle_1xvk.cif")
    arr = arr[(np.char.upper(arr.element) != "MG") & (arr.res_name != "HOH")]
    ctx = _prep_ctx(build_context, arr)
    recs = ctx.parameter_database.scoring.cartbonded.connection_params
    assert any({r.connection1, r.connection2} == {"conj_C", "conj_OG"} for r in recs)
    _assert_stiff(recs)
    qui = next(r for r in ctx.restype_set.residue_types if r.name == "QUI")
    assert {"N1", "C2", "O1"} <= set(qui.atom_to_idx) and np.isfinite(
        qui.compute_ideal_coords()
    ).all()
    assert len(struc.get_residue_starts(arr, add_exclusive_stop=True)) - 1 == 18
    energies = []
    for order in (np.arange(18), np.arange(18)[::-1]):
        p = build_pose(_reorder(arr, order), context=ctx)
        assert_all_source_connections(p, _reorder(arr, order))
        energies.append(score_and_minimize(p, ctx)[0])
    sio.assert_same_energy(*energies)


@pytest.mark.parametrize(
    "fixture, shared_type",
    [
        ("repeated_glycans_6mub", None),
        ("repeated_partner_glycans_1ivo", "NAG:conj_C1"),
        ("repeated_partner_glycans_1hge", "NAG:conj_C1:conj_O4"),
        ("terminal_asj_glycans_1iau", "NAG:conj_C1"),
    ],
)
def test_repeated_glycans_share_transferable_attachment_targets(
    fixture, shared_type, build_context, build_pose, conformer_execution
):
    from tmol_core.ligand._connection_params import (
        _generate_conjugate_connection_params,
    )

    arr = _strip_mw(_load(f"{fixture}.cif.zst"))
    ctx = _prep_ctx(build_context, arr)
    db = ctx.parameter_database
    if fixture == "terminal_asj_glycans_1iau":
        ta = ctx.canonical_ordering.termini_patch_added_atoms
        assert {"OD1", "OD2"} <= set(ta["ASJ", "cterm"]) and {"OD1", "OD2"}.isdisjoint(
            ta["ASP", "cterm"]
        )
    recs = db.scoring.cartbonded.connection_params
    if shared_type is None:
        assert any(
            r.block_type1 == "MAN:conj_C1" and r.block_type2 == "MAN:conj_C1:conj_O2"
            for r in recs
        )
    else:
        key = (shared_type, "conj_C1")
        assert (
            len(
                {
                    p.x0
                    for r in recs
                    if key
                    in ((r.block_type1, r.connection1), (r.block_type2, r.connection2))
                    for p in r.length_parameters
                }
            )
            > 1
        )
    _assert_stiff(recs)
    n_res = len(struc.get_residue_starts(arr, add_exclusive_stop=True)) - 1
    rev = _reorder(arr, range(n_res - 1, -1, -1))
    regen = _generate_conjugate_connection_params(rev, db, seed=1)
    assert len(regen) == len(recs)
    for g, inst in zip(regen, recs):
        meta = json.loads(inst.provenance)
        assert (
            meta.pop("local_conjugate")["charge_model"]
            == "conserved-patched-residue-v1"
        )
        assert meta == json.loads(g.provenance) and attr.evolve(
            inst, provenance=""
        ) == attr.evolve(g, provenance="")

    energies, ids, cs = [], [], []
    for src in (arr, rev):
        pose = build_pose(src, context=ctx, find_additional_disulfides=False)
        st = struc.get_residue_starts(src, add_exclusive_stop=True)
        ret = np.concatenate(
            [
                np.full(b - a, np.isfinite(src.coord[a:b]).any() or src.hetero[a])
                for a, b in zip(st[:-1], st[1:])
            ]
        )
        assert not np.isfinite(src.coord[~ret]).any() and not src.hetero[~ret].any()
        assert_all_source_connections(pose, src[ret])
        blks, xyz = (
            list(zip(_types(pose), pose.block_coord_offset[0].tolist())),
            to_numpy(pose.coords)[0],
        )
        if fixture == "terminal_asj_glycans_1iau":
            asj = 0
            for (bt, off), res in zip(blks, struc.residue_iter(src[ret])):
                _assert_obs(xyz, bt, off, res, atol=1e-6, unique=True)
                if res.res_name[0] == "ASJ":
                    assert (
                        "cterm" in bt.name
                        and "conj_C" in bt.name
                        and {"OD1", "OD2"} <= set(bt.atom_to_idx)
                    )
                    asj += 1
            assert asj == 1
        if src is rev:
            blks.reverse()
        ids.append([bt.name for bt, _ in blks])
        cs.append(np.concatenate([xyz[o : o + bt.n_atoms] for bt, o in blks]))
        energies.append(score_and_minimize(pose, ctx)[0])
    assert ids[0] == ids[1]
    assert_allclose(cs[0], cs[1], strict=True, equal_nan=False, atol=1e-4, rtol=0)
    sio.assert_same_energy(*energies)


def test_unknown_heavy_atom_is_not_silently_deleted(backend):
    # The fixture deliberately conflicts: label XYZ versus author CG. The
    # native reader legitimately uses CG; the label-based view must reject XYZ.
    cif = pdbx.CIFFile.read(DATA / "unknown_heavy_atom_1a8o.cif")
    array = pdbx.get_structure(cif, model=1, use_author_fields=False)
    assert np.count_nonzero(array.atom_name == "XYZ") == 1
    with pytest.raises(ValueError, match="Heavy atoms.*ASP.*XYZ"):
        backend.canonical_form(array)


def test_duplicate_canonical_atoms_are_rejected(backend):
    ala = struc.AtomArray(6)
    ala.res_name[:], ala.res_id[:] = "ALA", 1
    ala.atom_name = ["N", "CA", "C", "O", "CB", "HB1"]
    ala.element = ["N", "C", "C", "O", "C", "H"]
    ala.coord[:] = np.arange(18).reshape(6, 3)
    for name, alias in (("CA", "CA"), ("HB1", "1HB")):
        dup = ala[ala.atom_name == name]
        dup.atom_name[:] = alias
        with pytest.raises(ValueError, match="Multiple input atoms map to canonical"):
            backend.canonical_form(ala + dup)
    second = ala.copy()
    second.ins_code[:] = "A"
    canonical = backend.canonical_form(ala + second)
    assert canonical["res_types"].shape == (1, 2)
    assert np.isfinite(to_numpy(canonical["coords"])).all(-1).sum() == 2 * len(ala)


@pytest.mark.parametrize(
    "kind,n_hydrogens,bond_type", [("amine", 1, "SINGLE"), ("imine", 0, "DOUBLE")]
)
def test_generated_amine_attachment_uses_bonded_hydrogen_count(
    kind, n_hydrogens, bond_type, build_context, build_pose
):
    from tmol_core.ligand._conjugation_patches import _hydrogens_on

    arr = _load(f"generated_{kind}_attachment.cif")
    ctx = _prep_ctx(build_context, arr, seed=20260913)
    db = ctx.parameter_database
    res = {r.name: r for r in db.chemical.residues}
    name = str(arr.res_name[arr.atom_name == "N1"][0])
    base, pat = res[name], res[f"{name}:conj_N1"]
    assert len(_hydrogens_on(base, "N1", db.chemical)) == 3
    assert len(_hydrogens_on(pat, "N1", db.chemical)) == n_hydrogens
    assert next(c.type for c in pat.connections if c.name == "conj_N1") == bond_type
    assert next(a.atom_type for a in pat.atoms if a.name == "N1") == (
        "Nad" if kind == "amine" else "Nim"
    )
    if bond_type == "DOUBLE":
        assert all(
            c.name not in (t.b.connection, t.c.connection)
            for rt in res.values()
            for c in rt.connections
            if c.type == "DOUBLE"
            for t in rt.torsions
        )
    assert sum(residue_charges(db, pat).values()) == pytest.approx(
        sum(residue_charges(db, base).values()), abs=1e-8
    )
    pose = build_pose(arr, context=ctx)
    assert_all_source_connections(pose, arr)
    score_and_minimize(pose, ctx)


def test_schiff_base_reports_missing_covalent_partner_backbone(api, device):
    # The double bond can be prepared, but this source has no LYS N/CA/C
    # coordinates. Construction must not discard its covalent partner.
    with pytest.raises(
        ValueError, match="Cannot discard an incomplete or unsupported residue"
    ):
        _pose_file(api, DATA / "schiff_base_double_bond.cif", device)


def test_conflicting_myristate_connections_are_reported(build_pose):
    myr = _load("conflicting_myristate_1aym.cif.zst")
    # The complete source has a free zinc ion; metal parameters are out of scope.
    myr = myr[myr.res_name != "ZN"]
    before = myr.bonds.as_array().copy()
    with pytest.raises(ValueError, match=r"MYR\.C1.*multiple declared partners") as exc:
        build_pose(myr, prepare_ligands=True, ligand_seed=20250828)
    assert ".N (" in str(exc.value) and ".CA (" in str(exc.value)
    assert_array_equal(myr.bonds.as_array(), before)


def test_a_histidine_bridging_two_zinc_is_the_imidazolate(build_pose):
    nms = [
        bt.name.split(":")
        for bt in _types(build_pose(_load("bridging_histidine_6iu8.cif.zst")))
    ]
    assert [(n[0], sorted(n[1:])) for n in nms if len(n) > 2 and n[0] == "HIS_DEP"] == [
        ("HIS_DEP", ["metal_ND1", "metal_NE2"])
    ]


@pytest.fixture
def thioglycine(build_pose):
    array = atom_array_from_file(DATA / "thioglycine_1mro.cif.zst")
    return build_pose(array, prepare_ligands=True, ligand_seed=20260928)


def test_a_thioglycine_link_read_as_an_iminothiol_builds_as_the_thioamide(thioglycine):
    """1MRO GL3 445 reads C=N to TYR 446 with an SH; it is the C=S thioamide."""
    (gl3,) = [bt for bt in _types(thioglycine) if bt.name == "GL3"]
    orders = {frozenset((str(a), str(b))): str(o) for a, b, o, *_ in gl3.bonds}
    assert orders[frozenset(("C", "S"))] == "DOUBLE"


def test_a_thioglycine_link_is_a_backbone_bond_not_a_conjugation(thioglycine):
    """1MRO GL3 445 C(=S) bonds TYR 446 N as the backbone: TYR gets no conj_N type."""
    names = {bt.name for bt in thioglycine.packed_block_types.active_block_types}
    assert not [n for n in names if n.startswith("TYR") and "conj_N" in n]


def test_an_ester_oxygen_and_a_metal_bound_oxygen_keep_their_own_forms(
    build_context, build_pose
):
    """In each of three chains PLM esterifies SER 360 OG and SER 342 OG binds Na."""
    arr = _load("attachment_contexts_8trb.cif.zst")
    arr = arr[np.char.upper(arr.element) != "H"]
    pose = build_pose(arr, context=_prep_ctx(build_context, arr, seed=20260928))
    bts, blks = (
        pose.packed_block_types.active_block_types,
        pose.block_type_ind[0].tolist(),
    )
    partners = collections.Counter()
    for res, bt in enumerate(blks):
        tag = bts[bt].name.split(":")[-1] if bt >= 0 else ""
        if bts[bt].base_name == "SER" and tag in ("conj_OG", "metal_OG"):
            other = int(
                pose.inter_residue_connections[
                    0, res, bts[bt].connection_to_cidx[tag], 0
                ]
            )
            partners[tag, bts[blks[other]].io_equiv_class] += 1
    assert partners == {("conj_OG", "PLM"): 3, ("metal_OG", "NA"): 3}


def test_entirely_unresolved_ligand_keeps_its_chemical_identity(api, device):
    path = DATA / "unresolved_unl.cif"
    lig = atom_array_from_file(path)
    lig = lig[lig.res_name == "UNL"]
    assert (
        len(lig) == 28 and np.isnan(lig.coord).all() and lig.bonds.get_bond_count() > 0
    )
    with pytest.raises(RuntimeError, match="UNL|missing"):
        _pose_file(api, path, device)


@pytest.mark.parametrize(
    "filename", ["conditional_generation.cif", "acetylated_peptide_1j8z.cif"]
)
def test_backbone_only_and_crosslinked_modified_peptides_build_and_score(
    filename, api, device
):
    pose, ctx = _pose_file(api, DATA / filename, device, return_context=True)
    score_and_minimize(pose, ctx)
    if filename == "acetylated_peptide_1j8z.cif":
        ts, irc = _types(pose), pose.inter_residue_connections[0]
        assert ts[4].name.split(":")[0] == "BCX" and ts[4].properties.polymer.is_polymer
        assert int(irc[3, ts[3].up_connection_ind, 0]) == 4
        assert int(irc[4, ts[4].up_connection_ind, 0]) == 5


def test_chromophore_imine_junction_retains_generated_restoring_forces(build_pose):
    """3SVU's acyl-imine junction must not collapse during relaxation."""
    arr = atom_array_from_file(
        DATA.parent / "ncaa_fixtures" / "chromophore_nrq_3svu.cif"
    )
    ch = arr[arr.res_name == "NRQ"]
    assert any(
        {ch.atom_name[a], ch.atom_name[b]} == {"N1", "CA1"}
        and o == int(struc.BondType.DOUBLE)
        for a, b, o in ch.bonds.as_array()
    )
    pose, ctx = build_pose(
        arr, prepare_ligands=True, ligand_seed=20260914, return_context=True
    )
    assert int((pose.block_type_ind >= 0).sum()) == 5
    par = ctx.parameter_database.scoring.cartbonded.residue_params["NRQ"]
    bond = next(p for p in par.length_parameters if {p.atm1, p.atm2} == {"N1", "+C"})
    assert bond.K == 300 and 1.3 < bond.x0 < 1.5
    angs = [p for p in par.angle_parameters if "+C" in (p.atm1, p.atm2, p.atm3)]
    assert len(angs) == 3 and all(p.K == 80 for p in angs)
    _, rel = score_and_minimize(pose, ctx, max_iter=200, fixed_iterations=True)
    sio.assert_same_connections(rel, pose)
    bts = rel.packed_block_types.active_block_types
    for blk, ti in enumerate(rel.block_type_ind[0].tolist()):
        bt = bts[ti]
        if bt.base_name == "NRQ":
            p, pt = rel.inter_residue_connections[
                0, blk, bt.connection_to_cidx["down"]
            ].tolist()
            nb = bts[int(rel.block_type_ind[0, p])]
            a = int(rel.block_coord_offset[0, blk]) + bt.atom_to_idx["N1"]
            b = int(rel.block_coord_offset[0, p]) + int(nb.ordered_connection_atoms[pt])
            assert (
                abs(
                    np.linalg.norm(to_numpy(rel.coords[0, a] - rel.coords[0, b]))
                    - bond.x0
                )
                < 0.08
            )


def test_a_retinal_conformer_keeps_its_trans_double_bonds(monkeypatch, build_context):
    """4XXJ LYR: the generated conformer keeps the four declared trans double bonds."""
    from rdkit import Chem
    import tmol_core.ligand._rdkit_backend as conformers

    gen, orig = [], conformers._generate_coordinates

    def rec(smiles, seed):
        c = orig(smiles, seed)
        gen.append((smiles, np.array(c)))
        return c

    monkeypatch.setattr(conformers, "_generate_coordinates", rec)
    conformers._seeded_coordinates.cache_clear()
    _prep_ctx(build_context, _load("retinyl_lysine_4xxj.cif"))
    tors = []
    for smiles, xyz in gen:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        Chem.SetBondStereoFromDirections(mol)
        for b in mol.GetBonds():
            if b.GetStereo() == Chem.BondStereo.STEREOTRANS:
                a, d = b.GetStereoAtoms()
                p0, p1, p2, p3 = xyz[[a, b.GetBeginAtomIdx(), b.GetEndAtomIdx(), d]]
                ax = (p2 - p1) / np.linalg.norm(p2 - p1)
                u, v = p0 - p1, p3 - p2
                u, v = u - u.dot(ax) * ax, v - v.dot(ax) * ax
                tors.append(np.degrees(np.arctan2(np.cross(ax, u).dot(v), u.dot(v))))
    assert len(tors) == 4 and all(abs(t) > 160 for t in tors)


@pytest.mark.parametrize(
    "fixture,blocks,missing",
    [
        ("missing_ribose_oxygen_6dp5", 5, "O2'"),
        ("missing_sugar_carbon_7n5v", 2, "C2'"),
        ("retinyl_lysine_4xxj", 3, None),
        ("missing_proline_ring_7no8", 3, "CD"),
        ("orphan_hydrogen_9ewf", 1, None),
    ],
)
def test_random_cif_completion_and_relax(
    fixture, blocks, missing, build_context, build_pose, backend, api
):
    arr = _load(f"{fixture}.cif")
    if fixture == "orphan_hydrogen_9ewf":
        neighbors, _ = arr.bonds.get_all_bonds()
        assert ((arr.element == "H") & (neighbors[:, 0] < 0)).any()
    if missing:
        assert np.isnan(arr.coord[arr.atom_name == missing]).any()
    ctx = _prep_ctx(build_context, arr)
    pose = build_pose(arr, context=ctx)
    assert int((pose.block_type_ind >= 0).sum()) == blocks
    xyz, ts = to_numpy(pose.coords)[0], _types(pose)
    if fixture == "missing_proline_ring_7no8":
        bt = ts[0]
        assert bt.name == "PRO:nterm"
        nx = xyz[bt.atom_to_idx["N"]]
        assert all(
            0.9 < float(np.linalg.norm(xyz[bt.atom_to_idx[h]] - nx)) < 1.1
            for h in ("H2", "H3")
        )
    assert_all_source_connections(pose, arr)
    if missing:
        for bi, res in enumerate(struc.residue_iter(arr)):
            _assert_obs(
                xyz, ts[bi], int(pose.block_coord_offset[0, bi]), res, atol=1e-5
            )
    elif fixture == "retinyl_lysine_4xxj":
        assert ts[1].base_name == "LYR" and ts[1].properties.polymer.is_polymer
        assert any(
            {a, b} == {"NZ", "C1"} and o == "SINGLE" for a, b, o, _ in ts[1].bonds
        )
    else:
        bt, hv = ts[0], arr[arr.element != "H"]
        assert set(hv.atom_name) <= set(bt.atom_to_idx)
        hv = hv[_finite(hv)]
        assert_allclose(
            xyz[[bt.atom_to_idx[n] for n in hv.atom_name]],
            hv.coord,
            rtol=1.3e-6,
            atol=1e-5,
            equal_nan=False,
            strict=True,
        )
        assert {a.name for a in bt.atoms} == {
            n for a, b, *_ in bt.bonds for n in (a, b)
        }

    score_and_minimize(pose, ctx)
    sf = api.beta2016_score_function(
        device=pose.device, param_db=ctx.parameter_database
    )
    rel = api.fast_relax(
        pose,
        sf,
        minimizer=lambda cur, s, **kw: api.run_cart_min(
            cur, s, optimizer_kwargs={"max_iter": 100}
        ),
        num_repeats=1,
        schedule=[1.0],
    )
    sio.assert_same_connections(rel, pose)
    e, g = backend.score_and_grad(rel, sf)
    assert np.isfinite(e.sum()) and np.isfinite(g).all()
    if missing:
        rxyz = to_numpy(rel.coords)[0]
        for bi, bt in enumerate(_types(rel)):
            off = int(rel.block_coord_offset[0, bi])
            for a, b, *_ in bt.bonds:
                if missing in (a, b) and not (a.startswith("H") or b.startswith("H")):
                    pa, pb = (
                        rxyz[off + bt.atom_to_idx[a]],
                        rxyz[off + bt.atom_to_idx[b]],
                    )
                    assert 1.2 < float(np.linalg.norm(pa - pb)) < 1.8


def test_partial_sugar_rings_construct_score_and_minimize(build_context, build_pose):
    """Partial MAN sugar rings rebuild with ideal distances, chirality, and finite min."""
    from rdkit import Chem
    from tmol_core.ligand._conjugate_model import _capped_conjugate_models

    arr = _load("partial_sugar_rings_2msb.cif.zst")
    sugars = [
        r for r in struc.residue_iter(arr) if r.res_name[0] in ("NAG", "BMA", "MAN")
    ]
    part = sugars[-1]
    assert part.res_name[0] == "MAN" and set(part.atom_name[_finite(part)]) == {"C1"}
    assert set(part.atom_name) == set("C1 C2 C3 C4 C5 C6 O2 O3 O4 O5 O6".split())
    bonds = {
        frozenset((str(part.atom_name[a]), str(part.atom_name[b])))
        for a, b, _ in part.bonds.as_array()
    }
    rn = ("C1", "C2", "C3", "C4", "C5", "O5", "C1")
    assert all(frozenset(p) in bonds for p in zip(rn[:-1], rn[1:]))
    tpl = arr._custom_ccd_registry["MAN"]
    stereo = dict(zip(tpl.atom_name, tpl.stereo))
    assert [stereo[n] for n in rn[:5]] == list("SSSSR")
    tpl0 = tpl.copy()
    arr = _strip_mw(arr, elements=("CA",))
    sup = arr.coord.copy()
    ctx = _prep_ctx(build_context, arr)
    st = struc.get_residue_starts(arr, add_exclusive_stop=True)
    last = max(i for i in range(len(st) - 1) if arr.res_name[st[i]] == "MAN")
    ctrs = {i for i in range(st[last], st[last + 1]) if arr.atom_name[i] in rn[:5]}
    seen = set()
    for m in _capped_conjugate_models(arr, ctx.parameter_database.chemical):
        for loc, si in enumerate(m.source_atom_indices):
            if si in ctrs:
                assert (
                    m.molecule.GetAtomWithIdx(loc).GetChiralTag()
                    != Chem.ChiralType.CHI_UNSPECIFIED
                )
                seen.add(si)
    assert seen == ctrs and tpl.equal_annotations(tpl0)
    assert_array_equal(tpl.coord, tpl0.coord)

    pose = build_pose(arr, context=ctx)
    assert_array_equal(arr.coord, sup)
    pkeys = {
        (str(r.chain_id[0]), int(r.res_id[0]))
        for r in sugars
        if not np.isfinite(r.coord[r.element != "H"]).all()
    }
    assert len(pkeys) == 2
    pbt = pose.packed_block_types
    coords, tys, offs, is_h = map(
        to_numpy,
        (
            pose.coords,
            pose.block_type_ind,
            pose.block_coord_offset,
            pbt.atom_is_hydrogen,
        ),
    )
    chs, rids = pose.pdb_info.chain_labels[0], pose.pdb_info.residue_labels[0]
    pblks = [
        bi
        for bi, ti in enumerate(tys[0].tolist())
        if ti >= 0 and (str(chs[bi]), int(rids[bi])) in pkeys
    ]
    assert len(pblks) == 2
    for bi in pblks:
        ti = int(tys[0, bi])
        bt, off = pbt.active_block_types[ti], int(offs[0, bi])
        ring = [bt.atom_to_idx[n] for n in rn[:6]]
        ideal = np.asarray(bt.ideal_coords[bt.at_to_icoor_ind], np.float32)
        xyz = coords[0, off : off + bt.n_atoms]
        assert_allclose(
            np.linalg.norm(xyz[ring, None, :] - xyz[None, ring, :], axis=-1),
            np.linalg.norm(ideal[ring, None, :] - ideal[None, ring, :], axis=-1),
            atol=1e-4,
            rtol=1e-5,
        )
        for a in range(bt.n_atoms):
            hv = _hv_nbrs(bt, is_h[ti], a)
            if len(hv) == 3 and abs(bef := float(_hand(ideal, a, hv))) > 0.1:
                assert bef * float(_hand(xyz, a, hv)) > 0

    _, mp = score_and_minimize(pose, ctx, max_iter=100)
    assert np.isfinite(to_numpy(mp.coords)[to_numpy(mp.real_atoms)]).all()
