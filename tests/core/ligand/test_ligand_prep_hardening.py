"""Regression tests for ligand preparation and tensor store hardening (T9-W7)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace as _NS

import attr
from atomworks.io.utils import ccd
import biotite.structure as struc
import numpy as np
import pytest
from rdkit import Chem

from tests.data import data_path
from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.io import atom_array_from_file
from tmol_core.io.canonical_ordering import CanonicalOrdering
from tmol_core.ligand import (
    LigandPreparationError,
    _detect as det,
    prepare_ligands,
)
from tmol_core.ligand._atom_typing import AtomTypeAssignment as _ATA, _modify_polar_c
from tmol_core.ligand._conjugation_patches import _declared_heavy_leaving_groups as _lg
from tmol_core.ligand._polymer_profile import (
    _alpha_profile,
    _chain_end_candidates,
    _displaced_atoms,
)
from tmol_core.scoring.tensor_store import BaseEnergyTensorStoreWriter as _Writer

_CHEMDB = default_patched_chemical_database()
_CO = CanonicalOrdering.from_chemdb(_CHEMDB)
_PROB = partial(det._residue_chemistry_problem, covalently_linked=False)
_MOL2 = (
    "@<TRIPOS>MOLECULE\nmethane\n 5 4 1 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n"
    "1 C1 0 0 0 C.3 1 <1> 0\n2 H1 1.09 0 0 H 1 <1> 0\n3 H2 -0.36 1.03 0 H 1 <1> 0\n"
    "4 H3 -0.36 -0.51 0.89 H 1 <1> 0\n5 H4 -0.36 -0.51 -0.89 H 1 <1> 0\n"
    "@<TRIPOS>BOND\n1 1 2 1\n2 1 3 1\n3 1 4 1\n4 1 5 1\n"
)


def _plain(arr: struc.AtomArray) -> struc.AtomArray:
    out = struc.AtomArray(len(arr))
    out.coord, out.bonds = arr.coord.copy(), arr.bonds.copy()
    for c in "atom_name element res_name chain_id res_id ins_code hetero".split():
        out.set_annotation(c, arr.get_annotation(c).copy())
    return out


def _atoms(names, elems, res="X01", bonds=(), xyz=None, rids=None, reg=None, **anns):
    an = names.split() if isinstance(names, str) else list(names)
    el = elems.split() if isinstance(elems, str) else list(elems)
    arr = struc.AtomArray(n := len(an))
    arr.atom_name, arr.element = np.array(an, "U6"), np.array(el, "U2")
    rn = [res] * n if isinstance(res, str) else res
    arr.res_name, arr.chain_id = np.array(rn, "U6"), np.full(n, "A", "U2")
    arr.res_id = np.ones(n, "i4") if rids is None else np.array(rids, "i4")
    arr.coord = np.zeros((n, 3), "f4") if xyz is None else np.array(xyz, "f4")
    if bonds:
        arr.bonds = struc.BondList(n, np.array(bonds, "i4"))
    for k, v in anns.items():
        arr.set_annotation("is_leaving_atom" if k == "lv" else k, np.asarray(v))
    if reg is not None:
        arr._custom_ccd_registry = reg
    return arr


def _linked(rns, sites, a=("C1", "C2"), reg=None):
    nm, el, rs, ri, bd = [], [], [], [], []
    for k, (rn, s) in enumerate(zip(rns, sites)):
        o = 4 * k
        nm, el = nm + [*a, "SG", "CB"], el + ["C", "C", "S", "C"]
        rs, ri = rs + [rn, rn, "CYS", "CYS"], ri + [2 * k + 1] * 2 + [2 * k + 2] * 2
        bd += [[o, o + 1, 1], [o + s, o + 2, 1], [o + 2, o + 3, 1]]
    return _atoms(nm, el, rs, bd, rids=ri, reg=reg)


def _tpl3(c2="C2", lv="O2", site=1):
    b = [[0, 1, 1], [site, 2, 1]]
    return _atoms(["C1", c2, lv], "C C O", "X01", b, lv=[0, 0, 1])


def _bundled_ccd(code: str) -> struc.AtomArray:
    return ccd.atom_array_from_bundled_ccd_code(code, ccd_mirror_path=None)


def _rename_atoms(arr: struc.AtomArray, mapping: dict) -> struc.AtomArray:
    out = arr.copy()
    names = [
        mapping.get(k, mapping.get(str(n), str(n))) for k, n in enumerate(out.atom_name)
    ]
    out.atom_name = np.array(names, dtype="U6")
    return out


def _with_custom_ccd(arr: struc.AtomArray, key: str, tpl: struc.AtomArray):
    out = arr.copy()
    out._custom_ccd_registry = {key: tpl}
    return out


def _idx(arr: struc.AtomArray, name: str) -> int:
    return int(np.flatnonzero(arr.atom_name == name)[0])


def _with_coord(arr: struc.AtomArray, names, val=np.nan) -> struc.AtomArray:
    out = arr.copy()
    out.coord[np.isin(out.atom_name, names)] = val
    return out


def _assert_resolved_close(obs: struc.AtomArray, code: str, expected, *, atol=1e-3):
    out = det._with_resolved_coordinates(obs, code)
    assert out is not None and np.isfinite(out.coord).all()
    np.testing.assert_allclose(out.coord, expected, atol=atol)
    return out


def _assert_unresolved(obs: struc.AtomArray, code: str = "B3K", tpl=None, key=" b3k "):
    src = obs if tpl is None else _with_custom_ccd(obs, key, tpl)
    assert det._with_resolved_coordinates(src, code) is None


def _swap_cb_cg(arr: struc.AtomArray) -> struc.AtomArray:
    return _rename_atoms(arr, {"CG": "CB", "CB": "CG"})


_B3K_TAIL = ("CD", "CE", "CF", "NZ")


def test_plain_atom_array_custom_ccd_detection_and_isolation() -> None:
    arr = atom_array_from_file(data_path("cif", "184l__1__1.A__1.E.cif"))
    plain, lig = _plain(arr), np.flatnonzero(arr.res_name == "I4B")
    reg, detect = arr._custom_ccd_registry, det._detect_nonstandard_residues
    dropped = plain[np.arange(len(plain)) != lig[0]]
    dropped._custom_ccd_registry = dict(reg)
    i4b = next(d for d in detect(dropped, _CO) if d.res_name == "I4B")
    assert i4b.chemistry_problem == "I4B: missing declared heavy atoms: C1"
    assert i4b.atom_array._custom_ccd_registry is not dropped._custom_ccd_registry
    sub = _plain(arr[lig])[1:]
    sub.res_name, parent = np.full(len(sub), " i4b ", "U5"), sub.copy()
    parent._custom_ccd_registry = {"I4B": reg["I4B"]}
    assert "C1" in (_PROB(parent, sub) or "")
    plain.res_name, tpl = plain.res_name.astype("U5"), reg["I4B"].copy()
    plain.res_name[lig], plain.coord[lig[-1]], tpl.res_name[:] = " Z99 ", np.nan, "Z99"
    plain._custom_ccd_registry = {" z99 ": tpl}
    z99 = next(d for d in detect(plain, _CO) if d.res_name == "Z99")
    res = det._with_resolved_coordinates(z99.atom_array, z99.res_name)
    assert res is not None and np.isfinite(res.coord).all()
    assert res._custom_ccd_registry is not z99.atom_array._custom_ccd_registry
    del z99.atom_array._custom_ccd_registry[" z99 "], res._custom_ccd_registry[" z99 "]
    assert " z99 " in plain._custom_ccd_registry
    plain._custom_ccd_registry = None
    assert not any(k[0] == "Z99" for k in _lg(plain, _CHEMDB))


def test_custom_ccd_lookup_displaced_and_padded_leaving_groups() -> None:
    b = [[0, 1, 1], [1, 2, 1], [2, 3, 2], [2, 4, 1], [2, 5, 1]]
    t = _atoms("N CA C O OXT O2", "N C C O O O", "XAA", b, lv=[0, 0, 0, 0, 1, 0])
    res = _atoms("N CA C O OXT O2", "N C C O O O", " xaa ", b, reg={"XAA": t})
    assert _displaced_atoms(res, _alpha_profile(_CHEMDB)) == {"OXT"}
    g0 = _lg(_linked([" x01 "], [1], reg={"X01": _tpl3()}), _CHEMDB)
    assert g0[("x01", "C2")] == {"O2"}
    ta = _atoms("C1 C2", "C C", xyz=[[0, 0, 0], [1.5, 0, 0]])
    tb, look = ta.copy(), det._lookup_custom_ccd_template
    reg = {"X01": ta, " X01 ": tb}
    assert look(reg, "X01") is ta and look(reg, " X01 ") is tb
    with pytest.raises(ValueError, match="Ambiguous custom CCD template"):
        look(reg, "x01")
    assert look({1: ta}, "1") is None and look({1: ta}, 1) is ta
    for pairs in ([(1, ta), ("1", tb)], [("1", tb), (1, ta)]):
        assert look(dict(pairs), " 1 ") is tb
    msgs = []
    for pairs in ([("1", ta), (" 1 ", tb)], [(" 1 ", tb), ("1", ta)]):
        with pytest.raises(ValueError, match="Ambiguous custom CCD template") as exc:
            look(dict(pairs), "  1  ")
        msgs.append(str(exc.value))
    assert msgs[0] == msgs[1] and "' 1 ', '1'" in msgs[0]
    obs = ta.copy()
    obs.coord[1], obs._custom_ccd_registry = np.nan, {" X01 ": ta, " x01 ": tb}
    with pytest.raises(ValueError, match="Ambiguous custom CCD template"):
        det._with_resolved_coordinates(obs, "X01")
    b2 = [[0, 1, 1], [1, 2, 1], [0, 3, 1], [3, 4, 1]]
    an5 = ["C1", " C2 ", "O2", "C2", "O3"]
    t_b = _atoms(an5, "C C O C O", "X01", b2, lv=[0, 0, 1, 0, 1])
    for tpl, key in (
        (_tpl3(" C2 "), ("X01", "C2")),
        (t_b, ("X01", " C2 ")),
        (_tpl3("C2"), ("X01", "C2")),
    ):
        g = _lg(_linked(["X01"], [1], ("C1", " C2 "), reg={"X01": tpl}), _CHEMDB)
        assert g[key] == {"O2"}
    b4 = [[0, 1, 1], [1, 2, 2], [1, 3, 1]]
    rns, b6 = ["X01"] * 4 + ["CYS"] * 2, b4 + [[1, 4, 1], [4, 5, 1]]
    ri = [1, 1, 1, 1, 2, 2]
    for kw in ({"lv": [0, 0, 0, 1]}, {}):
        tpl = _atoms("C1 C2 O1 O2", "C C O O", "X01", b4, **kw)
        for c2, o2 in (("C2", "O2"), (" C2 ", " O2 ")):
            an6 = ["C1", c2, "O1", o2, "SG", "CB"]
            obs2 = _atoms(an6, "C C O O S C", rns, b6, rids=ri, reg={"X01": tpl})
            assert _lg(obs2, _CHEMDB)[("X01", "C2")] == frozenset()


@pytest.mark.parametrize("order", [("X01", " X01 "), (" X01 ", "X01")])
def test_leaving_groups_distinct_padded_templates(order: tuple[str, str]) -> None:
    rc = {"X01": _tpl3("C2", "O2", 1), " X01 ": _tpl3("C2", "O3", 1)}
    with pytest.raises(ValueError, match="Incompatible declared leaving groups"):
        _lg(_linked(order, [1, 1], reg=rc), _CHEMDB)
    sites = {"X01": 0, " X01 ": 1}
    rd = {"X01": _tpl3("C2", "O2", 0), " X01 ": _tpl3("C2", "O3", 1)}
    g = _lg(_linked(order, [sites[order[0]], sites[order[1]]], reg=rd), _CHEMDB)
    assert g[("X01", "C1")] == {"O2"} and g[("X01", "C2")] == {"O3"}


@pytest.mark.parametrize("order", [(" x01 ", "x01"), ("x01", " x01 ")])
@pytest.mark.parametrize("k2", [" X01 ", "x01"])
@pytest.mark.parametrize("rids", [[1, 2], [1, 1]])
def test_mixed_residue_spellings_reject_ambiguous_types(order, k2, rids) -> None:
    exp = {" x01 ": "NON-POLYMER", k2: "L-PEPTIDE LINKING"}
    arr = _atoms("C1 C2", "C C", list(order), rids=rids)
    with pytest.raises(ValueError, match="Conflicting explicit chem_comp_type"):
        det._detect_nonstandard_residues(arr, _CO, chem_comp_types=exp)
    ok = det._detect_nonstandard_residues(arr, _CO, {" x01 ": "NON-POLYMER"})
    assert [(d.res_name, d.component_type) for d in ok] == [("x01", "NON-POLYMER")]


@pytest.mark.parametrize("rids", [[1, 1], [1, 2]])
@pytest.mark.parametrize("bonds", [(), ((0, 1, 1),)])
def test_mixed_residue_spellings_reject_conflicting_templates(rids, bonds) -> None:
    reg = {" x01 ": _atoms("C1 C2", "C C"), "x01": _atoms("C1 C2 O2", "C C O")}
    conflict = "Conflicting custom CCD templates"
    msgs = []
    for order in ([" x01 ", "x01"], ["x01", " x01 "]):
        arr = _atoms("C1 C2", "C C", order, bonds=bonds, rids=rids, reg=reg)
        with pytest.raises(ValueError, match=conflict) as exc:
            det._detect_nonstandard_residues(arr, _CO)
        msgs.append(str(exc.value))
        if rids == [1, 1]:
            for linked in (False, True):
                with pytest.raises(ValueError, match=conflict):
                    det._residue_chemistry_problem(arr, arr, covalently_linked=linked)
            miss = arr.copy()
            miss.coord[1], miss._custom_ccd_registry = np.nan, reg
            for code in (order[0], "x01", "X01"):
                with pytest.raises(ValueError, match=conflict):
                    det._with_resolved_coordinates(miss, code)
    assert msgs[0] == msgs[1]


@pytest.mark.parametrize(
    "bad_lv",
    [
        np.array([0, 0, 2], "i8"),
        np.array([0, 0, 1], "timedelta64[D]"),
        np.array([[False], [False], [True]]),
    ],
)
def test_leaving_group_consumers_reject_invalid_annotations(bad_lv) -> None:
    tpl = _atoms("C1 C2 O2", "C C O", "X01", [[0, 1, 1], [1, 2, 1]], lv=bad_lv)
    with pytest.raises(ValueError, match="is_leaving_atom"):
        _lg(_linked(["X01"], [1], reg={" x01 ": tpl}), _CHEMDB)
    b = [[0, 1, 1], [1, 2, 1], [2, 3, 2], [2, 4, 1], [2, 5, 1]]
    pad = np.zeros((3, 1), bool) if bad_lv.ndim > 1 else np.zeros(3, bad_lv.dtype)
    t6 = _atoms(
        "N CA C O OXT O2", "N C C O O O", "XAA", b, lv=np.concatenate([pad, bad_lv])
    )
    res = _atoms("N CA C O OXT O2", "N C C O O O", " xaa ", b, reg={" xaa ": t6})
    with pytest.raises(ValueError, match="is_leaving_atom"):
        _displaced_atoms(res, _alpha_profile(_CHEMDB))


def test_component_types_override_priority_and_nonstring_keys() -> None:
    comp_t, get_t = det._component_types_from_annotations, det._get_chem_comp_type
    arr = _atoms("C1 C2", "C C", "LIG", chem_comp_type=["NON-POLYMER", "OTHER"])
    assert get_t("LIG", comp_t(arr, {" lig ": "non-polymer"})) == "NON-POLYMER"
    d_arr = _atoms("C1 C1", "C C", [" x01 ", " X01 "], rids=[1, 2])
    exp0 = {" x01 ": "NON-POLYMER", " X01 ": "L-PEPTIDE LINKING"}
    out = det._detect_nonstandard_residues(d_arr, _CO, exp0)
    want = [("x01", "NON-POLYMER"), ("X01", "L-PEPTIDE LINKING")]
    assert [(d.res_name, d.component_type) for d in out] == want
    kv = [(1, "NON-POLYMER"), ("1", "L-PEPTIDE LINKING")]
    for exp in (dict(kv), dict(reversed(kv))):
        m = comp_t(_atoms("C1", "C", "1"), exp)
        assert m[1] == "NON-POLYMER" and m["1"] == "L-PEPTIDE LINKING"
        assert get_t("1", m) == get_t(" 1 ", m) == "L-PEPTIDE LINKING"
    assert get_t("1", {1: "NON-POLYMER"}) is None


def test_chemistry_guards_polar_c_and_mol2_empty_res_name() -> None:
    mol = Chem.MolFromSmiles("CS(=O)C")
    by_z = {a.GetAtomicNum(): a.GetIdx() for a in mol.GetAtoms()}
    a = [_ATA("O1", "OG2", "O", by_z[8]), _ATA("S1", "SG3", "S", by_z[16])]
    assert {x.index: x.atom_type for x in _modify_polar_c(a, mol)}[by_z[8]] == "OS2"
    reg0 = {"Clx": _atoms("CL", "Cl", "Clx", charge=[-1])}
    src = {"tmol_source_formal_charge": ["0"]}
    cl = _atoms("CL", "Cl", "Clx", reg=reg0, charge=[0], **src)
    assert "declares -1" in (_PROB(cl, cl) or "")
    t_nan = _atoms("CL", "Cl", "Clx", charge=np.array([np.nan], "f4"))
    for reg_tpl in (_atoms("CL", "Cl", "Clx"), t_nan):
        cl._custom_ccd_registry = {"Clx": reg_tpl}
        msg = _PROB(cl, cl)
        assert msg is not None and "CCD component definition declares" not in msg
    t_nan.set_annotation("tmol_formal_charge_specified", np.array([False]))
    assert "unspecified" in (_PROB(t_nan, t_nan) or "")
    obs = _atoms("C1 O1", "C O", "ZTR", reg={"ZTR": _atoms("C1 O1 T1", "C O T", "ZTR")})
    assert _PROB(obs, obs) is None
    t_int = _atoms("C1 C2 C3 O2", "C C C O", "ZLV", lv=np.array([0, 0, 0, 1], "i8"))
    o_int = _atoms("C1 C2 C3", "C C C", "ZLV", reg={"ZLV": t_int})
    assert _PROB(o_int, o_int) is None
    assert "C3" in (_PROB(o_int, _atoms("C1 C2", "C C", "ZLV")) or "")
    for bad_lv in (
        np.array([0, 2, 0, 1], "i8"),
        np.array([0.0, 0.0, 0.0, 1.0], "f4"),
        np.array([0, 0, 0, 1], "timedelta64[D]"),
        np.array([[False], [False], [False], [True]]),
        np.array(["0", "0", "0", "1"]),
    ):
        o_int._custom_ccd_registry = {
            "ZLV": _atoms("C1 C2 C3 O2", "C C C O", "ZLV", lv=bad_lv)
        }
        with pytest.raises(ValueError, match="is_leaving_atom"):
            _PROB(o_int, o_int)
    info = det._nonstandard_residue_info_from_mol2_block(_MOL2, res_name="")
    assert info.res_name == "" and info.atom_array.res_name.tolist() == [""] * 5


def test_resolved_coordinates_thread_safe_and_no_deadlock(monkeypatch) -> None:
    xyz = [[0, 0, 0], [1.5, 0, 0], [0, 1.5, 0], [0, 0, 1.4]]
    b3 = [[0, 1, 1], [0, 2, 1], [0, 3, 1]]
    tp = _atoms("C1 C2 C3 O4", "C C C O", "XZZ99", b3, xyz)
    tn, op, on = tp.copy(), tp.copy(), tp.copy()
    tn.coord[3, 2], op.coord[3], on.coord[3] = -1.4, np.nan, np.nan
    op._custom_ccd_registry, on._custom_ccd_registry = {" XZZ99 ": tp}, {" xzz99 ": tn}
    monkeypatch.setattr(ccd, "custom_ccd_residues", pytest.fail)
    orig, prior = det._fit_missing_coordinates, set(ccd._ccd_registry)
    bar, done = threading.Barrier(3), threading.Event()
    resolve = det._with_resolved_coordinates

    def _fit(*a, **k):
        bar.wait(5.0)
        done.wait(5.0)
        return orig(*a, **k)

    def _reader():
        try:
            bar.wait(5.0)
            assert "XZZ99" not in ccd._ccd_registry
        finally:
            done.set()

    monkeypatch.setattr(det, "_fit_missing_coordinates", _fit)
    with ThreadPoolExecutor(3) as pool:
        f1 = pool.submit(resolve, op, "XZZ99")
        f2, f3 = pool.submit(resolve, on, "XZZ99"), pool.submit(_reader)
        rp, rn, _ = f1.result(10.0), f2.result(10.0), f3.result(10.0)
    assert set(ccd._ccd_registry) == prior
    np.testing.assert_allclose(rp.coord[3], [0, 0, 1.4], atol=1e-5)
    np.testing.assert_allclose(rn.coord[3], [0, 0, -1.4], atol=1e-5)

    monkeypatch.setattr(det, "_fit_missing_coordinates", orig)
    ala = _bundled_ccd("ALA")
    cb = _idx(ala, "CB")
    tpl_ala, oa, ob = ala.copy(), ala.copy(), ala.copy()
    tpl_ala.coord[cb] = oa.coord[cb] = ob.coord[cb] = np.nan
    oa._custom_ccd_registry = {"ALA": tpl_ala}
    held, b_done = threading.Event(), threading.Event()

    def _ta():
        with ccd._ccd_registry_lock:
            held.set()
            r = resolve(oa, "ALA")
            assert b_done.wait(5.0)
            return r

    def _tb():
        try:
            assert held.wait(5.0)
            return resolve(ob, "ALA")
        finally:
            b_done.set()

    with ThreadPoolExecutor(2) as pool:
        ra, rb = [f.result(10.0) for f in (pool.submit(_ta), pool.submit(_tb))]
    assert np.isfinite(ra.coord).all() and np.isfinite(rb.coord).all()
    assert np.isnan(tpl_ala.coord[cb]).all()
    ca = _idx(ala, "CA")
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "f4")
    t_tr = ala.copy()
    t_tr.coord = t_tr.coord @ rot.T + np.array([100.0, -25.0, 10.0], "f4")
    want_cb, t_tr.coord[cb] = t_tr.coord[cb].copy(), np.nan

    def _check_ala(obs, i_ca=None, i_cb=None):
        res = resolve(obs, "ALA")
        assert res is not None and np.isfinite(res.coord).all()
        if i_ca is None:
            i_ca, i_cb = _idx(res, "CA"), _idx(res, "CB")
        np.testing.assert_allclose(res.coord[i_cb], want_cb, atol=1e-4)
        assert np.isclose(
            np.linalg.norm(res.coord[i_ca] - res.coord[i_cb]), 1.5294, atol=1e-3
        )

    _check_ala(_with_custom_ccd(t_tr, " ala ", t_tr), ca, cb)
    for h_name in ("HXT", "HB1"):
        t_hx = _rename_atoms(t_tr, {_idx(ala, h_name): "HX"})
        _check_ala(_with_custom_ccd(t_hx[t_hx.element != "H"], " ala ", t_hx))


@pytest.mark.parametrize(
    "mode",
    [
        "single_finite_ca",
        "padded_cd",
        "empty_bonds",
        "padded_obs_translated",
        "duplicate_padded_cd",
        "missing_cd_row",
        "inf_coords",
        "missing_cg_cd_bond",
    ],
)
def test_with_resolved_coordinates_b3k_template_fallbacks(mode: str) -> None:
    base = _bundled_ccd("B3K")
    obs, tpl = _with_coord(base, _B3K_TAIL), base.copy()
    if mode in ("single_finite_ca", "inf_coords"):
        tpl.coord[tpl.atom_name != "CA"] = np.nan if mode[0] == "s" else np.inf
    elif mode == "padded_cd":
        tpl = _rename_atoms(tpl, {"CD": " CD "})
    elif mode == "empty_bonds":
        tpl.bonds = struc.BondList(len(tpl))
    elif mode == "padded_obs_translated":
        obs.atom_name = np.array([f" {n} " for n in obs.atom_name], dtype="U6")
        tpl = _with_coord(tpl, ["CD"])
        tpl.coord = tpl.coord + np.array([100.0, 0.0, 0.0])
    elif mode == "duplicate_padded_cd":
        tpl = _rename_atoms(tpl, {"HXT": " CD "})
    elif mode == "missing_cd_row":
        tpl = tpl[tpl.atom_name != "CD"]
    else:
        pair = {_idx(tpl, "CG"), _idx(tpl, "CD")}
        keep = [r for r in tpl.bonds.as_array() if {int(r[0]), int(r[1])} != pair]
        tpl.bonds = struc.BondList(len(tpl), np.asarray(keep, dtype=np.uint32))
    _assert_resolved_close(_with_custom_ccd(obs, " b3k ", tpl), "B3K", base.coord)


def test_with_resolved_coordinates_topology_element_and_nonfinite_guards() -> None:
    base = _bundled_ccd("B3K")
    swapped = _swap_cb_cg(base)
    obs_sw = _with_coord(swapped, _B3K_TAIL)
    for tpl in (
        _with_coord(swapped, ["CD"]),
        swapped[swapped.atom_name != "CD"].copy(),
        None,
        base[base.atom_name != "HXT"].copy(),
    ):
        _assert_unresolved(obs_sw, "B3K", tpl)
    # Element mismatch with empty template bonds is rejected.
    tpl_el = _with_coord(base, ["CD"])
    tpl_el.bonds, tpl_el.element[tpl_el.atom_name == "CD"] = (
        struc.BondList(len(tpl_el)),
        "O",
    )
    _assert_unresolved(_with_coord(base, _B3K_TAIL), "B3K", tpl_el)
    # Observed infinite coordinates are treated as unresolved and fitted cleanly.
    _assert_resolved_close(_with_coord(base, ["CD"], np.inf), "B3K", base.coord)
    # Element-disambiguated padded names ("CD " carbon vs " CD " hydrogen) must not raise.
    tpl_pad = _rename_atoms(
        base, {"CD": "CD ", int(np.flatnonzero(base.element == "H")[0]): " CD "}
    )
    _assert_resolved_close(
        _with_custom_ccd(_with_coord(base, ["CE"]), " b3k ", tpl_pad), "B3K", base.coord
    )
    # Claimed exact carbon "C1" and dual stripped matches must not mask exact-name element conflict
    # (preserving X01 template A -> B -> A transition order).
    xyz5 = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    b5 = [[0, 1, 1], [0, 2, 1], [2, 3, 1], [2, 4, 1]]
    b5_rev = [[0, 1, 1], [1, 2, 1], [2, 3, 1], [2, 4, 1]]
    xyz5_rev = [xyz5[1], xyz5[0], *xyz5[2:]]
    tpl_cl = _atoms(["C1", " C1 ", "N", "C2", "F"], "C O N C F", "X01", b5, xyz=xyz5)
    tpl_ex = _atoms(
        "C1 N C2 H",
        "C N C H",
        "X01",
        [[0, 1, 1], [1, 2, 1], [0, 3, 1]],
        xyz=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1.09]],
    )
    for an_d, el_d, b_d, xyz_d, tpl_d in (
        (["C1", "C1 ", "N", "C2", "F"], "C C N C F", b5, xyz5, tpl_cl),
        (
            ["C1", "C1 ", "N", "C2", "H"],
            "O C N C H",
            [[0, 1, 1], [1, 2, 1], [2, 3, 1], [0, 4, 1]],
            [[2, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0], [np.nan] * 3],
            tpl_ex,
        ),
        (["C1 ", "C1", "N", "C2", "F"], "C O N C F", b5, xyz5, tpl_cl),
        (["C1", "C1 ", "N", "C2", "F"], "O C N C F", b5_rev, xyz5_rev, tpl_cl),
    ):
        obs_d = _atoms(an_d, el_d, "X01", b_d, xyz=xyz_d, reg={"X01": tpl_d})
        obs_d.coord[4] = np.nan
        _assert_unresolved(obs_d, "X01")
    ala = _bundled_ccd("ALA")
    ala_h = ala[ala.element != "H"].copy()
    cb_i, o_i, oxt_i = (_idx(ala_h, n) for n in ("CB", "O", "OXT"))
    ala_tpl = _rename_atoms(ala_h, {cb_i: "C1", o_i: " C1 "})
    ala_obs = _rename_atoms(ala_h, {cb_i: "C1 ", o_i: "C1"})
    ala_obs.coord[oxt_i] = np.nan
    ala_obs._custom_ccd_registry = {"ALA": ala_tpl}
    _assert_unresolved(ala_obs, "ALA")
    perm = list(range(len(ala_obs)))
    perm[cb_i], perm[o_i] = perm[o_i], perm[cb_i]
    _assert_unresolved(ala_obs[perm], "ALA", ala_tpl, "ALA")


def test_atom_name_matching_one_to_one_and_conjugation_batch_resolution() -> None:
    base = _bundled_ccd("B3K")
    # 1. Strictly 1-to-1 matching rejects duplicate source names and duplicate template elements.
    assert det._match_atom_names(["C1", "C1"], ["C1"], ["C", "C"], ["C"]) == [
        None,
        None,
    ]
    _assert_unresolved(
        _with_coord(_rename_atoms(base, {"CE": "CD"}), ["CD"]), "B3K", base.copy()
    )
    r_one = _atoms(
        ["C1"], ["C"], reg={"X01": _atoms(["C1", "C1"], ["C", "O"])}, charge=[1]
    )
    assert "missing declared heavy atoms: C1" in (_PROB(r_one, r_one) or "")
    # 2. Exact match claims its destination before stripped resolution (chemistry + coord fit).
    t_chem = _atoms(["C1", " C1 "], ["C", "C"])
    r_ok = _atoms(["C1", "C1 "], ["C", "C"], reg={"X01": t_chem})
    assert _PROB(r_ok, r_ok) is None
    r_bad_el = _atoms(["C1", " C1 "], ["O", "C"], reg={"X01": t_chem})
    assert "C1" in (_PROB(r_bad_el, r_bad_el) or "")
    obs2 = _with_coord(_rename_atoms(base, {"H": " CD "}), _B3K_TAIL)
    _assert_resolved_close(
        _with_custom_ccd(obs2, " b3k ", _rename_atoms(base, {"H": "CD "})),
        "B3K",
        base.coord,
    )
    # 3. _declared_heavy_leaving_groups preserves distinct padded site identities and skips unmatched duplicates.
    tpl_conj = _atoms(
        ["C2", " C2 ", "O1"],
        "C C O",
        "X01",
        [[0, 1, 1], [1, 2, 1]],
        lv=[False, False, True],
    )
    obs_conj = _atoms(
        ["C2", "C2 ", "N1", "N2"],
        "C C N N",
        ["X01", "X01", "X02", "X03"],
        [[0, 1, 1], [1, 2, 1], [0, 3, 1]],
        rids=[1, 1, 2, 3],
        reg={"X01": tpl_conj},
    )
    chemdb = _NS(residues=(), atom_types=())
    assert _lg(obs_conj, chemdb) == {
        ("X01", "C2"): frozenset(),
        ("X01", " C2 "): frozenset({"O1"}),
    }
    obs_dup_conj = _atoms(
        "C1 C2 C2 N1",
        "C C C N",
        ["X01", "X01", "X01", "X02"],
        [[0, 1, 1], [1, 2, 1], [2, 3, 1]],
        rids=[1, 1, 1, 2],
        reg={"X01": _tpl3("C2", "O2", 1)},
    )
    assert _lg(obs_dup_conj, chemdb) == {}


def test_prepare_ligands_tripeptide_rejects_swapped_custom_template() -> None:
    from tests.core.ligand.test_ligand_entry_paths import _core_param_db

    base, ala = _bundled_ccd("B3K"), _bundled_ccd("ALA")

    def _piece(src, drop, rid, dx=0.0):
        out = src[~np.isin(src.atom_name, drop)].copy()
        out.res_id[:] = rid
        if dx:
            out.coord = out.coord + np.array([dx, 0.0, 0.0])
        return out

    ala1, ala3 = _piece(ala, ["OXT", "HXT"], 1), _piece(ala, ["H2"], 3, 10.0)
    b3k_in = _with_coord(_piece(base, ["OXT", "HXT", "H2"], 2, 5.0), _B3K_TAIL)

    def _tripeptide(mid: struc.AtomArray, tpl: struc.AtomArray) -> struc.AtomArray:
        poly = struc.concatenate([ala1, mid, ala3])
        poly.chain_id[:] = "A"
        for r1, r2 in ((1, 2), (2, 3)):
            c_i = int(np.flatnonzero((poly.res_id == r1) & (poly.atom_name == "C"))[0])
            n_i = int(np.flatnonzero((poly.res_id == r2) & (poly.atom_name == "N"))[0])
            poly.bonds.add_bond(c_i, n_i, struc.BondType.SINGLE)
        poly._custom_ccd_registry = {" b3k ": tpl}
        return poly

    base_db = _core_param_db()
    pdb_db = attr.evolve(
        base_db, scoring=attr.evolve(base_db.scoring, dun=_NS(dun_lookup=()))
    )
    mid_sw = _swap_cb_cg(b3k_in)
    for bad_tpl in (
        _with_coord(_swap_cb_cg(base), ["CD"]),
        base[base.atom_name != "HXT"].copy(),
    ):
        with pytest.raises(LigandPreparationError, match="unresolved"):
            prepare_ligands(_tripeptide(mid_sw, bad_tpl), param_db=pdb_db)
    new_db, _ = prepare_ligands(
        _tripeptide(b3k_in, _with_coord(base, ["CD"], np.inf)), param_db=pdb_db
    )
    assert any(r.name == "B3K" for r in new_db.chemical.residues)


@pytest.mark.parametrize(
    ("names", "bonds", "want"),
    [
        ("N C N", [[0, 1, 2], [1, 2, 2]], ["N"]),
        ("N1 C N2", [[0, 1, 2], [1, 2, 2]], ["N1", "N2"]),
        ("N C", [[0, 1, 3]], None),
    ],
)
def test_chain_end_candidates_preserves_duplicate_name_bond_multiplicity(
    names: str, bonds: list[list[int]], want: list[str] | None
) -> None:
    elems = [n[0] for n in names.split()]
    arr = _atoms(names, elems, "XCN", bonds, charge=np.zeros(len(elems), "i4"))
    assert _chain_end_candidates(arr, "C") == want


def test_tensor_workspace_metadata_handling(tmp_path: Path) -> None:
    falsy_cls = type("FalsyDict", (dict,), {"__bool__": lambda self: False})

    def _save(p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        return (p.write_bytes(b"rec"), {"bytes": 3, "sha256": "0" * 64})[1]

    def _mk_p(_rid):
        return _NS(_tables=[], _last_key_by_slot={}, save=lambda p: p.write_bytes(b"p"))

    plan = _NS(_state={"leaf": {"source": [0, 1]}}, save=_save)
    pcls = _NS(_pose_from_file=lambda p, d: str(p), from_pose=lambda *a, **k: plan)
    scls = _NS(_plan_cls=pcls, _param_cls=_mk_p, _parameter_suffixes=(".bin",))
    ws, falsy = _Writer(scls, tmp_path / "ws"), falsy_cls(tag="keep")
    assert ws.add_pose("k1", "p", metadata=falsy)["tag"] == "keep"
    row = ws.add_file("k2", tmp_path / "in.pdb", metadata=falsy)
    assert row["tag"] == "keep" and row["source_file"].endswith("in.pdb")
    lk_cls = type("LKDict", (dict,), {"keys": lambda s: list(dict.keys(s))})
    assert ws.add_pose("k3", "p", metadata=lk_cls(tag="lk"))["tag"] == "lk"
    with pytest.raises(
        ValueError, match="Metadata cannot replace tensor record fields"
    ):
        ws.add_pose("k4", "p", metadata=lk_cls(record="bad"))
    for bad, exc_cls in ((0, TypeError), ([], AttributeError)):
        with pytest.raises(exc_cls):
            ws.add_pose(f"bp_{type(bad).__name__}", "p", metadata=bad)
        with pytest.raises(TypeError):
            ws.add_file(f"bf_{type(bad).__name__}", tmp_path / "in.pdb", metadata=bad)
