"""Chemical model, independent RDKit curvature and native attachment checks."""

import json
import math
from dataclasses import replace

import attr
import biotite.structure as struc
import numpy as np
import pytest

from tmol_core.database.cartbonded import CartBondedDatabase
from tests.scientific.score import single_term
from tests.scientific.score.cartbonded import check_gradients
from tmol_core.runtime import to_numpy
from tmol_core.ligand._connection_params import _generate_conjugate_connection_params
from tmol_core.ligand import (
    _connection_params,
    load_params_file,
    write_params_file,
)
from tmol_core.ligand._registry import _inject_ligand_preparations
from .preparation import prepare_uncorrected_conjugate, transformed_copy, reverse_atoms

_gen = _generate_conjugate_connection_params
_ev = attr.evolve


def _evolve_residues(db, fn):
    return _ev(
        db, chemical=_ev(db.chemical, residues=tuple(map(fn, db.chemical.residues)))
    )


def test_generated_records_ignore_coordinates_and_instance_numbering(conjugate_input):
    _, orig, db = conjugate_input
    exp = _gen(orig, db)
    assert exp
    sec = reverse_atoms(transformed_copy(orig, 1000))
    assert _gen(sec, db) == exp and _gen(orig + sec, db) == exp
    meta = {
        "method": "tmol-generator-ideals-cartbonded-v1",
        "length_K": 300.0,
        "angle_K": 80.0,
        "ph": 7.4,
    }
    for rec in exp:
        p = json.loads(rec.provenance)
        assert all(p[k] == v for k, v in meta.items())
        assert p["protonation"]["selection"] == "first ordered variant"
        assert len(p["protonation"]["rules_sha256"]) == 64 and p["capped_smiles"]
        assert len(rec.length_parameters) == 1
        for r in (*rec.length_parameters, *rec.angle_parameters):
            assert math.isfinite(r.K) and r.K > 0 and math.isfinite(r.x0) and r.x0 > 0


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_reused_residue_name_with_changed_attachment_chemistry_raises(conjugate_input):
    _, orig, db = conjugate_input
    sec = orig.copy()
    sec.chain_id[:] = "ZZ"
    c = int(np.flatnonzero((sec.res_name == "BTN") & (sec.atom_name == "C11"))[0])
    ox = next(
        int(i)
        for i, o in zip(*sec.bonds.get_bonds(c))
        if o == struc.BondType.DOUBLE and sec.element[i] == "O"
    )
    sec.bonds.remove_bond(c, ox)
    sec.bonds.add_bond(c, ox, struc.BondType.SINGLE)
    msg = "Incompatible conjugate chemistry shares residue identity"
    with pytest.raises(ValueError, match=msg) as err:
        _gen(orig + sec, db)
    assert "ZZ:" in str(err.value) and "differ at" in str(err.value)


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_attachment_hydrogen_inventory_must_match_patched_type(conjugate_input):
    _, orig, db = conjugate_input

    def strip_hz1(rt):
        if rt.base_name != "LYS" or "conj_NZ" not in rt.name:
            return rt
        return _ev(
            rt,
            atoms=tuple(a for a in rt.atoms if a.name != "HZ1"),
            bonds=tuple(b for b in rt.bonds if "HZ1" not in b[:2]),
        )

    modified_db = _evolve_residues(db, strip_hz1)
    with pytest.raises(ValueError, match="Attachment neighborhood differs"):
        _gen(orig, modified_db)


def test_duplicate_groups_parameterized_once_per_call(
    conjugate_input, parameterization_calls
):
    fix, orig, db = conjugate_input
    copies = [orig.copy() for _ in range(3)]
    for i, c in enumerate(copies):
        c.res_id += 10000 * i
    combined, n = struc.concatenate(copies), 2 if fix == "nglycan" else 1
    _gen(combined, db)
    assert parameterization_calls == [7.4] * n
    # No cached molecule/assignment survives the call or a pH change.
    _gen(combined, db, ph=6.4)
    assert parameterization_calls == [7.4] * n + [6.4] * n


def test_generated_record_bundle_preserves_model_provenance(
    api, default_database, conjugate_input, tmp_path, monkeypatch
):
    _, arr, db = conjugate_input
    prep, recs = api.ligand.prepare_ligands, db.scoring.cartbonded.connection_params
    gen = _gen(arr, db, seed=20250828)
    assert [_ev(r, provenance="") for r in recs] == [_ev(r, provenance="") for r in gen]
    path = tmp_path / "generated.tmol"
    prep(arr, seed=20250828, params_output=str(path))
    restored = load_params_file(path)
    assert restored[0].connection_params == recs
    for base in (default_database, db):
        enr = _inject_ligand_preparations(base, restored)
        assert enr.scoring.cartbonded.connection_params == recs
        assert _inject_ligand_preparations(enr, restored) is enr

    # Older bundles without attachment records acquire them on preparation.
    prepare_uncorrected_conjugate(prep, arr, seed=20250828, params_output=str(path))
    regen, _ = prep(arr, params_files=[str(path)], seed=20250828)
    assert regen.scoring.cartbonded.connection_params == recs

    # Explicit records are authoritative, including a different scientific fit.
    lp0 = _ev(recs[0].length_parameters[0], K=123.0)
    custom = _ev(
        recs[0], length_parameters=(lp0,), provenance="user supplied reference"
    )
    restored[0] = replace(restored[0], connection_params=(custom, *recs[1:]))
    write_params_file(restored, path)

    def unexpected(*args, **kwargs):
        pytest.fail("Supplied attachment parameters must not be regenerated")

    monkeypatch.setattr(_connection_params, "_parameterized_model", unexpected)
    reused, _ = prep(arr, params_files=[str(path)], seed=123)
    assert reused.scoring.cartbonded.connection_params == restored[0].connection_params
    # Reusing this database for an ordinary protein does not require attachment bonds.
    prot = arr[~arr.hetero]
    assert len(prot)
    prot.bonds = None
    unrelated, _ = prep(prot, param_db=reused)
    assert unrelated is reused


def test_attachment_bond_order_must_match_patched_type(conjugate_input):
    _, arr, db = conjugate_input

    def double_conj(rt):
        cs = tuple(
            _ev(c, type="DOUBLE") if c.name.startswith("conj_") else c
            for c in rt.connections
        )
        return _ev(rt, connections=cs)

    modified_db = _evolve_residues(db, double_conj)
    with pytest.raises(ValueError, match="Attachment bond order differs"):
        _gen(arr, modified_db)


def _pose_record_paths(pose, records):
    by_key = {
        (r.block_type1, r.connection1, r.block_type2, r.connection2): r for r in records
    }
    cn, off, ty = (
        to_numpy(getattr(pose, k))
        for k in ("inter_residue_connections", "block_coord_offset", "block_type_ind")
    )
    bts, paths = pose.packed_block_types.active_block_types, []
    # Enumerate each inter-residue bond once, then orient it as in the record.
    for p, i, ci in np.argwhere(cn[..., 0] > np.arange(ty.shape[1])[:, None]):
        j, cj = cn[p, i, ci]
        lt, rt = bts[ty[p, i]], bts[ty[p, j]]
        k = (lt.name, lt.connections[ci].name, rt.name, rt.connections[cj].name)
        if k in by_key:
            rec, order = by_key[k], (i, j)
        elif (rev := (*k[2:], *k[:2])) in by_key:
            rec, order = by_key[rev], (j, i)
        else:
            continue

        def atom(name):
            b = order[name.startswith("+")]
            return off[p, b] + bts[ty[p, b]].atom_to_idx[name.removeprefix("+")]

        # Tables store float32 parameters even with double coordinates.
        terms = [
            (
                kd,
                [atom(r.atm1), atom(r.atm2), *([atom(r.atm3)] if kd else [])],
                float(np.float32(r.x0)),
                float(np.float32(r.K)),
            )
            for kd, ps in enumerate((rec.length_parameters, rec.angle_parameters))
            for r in ps
        ]
        paths.append((p, i, j, terms))
    return paths


def _reference(backend, coords, paths, pair_weights):
    """Evaluate lengths and angles independently of the native kernels."""
    energies, xp = [], backend.xp
    for kd in (0, 1):
        rows = [
            (p, i, j, a, x0, k)
            for p, i, j, ts in paths
            for t, a, x0, k in ts
            if t == kd
        ]
        p, i, j, ats, tgt, k = map(np.asarray, zip(*rows))
        xyz = coords[p[:, None], ats]
        f = xyz[:, 0] - xyz[:, 1]
        if kd == 0:
            v = (f * f).sum(-1) ** 0.5
        else:
            s = xyz[:, 2] - xyz[:, 1]
            cx = xp.linalg.cross(f, s)
            v = xp.atan2((cx * cx).sum(-1) ** 0.5, (f * s).sum(-1))
        cost = 0.5 * backend.array(k) * (v - backend.array(tgt)) ** 2
        energies.append((pair_weights[p, i, j] * cost).sum())
    return xp.stack(energies)


@pytest.mark.parametrize("block_pairs", [False, True])
def test_generated_attachment_energy_and_gradients(
    conjugate_input, api, backend, device, block_pairs
):
    fix, arr, db = conjugate_input
    recs = db.scoring.cartbonded.connection_params
    assert recs
    pose = api.pose_stack_from_atom_array(
        arr, device=device, param_db=db, optimize_hydrogens=False
    )
    # Isolate generated terms, so a legacy wildcard cannot mask missing rows.
    cb = CartBondedDatabase.from_cartres_dict({}, recs)
    sc = single_term(
        api, _ev(db, scoring=_ev(db.scoring, cartbonded=cb)), device, "cartbonded"
    )
    mname = (
        "render_block_pair_scoring_module"
        if block_pairs
        else "render_whole_pose_scoring_module"
    )
    mod = getattr(sc, mname)(pose)
    paths = _pose_record_paths(pose, recs)
    links, angles = {"biotin": (1, 4), "nglycan": (8, 33), "oglycan": (6, 24)}[fix]
    assert len(paths) == links
    assert sum(kd == 1 for _, _, _, rows in paths for kd, *_ in rows) == angles

    def wave(sh):
        return np.sin(np.arange(np.prod(sh), dtype=np.float32)).reshape(sh)

    with backend.double_precision():
        c0 = backend.numpy(pose.coords).astype(np.float64)
        x = backend.array(c0 + 0.03 * wave(c0.shape))
        w = np.ones((pose.n_poses, pose.max_n_blocks, pose.max_n_blocks))
        if block_pairs:
            w += 0.2 * wave(w.shape)
        w = backend.array(w)

        def ch(c):
            v = mod(c, sum_terms=False, apply_weights=False)[:2]
            return (v * w).sum((1, 2, 3)) if block_pairs else v.sum(1)

        out = check_gradients(
            backend, x, ch, lambda c: _reference(backend, c, paths, w), [0.7, 1.9]
        )
        assert np.all(out > 0)
