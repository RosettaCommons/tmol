"""Regression tests for PoseStackBuilder.from_poses fast paths and backend parity."""

from __future__ import annotations

import attr
import numpy as np
import pytest

from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import ResidueTypeSet
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.pose.packed_block_types import PackedBlockTypes
from tmol_core.runtime import backend_for_array

_ALL = ["ALA:nterm", "GLY", "SER", "VAL:cterm"]
_SHORT = ["ALA:nterm", "VAL:cterm"]
_FIELDS = (
    "coords",
    "block_coord_offset",
    "block_type_ind",
    "chain_id",
    "inter_residue_connections",
)
_eq = np.testing.assert_array_equal


def _env():
    db = default_patched_chemical_database()
    rts = ResidueTypeSet.from_database(db)
    return db, rts, {rt.name: rt for rt in rts.residue_types}


def _pbt(env, names, dev):
    db, rts, by = env
    return PackedBlockTypes.from_restype_list(
        db, rts, [by[n] for n in names], device=dev
    )


def _torch_devs():
    torch = pytest.importorskip("torch")
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return torch, devs


def _make_pose_stack(device, pbt: PackedBlockTypes, names: list[str], seed: int):
    p = PoseStackBuilder.from_block_type_names(pbt, [names], [[len(names)]])
    c = np.random.default_rng(seed).standard_normal(p.coords.shape).astype(np.float32)
    return attr.evolve(
        p, coords=backend_for_array(pbt.n_atoms).from_numpy(c, device=device)
    )


def _reference_from_poses(poses, pbt: PackedBlockTypes):
    b = backend_for_array(poses[0].coords)
    np_ = sum(p.n_poses for p in poses)
    mb, ma = max(p.max_n_blocks for p in poses), max(p.coords.shape[1] for p in poses)
    coords = np.zeros((np_, ma, 3), dtype=np.float32)
    offs = np.zeros((np_, mb), dtype=np.int32)
    bti = np.full((np_, mb), -1, dtype=np.int32)
    chains = np.full((np_, mb), -1, dtype=np.int32)
    conns = np.full((np_, mb, pbt.max_n_conn, 2), -1, dtype=np.int32)
    bt_idx = {bt.name: i for i, bt in enumerate(pbt.active_block_types)}
    row = 0
    for p in poses:
        s = slice(row, row + p.n_poses)
        c, o, t, ch, cn = (b.to_numpy(getattr(p, k)) for k in _FIELDS)
        coords[s, : c.shape[1], :] = c
        offs[s, : o.shape[1]] = o
        chains[s, : ch.shape[1]] = ch
        conns[s, : cn.shape[1], : cn.shape[2], :] = cn
        bts = p.packed_block_types.active_block_types
        remap = np.array([bt_idx[bt.name] for bt in bts], dtype=np.int32)
        bti[s, : t.shape[1]] = np.where(t >= 0, remap[np.maximum(t, 0)], -1)
        row += p.n_poses
    return coords, offs, bti, chains, conns


def _backend_cases():
    cases = []
    try:
        import torch

        cases.append(("torch", torch.device("cpu")))
        if torch.cuda.is_available():
            cases.append(("torch", torch.device("cuda")))
    except ImportError:
        pass
    try:
        import jax

        cases.append(("jax", jax.devices()[0]))
    except ImportError:
        pass
    return cases


@pytest.mark.parametrize("backend_name,device", _backend_cases())
@pytest.mark.parametrize(
    "pattern",
    ["single", "homogeneous", "het_alternating", "het_irregular", "mixed_pbt"],
)
def test_from_poses_fast_paths_match_reference(backend_name, device, pattern):
    env = _env()
    pbt_full, pbt_small = _pbt(env, _ALL, device), _pbt(env, _SHORT, device)
    sp = _make_pose_stack(device, pbt_full, _SHORT, seed=1)
    lp = _make_pose_stack(device, pbt_full, _ALL, seed=2)
    mp = _make_pose_stack(device, pbt_small, _SHORT, seed=3)
    poses = {
        "single": [sp],
        "homogeneous": [sp] * 4,
        "het_alternating": [sp, lp] * 3,
        "het_irregular": [sp, sp, lp, sp, lp, lp],
        "mixed_pbt": [mp, lp, mp],
    }[pattern]
    batched = PoseStackBuilder.from_poses(poses)
    b = backend_for_array(batched.coords)
    refs = _reference_from_poses(poses, batched.packed_block_types)
    for f, ref in zip(_FIELDS, refs, strict=True):
        _eq(b.to_numpy(getattr(batched, f)), ref)
    if pattern == "single":
        assert batched.coords is not sp.coords


def test_from_poses_heterogeneous_torch_autograd():
    torch, devs = _torch_devs()
    env = _env()
    for dev in devs:
        pbt = _pbt(env, _ALL, dev)
        p1 = _make_pose_stack(dev, pbt, _SHORT, 11)
        p2 = _make_pose_stack(dev, pbt, _ALL, 12)
        c1, c2 = (p.coords.detach().clone().requires_grad_(True) for p in (p1, p2))
        p1g, p2g = attr.evolve(p1, coords=c1), attr.evolve(p2, coords=c2)
        # Exercises both strided-slice (alternating) and run-coalesced (irregular) paths.
        for batch in ([p1g, p2g, p1g, p2g], [p1g, p1g, p2g, p1g, p2g]):
            c1.grad = c2.grad = None
            (PoseStackBuilder.from_poses(batch).coords ** 2).sum().backward()
            for pose, c in ((p1g, c1), (p2g, c2)):
                exp = 2.0 * sum(p is pose for p in batch) * c.detach()
                torch.testing.assert_close(c.grad, exp)


def test_live_connectivity_cache_honors_inplace_edits_and_replacement():
    """Live in-place edits and field replacements invalidate host connectivity caches."""
    torch, devs = _torch_devs()
    from tmol_core.pose.builder import _find_conjugated_groups
    from tmol_core.pose.packed_block_types import (
        _annotate_packed_block_types_w_conjugation_conns as ann_conj,
        _annotate_packed_block_types_w_kinematic_conns as ann_kin,
    )
    from tmol_core.pose.pose_stack import PoseStack

    env = _env()
    cyd = env[2]["CYD"]
    slot = cyd.connection_to_cidx["dslf"]

    for dev in devs:
        # 1. In-place mutation and 2. Field replacement of kinematic_conn before conjugation.
        for replace_field in (False, True):
            pbt = _pbt(env, ["CYD"], dev)
            ann_kin(pbt)
            if replace_field:
                kin = pbt.kinematic_conn.clone()
                kin[0, slot] = True
                pbt.kinematic_conn = kin
            else:
                assert not bool(pbt.kinematic_conn[0, slot])
                pbt.kinematic_conn[0, slot] = True
            ann_conj(pbt)
            assert bool(pbt.conjugation_conn[0, slot])

        # 3. Live in-place edit and replacement of conjugation_conn in _find_conjugated_groups.
        pbt = _pbt(env, ["CYD"], dev)

        def t32(v):
            return torch.tensor(v, dtype=torch.int32, device=dev)

        nc = pbt.max_n_conn
        irc = torch.full((1, 2, nc, 2), -1, dtype=torch.int32, device=dev)
        irc[0, 0, slot], irc[0, 1, slot] = t32([1, slot]), t32([0, slot])
        pose = PoseStack._from_layout(
            packed_block_types=pbt,
            coords=torch.zeros(
                (1, 2 * cyd.n_atoms, 3), dtype=torch.float32, device=dev
            ),
            block_coord_offset=t32([[0, cyd.n_atoms]]),
            inter_residue_connections=irc,
            inter_block_bondsep=torch.zeros(
                (1, 2, 2, nc, nc), dtype=torch.int32, device=dev
            ),
            block_type_ind=t32([[0, 0]]),
            chain_id=t32([[0, 1]]),
            pdb_info=None,
            constraint_set=None,
            device=dev,
        )
        assert _find_conjugated_groups(pose) == []
        pbt.conjugation_conn[0, slot] = True
        assert len(_find_conjugated_groups(pose)) == 1
        pbt.conjugation_conn = torch.zeros_like(pbt.conjugation_conn)
        assert _find_conjugated_groups(pose) == []
        en = torch.zeros_like(pbt.conjugation_conn)
        en[0, slot] = True
        pbt.conjugation_conn = en
        assert len(_find_conjugated_groups(pose)) == 1


def test_jax_pbt_construction_does_not_query_cpu_platform(monkeypatch):
    """Building a JAX PBT must not call jax.devices('cpu') when a device is provided."""
    jax = pytest.importorskip("jax")
    from tmol_core.pose.packed_block_types import _upload_packed_arrays
    from tmol_jax._backend import JaxBackend

    dev, orig_devices = jax.devices()[0], jax.devices

    def _forbid_cpu_lookup(backend=None):
        if backend == "cpu":
            raise RuntimeError("CPU platform unavailable under JAX_PLATFORMS=cuda")
        return orig_devices(backend)

    monkeypatch.setattr(jax, "devices", _forbid_cpu_lookup)
    assert _pbt(_env(), _SHORT, dev).n_types == 2

    # Exercise the non-CPU packed upload branch directly without touching cpu platform.
    b = JaxBackend()
    monkeypatch.setattr(b, "device_kind", lambda _d: "cuda")
    raw = {"a": [1, 2], "b": [3, 4, 5]}
    up = _upload_packed_arrays(
        b, {k: np.array(v, dtype=np.int32) for k, v in raw.items()}, dev
    )
    for k, v in raw.items():
        _eq(b.to_numpy(up[k]), v)
