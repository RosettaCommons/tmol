"""Invariants for cubic Hermite helpers, NumPy library archives, and native score headers."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from tmol_core import cubic_hermite as ch
from tmol_core.database.numpy_libraries import (
    DunbrackRotamerLibrary,
    NumPyScoringDatabase,
    OmegaBBDepDatabase,
    RamaDatabase,
)
from tmol_core.scoring import native as native_scores
from tmol_core.scoring.channels import _TERMS


@pytest.mark.parametrize(
    ("x0", "x1", "p0", "dpdx0", "p1", "dpdx1"),
    [
        (0.0, 1.0, 1.5, -0.7, -0.3, 2.1),
        (-2.5, 3.5, 0.8, 1.2, -1.4, -0.6),
        (1.0, 1.25, -3.0, 4.0, 2.5, -5.0),
    ],
)
def test_cubic_hermite_endpoints_and_finite_difference_derivatives(
    x0, x1, p0, dpdx0, p1, dpdx1
):
    ap, args, zargs = pytest.approx, (x0, p0, dpdx0, x1, p1, dpdx1), (x0, p0, dpdx0, x1)
    for x, val, dx in ((x0, p0, dpdx0), (x1, p1, dpdx1)):
        assert ch._interpolate(x, *args) == ap(val, abs=1e-12)
        assert ch._interpolate_dx(x, *args) == ap(dx, abs=1e-12)

    eps = 1e-6
    for frac in (0.15, 0.5, 0.82):
        x = x0 + frac * (x1 - x0)
        fd = (ch._interpolate(x + eps, *args) - ch._interpolate(x - eps, *args)) / (
            2 * eps
        )
        assert ch._interpolate_dx(x, *args) == ap(fd, rel=1e-6, abs=1e-8)
        for zf, gf in (
            (ch._interpolate_to_zero, ch._interpolate),
            (ch._interpolate_to_zero_dx, ch._interpolate_dx),
        ):
            assert zf(x, *zargs) == ap(gf(x, *zargs, 0.0, 0.0), abs=1e-12)

    for t in (0.0, 0.3, 0.7, 1.0):
        for tf, xf, ztf in (
            (ch._interpolate_t, ch._interpolate, ch._interpolate_to_zero_t),
            (ch._interpolate_dt, ch._interpolate_dx, ch._interpolate_to_zero_dt),
        ):
            assert tf(t, p0, dpdx0, p1, dpdx1) == ap(
                xf(t, 0.0, p0, dpdx0, 1.0, p1, dpdx1), abs=1e-12
            )
            assert ztf(t, p0, dpdx0) == ap(tf(t, p0, dpdx0, 0.0, 0.0), abs=1e-12)


def _write_synthetic_scoring_dir(dst: Path) -> Path:
    import tmol.database

    src = Path(tmol.database.__file__).parent / "default" / "scoring"
    dst.mkdir(parents=True, exist_ok=True)
    for yml in src.glob("*.yaml"):
        shutil.copy(yml, dst / yml.name)

    f32, f64, i32 = np.float32, np.float64, np.int32
    bb = dict(
        __n_tables=i32(1),
        t0__bbstep=np.array([np.pi / 2, np.pi / 2], f64),
        t0__bbstart=np.array([-np.pi, -np.pi], f64),
    )
    np.savez(
        dst / "rama.npz",
        **bb,
        t0__table_id=np.array("_ala"),
        t0__table=np.linspace(-1.0, 1.0, 16, dtype=f32).reshape(4, 4),
    )
    np.savez(
        dst / "omega_bbdep.npz",
        **bb,
        t0__table_id=np.array("_all"),
        t0__mu=np.full((4, 4), np.pi, f32),
        t0__sigma=np.full((4, 4), 0.1, f32),
    )
    rot_base = {
        "rotamers": np.array([[1], [2]], i32),
        "rotamer_probabilities": np.full((2, 2, 2), 0.5, f32),
        "rotamer_means": np.zeros((2, 2, 2, 1), f32),
        "rotamer_stdvs": np.ones((2, 2, 2, 1), f32),
        "prob_sorted_rot_inds": np.broadcast_to(
            np.array([0, 1], i32), (2, 2, 2)
        ).copy(),
        "backbone_dihedral_start": np.array([-np.pi, -np.pi], f32),
        "backbone_dihedral_step": np.array([np.pi, np.pi], f32),
        "rotamer_alias": np.zeros((0, 2), i32),
    }
    dun_arrays = {
        "__n_rot": i32(1),
        "__n_semi": i32(1),
        "rot0__table_name": np.array("val"),
        "rot0__data__backbone_is_mirrored": np.array(True),
        "rot0__data__backbone_source_start": np.array([-np.pi, -np.pi], f32),
        "semi0__table_name": np.array("asp"),
        "semi0__non_rot_chi_start": f64(-np.pi / 2),
        "semi0__non_rot_chi_step": f64(np.pi / 6),
        "semi0__non_rot_chi_period": f64(np.pi),
        "semi0__rotameric_chi_rotamers": np.array([[1], [2]], i32),
        "semi0__nonrotameric_chi_probabilities": np.full((2, 2, 2, 6), 1.0 / 6.0, f32),
        "semi0__rotamer_boundaries": np.array([0.0, np.pi / 2], f32),
        **{
            p + k: v
            for p in ("rot0__data__", "semi0__data__")
            for k, v in rot_base.items()
        },
    }
    np.savez(dst / "dunbrack.npz", **dun_arrays)
    return dst


def test_numpy_scoring_database_archive_loading_readonly_and_content_hash(tmp_path):
    d = _write_synthetic_scoring_dir(tmp_path / "scoring")
    rama_a = RamaDatabase.from_file(str(d / "rama.yaml"))
    rama_b = RamaDatabase.from_file(str(d / "rama.yaml"))
    assert rama_a.uniq_id == rama_b.uniq_id == rama_a.content_id()
    assert len(rama_a.rama_tables) == 1

    omega = OmegaBBDepDatabase.from_file(str(d / "omega_bbdep.yaml"))
    assert omega.uniq_id == omega.content_id()

    dun = DunbrackRotamerLibrary.from_file(str(d / "dunbrack.yaml"))
    assert len(dun.rotameric_libraries) == len(dun.semi_rotameric_libraries) == 1
    rot = dun.rotameric_libraries[0].rotameric_data
    assert (
        rot.nchi() == 1
        and rot.backbone_is_mirrored is True
        and rot.backbone_source_start is not None
    )
    for arr in (
        rama_a.rama_tables[0].table,
        omega.bbdep_omega_tables[0].mu,
        omega.bbdep_omega_tables[0].sigma,
        rot.rotamers,
        dun.semi_rotameric_libraries[0].rotamer_boundaries,
    ):
        assert not arr.flags.writeable

    db = NumPyScoringDatabase.from_file(str(d))
    assert (
        db.dun is db.dunbrack
        and db.rama.uniq_id == rama_a.uniq_id
        and db.omega_bbdep.uniq_id == omega.uniq_id
    )


def test_native_score_header_generation_and_atomic_idempotency(tmp_path):
    text = native_scores._header(_TERMS)
    assert text.startswith("#pragma once\n")
    for token in (
        "#define TMOL_PAIR_SCORES(V)",
        "#define TMOL_ATOM_PAIR_SCORES(V)",
        "#define TMOL_CHARGE_PAIR_SCORES(V)",
        "static_assert(",
        "registry charge policy",
    ):
        assert token in text

    native_scores.write_header(tmp_path)
    out = tmp_path / "tmol" / "native_scores.hh"
    assert out.is_file() and out.read_text() == text

    before = out.stat()
    os.utime(out, (before.st_atime - 10, before.st_mtime - 10))
    stamped = out.stat()
    native_scores.write_header(tmp_path)
    after = out.stat()
    assert after.st_ino == stamped.st_ino and after.st_mtime == stamped.st_mtime
