"""Invariants for cubic Hermite helpers, NumPy library archives, and native score headers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tmol_core import cubic_hermite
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
    assert cubic_hermite._interpolate(
        x0, x0, p0, dpdx0, x1, p1, dpdx1
    ) == pytest.approx(p0, abs=1e-12)
    assert cubic_hermite._interpolate(
        x1, x0, p0, dpdx0, x1, p1, dpdx1
    ) == pytest.approx(p1, abs=1e-12)
    assert cubic_hermite._interpolate_dx(
        x0, x0, p0, dpdx0, x1, p1, dpdx1
    ) == pytest.approx(dpdx0, abs=1e-12)
    assert cubic_hermite._interpolate_dx(
        x1, x0, p0, dpdx0, x1, p1, dpdx1
    ) == pytest.approx(dpdx1, abs=1e-12)

    eps = 1e-6
    for frac in (0.15, 0.5, 0.82):
        x = x0 + frac * (x1 - x0)
        fd = (
            cubic_hermite._interpolate(x + eps, x0, p0, dpdx0, x1, p1, dpdx1)
            - cubic_hermite._interpolate(x - eps, x0, p0, dpdx0, x1, p1, dpdx1)
        ) / (2 * eps)
        exact = cubic_hermite._interpolate_dx(x, x0, p0, dpdx0, x1, p1, dpdx1)
        assert exact == pytest.approx(fd, rel=1e-6, abs=1e-8)

        # _interpolate_to_zero* must match general _interpolate* with p1=0, dpdx1=0.
        z_val = cubic_hermite._interpolate_to_zero(x, x0, p0, dpdx0, x1)
        gen_val = cubic_hermite._interpolate(x, x0, p0, dpdx0, x1, 0.0, 0.0)
        assert z_val == pytest.approx(gen_val, abs=1e-12)

        z_dx = cubic_hermite._interpolate_to_zero_dx(x, x0, p0, dpdx0, x1)
        gen_dx = cubic_hermite._interpolate_dx(x, x0, p0, dpdx0, x1, 0.0, 0.0)
        assert z_dx == pytest.approx(gen_dx, abs=1e-12)

    # Unit-interval helpers match general helpers on [0, 1].
    for t in (0.0, 0.3, 0.7, 1.0):
        assert cubic_hermite._interpolate_t(t, p0, dpdx0, p1, dpdx1) == pytest.approx(
            cubic_hermite._interpolate(t, 0.0, p0, dpdx0, 1.0, p1, dpdx1), abs=1e-12
        )
        assert cubic_hermite._interpolate_dt(t, p0, dpdx0, p1, dpdx1) == pytest.approx(
            cubic_hermite._interpolate_dx(t, 0.0, p0, dpdx0, 1.0, p1, dpdx1), abs=1e-12
        )
        assert cubic_hermite._interpolate_to_zero_t(t, p0, dpdx0) == pytest.approx(
            cubic_hermite._interpolate_t(t, p0, dpdx0, 0.0, 0.0), abs=1e-12
        )
        assert cubic_hermite._interpolate_to_zero_dt(t, p0, dpdx0) == pytest.approx(
            cubic_hermite._interpolate_dt(t, p0, dpdx0, 0.0, 0.0), abs=1e-12
        )


def _write_synthetic_scoring_dir(dst: Path) -> Path:
    import tmol.database

    src_scoring = Path(tmol.database.__file__).parent / "default" / "scoring"
    dst.mkdir(parents=True, exist_ok=True)
    for yaml_file in src_scoring.glob("*.yaml"):
        shutil.copy(yaml_file, dst / yaml_file.name)

    np.savez(
        dst / "rama.npz",
        __n_tables=np.int32(1),
        t0__table_id=np.array("_ala"),
        t0__table=np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(4, 4),
        t0__bbstep=np.array([np.pi / 2, np.pi / 2], dtype=np.float64),
        t0__bbstart=np.array([-np.pi, -np.pi], dtype=np.float64),
    )
    np.savez(
        dst / "omega_bbdep.npz",
        __n_tables=np.int32(1),
        t0__table_id=np.array("_all"),
        t0__mu=np.full((4, 4), np.pi, dtype=np.float32),
        t0__sigma=np.full((4, 4), 0.1, dtype=np.float32),
        t0__bbstep=np.array([np.pi / 2, np.pi / 2], dtype=np.float64),
        t0__bbstart=np.array([-np.pi, -np.pi], dtype=np.float64),
    )
    rot_base = {
        "rotamers": np.array([[1], [2]], dtype=np.int32),
        "rotamer_probabilities": np.full((2, 2, 2), 0.5, dtype=np.float32),
        "rotamer_means": np.zeros((2, 2, 2, 1), dtype=np.float32),
        "rotamer_stdvs": np.ones((2, 2, 2, 1), dtype=np.float32),
        "prob_sorted_rot_inds": np.broadcast_to(
            np.array([0, 1], dtype=np.int32), (2, 2, 2)
        ).copy(),
        "backbone_dihedral_start": np.array([-np.pi, -np.pi], dtype=np.float32),
        "backbone_dihedral_step": np.array([np.pi, np.pi], dtype=np.float32),
        "rotamer_alias": np.zeros((0, 2), dtype=np.int32),
    }
    dun_arrays = {
        "__n_rot": np.int32(1),
        "__n_semi": np.int32(1),
        "rot0__table_name": np.array("val"),
        "rot0__data__backbone_is_mirrored": np.array(True),
        "rot0__data__backbone_source_start": np.array(
            [-np.pi, -np.pi], dtype=np.float32
        ),
        "semi0__table_name": np.array("asp"),
        "semi0__non_rot_chi_start": np.float64(-np.pi / 2),
        "semi0__non_rot_chi_step": np.float64(np.pi / 6),
        "semi0__non_rot_chi_period": np.float64(np.pi),
        "semi0__rotameric_chi_rotamers": np.array([[1], [2]], dtype=np.int32),
        "semi0__nonrotameric_chi_probabilities": np.full(
            (2, 2, 2, 6), 1.0 / 6.0, dtype=np.float32
        ),
        "semi0__rotamer_boundaries": np.array([0.0, np.pi / 2], dtype=np.float32),
    }
    for prefix in ("rot0__data__", "semi0__data__"):
        for k, v in rot_base.items():
            dun_arrays[prefix + k] = v
    np.savez(dst / "dunbrack.npz", **dun_arrays)
    return dst


def test_numpy_scoring_database_archive_loading_readonly_and_content_hash(tmp_path):
    scoring_dir = _write_synthetic_scoring_dir(tmp_path / "scoring")

    rama_a = RamaDatabase.from_file(str(scoring_dir / "rama.yaml"))
    rama_b = RamaDatabase.from_file(str(scoring_dir / "rama.yaml"))
    assert rama_a.uniq_id == rama_b.uniq_id == rama_a.content_id()
    assert len(rama_a.rama_tables) == 1
    assert not rama_a.rama_tables[0].table.flags.writeable

    omega = OmegaBBDepDatabase.from_file(str(scoring_dir / "omega_bbdep.yaml"))
    assert omega.uniq_id == omega.content_id()
    assert not omega.bbdep_omega_tables[0].mu.flags.writeable
    assert not omega.bbdep_omega_tables[0].sigma.flags.writeable

    dun = DunbrackRotamerLibrary.from_file(str(scoring_dir / "dunbrack.yaml"))
    assert len(dun.rotameric_libraries) == 1
    assert len(dun.semi_rotameric_libraries) == 1
    rot_data = dun.rotameric_libraries[0].rotameric_data
    assert rot_data.nchi() == 1
    assert rot_data.backbone_is_mirrored is True
    assert rot_data.backbone_source_start is not None
    assert not rot_data.rotamers.flags.writeable
    assert not dun.semi_rotameric_libraries[0].rotamer_boundaries.flags.writeable

    db = NumPyScoringDatabase.from_file(str(scoring_dir))
    assert db.dun is db.dunbrack
    assert db.rama.uniq_id == rama_a.uniq_id
    assert db.omega_bbdep.uniq_id == omega.uniq_id


def test_native_score_header_generation_and_atomic_idempotency(tmp_path):
    text = native_scores._header(_TERMS)
    assert text.startswith("#pragma once\n")
    assert "#define TMOL_PAIR_SCORES(V)" in text
    assert "#define TMOL_ATOM_PAIR_SCORES(V)" in text
    assert "#define TMOL_CHARGE_PAIR_SCORES(V)" in text
    assert "static_assert(" in text and "registry charge policy" in text

    native_scores.write_header(tmp_path)
    out = tmp_path / "tmol" / "native_scores.hh"
    assert out.is_file()
    assert out.read_text() == text

    # Re-writing unchanged content is a no-op that preserves the file's mtime/inode.
    before = out.stat()
    os.utime(out, (before.st_atime - 10, before.st_mtime - 10))
    stamped = out.stat()
    native_scores.write_header(tmp_path)
    after = out.stat()
    assert after.st_ino == stamped.st_ino
    assert after.st_mtime == stamped.st_mtime
