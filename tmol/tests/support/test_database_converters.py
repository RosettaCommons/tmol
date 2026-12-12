import os
from pathlib import Path
import yaml
import numpy
import torch

from ._rosetta import requires_rosetta_database

from tmol.support.scoring._hbond_param_import import RosettaHBParams
from tmol.support.scoring._rewrite_dunbrack_binary import (
    _create_dunbrack_rotamer_library,
)
import tmol.support.scoring._rewrite_rama_binary as rewrite_rama_binary
import tmol.support.scoring._rewrite_omega_bbdep_binary as rewrite_omega_bbdep_binary


@requires_rosetta_database
def test_hbond_param_import(rosetta_database):
    params = RosettaHBParams(
        os.path.join(rosetta_database, "scoring/score_functions/hbonds/sp2_elec_params")
    )

    yaml.safe_load(params.to_yaml())


@requires_rosetta_database
def test_rama_table_read(rosetta_database, default_database):
    r3_rama_dir = os.path.join(
        rosetta_database, "scoring/score_functions/rama/fd_beta_nov2016/"
    )
    r3_paapp_dir = os.path.join(
        rosetta_database, "scoring/score_functions/P_AA_pp/shapovalov/10deg/kappa131/"
    )
    r3_paa_dir = os.path.join(rosetta_database, "scoring/score_functions/P_AA_pp/")

    r3_general, r3_prepro = rewrite_rama_binary._parse_all_tables(
        0.5, r3_rama_dir, 0.61, r3_paapp_dir, r3_paa_dir
    )

    ramatables = default_database.scoring.rama.rama_tables

    table_keys = [i.table_id for i in ramatables]

    # tmol ships every Rosetta table plus tables of its own
    assert set(r3_general) | {aa + "_prepro" for aa in r3_general} <= set(table_keys)

    for aa in r3_general:
        gen_idx = table_keys.index(aa)
        numpy.testing.assert_allclose(r3_general[aa], ramatables[gen_idx].table)
        numpy.testing.assert_allclose(
            ramatables[gen_idx].bbstep, numpy.array([numpy.pi / 18.0, numpy.pi / 18.0])
        )
        numpy.testing.assert_allclose(
            ramatables[gen_idx].bbstart, numpy.array([-numpy.pi, -numpy.pi])
        )

        prepro_idx = table_keys.index(aa + "_prepro")
        numpy.testing.assert_allclose(r3_prepro[aa], ramatables[prepro_idx].table)
        numpy.testing.assert_allclose(
            ramatables[prepro_idx].bbstep,
            numpy.array([numpy.pi / 18.0, numpy.pi / 18.0]),
        )
        numpy.testing.assert_allclose(
            ramatables[prepro_idx].bbstart, numpy.array([-numpy.pi, -numpy.pi])
        )


@requires_rosetta_database
def test_bbdep_omega_table_read(rosetta_database):
    r3_bbdepomega_dir = os.path.join(rosetta_database, "scoring/score_functions/omega/")

    tables = rewrite_omega_bbdep_binary._parse_all_tables(r3_bbdepomega_dir)

    assert len(tables) == 5


@requires_rosetta_database
def test_dunbrack_table_read(rosetta_database, default_database):
    r3_beta16_dunbrack_dir = os.path.join(rosetta_database, "rotamer/beta_nov2016")
    r3_beta15_dunbrack_dir = os.path.join(rosetta_database, "rotamer/ExtendedOpt1-5")
    fresh = _create_dunbrack_rotamer_library(
        r3_beta16_dunbrack_dir, r3_beta15_dunbrack_dir
    )

    default = default_database.scoring.dun

    # tmol ships every Rosetta library plus the D-amino-acid mirrors
    def lookup_pairs(library):
        return {(m.dun_table_name, m.residue_name) for m in library.dun_lookup}

    assert lookup_pairs(fresh) <= lookup_pairs(default)

    def compare_rotameric_data(default_rotdat, fresh_rotdat):
        torch.testing.assert_close(default_rotdat.rotamers, fresh_rotdat.rotamers)
        torch.testing.assert_close(
            default_rotdat.rotamer_probabilities, fresh_rotdat.rotamer_probabilities
        )
        torch.testing.assert_close(
            default_rotdat.rotamer_means, fresh_rotdat.rotamer_means
        )
        torch.testing.assert_close(
            default_rotdat.backbone_dihedral_start, fresh_rotdat.backbone_dihedral_start
        )
        torch.testing.assert_close(
            default_rotdat.backbone_dihedral_step, fresh_rotdat.backbone_dihedral_step
        )
        torch.testing.assert_close(
            default_rotdat.rotamer_alias, fresh_rotdat.rotamer_alias
        )

    default_rotameric = {lib.table_name: lib for lib in default.rotameric_libraries}
    for fresh_lib in fresh.rotameric_libraries:
        compare_rotameric_data(
            default_rotameric[fresh_lib.table_name].rotameric_data,
            fresh_lib.rotameric_data,
        )

    def compare_semirotameric_data(default_srdat, fresh_srdat):
        compare_rotameric_data(default_srdat.rotameric_data, fresh_srdat.rotameric_data)
        torch.testing.assert_close(
            default_srdat.non_rot_chi_start, fresh_srdat.non_rot_chi_start
        )
        torch.testing.assert_close(
            default_srdat.non_rot_chi_step, fresh_srdat.non_rot_chi_step
        )
        torch.testing.assert_close(
            default_srdat.non_rot_chi_period, fresh_srdat.non_rot_chi_period
        )
        torch.testing.assert_close(
            default_srdat.rotameric_chi_rotamers, fresh_srdat.rotameric_chi_rotamers
        )
        torch.testing.assert_close(
            default_srdat.nonrotameric_chi_probabilities,
            fresh_srdat.nonrotameric_chi_probabilities,
        )
        torch.testing.assert_close(
            default_srdat.rotamer_boundaries, fresh_srdat.rotamer_boundaries
        )

    default_semi_rotameric = {
        lib.table_name: lib for lib in default.semi_rotameric_libraries
    }
    for fresh_lib in fresh.semi_rotameric_libraries:
        compare_semirotameric_data(
            default_semi_rotameric[fresh_lib.table_name], fresh_lib
        )


@requires_rosetta_database
def test_converters_build_cpu_tensors_under_other_default_device(
    rosetta_database, monkeypatch
):
    from tmol.tests.database.scoring.test_database_devices import _tensors

    # The rama and omega converters read their lookup yaml relative to the
    # repository root.
    monkeypatch.chdir(Path(__file__).parents[3])
    score_functions = os.path.join(rosetta_database, "scoring/score_functions/")
    with torch.device("meta"):
        databases = [
            _create_dunbrack_rotamer_library(
                os.path.join(rosetta_database, "rotamer/beta_nov2016/"),
                os.path.join(rosetta_database, "rotamer/ExtendedOpt1-5/"),
            ),
            rewrite_rama_binary._create_rama_database(
                0.5,
                os.path.join(score_functions, "rama/fd_beta_nov2016/"),
                0.61,
                os.path.join(score_functions, "P_AA_pp/shapovalov/10deg/kappa131/"),
                os.path.join(score_functions, "P_AA_pp/"),
            ),
            rewrite_omega_bbdep_binary._create_omega_db(
                os.path.join(score_functions, "omega/")
            ),
        ]
    for database in databases:
        devices = {t.device for t in _tensors(database)}
        assert devices == {torch.device("cpu")}
