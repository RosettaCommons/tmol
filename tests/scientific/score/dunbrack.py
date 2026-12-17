"""Dunbrack library subsets and isolated residue annotations."""

import attr

from . import fresh_pose


def fresh_scoring_pose(pose):
    return fresh_pose(pose, ("dunbrack_", "_dunbrack_"))


def ubiquitin(api, pdb, device, end=12):
    return api.pose_stack_from_file(
        pdb,
        device=device,
        residue_start=0,
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def with_library(database, library):
    scoring = attr.evolve(database.scoring, **{database._dunbrack_attribute: library})
    return attr.evolve(database, scoring=scoring)


def changed_database(database, change):
    dun = getattr(database.scoring, database._dunbrack_attribute)
    leu = next(
        row.dun_table_name for row in dun.dun_lookup if row.residue_name == "LEU"
    )
    lookup = tuple(
        (
            attr.evolve(row, dun_table_name=leu)
            if row.residue_name == "ILE" and change == "remap"
            else row
        )
        for row in dun.dun_lookup
        if change != "remove" or row.residue_name != "ILE"
    )
    return with_library(database, attr.evolve(dun, dun_lookup=lookup))


def select_libraries(database, kind):
    selected_residue = {"rotameric": "LEU", "semirotameric": "PHE", "empty": None}[kind]
    names = {
        row.dun_table_name
        for row in database.dun_lookup
        if row.residue_name == selected_residue
    }
    return attr.evolve(
        database,
        dun_lookup=tuple(
            row for row in database.dun_lookup if row.dun_table_name in names
        ),
        rotameric_libraries=tuple(
            lib for lib in database.rotameric_libraries if lib.table_name in names
        ),
        semi_rotameric_libraries=tuple(
            lib for lib in database.semi_rotameric_libraries if lib.table_name in names
        ),
    )
