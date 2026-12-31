"""Copy parent-class rama and bbdep-omega lookup rows onto equivalence-class residues.

Run: ``python -m tmol.support.scoring._add_equiv_class_lookup_rows``
"""

import argparse
import os

import attr

from tmol.database.scoring import OmegaBBDepDatabase, RamaDatabase
from tmol.database.scoring._omega_bbdep import OmegaBBDepMappingParams  # noqa: F401
from tmol.database.scoring._rama import RamaMappingParams  # noqa: F401
from tmol.support.scoring._add_symmetric_gly_tables import _detach, _save
from tmol_core.chemical import ChemicalDatabase


def _borrowers(chemdb: ChemicalDatabase, covered) -> list:
    """(residue name, class name) for each type that must borrow its class's rows."""
    return [
        (rt.name, rt.io_equiv_class)
        for rt in chemdb.residues
        if rt.name == rt.base_name
        and rt.properties.polymer.polymer_type == "amino_acid"
        and rt.properties.polymer.sidechain_chirality != "d"
        and rt.name not in covered
        and rt.io_equiv_class != rt.name
        and rt.io_equiv_class in covered
        and rt.rama_reference in (None, rt.name)
    ]


def _add_rows(lookup, chemdb, make_row):
    """Copy each class's lookup rows onto the types that share its class."""
    by_source = {}
    for row in lookup:
        by_source.setdefault(row.res_middle, []).append(row)
    added = []
    for name, equiv in _borrowers(chemdb, by_source):
        for row in by_source[equiv]:
            added.append(make_row(row, name))
            print(f"  {name} / {row.res_upper} -> {row.table_id} (from {equiv})")
    return (*lookup, *added)


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_dir", default=None)
    args = parser.parse_args()

    chemdb = ChemicalDatabase.from_file(
        os.path.join(args.db_dir or "tmol_core/default", "chemical")
    )
    scoring_dir = os.path.join(args.db_dir or "tmol/database/default", "scoring")
    specs = (
        ("rama", RamaDatabase, "rama_tables", ("table",), "rama_lookup"),
        (
            "omega_bbdep",
            OmegaBBDepDatabase,
            "bbdep_omega_tables",
            ("mu", "sigma"),
            "bbdep_omega_lookup",
        ),
    )
    for stem, db_cls, tables_attr, cols, lookup_attr in specs:
        path = os.path.join(scoring_dir, f"{stem}.zip")
        print(f"{stem}: {path}")
        db = db_cls.from_file(path)
        updated = attr.evolve(
            db,
            **{
                tables_attr: tuple(_detach(t, *cols) for t in getattr(db, tables_attr)),
                lookup_attr: _add_rows(
                    getattr(db, lookup_attr),
                    chemdb,
                    lambda row, name: attr.evolve(row, res_middle=name),
                ),
            },
        )
        _save(updated, path)


if __name__ == "__main__":
    _main()
