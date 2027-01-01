import argparse
import os
from pathlib import Path

import attr
import cattr
import numpy
import torch
import yaml

from tmol.database.scoring import OmegaBBDepDatabase
from tmol.database.scoring._omega_bbdep import OmegaBBDepTables
from tmol.support.scoring._on_cpu import on_cpu


def _parse_lines_as_ndarrays(lines, mucol=4, sigmacol=5):
    mu, sigma = numpy.zeros((36, 36)), numpy.zeros((36, 36))
    for line in lines:
        if line and line[0] != "#":
            cols = line.split()
            x, y = int(cols[0]), int(cols[1])
            mu[x, y] = float(cols[mucol])
            sigma[x, y] = float(cols[sigmacol])
    return mu, sigma


def _parse_all_tables(r3_bbdepomega_dir):
    tables = {}
    for tid in ("all", "gly", "prepro", "pro", "valile"):
        with open(f"{r3_bbdepomega_dir}omega_ppdep.{tid}.txt") as f:
            tables[tid] = _parse_lines_as_ndarrays(f)
    return tables


@on_cpu
def _create_omega_db(r3_bbdepomega_dir):
    """Build the BBDep omega database from Rosetta text tables."""
    step, start = (numpy.pi / 18.0,) * 2, (numpy.pi / 36.0,) * 2
    tables = [
        OmegaBBDepTables(
            aa, torch.Tensor(mu), torch.Tensor(sig), list(step), list(start)
        )
        for aa, (mu, sig) in _parse_all_tables(r3_bbdepomega_dir).items()
    ]
    with open("tmol/database/default/scoring/omega_bbdep.yaml") as infile:
        lookup = cattr.structure(
            yaml.safe_load(infile)["omega_bbdep_lookup"],
            attr.fields(OmegaBBDepDatabase).bbdep_omega_lookup.type,
        )
    db = OmegaBBDepDatabase("", lookup, tables)
    return attr.evolve(db, uniq_id=db.content_id())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rosetta_dir", default=os.path.join(Path.home(), "Rosetta/main/")
    )
    args, _ = parser.parse_known_args()
    parser.add_argument(
        "--r3_bbdepomega_dir",
        default=os.path.join(
            args.rosetta_dir, "database/scoring/score_functions/omega/"
        ),
    )
    out = os.path.join(
        os.path.dirname(os.path.realpath(__file__)),
        "../../database/default/scoring/omega_bbdep.zip",
    )
    parser.add_argument("--output", default=out)
    args = parser.parse_args()
    torch.save(_create_omega_db(args.r3_bbdepomega_dir), args.output)
