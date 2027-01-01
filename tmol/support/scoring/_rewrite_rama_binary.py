"""Convert Rosetta backbone probability tables (rama, p_aa_pp, p_aa) to TMol format."""

import argparse
import os
from pathlib import Path

import attr
import cattr
import numpy
import torch
import yaml

from tmol.database.scoring import RamaDatabase
from tmol.database.scoring._rama import RamaTables
from tmol.numeric._bspline import BSplineInterpolation
from tmol.support.scoring._on_cpu import on_cpu


def _parse_paa(lines):
    return {
        cols[0]: float(cols[1]) for line in lines if (cols := line.split())[0][0] != "#"
    }


def _parse_lines_as_ndarrays(lines, aacol=0, phipsicol=1, probcol=3):
    tables = {}
    for line in lines:
        cols = line.split()
        if cols[0][0] == "#":
            continue
        curaa = cols[aacol]
        if curaa not in tables:
            tables[curaa] = numpy.zeros((36, 36), dtype=float)
        phi, psi = (int(float(x)) // 10 + 18 for x in cols[phipsicol : phipsicol + 2])
        tables[curaa][phi, psi] = float(cols[probcol])
    return tables


def _read_lines(path):
    with open(path) as infile:
        return infile.readlines()


def _parse_all_tables(rama_wt, r3_rama_dir, paapp_wt, r3_paapp_dir, r3_paa_dir):
    general = _parse_lines_as_ndarrays(_read_lines(r3_rama_dir + "all.ramaProb"))
    prepro = _parse_lines_as_ndarrays(_read_lines(r3_rama_dir + "prepro.ramaProb"))
    paapp = _parse_lines_as_ndarrays(_read_lines(r3_paapp_dir + "a20.prop"), 2, 0)
    paa = _parse_paa(_read_lines(r3_paa_dir + "P_AA"))

    x = torch.arange(36, dtype=torch.float) - 0.5
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    xs = torch.stack((xx, yy)).reshape(2, -1).transpose(0, 1).contiguous()

    for aa, prob in paapp.items():
        # Convert p_aa_pp to energies and resample shifted by -5 degrees.
        espline = BSplineInterpolation.from_coordinates(
            torch.tensor(-numpy.log(prob / paa[aa]), dtype=torch.float)
        )
        paapp[aa] = espline.interpolate(xs).reshape(36, 36).numpy()

    for tables in (prepro, general):
        for aa, prob in tables.items():
            energies = -numpy.log(prob) + numpy.sum(prob * numpy.log(prob))
            tables[aa] = rama_wt * energies + paapp_wt * paapp[aa]

    return (general, prepro)


@on_cpu
def _create_rama_database(rama_wt, r3_rama_dir, paapp_wt, r3_paapp_dir, r3_paa_dir):
    general, prepro = _parse_all_tables(
        rama_wt, r3_rama_dir, paapp_wt, r3_paapp_dir, r3_paa_dir
    )
    rama_tables = [
        RamaTables(
            table_id=aa + suffix,
            table=torch.Tensor(prob),
            bbstep=[numpy.pi / 18.0, numpy.pi / 18.0],
            bbstart=[-numpy.pi, -numpy.pi],
        )
        for tables, suffix in ((general, ""), (prepro, "_prepro"))
        for aa, prob in tables.items()
    ]
    with open("tmol/database/default/scoring/rama.yaml", "r") as infile:
        rama_lookup = cattr.structure(
            yaml.safe_load(infile)["rama_lookup"],
            attr.fields(RamaDatabase).rama_lookup.type,
        )
    db = RamaDatabase("", rama_lookup, rama_tables)
    return attr.evolve(db, uniq_id=db.content_id())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rosetta_dir", default=os.path.join(Path.home(), "Rosetta/main/")
    )
    args, _ = parser.parse_known_args()
    for flag, rel in (
        ("--r3_rama_dir", "database/scoring/score_functions/rama/fd_beta_nov2016/"),
        (
            "--r3_paapp_dir",
            "database/scoring/score_functions/P_AA_pp/shapovalov/10deg/kappa131/",
        ),
        ("--r3_paa_dir", "database/scoring/score_functions/P_AA_pp/"),
    ):
        parser.add_argument(flag, default=os.path.join(args.rosetta_dir, rel))
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "../../database/default/scoring/rama.zip",
        ),
    )
    args = parser.parse_args()
    torch.save(
        _create_rama_database(
            0.5, args.r3_rama_dir, 0.61, args.r3_paapp_dir, args.r3_paa_dir
        ),
        args.output,
    )
