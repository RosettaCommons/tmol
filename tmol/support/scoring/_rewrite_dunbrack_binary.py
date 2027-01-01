import argparse
import gzip
import os
from pathlib import Path

import attr
import cattr
import numpy as np
import torch
import yaml

from tmol.database.scoring import DunbrackRotamerLibrary
from tmol.database.scoring._dunbrack_libraries import (
    RotamericAADunbrackLibrary,
    RotamericDataForAA,
    SemiRotamericAADunbrackLibrary,
)
from tmol.support.scoring._on_cpu import on_cpu

rotamer_aliases = {"pro": np.array([[1, 3, 1, 1, 1, 1], [3, 1, 3, 2, 1, 1]], dtype=int)}
_NCHI_FOR_AA = {
    aa: n
    for n, aas in (
        (1, "CYS SER THR VAL"),
        (2, "ASP PHE HIS ILE LEU ASN TRP TYR"),
        (3, "GLU MET PRO GLN"),
        (4, "LYS ARG"),
    )
    for aa in aas.split()
}
_ROTAMERIC_AAS = "cys ile lys leu met pro arg ser thr val".split()
_SEMIROT_AAS = "asp glu phe his asn gln trp tyr".split()


def _strip_comments(lines):
    return [line for line in lines if line and line[0] != "#"]


def _read_gz_lines(path):
    with gzip.GzipFile(path) as fid:
        return [line.decode("utf-8") for line in fid]


def _sorted_rotamers(lines, nchi):
    rots = sorted({tuple(int(x) for x in line.split()[4 : 4 + nchi]) for line in lines})
    return np.array(rots, dtype=int), {rot: i for i, rot in enumerate(rots)}


def _iter_phi_psi(lines):
    for line in lines:
        cols = line.split()
        phi, psi = (int(x) for x in cols[1:3])
        phi_ind, psi_ind = phi // 10 + 18, psi // 10 + 18
        if phi_ind < 36 and psi_ind < 36:
            yield cols, phi_ind, psi_ind


def _create_rotameric_data_for_aa(aa_lines, nchi, rotamer_alias=None):
    sorted_rots_array, rot_to_ind = _sorted_rotamers(aa_lines, nchi)
    nrots = len(rot_to_ind)
    probs = np.zeros((nrots, 36, 36), dtype=float)
    means = np.zeros((nrots, 36, 36, nchi), dtype=float)
    stdvs = np.zeros((nrots, 36, 36, nchi), dtype=float)
    prob_sorted = np.zeros((36, 36, nrots), dtype=int)
    neg_prob = np.ones((36, 36, nrots), dtype=float)
    counts = np.zeros((36, 36), dtype=int)
    if rotamer_alias is None:
        rotamer_alias = np.zeros((0, nchi), dtype=int)

    for cols, phi, psi in _iter_phi_psi(aa_lines):
        ri = rot_to_ind[tuple(int(x) for x in cols[4 : 4 + nchi])]
        prob = float(cols[8])
        probs[ri, phi, psi] = prob
        means[ri, phi, psi] = [float(x) for x in cols[9 : 9 + nchi]]
        stdvs[ri, phi, psi] = [float(x) for x in cols[13 : 13 + nchi]]
        slot = counts[phi, psi]
        prob_sorted[phi, psi, slot] = ri
        neg_prob[phi, psi, slot] = -prob
        counts[phi, psi] = slot + 1

    prob_sorted = np.take_along_axis(prob_sorted, np.argsort(neg_prob, axis=2), axis=2)
    np.testing.assert_array_equal(counts, nrots * np.ones((36, 36), dtype=int))

    return RotamericDataForAA(
        rotamers=torch.tensor(sorted_rots_array),
        rotamer_probabilities=torch.tensor(probs, dtype=torch.float32),
        rotamer_means=torch.tensor(means, dtype=torch.float32),
        rotamer_stdvs=torch.tensor(stdvs, dtype=torch.float32),
        prob_sorted_rot_inds=torch.tensor(prob_sorted),
        backbone_dihedral_start=torch.tensor([-180, -180], dtype=torch.float32),
        backbone_dihedral_step=torch.tensor([10, 10], dtype=torch.float32),
        rotamer_alias=torch.tensor(rotamer_alias),
    )


def _create_rotameric_aa_dunbrack_library(aa3, lines, nchi_for_aa, rotamer_alias):
    return RotamericAADunbrackLibrary(
        aa3, _create_rotameric_data_for_aa(lines, nchi_for_aa, rotamer_alias)
    )


def _create_semi_rotameric_aa_dunbrack_library(
    aa3,
    nchi,
    bb_rotamer_lines,
    bbdep_density_lines,
    ref_bbdep_density_lines,
    bbind_rotamer_def_lines,
):
    n_rot_chi = nchi - 1
    rot_data = _create_rotameric_data_for_aa(_strip_comments(bb_rotamer_lines), nchi)
    allchi_to_ind = {tuple(row): i for i, row in enumerate(rot_data.rotamers.tolist())}

    # Chi labels and sampling grid live in the second-to-last header comment line.
    chi_col = 5 + 3 * n_rot_chi
    for i, line in enumerate(ref_bbdep_density_lines):
        if not line or line[0] == "#":
            continue
        assert i >= 2
        labels = [int(x) for x in ref_bbdep_density_lines[i - 2][1:].split()[chi_col:]]
        start = labels[0]
        step = labels[1] - start
        period = labels[-1] - start + step
        break

    density_lines = _strip_comments(bbdep_density_lines)
    rotchi_array, rotchi_to_ind = _sorted_rotamers(density_lines, n_rot_chi)
    nrc_probs = np.zeros((len(rotchi_to_ind), 36, 36, len(labels)), dtype=float)
    for cols, phi, psi in _iter_phi_psi(density_lines):
        base_prob = float(cols[4 + n_rot_chi])
        ri = rotchi_to_ind[tuple(int(x) for x in cols[4 : 4 + n_rot_chi])]
        nrc_probs[ri, phi, psi] = [base_prob * float(x) for x in cols[chi_col:]]

    boundaries = np.zeros((len(allchi_to_ind), 2), dtype=float)
    for line in _strip_comments(bbind_rotamer_def_lines):
        cols = line.split()
        ri = allchi_to_ind[tuple(int(x) for x in cols[:nchi])]
        boundaries[ri] = [float(x) for x in cols[6:9:2]]

    return SemiRotamericAADunbrackLibrary(
        table_name=aa3,
        rotameric_data=rot_data,
        non_rot_chi_start=start,
        non_rot_chi_step=step,
        non_rot_chi_period=period,
        rotameric_chi_rotamers=torch.tensor(rotchi_array),
        nonrotameric_chi_probabilities=torch.tensor(nrc_probs, dtype=torch.float32),
        rotamer_boundaries=torch.tensor(boundaries, dtype=torch.float32),
    )


@on_cpu
def _create_dunbrack_rotamer_library(path_to_db_dir, path_to_reference_db_dir):
    pjoin = os.path.join
    with open("tmol/database/default/scoring/dunbrack.yaml") as infile:
        raw = yaml.load(infile, Loader=yaml.FullLoader)
    dun_lookup = cattr.structure(
        raw["dunbrack_lookup"], attr.fields(DunbrackRotamerLibrary).dun_lookup.type
    )

    rdls = tuple(
        _create_rotameric_aa_dunbrack_library(
            aa,
            _strip_comments(
                _read_gz_lines(pjoin(path_to_db_dir, f"{aa}.bbdep.rotamers.lib.gz"))
            ),
            _NCHI_FOR_AA[aa.upper()],
            rotamer_aliases.get(aa),
        )
        for aa in _ROTAMERIC_AAS
    )
    srdls = tuple(
        _create_semi_rotameric_aa_dunbrack_library(
            aa,
            nchi := _NCHI_FOR_AA[aa.upper()],
            *(
                _read_gz_lines(pjoin(d, f))
                for d, f in (
                    (path_to_db_dir, f"{aa}.bbdep.rotamers.lib.gz"),
                    (path_to_db_dir, f"{aa}.bbdep.densities.lib.gz"),
                    (path_to_reference_db_dir, f"{aa}.bbdep.densities.lib.gz"),
                    (path_to_db_dir, f"{aa}.bbind.chi{nchi}.Definitions.lib.gz"),
                )
            ),
        )
        for aa in _SEMIROT_AAS
    )
    return DunbrackRotamerLibrary(
        dun_lookup=dun_lookup, rotameric_libraries=rdls, semi_rotameric_libraries=srdls
    )


if __name__ == "__main__":
    pjoin = os.path.join
    parser = argparse.ArgumentParser()
    parser.add_argument("--rosetta_dir", default=pjoin(Path.home(), "Rosetta/main/"))
    args, _ = parser.parse_known_args()
    parser.add_argument(
        "--path_to_db_dir",
        default=pjoin(args.rosetta_dir, "database/rotamer/beta_nov2016/"),
    )
    parser.add_argument(
        "--path_to_reference_db_dir",
        default=pjoin(args.rosetta_dir, "database/rotamer/ExtendedOpt1-5/"),
    )
    parser.add_argument(
        "--output",
        default=pjoin(
            os.path.dirname(os.path.realpath(__file__)),
            "../../database/default/scoring/dunbrack.bin",
        ),
    )
    args = parser.parse_args()
    torch.save(
        _create_dunbrack_rotamer_library(
            args.path_to_db_dir, args.path_to_reference_db_dir
        ),
        args.output,
    )
