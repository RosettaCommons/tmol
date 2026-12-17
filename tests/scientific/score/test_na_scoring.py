"""Nucleotide contributions to beta2016 in isolated chains and complexes."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy


@pytest.fixture
def score(api, device):
    return api.beta2016_score_function(device=device)


def _unweighted(score, pose):
    scorer = score.render_whole_pose_scoring_module(pose)
    values = to_numpy(scorer.unweighted_scores(pose.coords))
    return dict(zip((st.name for st in score.all_score_types()), values, strict=True))


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
def test_beta2016_scores_na_are_finite(fixture, request, backend, score):
    pose = backend.canonical_pdb_pose(request.getfixturevalue(fixture))
    for term, value in _unweighted(score, pose).items():
        assert np.isfinite(value).all(), term
    total = score.render_whole_pose_scoring_module(pose)(pose.coords)
    assert np.isfinite(to_numpy(total)).all()


def test_beta2016_parameterized_terms_see_dna(dna_pdb, backend, score):
    scores = _unweighted(score, backend.canonical_pdb_pose(dna_pdb))
    for name in (
        "fa_ljatr",
        "fa_ljrep",
        "fa_lk",
        "fa_elec",
        "hbond",
        "lk_ball",
        "lk_ball_iso",
        "cart_lengths",
        "cart_angles",
    ):
        assert np.abs(scores[name]).sum() > 0, name
    # The kernel splits base planarity between torsions and impropers.
    assert (
        sum(np.abs(scores[name]).sum() for name in ("cart_torsions", "cart_impropers"))
        > 0
    )


def test_beta2016_unparameterized_terms_are_zero_for_dna(dna_pdb, backend, score):
    scores = _unweighted(score, backend.canonical_pdb_pose(dna_pdb))
    for name in (
        "gen_torsions",
        "rama",
        "omega",
        "ref",
        "dunbrack_rot",
        "dunbrack_rotdev",
        "dunbrack_semirot",
    ):
        assert np.abs(scores[name]).sum() == 0, name


def test_beta2016_protein_dna_is_more_than_parts(protein_dna_pdb, backend, score):
    """The interface contributes to the energy of the complex."""

    def total(pdb):
        pose = backend.canonical_pdb_pose(pdb)
        return float(score.render_whole_pose_scoring_module(pose)(pose.coords).sum())

    def chains(ids):
        return "\n".join(
            line
            for line in protein_dna_pdb.split("\n")
            if not line.startswith("ATOM") or line[21:22] in ids
        )

    complexed = total(protein_dna_pdb)
    separate = total(chains(("A", "B"))) + total(chains(("C", "D")))
    assert complexed != pytest.approx(separate, abs=1.0)
