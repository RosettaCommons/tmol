"""Changing a mean angle's full-turn representative cannot change its potential."""

import math

import attr
import pytest
import torch

import tmol
from tests.scientific.score.dunbrack import ubiquitin
from tmol.score import DunbrackEnergyTerm
from tmol.score.dunbrack._params import ScoringDunbrackDatabaseView
from . import evaluate, render


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("turns", [-2, 1, 3])
def test_mean_full_turns_preserve_energies_and_gradients(
    default_database, ubq_pdb, torch_device, block_pairs, turns
):
    pose = ubiquitin(tmol, ubq_pdb, torch_device)
    original = DunbrackEnergyTerm(default_database, device=torch_device)
    shifted = DunbrackEnergyTerm(default_database, device=torch_device)
    index = [field.name for field in attr.fields(ScoringDunbrackDatabaseView)].index(
        "rotameric_mean_tables"
    )
    # Shift a private coefficient tensor, leaving the shared resolver intact.
    # A constant full turn in every spline coefficient shifts every evaluated
    # mean by that turn and leaves its backbone derivatives unchanged.
    shifted.dunbrack_db[index] = (
        original.dunbrack_db[index].double() + turns * 2 * math.pi
    )

    left, right = (
        evaluate(render(term, pose, block_pairs), pose) for term in (original, shifted)
    )
    for actual, expected in zip(right, left):
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-8)
