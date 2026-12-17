"""Private chemistry databases need not carry both Dunbrack library families."""

import attr
import pytest
import torch

from tmol.score.dunbrack._params import DunbrackParamResolver
from tests.scientific.score.dunbrack import select_libraries


@pytest.mark.parametrize("kind", ["rotameric", "semirotameric", "empty"])
def test_lazy_sampler_matches_eager_tables(default_database, torch_device, kind):
    from tmol.score.dunbrack._params import _fit_coefficients, _host_record
    from tmol_core.scoring.dunbrack import prepare_dunbrack_tables

    database = select_libraries(default_database.scoring.dun, kind)
    if kind == "rotameric":
        library = database.rotameric_libraries[0]
        data = library.rotameric_data
        probs = data.rotamer_probabilities.clone()
        probs[0, 0, 0] = 0
        changed = attr.evolve(data, rotamer_probabilities=probs)
        database = attr.evolve(
            database,
            rotameric_libraries=(attr.evolve(library, rotameric_data=changed),),
        )
    eager = prepare_dunbrack_tables(_host_record(database), _fit_coefficients)
    resolver = DunbrackParamResolver.from_database(database, torch_device)
    if kind == "rotameric":
        # The floor used before taking a log must not change sampling probabilities.
        expected = _fit_coefficients([probs[0].numpy()])[0]
        torch.testing.assert_close(
            resolver.sampling_db.rotameric_prob_tables[0].cpu(),
            torch.from_numpy(expected),
            rtol=0,
            atol=0,
        )
    scoring = attr.asdict(resolver.scoring_db, recurse=False)
    assert tuple(scoring) == tuple(eager.scoring_db)
    sampling = attr.asdict(resolver.sampling_db, recurse=False)
    assert sampling.keys() == eager.sampling_db.keys()
    for name, expected in eager.sampling_db.items():
        if name in scoring:
            assert sampling[name] is scoring[name]
        torch.testing.assert_close(
            sampling[name].cpu(), torch.from_numpy(expected), rtol=0, atol=0, msg=name
        )
