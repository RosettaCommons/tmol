"""Derived Dunbrack tables must not keep every private parameter set alive."""

import gc
import weakref

import pytest
import torch

from tests.scientific.score.dunbrack import private_database
from tmol.score.dunbrack._params import DunbrackParamResolver


def test_resolver_cache_is_bounded_while_owners_remain_live(
    default_database, torch_device
):
    owners = [
        private_database(default_database.scoring.dun, f"cache_capacity_{i}")
        for i in range(5)
    ]
    references = []
    for database in owners:
        resolver = DunbrackParamResolver.from_database(database, torch_device)
        references.append(weakref.ref(resolver))
    del resolver
    gc.collect()
    assert references[0]() is None
    assert all(ref() is not None for ref in references[1:])
    assert len(DunbrackParamResolver._from_dun_db_cache) <= 4
    latest = references[-1]()
    assert DunbrackParamResolver.from_database(owners[-1], torch_device) is latest


def test_resolver_device_aliases_share_tables(default_database, torch_device):
    database = private_database(default_database.scoring.dun, "cache_device_alias")
    if torch_device.type == "cuda":
        alias = torch.device("cuda")
        concrete = torch.device("cuda", torch.cuda.current_device())
    else:
        alias, concrete = torch.device("cpu", 0), torch.device("cpu")
    first = DunbrackParamResolver.from_database(database, alias)
    second = DunbrackParamResolver.from_database(database, concrete)
    assert first is second
    assert first.device == concrete


@pytest.mark.parametrize("subclass_first", [False, True])
def test_resolver_subclass_identity(default_database, torch_device, subclass_first):
    class SpecializedResolver(DunbrackParamResolver):
        pass

    database = private_database(default_database.scoring.dun, "cache_subclass")
    classes = [DunbrackParamResolver, SpecializedResolver]
    if subclass_first:
        classes.reverse()
    for cls in classes:
        resolver = cls.from_database(database, torch_device)
        assert type(resolver) is cls
        assert cls.from_database(database, torch_device) is resolver
