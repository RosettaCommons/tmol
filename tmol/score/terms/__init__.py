"""Factories for constructing standard score terms."""

from typing import Any, Dict

import torch

from tmol_core.scoring.channels import TERM_CLASSES
from tmol.database import ParameterDatabase
from tmol.score._energy_term import EnergyTerm
from tmol.score._score_types import ScoreType, _score_types_for_term


class TermCreator:
    """Base class for registering score terms with the ScoreTermFactory."""

    @classmethod
    def create_term(
        cls, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        raise NotImplementedError()

    @classmethod
    def score_types(cls):
        raise NotImplementedError()


class ScoreTermFactory:
    """Factory mapping ScoreType channels to term creators."""

    creator_map: Dict = {}

    @classmethod
    def factory_register(cls, creator: "TermCreator") -> None:
        for st in creator.score_types():
            assert st not in cls.creator_map
            cls.creator_map[st] = creator

    @classmethod
    def create_term_for_score_type(
        cls,
        score_type: ScoreType,
        param_db: ParameterDatabase,
        *,
        device: torch.device | None = None,
    ) -> Any:
        return cls.creator_map[score_type].create_term(param_db, device=device)


class _LazyTermCreator(TermCreator):
    def __init__(self, key: str):
        self.key = key

    def score_types(self):
        return _score_types_for_term(self.key)

    def create_term(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        term = EnergyTerm._registered_term_class(self.key)
        return term(param_db, device=device)


for _key in TERM_CLASSES:
    ScoreTermFactory.factory_register(_LazyTermCreator(_key))

__all__ = []
