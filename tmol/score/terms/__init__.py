"""Factories for constructing standard score terms."""

import importlib
from typing import Any, Dict

import torch

from tmol.database import ParameterDatabase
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


def _score_term_creator(cls):
    ScoreTermFactory.factory_register(cls)
    return cls


class _LazyTermCreator(TermCreator):
    def __init__(self, key: str, module_path: str, cls_name: str):
        self._score_types = _score_types_for_term(key)
        self._module_path, self._cls_name = module_path, cls_name

    def score_types(self):
        return self._score_types

    def create_term(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        return getattr(importlib.import_module(self._module_path), self._cls_name)(
            param_db, device=device
        )


_STANDARD_TERMS = (
    ("backbone_torsion", "tmol.score._standard_terms", "BackboneTorsionEnergyTerm"),
    ("cartbonded", "tmol.score._standard_terms", "CartBondedEnergyTerm"),
    ("constraint", "tmol.score._standard_terms", "ConstraintEnergyTerm"),
    ("disulfide", "tmol.score._standard_terms", "DisulfideEnergyTerm"),
    ("dunbrack", "tmol.score._standard_terms", "DunbrackEnergyTerm"),
    ("elec", "tmol.score._standard_terms", "ElecEnergyTerm"),
    ("genbonded", "tmol.score._standard_terms", "GenBondedEnergyTerm"),
    ("hbond", "tmol.score._standard_terms", "HBondEnergyTerm"),
    ("ljlk", "tmol.score._standard_terms", "LJLKEnergyTerm"),
    ("lk_ball", "tmol.score._standard_terms", "LKBallEnergyTerm"),
    ("metal", "tmol.score._standard_terms", "MetalCoordinationEnergyTerm"),
    (
        "na_torsion",
        "tmol.score.na_torsion._na_torsion_energy_term",
        "NaTorsionEnergyTerm",
    ),
    ("ref", "tmol.score._standard_terms", "RefEnergyTerm"),
)

for _key, _module_path, _cls_name in _STANDARD_TERMS:
    ScoreTermFactory.factory_register(_LazyTermCreator(_key, _module_path, _cls_name))

__all__ = []
