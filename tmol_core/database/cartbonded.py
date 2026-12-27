import hashlib
import json
import os
from collections.abc import Iterable
from typing import Tuple

import attr
import cattr

from tmol_core._yaml import _existing_paths
from tmol_core.weak_identity_cache import WeakIdentityLRU

from ._yaml import _load_yaml

_CARTRES_JSON_CACHE = WeakIdentityLRU(capacity=512)


def _len_dict(g: "LengthGroup") -> dict[str, object]:
    return {"type": g.type, "atm1": g.atm1, "atm2": g.atm2, "x0": g.x0, "K": g.K}


def _ang_dict(g: "AngleGroup") -> dict[str, object]:
    return {
        "type": g.type,
        "atm1": g.atm1,
        "atm2": g.atm2,
        "atm3": g.atm3,
        "x0": g.x0,
        "K": g.K,
    }


def _tor_dict(g: "TorsionGroup") -> dict[str, object]:
    return {
        "type": g.type,
        "atm1": g.atm1,
        "atm2": g.atm2,
        "atm3": g.atm3,
        "atm4": g.atm4,
        "k1": g.k1,
        "k2": g.k2,
        "k3": g.k3,
        "phi1": g.phi1,
        "phi2": g.phi2,
        "phi3": g.phi3,
    }


def _cartres_json_bytes(record: "CartRes") -> bytes:
    def _build() -> bytes:
        data = {
            "angle_parameters": [_ang_dict(g) for g in record.angle_parameters],
            "hxltorsion_parameters": [
                _tor_dict(g) for g in record.hxltorsion_parameters
            ],
            "improper_parameters": [_tor_dict(g) for g in record.improper_parameters],
            "length_parameters": [_len_dict(g) for g in record.length_parameters],
            "torsion_parameters": [_tor_dict(g) for g in record.torsion_parameters],
        }
        return json.dumps(data, sort_keys=True).encode("utf-8")

    return _CARTRES_JSON_CACHE.get_or_create(record, "cartres", _build)


def _connection_json_bytes(record: "ConnectionCartRes") -> bytes:
    def _build() -> bytes:
        data = {
            "angle_parameters": [_ang_dict(g) for g in record.angle_parameters],
            "block_type1": record.block_type1,
            "block_type2": record.block_type2,
            "connection1": record.connection1,
            "connection2": record.connection2,
            "length_parameters": [_len_dict(g) for g in record.length_parameters],
            "provenance": record.provenance,
        }
        return json.dumps(data, sort_keys=True).encode("utf-8")

    return _CARTRES_JSON_CACHE.get_or_create(record, "conn", _build)


@attr.s(auto_attribs=True, slots=True, frozen=True)
class LengthGroup:
    atm1: str
    atm2: str
    x0: float
    K: float
    type: int = 0


@attr.s(auto_attribs=True, slots=True, frozen=True)
class AngleGroup:
    atm1: str
    atm2: str
    atm3: str
    x0: float
    K: float
    type: int = 1


@attr.s(auto_attribs=True, slots=True, frozen=True)
class TorsionGroup:
    atm1: str
    atm2: str
    atm3: str
    atm4: str
    k1: float = 0.0
    phi1: float = 0.0
    k2: float = 0.0
    phi2: float = 0.0
    k3: float = 0.0
    phi3: float = 0.0
    type: int = 2


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ImproperGroup(TorsionGroup):
    type: int = 3


@attr.s(auto_attribs=True, slots=True, frozen=True)
class HxlTorsionGroup(TorsionGroup):
    type: int = 4


@attr.s(auto_attribs=True, slots=True, frozen=True)
class CartRes:
    length_parameters: Tuple[LengthGroup, ...]
    angle_parameters: Tuple[AngleGroup, ...]
    torsion_parameters: Tuple[TorsionGroup, ...]
    improper_parameters: Tuple[ImproperGroup, ...]
    hxltorsion_parameters: Tuple[HxlTorsionGroup, ...]


@attr.s(auto_attribs=True, slots=True, frozen=True)
class ConnectionCartRes:
    """Complete length/angle parameters for one pair of named connections.

    Block names identify exact patched residue types. Atom names prefixed by
    '+' belong to block_type2; other names belong to block_type1. The record
    replaces legacy length/angle lookup for this pair, in either orientation.
    It must cover the bond and every two-block angle through it exactly once. Proper
    and improper torsions retain their existing independent ownership.
    """

    block_type1: str
    connection1: str
    block_type2: str
    connection2: str
    length_parameters: Tuple[LengthGroup, ...]
    angle_parameters: Tuple[AngleGroup, ...]
    provenance: str = ""


@attr.s(auto_attribs=True, slots=True, frozen=True)
class CartBondedDatabase:
    """Bonded records by base or exact patched residue name.

    An exact patched name supplies a complete CartRes replacement for that
    type. Other variants fall back to their base name. Wildcard parameter and
    explicit connection-record precedence are unchanged.
    """

    residue_params: dict[str, CartRes]
    database_hash: str
    connection_params: Tuple[ConnectionCartRes, ...] = attr.ib(default=(), kw_only=True)

    @property
    def hash(self) -> str:
        """Content hash, retained as a read alias for existing scoring code."""
        return self.database_hash

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        generated: Iterable[str | os.PathLike[str]] = (),
    ) -> "CartBondedDatabase":
        resparam_dict = _load_yaml(path)
        for extra in _existing_paths(generated):
            extension = _load_yaml(extra)
            resparam_dict["residue_params"].update(extension.get("residue_params", {}))
            if extension.get("connection_params"):
                resparam_dict.setdefault("connection_params", []).extend(
                    extension["connection_params"]
                )
        # A serialized cache key is derived data, not part of its own input.
        resparam_dict.pop("hash", None)
        resparam_dict.pop("database_hash", None)
        resparam_dict["database_hash"] = cls._generate_hash(resparam_dict)

        return cattr.structure(resparam_dict, cls)

    @classmethod
    def from_cartres_dict(
        cls,
        cartres_dict: dict[str, CartRes],
        connection_params: Iterable[ConnectionCartRes] = (),
    ) -> "CartBondedDatabase":
        connections = tuple(connection_params)
        database_hash = cls._hash_records(cartres_dict, connections)
        return cls(
            residue_params=cartres_dict,
            database_hash=database_hash,
            connection_params=connections,
        )

    def _with_updates(
        self,
        cartbonded_params: dict[str, CartRes] | None = None,
        connection_params: Iterable[ConnectionCartRes] | None = None,
    ) -> "CartBondedDatabase":
        changed_res = (
            [
                (k, v)
                for k, v in sorted(cartbonded_params.items())
                if self.residue_params.get(k) != v
            ]
            if cartbonded_params
            else []
        )
        added_conns = (
            tuple(
                c
                for c in dict.fromkeys(connection_params)
                if c not in self.connection_params
            )
            if connection_params
            else ()
        )
        if not changed_res and not added_conns:
            return self
        new_res_params = (
            {**self.residue_params, **cartbonded_params}
            if changed_res
            else self.residue_params
        )
        new_connections = (
            (*self.connection_params, *added_conns)
            if added_conns
            else self.connection_params
        )
        digest = hashlib.sha256()
        digest.update(self.database_hash.encode("ascii"))
        digest.update(b"\x00res:")
        for key, record in changed_res:
            digest.update(json.dumps(key).encode("utf-8"))
            digest.update(b":")
            digest.update(_cartres_json_bytes(record))
            digest.update(b"\x00")
        if added_conns:
            digest.update(b"\x00conn:")
            for record in added_conns:
                digest.update(_connection_json_bytes(record))
                digest.update(b"\x00")
        return type(self)(
            residue_params=new_res_params,
            database_hash=digest.hexdigest(),
            connection_params=new_connections,
        )

    @classmethod
    def _hash_records(
        cls,
        cartres_dict: dict[str, CartRes],
        connection_params: Tuple[ConnectionCartRes, ...],
    ) -> str:
        digest = hashlib.sha256()
        if connection_params:
            digest.update(b'{"connection_params": [')
            for i, record in enumerate(connection_params):
                if i:
                    digest.update(b", ")
                digest.update(_connection_json_bytes(record))
            digest.update(b'], "residue_params": {')
        else:
            digest.update(b"{")
        for i, (key, record) in enumerate(sorted(cartres_dict.items())):
            if i:
                digest.update(b", ")
            digest.update(json.dumps(key).encode("utf-8"))
            digest.update(b": ")
            digest.update(_cartres_json_bytes(record))
        digest.update(b"}}" if connection_params else b"}")
        return digest.hexdigest()

    @classmethod
    def _generate_hash(cls, resparam_dict):
        serialized = json.dumps(resparam_dict, sort_keys=True)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
