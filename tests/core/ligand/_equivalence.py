"""Shared ligand-preparation equivalence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import takewhile as _takewhile
from typing import Any, Callable, Iterable

_AROMATIC_EQUIV = frozenset({"AROMATIC", "SINGLE", "DOUBLE"})
_TWO_LETTER = frozenset({"CL", "BR", "NA", "MG", "ZN", "FE", "CA"})
_CARTRES_SPEC: dict[str, tuple[tuple[str, ...], Callable[[list[str]], Any]]] = {
    "length": (("atm1", "atm2"), frozenset),
    "angle": (
        ("atm1", "atm2", "atm3"),
        lambda a: (min(a[0], a[2]), a[1], max(a[0], a[2])),
    ),
    "improper": (("atm1", "atm2", "atm3", "atm4"), lambda a: tuple(sorted(a))),
}


def _identity_name(name: str) -> str:
    return name


def _is_heavy(name: str) -> bool:
    return not str(name).startswith("H")


def _infer_element_from_name(name: str) -> str:
    token = "".join(_takewhile(str.isalpha, str(name).strip()))
    if not token:
        return "?"
    upper = token.upper()
    return upper.capitalize() if len(token) > 1 and upper in _TWO_LETTER else upper[0]


def _element_from_atom_type(atom_type: Any) -> str | None:
    s = str(atom_type).strip()
    if not s:
        return None
    if s[:2].capitalize() in {"Cl", "Br"}:
        return s[:2].capitalize()
    return s[0].upper() if s[0].isalpha() else None


def _heavy_graph(
    residue_type: Any,
) -> tuple[list[str], dict[str, set[str]], dict[str, tuple[str, int]]]:
    types = {str(a.name): getattr(a, "atom_type", None) for a in residue_type.atoms}
    nodes = [str(a.name) for a in residue_type.atoms if _is_heavy(a.name)]
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b, *_ in residue_type.bonds:
        a, b = str(a), str(b)
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    labels = {}
    for n in nodes:
        elem = _element_from_atom_type(types.get(n))
        labels[n] = (
            elem if elem is not None else _infer_element_from_name(n),
            len(adj[n]),
        )
    return nodes, adj, labels


def _heavy_atom_name_mapping(
    generated_rt: Any, reference_rt: Any
) -> dict[str, str] | None:
    """Find a heavy-atom graph isomorphism from generated -> reference names."""
    gen_nodes, gen_adj, gen_labels = _heavy_graph(generated_rt)
    ref_nodes, ref_adj, ref_labels = _heavy_graph(reference_rt)
    if len(gen_nodes) != len(ref_nodes):
        return None
    if set(gen_nodes) == set(ref_nodes):
        return {n: n for n in gen_nodes}

    by_ref: dict[tuple[str, int], list[str]] = {}
    for r in sorted(ref_nodes):
        by_ref.setdefault(ref_labels[r], []).append(r)
    ordering = sorted(gen_nodes, key=lambda n: (-gen_labels[n][1], gen_labels[n][0], n))
    mapping: dict[str, str] = {}
    reverse: dict[str, str] = {}

    def backtrack(depth: int) -> bool:
        if depth == len(ordering):
            return True
        g_name = ordering[depth]
        g_nb = gen_adj[g_name]
        for r_name in by_ref.get(gen_labels[g_name], ()):
            if r_name in reverse:
                continue
            r_nb = ref_adj[r_name]
            if not (
                all(mapping[n] in r_nb for n in g_nb if n in mapping)
                and all(reverse[n] in g_nb for n in r_nb if n in reverse)
            ):
                continue
            mapping[g_name] = r_name
            reverse[r_name] = g_name
            if backtrack(depth + 1):
                return True
            del mapping[g_name], reverse[r_name]
        return False

    return mapping if backtrack(0) else None


def _bond_keyset(
    bonds: Iterable[tuple[Any, Any, Any, Any]],
    map_name: Callable[[str], str],
) -> set[tuple[frozenset[str], str, bool]]:
    out = set()
    for a, b, btype, *rest in bonds:
        an, bn = map_name(str(a)), map_name(str(b))
        if _is_heavy(an) and _is_heavy(bn):
            out.add((frozenset((an, bn)), str(btype), bool(rest[0]) if rest else False))
    return out


def _normalized_delocalized_bond_keys(
    bond_keys: set[tuple[frozenset[str], str, bool]],
    delocalized_pairs: set[frozenset[str]],
) -> set[tuple[frozenset[str], str, bool]]:
    return {
        (
            p,
            "DELOCALIZED" if p in delocalized_pairs and bt in _AROMATIC_EQUIV else bt,
            r,
        )
        for p, bt, r in bond_keys
    }


def _cartres_heavy_key_set(
    params: Iterable[Any], kind: str, map_name: Callable[[str], str] | None = None
) -> set[Any]:
    if kind not in _CARTRES_SPEC:
        raise ValueError(f"Unknown cartbonded group kind: {kind}")
    attrs, normalize = _CARTRES_SPEC[kind]
    name_fn = _identity_name if map_name is None else map_name
    keys = set()
    for p in params:
        names = [name_fn(str(getattr(p, attr))) for attr in attrs]
        if all(_is_heavy(n) for n in names):
            keys.add(normalize(names))
    return keys


@dataclass
class EquivalenceResult:
    """Outcome of comparing two ``LigandPreparation`` objects."""

    is_equivalent: bool
    checks: dict[str, bool]
    details: dict[str, Any]
    heavy_atom_map: dict[str, str] | None


def compare_semantic(
    generated: Any,
    reference: Any,
    *,
    charge_tolerance: float = 0.05,
    skip_checks: frozenset[str] | None = None,
) -> EquivalenceResult:
    """Compare two ``LigandPreparation`` objects with DUD test semantics."""
    skipped = skip_checks or frozenset()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    heavy_name_map = _heavy_atom_name_mapping(
        generated.residue_type, reference.residue_type
    )

    def map_gen(name: str) -> str:
        return heavy_name_map.get(name, name) if heavy_name_map else name

    def sdiff(gen: set[Any], ref: set[Any]) -> dict[str, list[Any]]:
        return {
            "only_in_generated": sorted(gen - ref),
            "only_in_reference": sorted(ref - gen),
        }

    def record(key: str, ok: bool, detail: Any) -> None:
        checks[key] = ok
        if not ok:
            details[key] = detail

    gen_pairs = [
        (map_gen(str(a.name)), a.atom_type)
        for a in generated.residue_type.atoms
        if _is_heavy(a.name)
    ]
    ref_pairs = [
        (str(a.name), a.atom_type)
        for a in reference.residue_type.atoms
        if _is_heavy(a.name)
    ]
    gen_atoms, ref_atoms = set(gen_pairs), set(ref_pairs)
    record("atom_set", gen_atoms == ref_atoms, sdiff(gen_atoms, ref_atoms))

    gen_types, ref_types = dict(gen_pairs), dict(ref_pairs)
    bad_types = [
        (n, gen_types[n], ref_types[n])
        for n in sorted(gen_types.keys() & ref_types.keys())
        if gen_types[n] != ref_types[n]
    ]
    record("atom_types", not bad_types, bad_types)

    gen_bonds = _bond_keyset(generated.residue_type.bonds, map_gen)
    ref_bonds = _bond_keyset(reference.residue_type.bonds, _identity_name)
    all_bonds = gen_bonds | ref_bonds
    aro = {a for pair, bt, _ in all_bonds if bt == "AROMATIC" for a in pair}
    deloc = {
        p
        for p, bt, r in all_bonds
        if bt == "AROMATIC" or (bt in _AROMATIC_EQUIV and (r or bool(p & aro)))
    }
    gn, rn = _normalized_delocalized_bond_keys(
        gen_bonds, deloc
    ), _normalized_delocalized_bond_keys(ref_bonds, deloc)
    record("bonds", gn == rn, sdiff(gn, rn))

    gq = {
        map_gen(str(k)): v
        for k, v in generated.partial_charges.items()
        if _is_heavy(str(k))
    }
    rq = {str(k): v for k, v in reference.partial_charges.items() if _is_heavy(str(k))}
    shared = sorted(gq.keys() & rq.keys())
    bad_q = [
        (n, gq[n], rq[n], gq[n] - rq[n])
        for n in shared
        if abs(gq[n] - rq[n]) >= charge_tolerance
    ]
    record(
        "partial_charges",
        len(shared) > 0 and not bad_q,
        {
            "shared_atom_count": len(shared),
            "tolerance": charge_tolerance,
            "mismatches": bad_q,
            "mapped_heavy_atom_count_generated": len(gq),
            "heavy_atom_count_reference": len(rq),
        },
    )

    cb_diffs: dict[str, Any] = {}
    for attr, kind in (
        ("length_parameters", "length"),
        ("angle_parameters", "angle"),
        ("improper_parameters", "improper"),
    ):
        gk = _cartres_heavy_key_set(
            getattr(generated.cartbonded_params, attr), kind, map_name=map_gen
        )
        rk = _cartres_heavy_key_set(getattr(reference.cartbonded_params, attr), kind)
        if gk != rk:
            cb_diffs[attr] = sdiff(gk, rk)
    record("cartbonded_params", not cb_diffs, cb_diffs)

    for name in skipped:
        checks[name] = True
        details[name] = "skipped"

    return EquivalenceResult(
        is_equivalent=all(v for k, v in checks.items() if k not in skipped),
        checks=checks,
        details=details,
        heavy_atom_map=heavy_name_map,
    )
