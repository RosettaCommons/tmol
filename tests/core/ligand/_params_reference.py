"""Shared parsing and strict comparison of Rosetta ``.params`` reference files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BOND_TOKEN_TO_TYPE = {
    "1": "SINGLE",
    "2": "DOUBLE",
    "3": "TRIPLE",
    "4": "AROMATIC",
    "SINGLE": "SINGLE",
    "DOUBLE": "DOUBLE",
    "TRIPLE": "TRIPLE",
    "AROMATIC": "AROMATIC",
    "ARO": "AROMATIC",
}


@dataclass(frozen=True)
class ReferenceParams:
    """Structured view of a Rosetta ``.params`` reference file."""

    name: str
    atoms: tuple[tuple[str, str, float], ...]
    bond_types: frozenset[tuple[frozenset[str], str, str]]
    cut_bonds: frozenset[frozenset[str]]
    chis: tuple[tuple[int, tuple[str, str, str, str], bool], ...]
    proton_chis: tuple[str, ...]
    nbr_atom: str
    icoor_topology: dict[str, tuple[str, str, str]] = field(default_factory=dict)

    @property
    def charges(self) -> dict[str, float]:
        return {name: charge for name, _atype, charge in self.atoms}

    @property
    def atom_types(self) -> dict[str, str]:
        return {name: atype for name, atype, _charge in self.atoms}

    @property
    def has_hydrogen(self) -> bool:
        return any(_is_hydrogen(name) for name, _t, _q in self.atoms)

    def heavy_atom_names(self) -> set[str]:
        return {name for name, _t, _q in self.atoms if not _is_hydrogen(name)}

    def all_bond_pairs(self) -> set[frozenset[str]]:
        return {pair for pair, _order, _ring in self.bond_types}


def _is_hydrogen(name: str) -> bool:
    return str(name).startswith("H")


def parse_reference_params(path: str | Path) -> ReferenceParams:  # noqa: C901
    """Parse a Rosetta ``.params`` file into a :class:`ReferenceParams`."""
    name, nbr_atom = "", ""
    atoms: list[tuple[str, str, float]] = []
    bond_types: set[tuple[frozenset[str], str, str]] = set()
    cut_bonds: set[frozenset[str]] = set()
    chis: list[tuple[int, tuple[str, str, str, str], bool]] = []
    proton_chis: list[str] = []
    icoor_topo: dict[str, tuple[str, str, str]] = {}

    with open(path) as handle:
        for line in handle:
            p = line.split()
            if not p:
                continue
            rec = p[0]
            if rec == "NAME" and len(p) >= 2:
                name = p[1]
            elif rec == "ATOM" and len(p) >= 5:
                atoms.append((p[1], p[2], float(p[4])))
            elif rec == "BOND_TYPE" and len(p) >= 4:
                ring = "RING" if len(p) >= 5 and p[4] == "RING" else ""
                bond_types.add((frozenset((p[1].strip(), p[2].strip())), p[3], ring))
            elif rec == "CUT_BOND" and len(p) >= 3:
                cut_bonds.add(frozenset((p[1].strip(), p[2].strip())))
            elif rec == "CHI" and len(p) >= 6:
                chis.append((int(p[1]), (p[2], p[3], p[4], p[5]), "#biaryl" in line))
            elif rec == "PROTON_CHI":
                proton_chis.append(line.strip())
            elif rec == "NBR_ATOM" and len(p) >= 2:
                nbr_atom = p[1]
            elif rec == "ICOOR_INTERNAL" and len(p) >= 8:
                icoor_topo[p[1]] = (p[5], p[6], p[7])

    return ReferenceParams(
        name=name,
        atoms=tuple(atoms),
        bond_types=frozenset(bond_types),
        cut_bonds=frozenset(cut_bonds),
        chis=tuple(chis),
        proton_chis=tuple(proton_chis),
        nbr_atom=nbr_atom,
        icoor_topology=icoor_topo,
    )


def as_legacy_dict(ref: ReferenceParams) -> dict:
    """Return the historical dict shape used by the existing regression suite."""
    return {
        "atoms": list(ref.atoms),
        "bond_types": set(ref.bond_types),
        "cut_bonds": set(ref.cut_bonds),
        "chis": list(ref.chis),
        "proton_chis": list(ref.proton_chis),
        "nbr_atom": ref.nbr_atom,
        "icoor_topology": dict(ref.icoor_topology),
    }


def reference_charges(path_or_ref: "str | Path | ReferenceParams") -> dict[str, float]:
    """Return the ``{atom_name: charge}`` sidecar for a ``.params`` reference."""
    ref = (
        path_or_ref
        if isinstance(path_or_ref, ReferenceParams)
        else parse_reference_params(path_or_ref)
    )
    return ref.charges


@dataclass(frozen=True)
class ChargeComparison:
    """Outcome of comparing two ``{atom_name: charge}`` maps."""

    ok: bool
    mismatches: list[tuple[str, float, float, float]]
    missing_in_generated: list[str]
    extra_in_generated: list[str]


def compare_charges(
    generated: dict[str, float],
    reference: dict[str, float],
    *,
    tolerance: float,
    require_same_keys: bool = True,
) -> ChargeComparison:
    """Compare two ``{atom_name: charge}`` maps within ``tolerance``."""
    gk, rk = set(generated), set(reference)
    missing, extra, shared = sorted(rk - gk), sorted(gk - rk), sorted(gk & rk)
    mismatches = [
        (n, generated[n], reference[n], generated[n] - reference[n])
        for n in shared
        if abs(generated[n] - reference[n]) >= tolerance
    ]
    ok = (
        bool(shared)
        and not mismatches
        and (not require_same_keys or (not missing and not extra))
    )
    return ChargeComparison(ok, mismatches, missing, extra)


def reference_bond_keys(ref: ReferenceParams) -> set[tuple[frozenset[str], str, bool]]:
    """Return normalized all-atom bond keys for a reference."""
    return {
        (pair, BOND_TOKEN_TO_TYPE.get(str(order).upper(), "SINGLE"), ring == "RING")
        for pair, order, ring in ref.bond_types
    }


@dataclass(frozen=True)
class GeneratedFields:
    """Per-field view of a prepared ligand for exact-by-name comparison."""

    atom_types: dict[str, str]
    bond_keys: frozenset[tuple[frozenset[str], str, bool]]
    icoor_topology: dict[str, tuple[str, str, str]]
    nbr_atom: str
    charges: dict[str, float]


def generated_fields_from_preparation(prep: object) -> GeneratedFields:
    """Extract :class:`GeneratedFields` from a ``LigandPreparation``."""
    rt = prep.residue_type  # type: ignore[attr-defined]
    return GeneratedFields(
        atom_types={str(a.name): a.atom_type for a in rt.atoms},
        bond_keys=frozenset(
            (frozenset((str(a), str(b))), str(order), bool(ring))
            for a, b, order, ring in rt.bonds
        ),
        icoor_topology={
            ic.name: (ic.parent, ic.grand_parent, ic.great_grand_parent)
            for ic in rt.icoors
        },
        nbr_atom=rt.default_jump_connection_atom,
        charges=dict(prep.partial_charges),  # type: ignore[attr-defined]
    )


@dataclass(frozen=True)
class StrictComparison:
    """Outcome of an exact-by-name comparison against a ``.params`` reference."""

    ok: bool
    checks: dict[str, bool]
    details: dict[str, object]


def compare_params_strict(
    generated: GeneratedFields,
    reference: ReferenceParams,
    *,
    charge_tolerance: float = 0.01,
) -> StrictComparison:
    """Compare a prepared ligand to a ``.params`` reference exactly, by name."""
    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    def dict_diff(gen: dict, ref: dict) -> list[tuple]:
        return [
            (n, gen.get(n), ref.get(n))
            for n in sorted(set(ref) | set(gen))
            if gen.get(n) != ref.get(n)
        ]

    def record(key: str, ok: bool, detail: object) -> None:
        checks[key] = ok
        if not ok:
            details[key] = detail

    bad_types = dict_diff(generated.atom_types, reference.atom_types)
    record("atom_types", not bad_types, bad_types)

    ref_bonds = reference_bond_keys(reference)
    record(
        "bonds",
        generated.bond_keys == ref_bonds,
        {
            "only_in_generated": sorted(
                map(_bond_repr, generated.bond_keys - ref_bonds)
            ),
            "only_in_reference": sorted(
                map(_bond_repr, ref_bonds - generated.bond_keys)
            ),
        },
    )
    record(
        "icoor_topology",
        generated.icoor_topology == reference.icoor_topology,
        dict_diff(generated.icoor_topology, reference.icoor_topology),
    )
    record(
        "nbr_atom",
        generated.nbr_atom == reference.nbr_atom,
        (generated.nbr_atom, reference.nbr_atom),
    )

    q = compare_charges(
        generated.charges, reference.charges, tolerance=charge_tolerance
    )
    record(
        "charges",
        q.ok,
        {
            "mismatches": q.mismatches,
            "missing_in_generated": q.missing_in_generated,
            "extra_in_generated": q.extra_in_generated,
        },
    )
    return StrictComparison(ok=all(checks.values()), checks=checks, details=details)


def _bond_repr(key: tuple[frozenset[str], str, bool]) -> tuple[str, str, str, bool]:
    pair, order, ring = key
    a, b = sorted(pair)
    return (a, b, order, ring)
