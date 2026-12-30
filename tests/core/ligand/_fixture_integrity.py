"""Fixture-integrity gate for mol2/``.params`` reference pairs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tests.core.ligand import ReferenceParams, parse_reference_params


class FixtureMismatch(ValueError):
    """Raised when a mol2 and its reference ``.params`` are not the same molecule."""


@dataclass(frozen=True)
class Mol2Summary:
    """Structural summary of a TRIPOS mol2 file (no chemistry perception)."""

    title: str
    atom_names: tuple[str, ...]
    heavy_names: frozenset[str]
    element_counts: dict[str, int]
    n_bonds: int
    charge_type: str

    @property
    def n_atoms(self) -> int:
        return len(self.atom_names)

    @property
    def has_hydrogen(self) -> bool:
        return self.element_counts.get("H", 0) > 0


def _element_of(sybyl_type: str) -> str:
    return sybyl_type.split(".", 1)[0]


def read_mol2_summary(path: str | Path) -> Mol2Summary:  # noqa: C901
    """Read structural counts and names from a single-molecule mol2 file."""
    title = charge_type = section = ""
    atom_names: list[str] = []
    heavy_names: set[str] = set()
    element_counts: dict[str, int] = {}
    n_bonds = mol_line = 0

    with open(path) as handle:
        for line in handle:
            s = line.strip()
            if s.startswith("@<TRIPOS>"):
                section, mol_line = s, 0
            elif section == "@<TRIPOS>MOLECULE":
                mol_line += 1
                if mol_line == 1 and not title:
                    title = s
                elif mol_line == 4 and not charge_type:
                    charge_type = s
            elif section == "@<TRIPOS>ATOM":
                parts = s.split()
                if len(parts) < 6:
                    continue
                name, el = parts[1], _element_of(parts[5])
                atom_names.append(name)
                element_counts[el] = element_counts.get(el, 0) + 1
                if el != "H":
                    heavy_names.add(name)
            elif section == "@<TRIPOS>BOND" and s:
                n_bonds += 1

    return Mol2Summary(
        title=title,
        atom_names=tuple(atom_names),
        heavy_names=frozenset(heavy_names),
        element_counts=element_counts,
        n_bonds=n_bonds,
        charge_type=charge_type,
    )


_CHARGE_MODEL_TAGS: dict[str, frozenset[str]] = {
    "mmff94": frozenset({"MMFF94_CHARGES"}),
    "user": frozenset({"USER_CHARGES"}),
    "input": frozenset({"USER_CHARGES"}),
    "gasteiger": frozenset({"GASTEIGER"}),
}
_NO_CHARGE_TAGS = frozenset({"", "NO_CHARGES"})


def _charge_model_failure(
    expected_charge_model: str, mol2_charge_type: str
) -> str | None:
    model, tag = expected_charge_model.strip().lower(), mol2_charge_type.upper()
    declared = mol2_charge_type or "NONE"
    if model in {"auto", "any"}:
        if tag in _NO_CHARGE_TAGS:
            return (
                f"charge model: expected usable charges (mode '{model}') "
                f"but mol2 declares '{declared}'"
            )
        return None
    accepted = _CHARGE_MODEL_TAGS.get(model)
    if accepted is None or tag not in accepted:
        wanted = sorted(accepted) if accepted else f"<unknown model '{model}'>"
        return (
            f"charge model: expected {wanted} for mode '{expected_charge_model}' "
            f"but mol2 declares '{declared}'"
        )
    return None


def require_paired_fixture(
    mol2_path: str | Path,
    reference: ReferenceParams | str | Path,
    *,
    expected_charge_model: str = "auto",
) -> Mol2Summary:
    """Verify a mol2 and its reference ``.params`` describe the same molecule."""
    if not isinstance(reference, ReferenceParams):
        reference = parse_reference_params(reference)

    mol2 = read_mol2_summary(mol2_path)
    ref_heavy = reference.heavy_atom_names()
    failures: list[str] = []

    checks = (
        (
            len(mol2.heavy_names) != len(ref_heavy),
            f"heavy-atom count: mol2={len(mol2.heavy_names)} params={len(ref_heavy)}",
        ),
        (
            mol2.heavy_names != ref_heavy,
            f"heavy-atom name set: only_in_mol2={sorted(mol2.heavy_names - ref_heavy)} "
            f"only_in_params={sorted(ref_heavy - mol2.heavy_names)}",
        ),
        (
            mol2.title != reference.name,
            f"residue name: mol2='{mol2.title}' params='{reference.name}'",
        ),
        (
            mol2.n_atoms != len(reference.atoms),
            f"total atom count: mol2={mol2.n_atoms} params={len(reference.atoms)}",
        ),
        (
            mol2.n_bonds != len(reference.bond_types),
            f"bond count: mol2={mol2.n_bonds} params={len(reference.bond_types)}",
        ),
        (
            mol2.has_hydrogen != reference.has_hydrogen,
            f"hydrogen presence: mol2={mol2.has_hydrogen} params={reference.has_hydrogen}",
        ),
    )
    failures.extend(msg for failed, msg in checks if failed)
    charge_failure = _charge_model_failure(expected_charge_model, mol2.charge_type)
    if charge_failure is not None:
        failures.append(charge_failure)
    if len(reference.charges) != len(reference.atoms):
        failures.append(
            f"charge coverage: reference has {len(reference.charges)} charges "
            f"for {len(reference.atoms)} atoms"
        )
    if failures:
        raise FixtureMismatch(
            f"Fixture mismatch between {Path(mol2_path).name} and params "
            f"'{reference.name}': " + "; ".join(failures)
        )
    return mol2
