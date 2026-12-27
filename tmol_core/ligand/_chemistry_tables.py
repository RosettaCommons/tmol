"""Database-backed ligand chemistry lookup tables.

These helpers derive atom-class sets and hbond metadata from the default
chemical database so atom-type updates can be handled centrally in YAML.
"""

from tmol_core.chemical.default import default_patched_chemical_database

from typing import Any

# Generic lookup types shared by preparation and saved-parameter validation.
AMIDE_N_TYPES = frozenset({"Nad", "Nad3"})
PLANAR_N_TYPES = AMIDE_N_TYPES | {"Ngu1", "Ngu2"}


_LEGACY_POLAR_CLASSES = frozenset(
    "Oat Oad Ohx Oal OG23 OG2 OG3 OS2 OS3 Nam Ngu1 Ngu2 NG22 SG5 PG3 PG5".split()
)


def _get_hbond_properties() -> dict[str, dict[str, Any]]:
    """Build hydrogen-bond related properties by atom-type name.

    Returns:
        Mapping from atom-type name to a compact property dictionary.
    """
    props: dict[str, dict] = {}
    for at in default_patched_chemical_database().atom_types:
        entry = {
            key: True
            for key in ("is_acceptor", "is_donor", "is_polarh", "is_hydroxyl")
            if getattr(at, key)
        }
        if at.acceptor_hybridization is not None:
            entry["acceptor_hybridization"] = str(at.acceptor_hybridization).upper()
        if entry:
            props[at.name] = entry
    return props


def _get_polar_classes() -> frozenset[str]:
    """Return configured legacy polar classes available in the database.

    Returns:
        Set of polar atom-class names that exist in the current database.
    """
    return _LEGACY_POLAR_CLASSES.intersection(
        at.name for at in default_patched_chemical_database().atom_types
    )
