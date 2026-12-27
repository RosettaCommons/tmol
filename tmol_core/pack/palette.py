"""Chemical compatibility for packing/design, independent of tensor execution.

The palette defines allowed residue replacements. Sampling conformers, applying
pose tasks and choosing a packing solution are separate execution operations.
"""

from dataclasses import dataclass

import numpy as np

from tmol_core.chemical import DEPROTONATED_STATE

_CHIRAL_EXCHANGES = (("l", "achiral"), ("achiral", "l"), ("d", "achiral"))


@dataclass(frozen=True)
class PackerPaletteData:
    max_n_allowed: int
    n_allowed: np.ndarray
    allowed_types: np.ndarray
    is_original: np.ndarray
    repack_mask: np.ndarray


def _set_compare(x, y):
    """Treat the collections x and y as if they are sets. Return true if they
    contain the same elements and false otherwise
    """
    return len(x) == len(y) and all(value in y for value in x)


def _mainchain_elements(block_type, element_for_atom_type):
    """The element of each mainchain atom, in mainchain order.

    A mainchain fingerprint identifies an atom by its position along the
    mainchain, so two block types can only exchange dofs when their mainchains
    agree position by position. Comparing elements rather than atom names lets
    two backbones of the same shape exchange dofs whatever they call their
    atoms, and comparing elements rather than atom types keeps a difference
    that does not move an atom from blocking the exchange.
    """
    types = {atom.name: atom.atom_type for atom in block_type.atoms}
    return tuple(
        element_for_atom_type[types[name]]
        for name in (block_type.properties.polymer.mainchain_atoms or ())
    )


def _backbone_signatures(chemical_database, block_types):
    """Mainchain elements and applied terminal chemistry for each block type."""
    element_for_atom_type = {at.name: at.element for at in chemical_database.atom_types}
    terminal_patches = {
        patch.display_name
        for patch in chemical_database.variants
        if {"<{down}>", "<{up}>"}.intersection(patch.remove_atoms)
    }
    return [
        (
            _mainchain_elements(bt, element_for_atom_type),
            frozenset(bt.name.split(":")[1:]) & terminal_patches,
        )
        for bt in block_types
    ]


def _backbone_key(bt, backbone):
    polymer = bt.properties.polymer
    return (
        polymer.is_polymer,
        polymer.polymer_type,
        polymer.backbone_type,
        bt.connections,
        bt.conjugation_context,
        backbone,
    )


def _exchangeable(orig_bt, alt_bt, orig_backbone, alt_backbone) -> bool:
    """Whether block types can exchange, aside from side-chain protonation."""
    return (
        _backbone_key(orig_bt, orig_backbone) == _backbone_key(alt_bt, alt_backbone)
        and _set_compare(
            alt_bt.properties.chemical_modifications,
            orig_bt.properties.chemical_modifications,
        )
        and _set_compare(
            alt_bt.properties.connectivity, orig_bt.properties.connectivity
        )
    )


def prepare_packer_palette(chemical_database, block_types, noncanonical_design=False):
    """Prepare ordered choices for arbitrary residue types and explicit chemistry."""
    block_types = tuple(block_types)
    backbones = _backbone_signatures(chemical_database, block_types)
    # types can exchange only within a group that agrees on these fields; each
    #    type's candidates keep the order of the full n^2 scan
    groups = {}
    for j, bt in enumerate(block_types):
        mods = bt.properties.chemical_modifications
        conn = bt.properties.connectivity
        key = (
            _backbone_key(bt, backbones[j]),
            bt.properties.protonation.protonation_state,
            len(mods),
            frozenset(mods),
            len(conn),
            frozenset(conn),
        )
        # Detection-only types must have a singleton palette row.
        if (
            bt.metal_sites
            or bt.properties.protonation.protonation_state == DEPROTONATED_STATE
        ):
            key = j
        groups.setdefault(key, []).append(j)
    # Within each bucket the backbone, connections and chemical classifications
    # already agree. Only the directional design rules remain.
    names = [bt.name3 for bt in block_types]
    chiral = [bt.properties.polymer.sidechain_chirality for bt in block_types]
    canonical = [bt.properties.is_canonical for bt in block_types]

    rows = [[] for _ in block_types]
    for members in groups.values():
        aa = block_types[members[0]].properties.polymer.polymer_type == "amino_acid"
        for i in members:
            rows[i] = [
                j
                for j in members
                if (noncanonical_design or canonical[j] or names[j] == names[i])
                and (
                    i == j
                    or chiral[i] == chiral[j]
                    or aa
                    and (
                        noncanonical_design
                        or (chiral[i], chiral[j]) in _CHIRAL_EXCHANGES
                    )
                )
            ]
    n_allowed = np.array([len(row) for row in rows], dtype=np.int64)
    width = int(n_allowed.max(initial=0))
    allowed = np.full((len(rows), width), -1, dtype=np.int64)
    repack = np.zeros(allowed.shape, dtype=bool)
    for i, row in enumerate(rows):
        allowed[i, : len(row)] = row
        repack[i, : len(row)] = [names[j] == names[i] for j in row]
    return PackerPaletteData(
        width,
        n_allowed,
        allowed,
        allowed == np.arange(len(rows))[:, None],
        repack,
    )
