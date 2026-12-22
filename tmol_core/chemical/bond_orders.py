"""Chemical (Lewis) bond orders for a residue type's intra-residue bonds."""

from tmol_core.chemical.restypes import _bond_type


def _order_name(order):
    return _bond_type(order.upper() if isinstance(order, str) else order).name


def _bond_type_name(bond: tuple) -> str:
    """Only a two-atom record omits the order and implies a single bond."""
    return _order_name(bond[2]) if len(bond) > 2 else "SINGLE"


def _chemical_bond_orders(block_type, chem_db, *, known_orders=None):
    """Resolve Lewis orders by atom pair, preserving ring aromaticity.

    Start from observed orders during completion or the declared orders for
    export. Localize remaining non-ring resonance bonds with at most one
    double bond to a terminal heteroatom per center.
    """
    element_for_type = {at.name: at.element for at in chem_db.atom_types}
    element_of = {a.name: element_for_type[a.atom_type] for a in block_type.atoms}
    order_of, in_ring = {}, {}
    for a, b, order, *rest in block_type.bonds:
        key = frozenset((a, b))
        order_of[key] = _order_name(order)
        in_ring[key] = bool(rest[0]) if rest else False
    fixed = block_type.io_bond_orders if known_orders is None else known_orders
    for a, b, order in fixed:
        order_of[frozenset((a, b))] = order
    neighbors = {}
    for key in order_of:
        a, b = tuple(key)
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)

    def terminal_heteroatom(name):
        heavy = [n for n in neighbors[name] if element_of[n] != "H"]
        return element_of[name] in ("O", "N", "S") and len(heavy) == 1

    delocalized = [
        k for k, order in order_of.items() if order == "AROMATIC" and not in_ring[k]
    ]
    ends_of = {}
    for key in delocalized:
        for center, end in (tuple(key), tuple(key)[::-1]):
            if terminal_heteroatom(end):
                ends_of.setdefault(center, list()).append(end)
    for center, ends in sorted(ends_of.items()):
        has_double = any(
            order_of[frozenset((center, n))] == "DOUBLE"
            and element_of[n] in ("O", "N", "S")
            for n in neighbors[center]
        )
        # Completion follows the donor's bond sequence for equivalent sites.
        # Export uses atom names so equivalent inputs serialize consistently.
        if known_orders is None:
            ends.sort()
        for end in ends:
            key = frozenset((center, end))
            if order_of[key] == "AROMATIC":
                order_of[key] = "SINGLE" if has_double else "DOUBLE"
                has_double = True
    for key in delocalized:
        if order_of[key] == "AROMATIC":
            order_of[key] = "SINGLE"
    return order_of
