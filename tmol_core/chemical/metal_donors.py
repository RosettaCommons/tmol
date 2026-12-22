"""Named nonkinematic donor ports for explicit metal coordination."""

from typing import Optional

from tmol_core.chemical import (
    Atom,
    Connection,
    VariantScope,
    VariantType,
    _metal_donor_connections,
)


def _metal_donor_patch(
    base_name: str,
    atom: str,
    n_metals: int = 1,
    leaving: Optional[str] = None,
    bound_type: Optional[str] = None,
) -> VariantType:
    """A patch giving ``atom`` a connection per metal: metal_<atom>, metal2_<atom>, ...
    Named for its last connection, so a patched type's name is one of its connections.
    A donor binding as its conjugate base also loses ``leaving`` and, where its type
    changes, takes ``bound_type``.
    """
    names = _metal_donor_connections(atom, n_metals)
    prefix = f"metal{n_metals}" if n_metals > 1 else "metal"
    return VariantType(
        name=f"{prefix}_{base_name}_{atom}",
        display_name=names[-1],
        pattern="",
        remove_atoms=(f"<{leaving}>",) if leaving else (),
        add_atoms=(),
        add_atom_aliases=(),
        modify_atoms=(
            (Atom(name=f"<{atom}>", atom_type=bound_type),) if bound_type else ()
        ),
        add_connections=tuple(
            Connection(name=name, atom=f"<{atom}>", kinematic=False) for name in names
        ),
        add_bonds=(),
        icoors=(),
        applies_to=VariantScope(base_names=(base_name,)),
    )
