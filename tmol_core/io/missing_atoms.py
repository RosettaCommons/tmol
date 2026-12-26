"""Common missing-atom chemistry, construction frames and hydrogen metadata."""

import attr
import numpy
from types import SimpleNamespace

_H_COMPLETION_MAX_NEIGH = 3


@attr.s(auto_attribs=True, slots=True, frozen=True)
class BlockTypeLeafAtomsAnnotation:
    is_leaf: numpy.ndarray
    terminal_chi_sibling: numpy.ndarray

    def buildable(self, present):
        sibling = self.terminal_chi_sibling
        return self.is_leaf | ((sibling >= 0) & present[sibling])


@attr.s(auto_attribs=True, slots=True, frozen=True)
class BlockTypeLeafAtomICoorAnnotation:
    geom: numpy.ndarray
    anc_uaids: numpy.ndarray
    geom_backup: numpy.ndarray
    anc_uaids_backup: numpy.ndarray


@attr.s(auto_attribs=True, slots=True, frozen=True)
class BlockTypeHCompletionAnnotation:
    eligible: numpy.ndarray
    parent: numpy.ndarray
    neigh: numpy.ndarray
    n_neigh: numpy.ndarray
    dist: numpy.ndarray
    par_conn: numpy.ndarray
    n_par_conn: numpy.ndarray


def _annotate_block_type_atom_is_leaf_atom(block_type, is_hydrogen):
    if hasattr(block_type, "leaf_atom_ann"):
        return
    is_hydrogen = numpy.asarray(is_hydrogen)[: block_type.n_atoms]
    is_parent = numpy.zeros(block_type.n_atoms, dtype=bool)
    icoor_is_parent = numpy.zeros(block_type.n_icoors, dtype=bool)
    icoor_is_parent[block_type.icoors_ancestors[:, 0]] = True

    icoorind_to_atomind = numpy.full(block_type.n_icoors, -1, dtype=numpy.int32)
    icoorind_to_atomind[block_type.at_to_icoor_ind] = numpy.arange(
        block_type.n_atoms, dtype=numpy.int32
    )

    is_parent[icoorind_to_atomind[icoorind_to_atomind != -1]] = icoor_is_parent[
        icoorind_to_atomind != -1
    ]

    # Exclude non-hydrogen 4th atoms of named dihedrals (e.g. ASP OD1, GLU OE1).
    fourth_torsion_atoms = block_type.ordered_torsions[:, 3, 0]
    is_fourth_chi_atom = numpy.zeros(block_type.n_atoms, dtype=bool)
    is_fourth_chi_atom[fourth_torsion_atoms[fourth_torsion_atoms != -1]] = True
    is_fourth_chi_atom[is_hydrogen == 1] = False
    is_icoor_parent = is_parent.copy()
    is_leaf = ~(is_parent | is_fourth_chi_atom)
    terminal_chi_sibling = _find_terminal_chi_siblings(
        block_type, is_hydrogen, is_icoor_parent, is_fourth_chi_atom
    )

    if block_type.n_atoms == 3 and not block_type.connections:
        is_leaf[:] = False
    block_type.leaf_atom_ann = BlockTypeLeafAtomsAnnotation(
        is_leaf, terminal_chi_sibling
    )


def _find_terminal_chi_siblings(
    block_type,
    is_hydrogen: numpy.ndarray,
    is_icoor_parent: numpy.ndarray,
    is_fourth_chi_atom: numpy.ndarray,
):
    """For each atom that is not a leaf only because it ends a chi, find the
    atom that pins down the same dihedral.
    """
    n_atoms = block_type.n_atoms
    sibling = numpy.full(n_atoms, -1, dtype=numpy.int32)
    props = block_type.properties
    if not (
        props.is_canonical
        and props.polymer.is_polymer
        and props.polymer.polymer_type == "amino_acid"
    ):
        return sibling

    for x in numpy.nonzero(is_fourth_chi_atom)[0]:
        if is_icoor_parent[x]:
            continue  # a real parent of other atoms cannot be rebuilt this way
        x_name = block_type.atoms[x].name
        x_icoor = block_type.icoors[block_type.icoors_index[x_name]]
        if (
            x_icoor.parent not in block_type.atom_to_idx
            or x_icoor.grand_parent not in block_type.atom_to_idx
        ):
            continue
        for y, y_atom in enumerate(block_type.atoms):
            if y == x or is_hydrogen[y] == 1 or is_fourth_chi_atom[y]:
                continue
            y_icoor = block_type.icoors[block_type.icoors_index[y_atom.name]]
            if (
                y_icoor.parent == x_icoor.parent
                and y_icoor.grand_parent == x_icoor.grand_parent
                and y_icoor.great_grand_parent == x_name
            ):
                sibling[x] = y
                break
    return sibling


def _uaid_for_at(bt, icoor_at_name):
    if icoor_at_name in bt.connection_to_cidx or icoor_at_name in ("up", "down"):
        return (-1, bt.connection_to_cidx.get(icoor_at_name, -1), 0)
    return (bt.atom_to_idx[icoor_at_name], -1, -1)


def _determine_leaf_atom_icoors_for_block_type(bt, atom_is_hydrogen):  # noqa: C901
    if hasattr(bt, "leaf_atom_icoor_ann"):
        return

    icoor_uaids = numpy.full((bt.n_atoms, 3, 3), -1, dtype=numpy.int32)
    icoor_geom = numpy.zeros((bt.n_atoms, 3), dtype=numpy.float32)
    icoor_uaids_backup = numpy.full((bt.n_atoms, 3, 3), -1, dtype=numpy.int32)
    icoor_geom_backup = numpy.zeros((bt.n_atoms, 3), dtype=numpy.float32)

    if bt.n_atoms <= 3 and not bt.connections:
        bt.leaf_atom_icoor_ann = BlockTypeLeafAtomICoorAnnotation(
            icoor_geom, icoor_uaids, icoor_geom_backup, icoor_uaids_backup
        )
        return
    at_idx = bt.atom_to_idx
    is_leaf_arr = bt.leaf_atom_ann.is_leaf
    cap_phi_offsets = {}
    torsion_defining_atoms = set(bt.ordered_torsions[:, 3, 0])
    partner_of_nonleaf_sibling = {
        int(sibling): x
        for x, sibling in enumerate(bt.leaf_atom_ann.terminal_chi_sibling)
        if sibling != -1 and not is_leaf_arr[sibling]
    }
    for j, at in enumerate(bt.atoms):
        j_icoor_ind = bt.icoors_index[at.name]
        j_icoor = own = bt.icoors[j_icoor_ind]
        p_uaid = _uaid_for_at(bt, j_icoor.parent)
        gp_uaid = _uaid_for_at(bt, j_icoor.grand_parent)
        phi, theta, d = j_icoor.phi, numpy.pi - j_icoor.theta, j_icoor.d

        # Compose sibling hydrogen dihedrals up to the first heavy reference.
        seen = {j_icoor_ind}
        while (
            j_icoor.great_grand_parent in at_idx
            and atom_is_hydrogen[at_idx[j_icoor.great_grand_parent]]
        ):
            ggp_ind = bt.icoors_index[j_icoor.great_grand_parent]
            if ggp_ind in seen:
                break
            seen.add(ggp_ind)
            j_icoor = bt.icoors[ggp_ind]
            phi += j_icoor.phi
        ggp_uaid = _uaid_for_at(bt, j_icoor.great_grand_parent)

        # One-heavy-atom polymer cap (e.g. NH2): continue one bond into partner.
        if gp_uaid[1] >= 0 and ggp_uaid == p_uaid:
            ggp_uaid = (-1, gp_uaid[1], 1)
            if atom_is_hydrogen[j]:
                phi += cap_phi_offsets.setdefault(p_uaid, numpy.pi - phi)

        ggp_ind_backup = None
        phi_backup = phi
        if j_icoor.great_grand_parent not in at_idx:
            while j_icoor.great_grand_parent not in at_idx:
                ggp_ind_backup = bt.icoors_index[j_icoor.great_grand_parent]
                j_icoor = bt.icoors[ggp_ind_backup]
                phi_backup += j_icoor.phi
        elif not atom_is_hydrogen[at_idx[j_icoor.great_grand_parent]]:
            seen_backup = set()
            while True:
                reference = j_icoor.great_grand_parent
                candidate = bt.icoors[bt.icoors_index[reference]]
                fixed_axis = (
                    candidate.parent == own.parent
                    and candidate.grand_parent == own.grand_parent
                    and at_idx.get(reference, -1) not in torsion_defining_atoms
                )
                ref_is_leaf = reference in at_idx and is_leaf_arr[at_idx[reference]]
                if not (ref_is_leaf or fixed_axis):
                    break
                ggp_ind_backup = bt.icoors_index[reference]
                if ggp_ind_backup in seen_backup:
                    break
                seen_backup.add(ggp_ind_backup)
                j_icoor = bt.icoors[ggp_ind_backup]
                phi_backup += j_icoor.phi

        cycle_partner = partner_of_nonleaf_sibling.get(j)
        if cycle_partner is not None:
            partner = bt.icoors[bt.icoors_index[bt.atoms[cycle_partner].name]]
            icoor_uaids[j] = (
                p_uaid,
                gp_uaid,
                _uaid_for_at(bt, partner.great_grand_parent),
            )
            icoor_geom[j] = (own.phi + partner.phi, numpy.pi - own.theta, own.d)
            continue

        sibling = bt.leaf_atom_ann.terminal_chi_sibling[j]
        if sibling != -1:
            sib_name = bt.atoms[sibling].name
            sib_icoor = bt.icoors[bt.icoors_index[sib_name]]
            icoor_uaids[j] = (p_uaid, gp_uaid, _uaid_for_at(bt, sib_name))
            icoor_geom[j] = (-sib_icoor.phi, theta, d)
            continue

        icoor_uaids[j] = (p_uaid, gp_uaid, ggp_uaid)
        icoor_geom[j] = (phi, theta, d)
        if ggp_ind_backup is not None:
            icoor_uaids_backup[j] = (
                p_uaid,
                gp_uaid,
                _uaid_for_at(bt, j_icoor.great_grand_parent),
            )
            icoor_geom_backup[j] = (phi_backup, theta, d)

    bt.leaf_atom_icoor_ann = BlockTypeLeafAtomICoorAnnotation(
        icoor_geom, icoor_uaids, icoor_geom_backup, icoor_uaids_backup
    )


def _determine_h_completion_for_block_type(bt, atom_is_hydrogen):
    """Flag per block type which added H should be placed from heavy-neighbor geometry."""
    if hasattr(bt, "h_completion_ann"):
        return
    n = bt.n_atoms
    is_h = numpy.asarray(atom_is_hydrogen).astype(bool)[:n]
    eligible = numpy.zeros(n, dtype=bool)
    parent = numpy.full(n, -1, dtype=numpy.int32)
    neigh = numpy.full((n, _H_COMPLETION_MAX_NEIGH), -1, dtype=numpy.int32)
    n_neigh = numpy.zeros(n, dtype=numpy.int32)
    dist = numpy.zeros(n, dtype=numpy.float32)
    par_conn = numpy.full((n, _H_COMPLETION_MAX_NEIGH), -1, dtype=numpy.int32)
    n_par_conn = numpy.zeros(n, dtype=numpy.int32)

    structural = {bt.down_connection_ind, bt.up_connection_ind}
    conjugated_atoms = {
        int(at)
        for i, at in enumerate(bt.ordered_connection_atoms)
        if i not in structural
    }
    regenerated = getattr(bt, "hydrogens_regenerated", False)
    if regenerated or conjugated_atoms:
        adj = [[] for _ in range(n)]
        for a0, a1 in bt.bond_indices:
            adj[int(a0)].append(int(a1))
        conns_on_atom = {}
        for ci, at in enumerate(bt.ordered_connection_atoms):
            conns_on_atom.setdefault(int(at), []).append(ci)
        for j in range(n):
            if not is_h[j] or len(adj[j]) != 1:
                continue
            par = adj[j][0]
            if is_h[par]:
                continue
            par_heavy = [k for k in adj[par] if not is_h[k]]
            par_n_h = sum(1 for k in adj[par] if is_h[k])
            par_conns = conns_on_atom.get(par, [])
            if (
                not 2 <= len(par_heavy) + len(par_conns) <= _H_COMPLETION_MAX_NEIGH
                or par_n_h != 1
            ):
                continue
            if not regenerated and par not in conjugated_atoms:
                continue
            eligible[j] = True
            parent[j] = par
            n_neigh[j] = len(par_heavy)
            neigh[j, : len(par_heavy)] = par_heavy
            n_par_conn[j] = len(par_conns)
            par_conn[j, : len(par_conns)] = par_conns
            dist[j] = float(bt.icoors[bt.icoors_index[bt.atoms[j].name]].d)

    bt.h_completion_ann = BlockTypeHCompletionAnnotation(
        eligible, parent, neigh, n_neigh, dist, par_conn, n_par_conn
    )


def prepare_leaf_atom_flags(block_types, atom_is_hydrogen, max_n_atoms):
    is_leaf_atom = numpy.zeros((len(block_types), max_n_atoms), dtype=bool)
    terminal_chi_sibling = numpy.full(
        (len(block_types), max_n_atoms), -1, dtype=numpy.int64
    )

    for i, block_type in enumerate(block_types):
        _annotate_block_type_atom_is_leaf_atom(block_type, atom_is_hydrogen[i, :])
        is_leaf_atom[i, : block_type.n_atoms] = block_type.leaf_atom_ann.is_leaf
        terminal_chi_sibling[i, : block_type.n_atoms] = (
            block_type.leaf_atom_ann.terminal_chi_sibling.astype(numpy.int64)
        )

    small_components = [
        bt.n_atoms == 3 and not bt.connections and not bt.properties.polymer.is_polymer
        for bt in block_types
    ]
    conformer_types = [
        (
            not bt.properties.polymer.is_polymer
            or not bt.properties.is_canonical
            or bt.properties.polymer.polymer_type == "nucleic_acid"
        )
        and (bt.n_atoms > 3 or bool(bt.connections) or small_components[i])
        for i, bt in enumerate(block_types)
    ]
    conformer_atoms = None
    has_conformer_frames = any(conformer_types)
    if has_conformer_frames:
        rebuildable = numpy.zeros((len(block_types), max_n_atoms), dtype=bool)
        for i, bt in enumerate(block_types):
            if conformer_types[i]:
                mainchain = set(bt.properties.polymer.mainchain_atoms or ())
                rebuildable[i, : bt.n_atoms] = numpy.asarray(
                    [atom.name not in mainchain for atom in bt.atoms]
                )
                if small_components[i]:
                    rebuildable[i] &= numpy.asarray(atom_is_hydrogen[i], dtype=bool)
                elif bt.properties.is_canonical:
                    rebuildable[i] &= is_leaf_atom[i]
                if bt.properties.polymer.polymer_type == "nucleic_acid":
                    for name in ("P", "O4'", "C1'", "C2'", "O2'"):
                        atom = bt.atom_to_idx.get(name)
                        if atom is not None:
                            rebuildable[i, atom] = True
        conformer_atoms = rebuildable
    return SimpleNamespace(
        is_leaf_atom=is_leaf_atom,
        terminal_chi_sibling=terminal_chi_sibling,
        has_conformer_frames=has_conformer_frames,
        conformer_atoms=conformer_atoms,
        conformer_types=numpy.asarray(conformer_types, dtype=bool),
    )


def prepare_leaf_icoor_metadata(block_types, atom_is_hydrogen, max_n_atoms):
    n = len(block_types)
    uaids = numpy.full((n, max_n_atoms, 3, 3), -1, dtype=numpy.int32)
    geom = numpy.full((n, max_n_atoms, 3), -1, dtype=numpy.float32)
    uaids_b = uaids.copy()
    geom_b = geom.copy()
    for i, bt in enumerate(block_types):
        _annotate_block_type_atom_is_leaf_atom(bt, atom_is_hydrogen[i, :])
        _determine_leaf_atom_icoors_for_block_type(bt, atom_is_hydrogen[i, :])
        ann = bt.leaf_atom_icoor_ann
        k = bt.n_atoms
        geom[i, :k], uaids[i, :k] = ann.geom, ann.anc_uaids
        geom_b[i, :k], uaids_b[i, :k] = ann.geom_backup, ann.anc_uaids_backup
    return BlockTypeLeafAtomICoorAnnotation(geom, uaids, geom_b, uaids_b)


def prepare_h_completion_metadata(block_types, atom_is_hydrogen, max_n_atoms):
    n = len(block_types)
    shape = (n, max_n_atoms)
    eligible = numpy.zeros(shape, dtype=bool)
    parent = numpy.full(shape, -1, dtype=numpy.int64)
    neigh = numpy.full((*shape, _H_COMPLETION_MAX_NEIGH), -1, dtype=numpy.int64)
    n_neigh = numpy.zeros(shape, dtype=numpy.int64)
    dist = numpy.zeros(shape, dtype=numpy.float32)
    par_conn = neigh.copy()
    n_par_conn = numpy.zeros(shape, dtype=numpy.int64)
    for i, bt in enumerate(block_types):
        _determine_h_completion_for_block_type(bt, atom_is_hydrogen[i, :])
        ann, k = bt.h_completion_ann, bt.n_atoms
        eligible[i, :k], parent[i, :k] = ann.eligible, ann.parent
        neigh[i, :k], n_neigh[i, :k] = ann.neigh, ann.n_neigh
        dist[i, :k] = ann.dist
        par_conn[i, :k], n_par_conn[i, :k] = ann.par_conn, ann.n_par_conn
    return BlockTypeHCompletionAnnotation(
        eligible, parent, neigh, n_neigh, dist, par_conn, n_par_conn
    )


LIGAND_HYDROGEN_MODES = ("input", "names", "rebuild")
BONDED_H_TOLERANCE = 0.4


def validate_ligand_hydrogens(mode):
    if mode not in LIGAND_HYDROGEN_MODES:
        raise ValueError(
            f"ligand_hydrogens must be one of {LIGAND_HYDROGEN_MODES}, not {mode!r}"
        )


def prepare_hydrogen_parents(active_types, is_hydrogen, max_n_atoms):
    """A named hydrogen's heavy parent and its recorded ideal bond distance."""
    parent = numpy.full((len(active_types), max_n_atoms), -1, dtype=numpy.int64)
    length = numpy.zeros(parent.shape, dtype=numpy.float32)
    for i, bt in enumerate(active_types):
        for a0, a1 in bt.bond_indices:
            h, heavy = int(a1), int(a0)
            if is_hydrogen[i, h] and not is_hydrogen[i, heavy]:
                parent[i, h] = heavy
                length[i, h] = bt.icoors[bt.icoors_index[bt.atoms[h].name]].d
    return parent, length
