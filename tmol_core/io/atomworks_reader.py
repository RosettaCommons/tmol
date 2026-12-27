"""Read supplied structure information before tmol validates parameter requirements."""

import io
import warnings
from string import ascii_uppercase
from uuid import uuid4

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
from biotite.rust.structure.io.pdb import PDBFile as RawPDBFile, decode_hybrid36
import numpy as np
from rdkit import Chem

from atomworks.constants import (
    BOND_DISTANCE_THRESHOLD_CHNO,
    BOND_DISTANCE_THRESHOLD_CHNOPS,
    BOND_DISTANCE_THRESHOLD_OTHER,
    METAL_ELEMENTS,
)
from atomworks.io import load_pdb
from atomworks.io.config import ParseConfig
from atomworks.io.parser import parse, parse_atom_array, prepare_atom_array
from atomworks.io.transforms.categories import category_to_dict
from atomworks.io.tools.rdkit import atom_array_to_rdkit, BIOTITE_BOND_TYPE_TO_RDKIT
from atomworks.io.utils.bonds import get_struct_conn_bonds
from atomworks.io.utils.ccd import (
    build_ccd_entries_from_cif_block,
    custom_ccd_residues,
    get_polymerization_atoms,
)
from atomworks.io.utils.io_utils import get_structure, infer_pdb_file_type, read_any
from atomworks.io.utils.link_chemistry import infer_link_order

from tmol_core.io.alternates import _one_residue_per_site, _pdb_lines_with_one_alternate

_AUTHOR_FIELDS = {
    "atom_name": "auth_atom_id",
    "res_name": "auth_comp_id",
    "chain_id": "auth_asym_id",
    "res_id": "auth_seq_id",
    "ins_code": "pdbx_PDB_ins_code",
}
_FIELDS = [
    *_AUTHOR_FIELDS.values(),
    "entity_id",
    "pdbx_formal_charge",
    "partial_charge",
]


from tmol_core.io.atom_array import INFERRED_POLYMER_BOND  # noqa: E402

_RETAINED_ANNOTATIONS = frozenset(
    (
        INFERRED_POLYMER_BOND,
        *"chain_id res_id ins_code res_name hetero atom_name element charge entity_id "
        "pdbx_formal_charge partial_charge is_polymer chain_type chem_comp_type "
        "auth_asym_id occupancy b_factor chain_iid transformation_id".split(),
    )
)


def _residue_positions(array):
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    return np.repeat(np.arange(len(starts) - 1, dtype=np.int32), np.diff(starts))


def _conect_pairs(lines, atom_ids, *, default=None):
    serial = {int(v): i for i, v in enumerate(atom_ids)}
    pairs = set()
    for line in lines:
        if line.startswith("CONECT"):
            atoms = [
                serial.get(decode_hybrid36(line[k : k + 5]), default)
                for k in range(6, 31, 5)
                if line[k : k + 5].strip()
            ]
            if atoms and atoms[0] is not None:
                pairs.update(
                    frozenset((atoms[0], j)) for j in atoms[1:] if j is not None
                )
    return pairs


def _extract_link_partners(lines):
    partners = []
    for line in lines:
        if not line.startswith("LINK  "):
            continue
        padded = line.ljust(80)
        if {padded[59:65].strip(), padded[66:72].strip()} - {"", "1555"}:
            continue
        partners.append(
            tuple(
                (
                    padded[k + 9].strip(),
                    padded[k + 10 : k + 14].strip(),
                    padded[k + 14].strip(),
                    padded[k + 5 : k + 8].strip(),
                    padded[k : k + 4].strip(),
                )
                for k in (12, 42)
            )
        )
    return partners


def _atom_identity_index(
    chains, res_ids, ins_codes, res_names, atom_names, indices=None
):
    index = {}
    for pos, key in enumerate(
        zip(chains, res_ids, ins_codes, res_names, atom_names, strict=True)
    ):
        val = pos if indices is None else indices[pos]
        if val is not None:
            index.setdefault(tuple(str(k).strip() for k in key), val)
    return index


def _pdb_declared_pairs(array, path, model, *, raw_file=None):
    """CONECT/LINK endpoints present in the selected conformer, without inference."""
    file = read_any(path) if raw_file is None else raw_file
    link_partners = _extract_link_partners(file.lines)
    pairs = _conect_pairs(file.lines, array.atom_id.tolist())
    if link_partners:
        serial = {int(v): i for i, v in enumerate(array.atom_id.tolist())}
        authored = RawPDBFile.get_structure(
            file, model=model, altloc="all", extra_fields=["atom_id"]
        )
        index = _atom_identity_index(
            authored.chain_id.tolist(),
            authored.res_id.tolist(),
            authored.ins_code.tolist(),
            authored.res_name.tolist(),
            authored.atom_name.tolist(),
            [serial.get(aid) for aid in authored.atom_id.tolist()],
        )
        for p0, p1 in link_partners:
            i, j = index.get(p0), index.get(p1)
            if i is not None and j is not None:
                pairs.add(frozenset((i, j)))
    return pairs


def _with_declared_pdb_bonds(array, declared):
    """Type declared links and restore polymer links across residue-number gaps."""
    if not declared:
        return array.bonds
    bonds = array.bonds if array.bonds is not None else struc.BondList(len(array))
    residue = _residue_positions(array)
    with custom_ccd_residues(getattr(array, "_custom_ccd_registry", {})):
        for i, j, kind in bonds.as_array():
            if (
                kind == struc.BondType.ANY
                and residue[i] != residue[j]
                and frozenset((int(i), int(j))) in declared
            ):
                bonds.add_bond(
                    int(i),
                    int(j),
                    infer_link_order(
                        array, int(i), int(j), allow_missing_templates=True
                    ),
                )
    existing = {frozenset(pair) for pair in bonds.as_array()[:, :2]}
    for i, j in (sorted(pair) for pair in declared - existing):
        first = get_polymerization_atoms(str(array.res_name[i]))
        second = get_polymerization_atoms(str(array.res_name[j]))
        if (array.atom_name[i], array.atom_name[j]) in (
            (first[0], second[1]),
            (first[1], second[0]),
        ):
            bonds.add_bond(
                i, j, infer_link_order(array, i, j, allow_missing_templates=True)
            )
    return bonds


def _mark_inferred_polymer_bonds(array, declared_pairs):
    if array.bonds is None:
        return
    residue = _residue_positions(array)
    bonds = array.bonds.as_array()
    crossing = (
        bonds[
            (residue[bonds[:, 0]] != residue[bonds[:, 1]])
            & (bonds[:, 2] != struc.BondType.COORDINATION)
        ]
        if len(bonds)
        else bonds
    )
    tags = np.full(len(array), "", dtype=object)
    if len(crossing):
        degree = np.bincount(crossing[:, :2].ravel(), minlength=len(array))
        res_names = array.res_name.tolist()
        atom_names = array.atom_name.tolist()
        chain_ids = array.chain_id.tolist()
        res_pos = residue.tolist()
        ports = {name: get_polymerization_atoms(name) for name in set(res_names)}
        namespace = uuid4().hex
        for a, b, _ in crossing.tolist():
            if (
                abs(res_pos[a] - res_pos[b]) == 1
                and chain_ids[a] == chain_ids[b]
                and degree[a] == 1
                and degree[b] == 1
                and (not declared_pairs or frozenset((a, b)) not in declared_pairs)
            ):
                first, second = ports[res_names[a]], ports[res_names[b]]
                if (atom_names[a], atom_names[b]) in (
                    (first[0], second[1]),
                    (first[1], second[0]),
                ):
                    tags[a] = tags[b] = f"{namespace}:{a}:{b}"
    array.set_annotation(INFERRED_POLYMER_BOND, tags)


def _polymer_from_backbone_bonds(array, *, declared_pairs=None):
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    residue_of = np.repeat(np.arange(len(starts) - 1, dtype=np.int32), np.diff(starts))
    polymer = ~array.hetero[starts[:-1]]
    anchors = np.flatnonzero(polymer)
    backbone_links = []

    if array.bonds is not None and not polymer.all():
        bonds = array.bonds.as_array()[:, :2]
        first, second = residue_of[bonds[:, 0]], residue_of[bonds[:, 1]]
        crossing = bonds[(first != second) & ~(polymer[first] & polymer[second])]
        ports = {
            str(name): get_polymerization_atoms(str(name))
            for name in np.unique(array.res_name[crossing])
        }
        for i, j in crossing:
            if array.auth_asym_id[i] != array.auth_asym_id[j]:
                continue
            near, far = ports[str(array.res_name[i])], ports[str(array.res_name[j])]
            joined = (str(array.atom_name[i]), str(array.atom_name[j]))
            if joined in ((near[0], far[1]), (near[1], far[0])):
                if (
                    declared_pairs is not None
                    and frozenset((int(i), int(j))) not in declared_pairs
                ):
                    array.bonds.remove_bond(int(i), int(j))
                    continue
                polymer[residue_of[[i, j]]] = True
                left, right = residue_of[[i, j]]
                if joined == (near[1], far[0]):
                    left, right = right, left
                backbone_links.append((left, right))

    array.set_annotation("is_polymer", polymer[residue_of])
    if declared_pairs is not None and backbone_links:
        return _rejoin_declared_polymer_residues(array, starts, anchors, backbone_links)
    return array


def _rejoin_declared_polymer_residues(array, starts, anchors, backbone_links):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(len(backbone_links)), np.array(backbone_links).T),
        shape=(len(starts) - 1, len(starts) - 1),
    )
    component = connected_components(graph, directed=False)[1]
    owners = {}
    for label in np.unique(component[np.asarray(backbone_links).ravel()]):
        anchored = anchors[component[anchors] == label]
        chains = np.unique(array.chain_id[starts[anchored]])
        if len(chains) == 1:
            owners[label] = chains[0]
    movable = np.isin(component, list(owners))
    movable[anchors] = False
    if movable.any():
        previous, following = {}, {}
        for left, right in backbone_links:
            if following.get(left, right) != right or previous.get(right, left) != left:
                raise ValueError("Multiple partners for a declared polymer attachment")
            following[left], previous[right] = right, left
        placed = set()

        def walk(anchor, neighbors):
            path = []
            residue = neighbors.get(anchor)
            while residue is not None and movable[residue] and residue not in placed:
                placed.add(residue)
                path.append(residue)
                array.chain_id[starts[residue] : starts[residue + 1]] = owners[
                    component[residue]
                ]
                residue = neighbors.get(residue)
            return path

        order = []
        for residue in np.flatnonzero(~movable):
            order.extend(reversed(walk(residue, previous)))
            order.append(residue)
            order.extend(walk(residue, following))
        assert len(order) == len(starts) - 1
        return array[
            np.concatenate([np.arange(starts[r], starts[r + 1]) for r in order])
        ]
    return array


def _declared_cif_pairs(array, block, bond_types=("covale", "disulf", "metalc")):
    struct_conn = category_to_dict(block, "struct_conn")
    alternate_atoms = set()
    if "label_alt_id" in array.get_annotation_categories():
        with_altloc = ~np.isin(array.label_alt_id, (".", "?", " ", ""))
        alternate_atoms = set(
            zip(
                array.chain_id[with_altloc],
                array.res_id.astype(str)[with_altloc],
                array.res_name[with_altloc],
                array.atom_name[with_altloc],
                strict=True,
            )
        )
    for partner in (1, 2):
        alt_col = f"pdbx_ptnr{partner}_label_alt_id"
        if alt_col in struct_conn:
            residue_ids = struct_conn[f"ptnr{partner}_label_seq_id"]
            residue_ids = np.where(
                residue_ids == ".",
                struct_conn.get(f"ptnr{partner}_auth_seq_id", residue_ids),
                residue_ids,
            )
            partner_atoms = zip(
                struct_conn[f"ptnr{partner}_label_asym_id"],
                residue_ids,
                struct_conn[f"ptnr{partner}_label_comp_id"],
                struct_conn[f"ptnr{partner}_label_atom_id"],
                strict=True,
            )
            has_alternate = np.array(
                [atom in alternate_atoms for atom in partner_atoms], dtype=bool
            )
            struct_conn[alt_col] = np.where(has_alternate, struct_conn[alt_col], ".")
    if struct_conn:
        struct_conn["pdbx_value_order"] = np.full(
            len(struct_conn["conn_type_id"]), "sing"
        )
    return get_struct_conn_bonds(
        array, struct_conn, add_bond_types=bond_types, distance_policy="keep"
    ).as_array()[:, :2]


def _one_disulfide_per_sulfur(array):
    bonds = array.bonds.as_array()
    if not len(bonds):
        return array.bonds
    sulfur = (array.element == "S") | (array.element == "s")
    if not sulfur.any():
        return array.bonds
    i, j = bonds[:, 0], bonds[:, 1]
    ss_idx = np.flatnonzero(sulfur[i] & sulfur[j])
    if not len(ss_idx):
        return array.bonds
    starts = struc.get_residue_starts(array)
    rows = ss_idx[
        np.searchsorted(starts, i[ss_idx], side="right")
        != np.searchsorted(starts, j[ss_idx], side="right")
    ]
    if len(rows) <= 1 or len(np.unique(bonds[rows, :2])) == 2 * len(rows):
        return array.bonds
    length = np.linalg.norm(array.coord[i[rows]] - array.coord[j[rows]], axis=-1)
    bonded, dropped = set(), []
    for k in np.argsort(
        np.nan_to_num(np.abs(length - 2.04), nan=np.inf), kind="stable"
    ):
        pair = {int(i[rows[k]]), int(j[rows[k]])}
        if pair & bonded:
            dropped.append(k)
        else:
            bonded |= pair
    warnings.warn(
        "Dropping disulfides that share a sulfur with one nearer 2.04 A: "
        + ", ".join(
            f"{array.chain_id[i[rows[k]]]}:{array.res_id[i[rows[k]]]}-"
            f"{array.chain_id[j[rows[k]]]}:{array.res_id[j[rows[k]]]} ({length[k]:.2f} A)"
            for k in dropped
        ),
        stacklevel=2,
    )
    return struc.BondList(len(array), np.delete(bonds, rows[dropped], axis=0))


def _renumbered_decreasing_chains(array):
    res_id, ins_code = array.res_id.copy(), array.ins_code.copy()
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    if len(starts) <= 1:
        return res_id, ins_code, []
    first = starts[:-1]
    res_chains, res_ids = array.chain_id[first].tolist(), res_id[first].tolist()
    last_id: dict[str, int] = {}
    decreasing_set: set[str] = set()
    decreasing_order: list[str] = []
    for chain, rid in zip(res_chains, res_ids):
        prev = last_id.get(chain)
        if prev is not None and rid < prev and chain not in decreasing_set:
            decreasing_set.add(chain)
            decreasing_order.append(str(chain))
        last_id[chain] = rid
    if not decreasing_set:
        return res_id, ins_code, []
    counts = dict.fromkeys(decreasing_set, 0)
    starts_list = starts.tolist()
    for chain, begin, end in zip(res_chains, starts_list[:-1], starts_list[1:]):
        if chain in decreasing_set:
            counts[chain] += 1
            res_id[begin:end] = counts[chain]
            ins_code[begin:end] = ""
    return res_id, ins_code, decreasing_order


def _link_bonds(array, lines):
    link_partners = _extract_link_partners(lines)
    if not link_partners:
        return struc.BondList(len(array))
    index = _atom_identity_index(
        array.auth_asym_id.tolist(),
        array.res_id.tolist(),
        array.ins_code.tolist(),
        array.res_name.tolist(),
        array.atom_name.tolist(),
    )
    elements = [e.upper() for e in array.element.tolist()]
    bonds = []
    for p0, p1 in link_partners:
        i, j = index.get(p0), index.get(p1)
        if i is None or j is None:
            continue
        pair = {elements[i], elements[j]}
        limit = (
            BOND_DISTANCE_THRESHOLD_CHNO
            if pair <= set("CHNO")
            else (
                BOND_DISTANCE_THRESHOLD_CHNOPS
                if pair <= set("CHNOPS")
                else BOND_DISTANCE_THRESHOLD_OTHER
            )
        )
        if np.linalg.norm(array.coord[i] - array.coord[j]) <= limit:
            bonds.append(
                (
                    i,
                    j,
                    (
                        struc.BondType.COORDINATION
                        if pair & METAL_ELEMENTS
                        else struc.BondType.ANY
                    ),
                )
            )
    return struc.BondList(len(array), np.array(bonds, dtype=np.int64).reshape(-1, 3))


def _stated_hetero_bonds(array, lines):
    residue = _residue_positions(array)
    shared = array.hetero & np.isin(array.res_name, array.res_name[~array.hetero])
    bonds = array.bonds.as_array()
    inside = shared[bonds[:, 0]] & (residue[bonds[:, 0]] == residue[bonds[:, 1]])
    stated = _conect_pairs(lines, array.atom_id.tolist(), default=-1)
    if not inside.any():
        return array.bonds, stated
    kept = [frozenset((int(i), int(j))) in stated for i, j in bonds[inside, :2]]
    bonds[np.flatnonzero(inside)[kept], 2] = struc.BondType.ANY
    inside[np.flatnonzero(inside)[kept]] = False
    return struc.BondList(len(array), bonds[~inside]), stated


def _extends_polymer(array, starts, anchor, residue, step):
    port = get_polymerization_atoms(str(array.res_name[starts[anchor]]))[step < 0]
    at = starts[anchor] + np.flatnonzero(
        array.atom_name[starts[anchor] : starts[anchor + 1]] == port
    )
    atoms = array.coord[starts[residue] : starts[residue + 1]]
    return bool(
        (
            np.linalg.norm(atoms[:, None] - array.coord[at], axis=-1)
            <= BOND_DISTANCE_THRESHOLD_CHNO
        ).any()
    )


def _mark_stated_polymer_ports(array, declared_pairs):
    from tmol_core.io.input_termini import EXPLICIT_TERMINI, _with_stated_termini
    from tmol_core.chemical.default import (
        default_patched_chemical_database,
        default_canonical_ordering,
    )

    residue = _residue_positions(array)
    bonds = array.bonds.as_array()
    inferred = residue[bonds[:, 0]] != residue[bonds[:, 1]]
    if declared_pairs and inferred.any():
        for idx in np.flatnonzero(inferred).tolist():
            if frozenset((int(bonds[idx, 0]), int(bonds[idx, 1]))) in declared_pairs:
                inferred[idx] = False
    co = default_canonical_ordering()
    cand_bonds = (
        struc.BondList(len(array), bonds[~inferred]) if inferred.any() else array.bonds
    )
    marked = _with_stated_termini(
        array, default_patched_chemical_database(), co, bonds=cand_bonds
    )
    if EXPLICIT_TERMINI not in marked.get_annotation_categories():
        return array
    flags = marked.get_annotation(EXPLICIT_TERMINI)
    if not flags.any():
        return array
    closed = set()
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    for begin, end in zip(starts[:-1], starts[1:]):
        if not flags[begin]:
            continue
        name = str(array.res_name[begin])
        required = co.restypes_required_mainchain_atoms.get(name)
        resolved = np.isfinite(array.coord[begin:end]).all(-1)
        if not required or not set(required) <= set(
            array.atom_name[begin:end][resolved]
        ):
            continue
        upper, lower = get_polymerization_atoms(name)
        for side, port in ((1, lower), (2, upper)):
            if flags[begin] & side:
                closed.update(
                    begin + np.flatnonzero(array.atom_name[begin:end] == port)
                )
    if closed:
        array.set_annotation(
            "_tmol_closed_polymer_port", np.isin(np.arange(len(array)), list(closed))
        )
    return array


def _read_pdb(path, model, *, raw_file=None):
    from tmol_core.ligand._mol2_names import _disambiguated_atom_names

    raw_file = read_any(path) if raw_file is None else raw_file
    lines = _pdb_lines_with_one_alternate(raw_file.lines, model)
    text = "\n".join(lines) + "\n"
    array, _ = load_pdb(io.StringIO(text), model=model)
    if array.coord.ndim == 3:
        array = array[0]
    authored = RawPDBFile.get_structure(
        read_any(io.StringIO(text)),
        model=model,
        altloc="first",
        extra_fields=["atom_id"],
    )
    chain_of = dict(zip(authored.atom_id.tolist(), authored.chain_id.tolist()))
    array.set_annotation(
        "auth_asym_id", np.array([chain_of[i] for i in array.atom_id.tolist()])
    )
    array.bonds, declared_pairs = _stated_hetero_bonds(array, lines)
    links = _link_bonds(array, lines)
    array.bonds = array.bonds.merge(links)
    declared_pairs.update(frozenset((int(i), int(j))) for i, j, _ in links.as_array())
    array = _mark_stated_polymer_ports(array, declared_pairs)
    array = _polymer_from_backbone_bonds(array, declared_pairs=declared_pairs)
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    author = array.auth_asym_id[starts[:-1]]
    for chain in np.unique(author[~array.hetero[starts[:-1]]]):
        records = np.flatnonzero((author == chain) & ~array.hetero[starts[:-1]])
        joined = list(range(records[0] + 1, records[-1]))
        for anchor, step in ((records[0], -1), (records[-1], 1)):
            while (
                0 <= anchor + step < len(author)
                and author[anchor + step] == chain
                and _extends_polymer(array, starts, anchor, anchor + step, step)
            ):
                anchor += step
                joined.append(anchor)
        for residue in joined:
            if author[residue] == chain:
                array.chain_id[starts[residue] : starts[residue + 1]] = chain
    order = np.arange(len(array))
    for chain in np.unique(array.chain_id[array.hetero]):
        in_chain = np.flatnonzero(array.chain_id == chain)
        if array.hetero[in_chain].all():
            order[in_chain] = in_chain[
                np.argsort(array.res_id[in_chain], kind="stable")
            ]
    atom_names = array.atom_name.tolist()
    for begin, end in zip(starts[:-1].tolist(), starts[1:].tolist()):
        names = atom_names[begin:end]
        if len(set(names)) < len(names):
            array.atom_name[begin:end] = _disambiguated_atom_names(names)
    blank = array.auth_asym_id == ""
    if blank.any():
        free = next(c for c in ascii_uppercase if c not in array.auth_asym_id)
        array.chain_id[blank] = array.auth_asym_id[blank] = free
    return array[order]


def _heavy(array):
    return ~np.isin(np.char.upper(array.element.astype(str)), ("H", "D"))


def _atoms(array):
    return set(zip(array.atom_name.tolist(), np.char.upper(array.element.astype(str))))


def _bond_table(array, rows=slice(None)):
    names = array.atom_name.astype(str)
    return {
        frozenset((names[i], names[j])): int(t)
        for i, j, t in array.bonds.as_array()[rows]
    }


def _own_template(residue, entry):
    from tmol_core.io.assemble import _component_template

    template = _component_template(residue)
    heavy, pairs = _heavy(template), _bond_table(entry)
    bonds = template.bonds.as_array()
    to_h = ~(heavy[bonds[:, 0]] & heavy[bonds[:, 1]])
    fits = _atoms(template[heavy]) <= _atoms(entry)
    fits &= _compatible_bonds(_bond_table(template, ~to_h), entry)
    kind = str(entry.chem_comp_type[0]) if fits else "NON-POLYMER"
    template.set_annotation("chem_comp_type", np.full(len(template), kind))
    if fits:
        index = {n: i for i, n in enumerate(template.atom_name.tolist())}
        stated = set(bonds[to_h, :2].ravel().tolist()) - set(np.flatnonzero(heavy))
        known = [
            (index[a], index[b], t)
            for (a, b), t in ((tuple(p), t) for p, t in pairs.items())
            if a in index and b in index and not {index[a], index[b]} & stated
        ]
        bonds[to_h, 2] = struc.BondType.SINGLE
        bonds = np.concatenate([bonds[to_h], np.reshape(known, (-1, 3))])
        template.bonds = struc.BondList(len(template), bonds.astype(np.uint32))
        charge = dict(zip(entry.atom_name.tolist(), entry.charge.tolist()))
        template.charge[heavy] = [charge[n] for n in template.atom_name[heavy]]
    return template, fits


def _compatible_bonds(stated, entry):
    known = _bond_table(entry)
    if not stated.keys() <= known.keys():
        return False
    explicit = {
        pair: kind for pair, kind in stated.items() if kind != struc.BondType.ANY
    }
    if all(kind == known[pair] for pair, kind in explicit.items()):
        return True
    try:
        reference = atom_array_to_rdkit(
            entry,
            sanitize=False,
            attempt_fixing_corrupted_molecules=False,
            annotations_to_keep=[],
        )
        Chem.SanitizeMol(reference)
        molecule = Chem.Mol(reference)
        Chem.Kekulize(molecule, clearAromaticFlags=True)
        index = {name: i for i, name in enumerate(entry.atom_name)}
        for (a, b), kind in explicit.items():
            molecule.GetBondBetweenAtoms(index[a], index[b]).SetBondType(
                BIOTITE_BOND_TYPE_TO_RDKIT[kind][0]
            )
        Chem.SanitizeMol(molecule)
        return all(
            bond.GetBondType() == reference.GetBondWithIdx(bond.GetIdx()).GetBondType()
            for bond in molecule.GetBonds()
        )
    except (ValueError, RuntimeError):
        return False


def _own_components(array, names=None):
    from tmol_core.io.cif import _component_dictionary_template

    bounds = struc.get_residue_starts(array, add_exclusive_stop=True)
    residue = struc.get_all_residue_positions(array)
    chosen = array.hetero if names is None else np.isin(array.res_name, list(names))
    bonds = array.bonds.as_array()
    within = residue[bonds[:, 0]] == residue[bonds[:, 1]]
    if names is not None:
        within &= _heavy(array)[bonds[:, 0]] & _heavy(array)[bonds[:, 1]]
    templates = {}
    for name in np.unique(array.res_name[chosen]).tolist():
        entry = _component_dictionary_template(name)
        mine = chosen & (array.res_name == name)
        if entry is None or (
            _atoms(array[mine & _heavy(array)]) <= _atoms(entry)
            and _compatible_bonds(_bond_table(array, within & mine[bonds[:, 0]]), entry)
        ):
            continue
        r = max(np.unique(residue[mine]), key=lambda r: bounds[r + 1] - bounds[r])
        template, fits = _own_template(array[bounds[r] : bounds[r + 1]], entry)
        if names is None and name in array.res_name[~array.hetero]:
            if fits:
                continue
            from tmol_core.ligand._preparation import _unused_ligand_name

            name = _unused_ligand_name(set(array.res_name.tolist()))
            array.res_name[mine] = name
            template.res_name[:] = name
        templates[name] = template
    return array, templates


def _own_cif_components(block, model):
    if block is None or "chem_comp_bond" not in block:
        return {}
    bonded = set(block["chem_comp_bond"]["comp_id"].as_array(str))
    if "chem_comp_atom" in block:
        bonded -= set(block["chem_comp_atom"]["comp_id"].as_array(str))
    if not bonded:
        return {}
    atoms = pdbx.get_structure(
        block, model=model, altloc="first", include_bonds=True, extra_fields=["charge"]
    )
    return _own_components(atoms, bonded)[1]


def _parse_repairing_author_numbering(path, config, model, assembly_id):
    is_pdb = infer_pdb_file_type(path) == "pdb"
    raw_file = read_any(path) if is_pdb else None
    pdb_array, templates = (
        _own_components(_read_pdb(path, model, raw_file=raw_file))
        if is_pdb
        else (None, {})
    )
    try:
        if is_pdb:
            with custom_ccd_residues(templates):
                return parse_atom_array(pdb_array, config=config), templates, raw_file
        result = parse(path, config=config)
        templates = _own_cif_components(result["cif_block"], model)
        if templates:
            with custom_ccd_residues(templates):
                result = parse(path, config=config)
        return result, templates, None
    except ValueError as refused:
        if assembly_id is not None or "non-decreasing order" not in str(refused):
            raise
        block = None
        if is_pdb:
            array = pdb_array
        else:
            file = read_any(path)
            block = getattr(file, "block", None)
            array = get_structure(file, model=model, extra_fields=_FIELDS)
            templates = {
                **build_ccd_entries_from_cif_block(block, on_mismatch="ignore"),
                **_own_cif_components(block, model),
            }
        res_id, ins_code, repaired = _renumbered_decreasing_chains(array)
        if not repaired:
            raise
        warnings.warn(
            f"Renumbering chain(s) {', '.join(repaired)}: author numbering that decreases "
            "within a chain is not an ordering that can be relied on downstream.",
            stacklevel=2,
        )
        repaired_array = array.copy()
        repaired_array.res_id, repaired_array.ins_code = res_id, ins_code
        with custom_ccd_residues(templates):
            atoms = prepare_atom_array(repaired_array, config=config, cif_block=block)
        return {"asym_unit": atoms, "cif_block": block}, templates, raw_file


def _read_structure(path, *, model=1, assembly_id=None):
    """Read PDB/CIF atoms and available bonds, supplemented from the CCD."""
    if model is None or model < 1:
        raise ValueError("The structure reader requires a positive model number")
    config = ParseConfig(
        model=model,
        add_missing_atoms=False,
        build_assembly=None if assembly_id is None else [assembly_id],
        extra_fields=_FIELDS,
        remove_ccds=[],
        remove_waters=False,
        fix_arginines=False,
        fix_ligands_at_symmetry_centers=False,
        add_bond_types_from_struct_conn=["covale", "disulf"],
        hydrogen_policy="keep",
        ccd_mirror_path=None,
        cif_ccd_on_mismatch="ignore",
        add_id_and_entity_annotations=False,
        keep_cif_block=True,
        return_atom_array_plus=True,
        long_bond_policy="keep",
        struct_conn_distance_policy="keep",
    )
    result, templates, raw_file = _parse_repairing_author_numbering(
        path, config, model, assembly_id
    )
    array = (
        result["asym_unit"]
        if assembly_id is None
        else result["assemblies"][assembly_id]
    )
    if "_tmol_closed_polymer_port" in array.get_annotation_categories():
        bonds = array.bonds.as_array()
        residue = _residue_positions(array)
        remove = (residue[bonds[:, 0]] != residue[bonds[:, 1]]) & (
            array._tmol_closed_polymer_port[bonds[:, :2]].any(axis=1)
        )
        array.bonds = struc.BondList(array.array_length(), bonds[~remove])
        array.del_annotation("_tmol_closed_polymer_port")
    array._custom_ccd_registry = {
        **getattr(array, "_custom_ccd_registry", {}),
        **templates,
    }
    if array.coord.ndim == 3:
        array = array[0]
    block = result.get("cif_block")
    if block is None and array.bonds is not None:
        from tmol_core.io.cif import _component_dictionary_template

        observed_by_res: dict[str, set[str]] = {}
        for rname, aname, elem in zip(
            array.res_name.tolist(), array.atom_name.tolist(), array.element.tolist()
        ):
            if elem not in ("H", "D"):
                observed_by_res.setdefault(rname, set()).add(aname)
        unknown_names = {
            name
            for name, obs in observed_by_res.items()
            if (tmpl := _component_dictionary_template(name)) is None
            or not obs <= set(tmpl.atom_name.tolist())
        }
        if unknown_names:
            residue = _residue_positions(array)
            bonds = array.bonds.as_array()
            i, j = bonds[:, 0], bonds[:, 1]
            bonds[
                np.isin(array.res_name, list(unknown_names))[i]
                & (residue[i] == residue[j]),
                2,
            ] = struc.BondType.ANY
            array.bonds = struc.BondList(len(array), bonds)
    if array.bonds is not None:
        array.bonds = _one_disulfide_per_sulfur(array)
    if block is None:
        declared = _pdb_declared_pairs(array, path, model, raw_file=raw_file)
        array.bonds = _with_declared_pdb_bonds(array, declared)
        array = _polymer_from_backbone_bonds(array)
    elif assembly_id is None and "struct_conn" in block:
        pairs = _declared_cif_pairs(array, block, ("metalc",))
        coord_bonds = np.column_stack(
            (pairs, np.full(len(pairs), struc.BondType.COORDINATION))
        )
        base = array.bonds if array.bonds is not None else struc.BondList(len(array))
        array.bonds = base.merge(struc.BondList(len(array), coord_bonds))
    if assembly_id is None:
        if block is not None:
            declared = {
                frozenset((int(i), int(j)))
                for i, j in _declared_cif_pairs(array, block)
            }
        _mark_inferred_polymer_bonds(array, declared)
    if assembly_id is not None:
        array.set_annotation("chain_id", array.chain_iid.copy())
    array = _one_residue_per_site(array)
    cats = array.get_annotation_categories()
    for target, source in _AUTHOR_FIELDS.items():
        if not (target == "chain_id" and assembly_id is not None) and source in cats:
            array.set_annotation(target, array.get_annotation(source).copy())
    array.ins_code[np.isin(array.ins_code, (".", "?"))] = ""
    for name in set(array.get_annotation_categories()) - _RETAINED_ANNOTATIONS:
        array.del_annotation(name)
    return array, block
