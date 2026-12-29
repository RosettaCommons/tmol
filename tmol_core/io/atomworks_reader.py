"""Read supplied structure information before tmol validates parameter requirements."""

import io
from string import ascii_uppercase
from uuid import uuid4
import warnings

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
from atomworks.io.tools.rdkit import BIOTITE_BOND_TYPE_TO_RDKIT, atom_array_to_rdkit
from atomworks.io.transforms.categories import category_to_dict
from atomworks.io.utils.bonds import get_struct_conn_bonds
from atomworks.io.utils.ccd import (
    build_ccd_entries_from_cif_block,
    custom_ccd_residues,
    get_polymerization_atoms,
)
from atomworks.io.utils.io_utils import get_structure, infer_pdb_file_type, read_any
from atomworks.io.utils.link_chemistry import infer_link_order

from tmol_core.io.alternates import _one_residue_per_site, _pdb_lines_with_one_alternate
from tmol_core.io.atom_array import INFERRED_POLYMER_BOND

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
_RETAINED_ANNOTATIONS = frozenset(
    (
        INFERRED_POLYMER_BOND,
        *"chain_id res_id ins_code res_name hetero atom_name element charge entity_id "
        "pdbx_formal_charge partial_charge is_polymer chain_type chem_comp_type "
        "auth_asym_id occupancy b_factor chain_iid transformation_id".split(),
    )
)


_LINK_COLS = ((9, 10), (10, 14), (14, 15), (5, 8), (0, 4))
_CHNO = frozenset("CHNO")
_CHNOPS = frozenset("CHNOPS")


def _residue_positions(array):
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    return np.repeat(np.arange(len(starts) - 1, dtype=np.int32), np.diff(starts))


def _bond_pair(i, j) -> frozenset[int]:
    return frozenset((int(i), int(j)))


def _polymer_port_direction(res_a, atom_a, res_b, atom_b, ports) -> int:
    near, far = ports[res_a], ports[res_b]
    pair = (atom_a, atom_b)
    return -1 if pair == (near[1], far[0]) else (1 if pair == (near[0], far[1]) else 0)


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
    out = []
    for line in lines:
        if line.startswith("LINK  "):
            p = line.ljust(80)
            if not ({p[59:65].strip(), p[66:72].strip()} - {"", "1555"}):
                out.append(
                    tuple(
                        tuple(p[k + a : k + b].strip() for a, b in _LINK_COLS)
                        for k in (12, 42)
                    )
                )
    return out


def _atom_identity_index(array, *, chain_attr="chain_id", indices=None):
    cols = (
        getattr(array, k).tolist()
        for k in (chain_attr, "res_id", "ins_code", "res_name", "atom_name")
    )
    index = {}
    for pos, key in enumerate(zip(*cols, strict=True)):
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
        idx = _atom_identity_index(
            authored, indices=[serial.get(aid) for aid in authored.atom_id.tolist()]
        )
        for p0, p1 in link_partners:
            i, j = idx.get(p0), idx.get(p1)
            if i is not None and j is not None:
                pairs.add(frozenset((i, j)))
    return pairs


def _with_declared_pdb_bonds(array, declared):
    """Type declared links and restore polymer links across residue-number gaps."""
    if not declared:
        return array.bonds
    bonds = array.bonds if array.bonds is not None else struc.BondList(len(array))
    residue = _residue_positions(array)

    def add(i, j):
        bonds.add_bond(
            i, j, infer_link_order(array, i, j, allow_missing_templates=True)
        )

    with custom_ccd_residues(getattr(array, "_custom_ccd_registry", {})):
        for i, j, kind in bonds.as_array():
            if (
                kind == struc.BondType.ANY
                and residue[i] != residue[j]
                and _bond_pair(i, j) in declared
            ):
                add(int(i), int(j))
    existing = {frozenset(pair) for pair in bonds.as_array()[:, :2]}
    for i, j in (sorted(pair) for pair in declared - existing):
        first = get_polymerization_atoms(str(array.res_name[i]))
        second = get_polymerization_atoms(str(array.res_name[j]))
        if (array.atom_name[i], array.atom_name[j]) in (
            (first[0], second[1]),
            (first[1], second[0]),
        ):
            add(i, j)
    return bonds


def _mark_inferred_polymer_bonds(array, declared_pairs):
    if array.bonds is None:
        return
    residue, bonds = _residue_positions(array), array.bonds.as_array()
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
        deg = np.bincount(crossing[:, :2].ravel(), minlength=len(array))
        rn, an = array.res_name.tolist(), array.atom_name.tolist()
        cid, rp = array.chain_id.tolist(), residue.tolist()
        ports, ns = {n: get_polymerization_atoms(n) for n in set(rn)}, uuid4().hex
        for a, b, _ in crossing.tolist():
            if (
                abs(rp[a] - rp[b]) == 1
                and cid[a] == cid[b]
                and deg[a] == deg[b] == 1
                and (not declared_pairs or frozenset((a, b)) not in declared_pairs)
                and _polymer_port_direction(rn[a], an[a], rn[b], an[b], ports)
            ):
                tags[a] = tags[b] = f"{ns}:{a}:{b}"
    array.set_annotation(INFERRED_POLYMER_BOND, tags)


def _polymer_from_backbone_bonds(array, *, declared_pairs=None):
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    res_of = np.repeat(np.arange(len(starts) - 1, dtype=np.int32), np.diff(starts))
    polymer = ~array.hetero[starts[:-1]]
    anchors, links = np.flatnonzero(polymer), []
    if array.bonds is not None and not polymer.all():
        bonds = array.bonds.as_array()[:, :2]
        r0, r1 = res_of[bonds[:, 0]], res_of[bonds[:, 1]]
        crossing = bonds[(r0 != r1) & ~(polymer[r0] & polymer[r1])]
        if len(crossing):
            ports = {
                str(n): get_polymerization_atoms(str(n))
                for n in np.unique(array.res_name[crossing])
            }
            for i, j in crossing:
                if array.auth_asym_id[i] != array.auth_asym_id[j]:
                    continue
                d = _polymer_port_direction(
                    str(array.res_name[i]),
                    str(array.atom_name[i]),
                    str(array.res_name[j]),
                    str(array.atom_name[j]),
                    ports,
                )
                if not d:
                    continue
                if (
                    declared_pairs is not None
                    and _bond_pair(i, j) not in declared_pairs
                ):
                    array.bonds.remove_bond(int(i), int(j))
                    continue
                left, right = res_of[[i, j]]
                polymer[[left, right]] = True
                links.append((right, left) if d < 0 else (left, right))
    array.set_annotation("is_polymer", polymer[res_of])
    return (
        _rejoin_declared_polymer_residues(array, starts, anchors, links)
        if declared_pairs is not None and links
        else array
    )


def _rejoin_declared_polymer_residues(array, starts, anchors, backbone_links):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n_res = len(starts) - 1
    comp = connected_components(
        coo_matrix(
            (np.ones(len(backbone_links)), np.array(backbone_links).T), (n_res, n_res)
        ),
        False,
    )[1]
    owners = {
        lbl: ch[0]
        for lbl in np.unique(comp[np.asarray(backbone_links).ravel()])
        if len(ch := np.unique(array.chain_id[starts[anchors[comp[anchors] == lbl]]]))
        == 1
    }
    movable = np.isin(comp, list(owners))
    movable[anchors] = False
    if not movable.any():
        return array
    prev, nxt = {}, {}
    for left, right in backbone_links:
        if nxt.get(left, right) != right or prev.get(right, left) != left:
            raise ValueError("Multiple partners for a declared polymer attachment")
        nxt[left], prev[right] = right, left
    placed, order = set(), []

    def walk(r, nbrs):
        path = []
        while (r := nbrs.get(r)) is not None and movable[r] and r not in placed:
            placed.add(r)
            path.append(r)
            array.chain_id[starts[r] : starts[r + 1]] = owners[comp[r]]
        return path

    for r in np.flatnonzero(~movable):
        order.extend((*reversed(walk(r, prev)), r, *walk(r, nxt)))
    assert len(order) == n_res
    return array[np.concatenate([np.arange(starts[r], starts[r + 1]) for r in order])]


def _declared_cif_pairs(array, block, bond_types=("covale", "disulf", "metalc")):
    sc, alt_atoms = category_to_dict(block, "struct_conn"), set()
    if "label_alt_id" in array.get_annotation_categories():
        alt = ~np.isin(array.label_alt_id, (".", "?", " ", ""))
        alt_atoms = set(
            zip(
                array.chain_id[alt],
                array.res_id.astype(str)[alt],
                array.res_name[alt],
                array.atom_name[alt],
                strict=True,
            )
        )
    for p in (1, 2):
        col = f"pdbx_ptnr{p}_label_alt_id"
        if col not in sc:
            continue
        rids = sc[f"ptnr{p}_label_seq_id"]
        rids = np.where(rids == ".", sc.get(f"ptnr{p}_auth_seq_id", rids), rids)
        pa = zip(
            sc[f"ptnr{p}_label_asym_id"],
            rids,
            sc[f"ptnr{p}_label_comp_id"],
            sc[f"ptnr{p}_label_atom_id"],
            strict=True,
        )
        sc[col] = np.where(
            np.array([a in alt_atoms for a in pa], dtype=bool), sc[col], "."
        )
    if sc:
        sc["pdbx_value_order"] = np.full(len(sc["conn_type_id"]), "sing")
    return get_struct_conn_bonds(
        array, sc, add_bond_types=bond_types, distance_policy="keep"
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
    a, b = i[rows], j[rows]
    length = np.linalg.norm(array.coord[a] - array.coord[b], axis=-1)
    bonded, dropped = set(), []
    for k in np.argsort(
        np.nan_to_num(np.abs(length - 2.04), nan=np.inf), kind="stable"
    ):
        pair = {int(a[k]), int(b[k])}
        if pair & bonded:
            dropped.append(k)
        else:
            bonded |= pair
    msg = ", ".join(
        f"{array.chain_id[a[k]]}:{array.res_id[a[k]]}-{array.chain_id[b[k]]}:{array.res_id[b[k]]} ({length[k]:.2f} A)"
        for k in dropped
    )
    warnings.warn(
        f"Dropping disulfides that share a sulfur with one nearer 2.04 A: {msg}",
        stacklevel=2,
    )
    return struc.BondList(len(array), np.delete(bonds, rows[dropped], axis=0))


def _renumbered_decreasing_chains(array):
    res_id, ins_code = array.res_id.copy(), array.ins_code.copy()
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    if len(starts) <= 1:
        return res_id, ins_code, []
    rchains, rids = array.chain_id[starts[:-1]].tolist(), res_id[starts[:-1]].tolist()
    last_id, dec = {}, {}
    for ch, rid in zip(rchains, rids):
        if (prev := last_id.get(ch)) is not None and rid < prev and ch not in dec:
            dec[ch] = 0
        last_id[ch] = rid
    if not dec:
        return res_id, ins_code, []
    sl = starts.tolist()
    for ch, b, e in zip(rchains, sl[:-1], sl[1:]):
        if ch in dec:
            dec[ch] += 1
            res_id[b:e], ins_code[b:e] = dec[ch], ""
    return res_id, ins_code, [str(c) for c in dec]


def _link_bonds(array, lines):
    partners = _extract_link_partners(lines)
    if not partners:
        return struc.BondList(len(array))
    idx = _atom_identity_index(array, chain_attr="auth_asym_id")
    elems, bonds = [e.upper() for e in array.element.tolist()], []
    for p0, p1 in partners:
        i, j = idx.get(p0), idx.get(p1)
        if i is None or j is None:
            continue
        pair = {elems[i], elems[j]}
        lim = (
            BOND_DISTANCE_THRESHOLD_CHNO
            if pair <= _CHNO
            else (
                BOND_DISTANCE_THRESHOLD_CHNOPS
                if pair <= _CHNOPS
                else BOND_DISTANCE_THRESHOLD_OTHER
            )
        )
        btype = (
            struc.BondType.COORDINATION if pair & METAL_ELEMENTS else struc.BondType.ANY
        )
        if np.linalg.norm(array.coord[i] - array.coord[j]) <= lim:
            bonds.append((i, j, btype))
    return struc.BondList(len(array), np.array(bonds, dtype=np.int64).reshape(-1, 3))


def _stated_hetero_bonds(array, lines):
    residue = _residue_positions(array)
    shared = array.hetero & np.isin(array.res_name, array.res_name[~array.hetero])
    bonds = array.bonds.as_array()
    inside = shared[bonds[:, 0]] & (residue[bonds[:, 0]] == residue[bonds[:, 1]])
    stated = _conect_pairs(lines, array.atom_id.tolist(), default=-1)
    if not inside.any():
        return array.bonds, stated
    kept_idx = np.flatnonzero(inside)[
        [_bond_pair(i, j) in stated for i, j in bonds[inside, :2]]
    ]
    bonds[kept_idx, 2] = struc.BondType.ANY
    inside[kept_idx] = False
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
    from tmol_core.chemical.default import (
        default_canonical_ordering,
        default_patched_chemical_database,
    )
    from tmol_core.io.input_termini import EXPLICIT_TERMINI, _with_stated_termini

    residue, bonds = _residue_positions(array), array.bonds.as_array()
    inferred = residue[bonds[:, 0]] != residue[bonds[:, 1]]
    if declared_pairs and inferred.any():
        for idx in np.flatnonzero(inferred).tolist():
            if _bond_pair(bonds[idx, 0], bonds[idx, 1]) in declared_pairs:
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
    closed, starts = set(), struc.get_residue_starts(array, add_exclusive_stop=True)
    for b, e in zip(starts[:-1], starts[1:]):
        if not flags[b]:
            continue
        name = str(array.res_name[b])
        req = co.restypes_required_mainchain_atoms.get(name)
        res = np.isfinite(array.coord[b:e]).all(-1)
        if not req or not set(req) <= set(array.atom_name[b:e][res]):
            continue
        upper, lower = get_polymerization_atoms(name)
        for side, port in ((1, lower), (2, upper)):
            if flags[b] & side:
                closed.update(b + np.flatnonzero(array.atom_name[b:e] == port))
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
    array = array[0] if array.coord.ndim == 3 else array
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
    declared_pairs.update(_bond_pair(i, j) for i, j, _ in links.as_array())
    array = _polymer_from_backbone_bonds(
        _mark_stated_polymer_ports(array, declared_pairs), declared_pairs=declared_pairs
    )
    starts = struc.get_residue_starts(array, add_exclusive_stop=True)
    author, non_het = array.auth_asym_id[starts[:-1]], ~array.hetero[starts[:-1]]
    for chain in np.unique(author[non_het]):
        recs = np.flatnonzero((author == chain) & non_het)
        joined = list(range(recs[0] + 1, recs[-1]))
        for anchor, step in ((recs[0], -1), (recs[-1], 1)):
            while (
                0 <= anchor + step < len(author)
                and author[anchor + step] == chain
                and _extends_polymer(array, starts, anchor, anchor + step, step)
            ):
                anchor += step
                joined.append(anchor)
        for r in joined:
            if author[r] == chain:
                array.chain_id[starts[r] : starts[r + 1]] = chain
    order = np.arange(len(array))
    for chain in np.unique(array.chain_id[array.hetero]):
        in_c = np.flatnonzero(array.chain_id == chain)
        if array.hetero[in_c].all():
            order[in_c] = in_c[np.argsort(array.res_id[in_c], kind="stable")]
    anames = array.atom_name.tolist()
    for b, e in zip(starts[:-1].tolist(), starts[1:].tolist()):
        if len(set(anames[b:e])) < e - b:
            array.atom_name[b:e] = _disambiguated_atom_names(anames[b:e])
    blank = array.auth_asym_id == ""
    if blank.any():
        array.chain_id[blank] = array.auth_asym_id[blank] = next(
            c for c in ascii_uppercase if c not in array.auth_asym_id
        )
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

    tmpl = _component_template(residue)
    heavy, pairs = _heavy(tmpl), _bond_table(entry)
    bonds = tmpl.bonds.as_array()
    to_h = ~(heavy[bonds[:, 0]] & heavy[bonds[:, 1]])
    fits = _atoms(tmpl[heavy]) <= _atoms(entry)
    fits &= _compatible_bonds(_bond_table(tmpl, ~to_h), entry)
    tmpl.set_annotation(
        "chem_comp_type",
        np.full(len(tmpl), str(entry.chem_comp_type[0]) if fits else "NON-POLYMER"),
    )
    if fits:
        idx = {n: i for i, n in enumerate(tmpl.atom_name.tolist())}
        stated = set(bonds[to_h, :2].ravel().tolist()) - set(np.flatnonzero(heavy))
        known = [
            (idx[a], idx[b], t)
            for p, t in pairs.items()
            for a, b in (tuple(p),)
            if a in idx and b in idx and not {idx[a], idx[b]} & stated
        ]
        bonds[to_h, 2] = struc.BondType.SINGLE
        tmpl.bonds = struc.BondList(
            len(tmpl),
            np.concatenate([bonds[to_h], np.reshape(known, (-1, 3))]).astype(np.uint32),
        )
        chg = dict(zip(entry.atom_name.tolist(), entry.charge.tolist()))
        tmpl.charge[heavy] = [chg[n] for n in tmpl.atom_name[heavy]]
    return tmpl, fits


def _compatible_bonds(stated, entry):
    known = _bond_table(entry)
    if not stated.keys() <= known.keys():
        return False
    explicit = {p: k for p, k in stated.items() if k != struc.BondType.ANY}
    if all(k == known[p] for p, k in explicit.items()):
        return True
    try:
        ref = atom_array_to_rdkit(
            entry,
            sanitize=False,
            attempt_fixing_corrupted_molecules=False,
            annotations_to_keep=[],
        )
        Chem.SanitizeMol(ref)
        mol = Chem.Mol(ref)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        idx = {n: i for i, n in enumerate(entry.atom_name)}
        for (a, b), kind in explicit.items():
            mol.GetBondBetweenAtoms(idx[a], idx[b]).SetBondType(
                BIOTITE_BOND_TYPE_TO_RDKIT[kind][0]
            )
        Chem.SanitizeMol(mol)
        return all(
            b.GetBondType() == ref.GetBondWithIdx(b.GetIdx()).GetBondType()
            for b in mol.GetBonds()
        )
    except (ValueError, RuntimeError):
        return False


def _own_components(array, names=None):
    from tmol_core.io.cif import _component_dictionary_template

    bounds = struc.get_residue_starts(array, add_exclusive_stop=True)
    residue = _residue_positions(array)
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
        tmpl, fits = _own_template(array[bounds[r] : bounds[r + 1]], entry)
        if names is None and name in array.res_name[~array.hetero]:
            if fits:
                continue
            from tmol_core.ligand._preparation import _unused_ligand_name

            name = _unused_ligand_name(set(array.res_name.tolist()))
            array.res_name[mine], tmpl.res_name[:] = name, name
        templates[name] = tmpl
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
            f"Renumbering chain(s) {', '.join(repaired)}: author numbering that "
            "decreases within a chain is not an ordering that can be relied on "
            "downstream.",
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
        del bonds, residue, remove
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

        obs_by_res: dict[str, set[str]] = {}
        for rn, an, el in zip(
            array.res_name.tolist(), array.atom_name.tolist(), array.element.tolist()
        ):
            if el not in ("H", "D"):
                if rn not in obs_by_res:
                    obs_by_res[rn] = {an}
                else:
                    obs_by_res[rn].add(an)
        unknown = [
            n
            for n, obs in obs_by_res.items()
            if (t := _component_dictionary_template(n)) is None
            or not obs <= set(t.atom_name.tolist())
        ]
        if unknown:
            residue = _residue_positions(array)
            bonds = array.bonds.as_array()
            bonds[
                np.isin(array.res_name, unknown)[bonds[:, 0]]
                & (residue[bonds[:, 0]] == residue[bonds[:, 1]]),
                2,
            ] = struc.BondType.ANY
            array.bonds = struc.BondList(len(array), bonds)
            del residue, bonds
    if array.bonds is not None:
        array.bonds = _one_disulfide_per_sulfur(array)
    if block is None:
        declared = _pdb_declared_pairs(array, path, model, raw_file=raw_file)
        array.bonds = _with_declared_pdb_bonds(array, declared)
        array = _polymer_from_backbone_bonds(array)
    elif assembly_id is None and "struct_conn" in block:
        pairs = _declared_cif_pairs(array, block, ("metalc",))
        cb = np.column_stack((pairs, np.full(len(pairs), struc.BondType.COORDINATION)))
        base = array.bonds if array.bonds is not None else struc.BondList(len(array))
        array.bonds = base.merge(struc.BondList(len(array), cb))
    if assembly_id is None:
        if block is not None:
            declared = {_bond_pair(i, j) for i, j in _declared_cif_pairs(array, block)}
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
