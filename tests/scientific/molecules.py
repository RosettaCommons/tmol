"""Canonical synthetic and crystallographic molecular test cases across all domains."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import attrs
import biotite.structure.io.pdbx as pdbx
import cattr
import numpy as np
from scipy.sparse.csgraph import connected_components

from tmol_core._yaml import _load_yaml
from tmol_core.chemical import (
    RawResidueType,
    _normalize_bond_tuples,
    _site_connections,
    _site_metal,
)
from tmol_core.chemical.restypes import refined_from_raw
from tmol_core.database.cartbonded import CartBondedDatabase, CartRes
from tmol_core.database.elec import PartialCharges
from tmol_core.ligand import FRAGMENT_ID_ANNOTATION, load_params_file

DATA = Path(__file__).parents[2] / "tmol/tests/data"
LIGAND = "protein_ligand_test/hsp90.xtal-lig.mmff94.tmol"
HYP_TMOL = "ligand_params/noncanonical_alpha_aa.tmol"
BETA_TMOL = "ligand_params/noncanonical_nonstandard_aa.tmol"
DNA_TMOL = "ligand_params/noncanonical_dna.tmol"
_DATABASE_CACHE = {}


@lru_cache(maxsize=None)
def _load_tmol_record(filename):
    record = _load_yaml(DATA / filename)
    residues = tuple(
        cattr.structure(raw, RawResidueType)
        for raw in _normalize_bond_tuples(record["chemical"])["residues"]
    )
    charges = tuple(
        cattr.structure(p, PartialCharges)
        for p in record["elec"]["atom_charge_parameters"]
    )
    bonded = {
        name: cattr.structure(value, CartRes)
        for name, value in record["cartbonded"]["residue_params"].items()
    }
    return residues, charges, bonded


@dataclass(frozen=True)
class MolecularCase:
    parameter_files: tuple
    sequences: tuple
    chain_lengths: tuple
    extra_conns: tuple = ()

    def database(self, base):
        if not self.parameter_files:
            return base
        key = (id(base), self.parameter_files)
        cached = _DATABASE_CACHE.get(key)
        if cached is not None and cached[0] is base:
            return cached[1]
        residues = {r.name: r for r in base.chemical.residues}
        charges = list(base.scoring.elec.atom_charge_parameters)
        bonded = dict(base.scoring.cartbonded.residue_params)
        for filename in self.parameter_files:
            f_res, f_chg, f_bnd = _load_tmol_record(filename)
            for r in f_res:
                residues[r.name] = r
            charges.extend(f_chg)
            bonded.update(f_bnd)
        result = attrs.evolve(
            base,
            chemical=attrs.evolve(base.chemical, residues=tuple(residues.values())),
            scoring=attrs.evolve(
                base.scoring,
                elec=attrs.evolve(
                    base.scoring.elec, atom_charge_parameters=tuple(charges)
                ),
                cartbonded=CartBondedDatabase.from_cartres_dict(bonded),
            ),
        )
        _DATABASE_CACHE[key] = (base, result)
        return result

    def blocks(self, database, dtype=np.float32):
        types = {r.name: r for r in database.chemical.residues}
        rng = np.random.default_rng(191)
        result = []
        for sequence in self.sequences:
            row = []
            for idx, name in enumerate(sequence):
                rt = refined_from_raw(types[name])
                coords = rt.ideal_coords[rt.at_to_icoor_ind].copy()
                coords += rng.normal(0, 0.025, coords.shape) + np.array(
                    [3.8 * idx, 0, 0]
                )
                row.append(
                    (name, tuple(a.name for a in rt.atoms), coords.astype(dtype))
                )
            result.append(row)
        return result

    def extra_connections(self):
        return self.extra_conns or tuple(() for _ in self.sequences)

    def connections(self):
        result = []
        for lengths, extra in zip(self.chain_lengths, self.extra_connections()):
            edges, begin = [], 0
            for length in lengths:
                edges.extend(
                    (i, "up", i + 1, "down") for i in range(begin, begin + length - 1)
                )
                begin += length
            edges.extend(extra)
            result.append(edges)
        return result


DOMAIN_CASES = {
    "ligand": MolecularCase((LIGAND,), (("LG1",),), ((1,),)),
    "noncanonical": MolecularCase((HYP_TMOL,), (("HYP",),), ((1,),)),
    "connected_noncanonical": MolecularCase((BETA_TMOL,), (("B3Q", "B3D"),), ((2,),)),
    "mixed_batch": MolecularCase(
        (LIGAND, HYP_TMOL), (("GLY", "HYP", "LG1"), ("HYP",)), ((1, 1, 1), (1,))
    ),
    "d_peptide": MolecularCase((), (("DALA", "DPRO", "DVAL"),), ((3,),)),
    "dna": MolecularCase((), (("DA", "DC"),), ((2,),)),
    "rna": MolecularCase((), (("RA", "RC"),), ((2,),)),
    "modified_dna": MolecularCase((DNA_TMOL,), (("DA", "5CM", "DG"),), ((3,),)),
    "metal_mixed": MolecularCase((), (("HIS", "ASP", "ZN_tetrahedral"),), ((1, 1, 1),)),
    "metal_cluster": MolecularCase((), (("SF4",),), ((1,),)),
}

BACKBONE_CASES = {
    "cyclic": MolecularCase(
        (), (("ALA", "PRO", "VAL"),), ((3,),), (((2, "up", 0, "down"),),)
    ),
    "canonical": MolecularCase((), (("ALA", "PRO", "VAL"),), ((3,),)),
    "variants": MolecularCase(
        (), (("ALA:nterm", "HIS_D", "CYD", "PRO:cterm"),), ((4,),)
    ),
}


@dataclass(frozen=True)
class DisulfideCase(MolecularCase):
    def extra_connections(self):
        return tuple(((0, "dslf", 1, "dslf"),) for _ in self.sequences)

    def blocks(self, database, dtype=np.float32):
        blocks = super().blocks(database, dtype)
        array = pdbx.get_structure(
            pdbx.CIFFile.read(DATA / "disulfide/6dmz_3_47_ld.cif"), model=1
        )
        for row in blocks:
            for idx, (name, names, coords) in enumerate(row[:2]):
                for atom in array[array.chain_id == ("A", "B")[idx]]:
                    if atom.atom_name in names:
                        coords[names.index(atom.atom_name)] = atom.coord
                if (name == "DCYD") != (idx == 1):
                    n, cb, sg = (
                        coords[names.index(a)].copy() for a in ("N", "CB", "SG")
                    )
                    normal = np.cross(cb - n, sg - n)
                    normal /= np.linalg.norm(normal)
                    coords -= 2 * ((coords - n) @ normal)[:, None] * normal
        return blocks


DISULFIDE_CASES = {
    "ll": DisulfideCase((), (("CYD", "CYD"),), ((1, 1),)),
    "mixed_batch": DisulfideCase(
        (), (("CYD", "DCYD", "GLY"), ("DCYD", "DCYD")), ((1, 1, 1), (1, 1))
    ),
}

DUNBRACK_CASES = {
    "l_peptide": MolecularCase((), (("ALA", "LEU", "ARG", "PHE"),), ((4,),)),
    "d_peptide": MolecularCase((), (("DALA", "DLEU", "DARG", "DPHE"),), ((4,),)),
}


def fragment_fixture():
    data = DATA / "protein_ligand_test"
    atoms = pdbx.get_structure(
        pdbx.CIFFile.read(data / "ace.tmol.nomin.cif"), model=1, include_bonds=True
    )
    params = data / "ace.xtal-lig.mmff94.tmol"
    residue = load_params_file(params)[0].residue_type
    by_name = {a.name: i for i, a in enumerate(residue.atoms)}
    graph = np.zeros((len(by_name), len(by_name)), bool)
    cut = frozenset(("C1", "C2"))
    for left, right, *_ in residue.bonds:
        if frozenset((left, right)) != cut:
            graph[by_name[left], by_name[right]] = graph[
                by_name[right], by_name[left]
            ] = True
    count, comps = connected_components(graph, directed=False)
    assert count == 2
    annotated = atoms.copy()
    labels = np.zeros(len(atoms), np.int32)
    for i in np.flatnonzero(atoms.res_name == "LG1"):
        labels[i] = 1 + comps[by_name[atoms.atom_name[i]]]
    annotated.set_annotation(FRAGMENT_ID_ANNOTATION, labels)
    return atoms, annotated, params


@dataclass(frozen=True)
class HydrogenBondCase(MolecularCase):
    donor: tuple = ()
    acceptor: tuple = ()

    def blocks(self, database, dtype=np.float32):
        result = super().blocks(database, np.float64)
        unit = lambda x: x / np.linalg.norm(x)  # noqa: E731
        for row in result:
            (dn, da, dx), (an, aa, ax) = row[0], row[1]
            D, H = (dx[da.index(a)] for a in self.donor)
            A, B, B0 = (ax[aa.index(a)] for a in self.acceptor)
            u, axis = unit(H - D), unit(B - A)
            side = unit(B0 - A - np.dot(B0 - A, axis) * axis)
            approach, normal = unit(-0.5 * axis - np.sqrt(0.75) * side), unit(
                np.cross(axis, side)
            )
            src = np.stack((approach, normal, np.cross(approach, normal)))
            target = -u
            normal_to = unit(np.cross(target, np.eye(3)[np.argmin(np.abs(u))]))
            dest = np.stack((target, normal_to, np.cross(target, normal_to)))
            placed = (ax - A) @ (src.T @ dest) + (H + 1.9 * u + 0.06 * normal_to)
            row[0], row[1] = (dn, da, dx.astype(dtype)), (an, aa, placed.astype(dtype))
        return result


HBOND_CASES = {
    "ligand_pair": HydrogenBondCase(
        (LIGAND,), (("LG1", "LG1"),), ((1, 1),), (), ("N2", "H14"), ("N1", "C11", "C12")
    ),
    "modified_dna": HydrogenBondCase(
        (DNA_TMOL,), (("5CM", "DG"),), ((1, 1),), (), ("N4", "HN1"), ("O6", "C6", "N1")
    ),
    "mixed_batch": HydrogenBondCase(
        (LIGAND, BETA_TMOL),
        (("ALA", "LG1"), ("DALA", "LG1")),
        ((1, 1), (1, 1)),
        (),
        ("N", "H"),
        ("N1", "C11", "C12"),
    ),
}


@dataclass(frozen=True)
class MetalCase(MolecularCase):
    donor_patches: tuple = ()

    def database(self, base):
        from tmol_core.chemical.metal_donors import _metal_donor_patch

        db = super().database(base)
        return attrs.evolve(
            db,
            chemical=db.chemical.with_variants_applied(
                [_metal_donor_patch(*r) for r in self.donor_patches]
            ),
        )

    def blocks(self, database, dtype=np.float32):
        blocks = super().blocks(database, dtype)
        raw = {r.name: r for r in database.chemical.residues}
        for row, edges in zip(blocks, self.extra_conns):
            for donor in sorted({e[2] for e in edges}):
                name, names, coords = row[donor]
                bt = refined_from_raw(raw[name])
                atom = bt.connections[
                    bt.connection_to_cidx[next(e[3] for e in edges if e[2] == donor)]
                ].atom
                coords -= coords[names.index(atom)].copy()
            for idx, (metal, port, _, _) in enumerate(edges):
                name, names, coords = row[metal]
                bt = refined_from_raw(raw[name])
                site, _ = _site_metal(bt, _site_connections(bt).index(port))
                target = np.array(
                    [-2.25 * np.cos(0.45 * idx), -2.25 * np.sin(0.45 * idx), 0.10],
                    dtype=dtype,
                )
                coords += target - coords[names.index(site.metal_atom)]
        return blocks


METAL_CASES = {
    "zinc_site": MetalCase(
        (),
        (("ZN_tetrahedral", "ASP:metal_OD1"),),
        ((1, 1),),
        (((0, "site1", 1, "metal_OD1"),),),
        (("ASP", "OD1", 1),),
    ),
    "bridging_donor": MetalCase(
        (),
        (("ZN_tetrahedral", "ZN_tetrahedral", "ASP:metal2_OD1"),),
        ((1, 1, 1),),
        (((0, "site1", 2, "metal_OD1"), (1, "site1", 2, "metal2_OD1")),),
        (("ASP", "OD1", 2),),
    ),
    "cluster_bridge": MetalCase(
        (),
        (("ZN_tetrahedral", "SF4:metal_S1"),),
        ((1, 1),),
        (((0, "site1", 1, "metal_S1"),),),
        (("SF4", "S1", 1),),
    ),
}

NA_CASES = {
    "termini": MolecularCase((), (("DA:na5prime", "DC", "DT:na3prime"),), ((3,),)),
    "mixed_batch": MolecularCase(
        (DNA_TMOL,), (("RA", "RU", "ALA"), ("5CM", "DA")), ((2, 1), (2,))
    ),
}
