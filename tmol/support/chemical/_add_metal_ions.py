"""Generate chemical/metal_ions.yaml and scoring/elec_metal_ions.yaml from metals.yaml."""

import math
import os

import numpy as np
import yaml

from tmol_core.chemical import _ideal_distances
from tmol_core.chemical.ideal_coords import _normalize

_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "database", "default")
CHEM_DIR = os.path.join(_DB_DIR, "chemical")
SCORING_DIR = os.path.join(_DB_DIR, "scoring")
SITE_DONOR = "Owat"


def _frame_from_coords(p1, p2, p3):
    """The builder's frame: origin at p3, z from p2 to p3."""
    z = _normalize(p3 - p2)
    v21 = _normalize(p1 - p2)
    y = _normalize(v21 - np.dot(z, v21) * z)
    return _normalize(np.cross(y, z)), y, z


def _acos_deg(cos_val):
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_val))))


def _icoors_for_sites(vertices, dist):
    """Icoors for the metal at the origin and a virtual per vertex."""
    sites = [np.array(v, dtype=np.float64) * dist for v in vertices]
    rows = [(0.0, 0.0, 0.0)]
    if not sites:
        return rows
    rows.append((0.0, 180.0, dist))
    if len(sites) > 1:
        cos_12 = np.dot(_normalize(sites[0]), _normalize(sites[1]))
        rows.append((0.0, 180.0 - _acos_deg(cos_12), dist))
    if len(sites) > 2:
        if abs(cos_12) > 0.999:
            raise ValueError(
                "first two vertices are collinear through the metal, leaving "
                "the dihedral frame undefined; reorder the geometry's vertices"
            )
        x, y, z = _frame_from_coords(sites[1], sites[0], np.zeros(3))
        for site in sites[2:]:
            u = _normalize(site)
            a, b, c = np.dot(u, x), np.dot(u, y), np.dot(u, z)
            rows.append((math.degrees(math.atan2(-a, b)), _acos_deg(c), dist))
    return rows


def _residue_for(ion, geometry, vertices, distances, n_sites):
    """The metal, a virtual per templated site, and a connection per site."""
    metal, name3 = ion["element"].upper(), ion["name3"]
    name = f"{name3}_{geometry}"
    virts = [f"V{i + 1}" for i in range(len(vertices))]
    sites = [f"site{i + 1}" for i in range(n_sites)]
    parent, grand, great = [metal, *virts, metal, metal][:3]

    atoms = [{"name": metal, "atom_type": ion["atom_type"]}] + [
        {"name": v, "atom_type": "Vrt"} for v in virts
    ]
    icoors = [
        {
            "name": atom,
            "phi": f"{phi:.6f} deg",
            "theta": f"{theta:.6f} deg",
            "d": round(d, 6),
            "parent": parent,
            "grand_parent": grand,
            "great_grand_parent": great,
        }
        for (phi, theta, d), atom in zip(
            _icoors_for_sites(vertices, distances[SITE_DONOR]), [metal, *virts]
        )
    ]
    polymer = {
        "is_polymer": False,
        "polymer_type": None,
        "backbone_type": None,
        "mainchain_atoms": [],
        "sidechain_chirality": "NA",
        "termini_variants": [],
    }
    protonation = {"protonated_atoms": [], "protonation_state": "neutral", "pH": 7}
    return {
        "name": name,
        "base_name": name,
        "name3": name3,
        "io_equiv_class": name3,
        "atoms": atoms,
        "atom_aliases": [],
        "bonds": [[metal, v, "SINGLE", False] for v in virts],
        "connections": [
            {"name": c, "atom": metal, "type": "SINGLE", "kinematic": False}
            for c in sites
        ],
        "torsions": [],
        "icoors": icoors,
        "properties": {
            "is_canonical": False,
            "polymer": polymer,
            "chemical_modifications": [],
            "connectivity": [],
            "protonation": protonation,
            "virtual": virts,
        },
        "chi_samples": [],
        "default_jump_connection_atom": metal,
        "metal_sites": [
            {
                "metal_atom": metal,
                "geometry": geometry,
                "internal_satisfiers": [],
                "site_virts": virts,
                "site_connections": sites,
            }
        ],
    }


def _dump_yaml(path, payload):
    with open(path, "w") as out:
        yaml.safe_dump(payload, out, default_flow_style=None, sort_keys=False)


def _main():
    with open(os.path.join(CHEM_DIR, "metals.yaml")) as infile:
        table = yaml.safe_load(infile)
    geoms = {
        g["name"]: (g["vertices"], len(g["vertices"]) or g["max_sites"])
        for g in table["geometries"]
    }

    residues, charges = [], []
    for ion in table["ions"]:
        distances = _ideal_distances(ion, table["donor_radii"])
        for geom_name in ion["geometries"]:
            verts, max_sites = geoms[geom_name]
            res = _residue_for(ion, geom_name, verts, distances, max_sites)
            residues.append(res)
            charges.extend(
                {
                    "res": res["name"],
                    "atom": a["name"],
                    "charge": float(ion["oxidation_state"]) if i == 0 else 0.0,
                }
                for i, a in enumerate(res["atoms"])
            )

    _dump_yaml(os.path.join(CHEM_DIR, "metal_ions.yaml"), {"residues": residues})
    _dump_yaml(
        os.path.join(SCORING_DIR, "elec_metal_ions.yaml"),
        {"atom_charge_parameters": charges, "atom_cp_reps_parameters": []},
    )
    print(f"wrote {len(residues)} metal residue types, {len(charges)} charges")


if __name__ == "__main__":
    _main()
