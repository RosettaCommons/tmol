"""Regenerate database/default/scoring/na_torsion.yaml from crystal structures.

Sweeps DNA and RNA structure lists using Rosetta's binning/averaging with heavy-atom
nu ring torsions, emitting both under ``dna:`` and ``rna:`` keys.

    python -m tmol.support.scoring._na_torsion_param_import \
        --pdb-dir ~/na_structures \
        --out tmol/database/default/scoring/na_torsion.yaml
    python -m tmol.support.scoring._na_torsion_param_import --requery
    python -m tmol.support.scoring._na_torsion_param_import \
        --pdb-dir ~/na_structures --validate ~/rosetta/database/scoring/dna/\
bound_dna_dihedrals.txt
"""

import argparse
import datetime
import gzip
import json
import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DNA_STRUCTURE_LIST = os.path.join(HERE, "na_torsion_dna_structures.txt")
RNA_STRUCTURE_LIST = os.path.join(HERE, "na_torsion_rna_structures.txt")

PURINE = {"DA", "DG", "A", "G", "ADE", "GUA"}
PYRIMIDINE = {"DC", "DT", "C", "T", "CYT", "THY", "U", "URA"}
NA_RESNAMES = PURINE | PYRIMIDINE
BASE1 = {
    "DA": "a", "A": "a", "ADE": "a", "DC": "c", "C": "c", "CYT": "c",
    "DG": "g", "G": "g", "GUA": "g", "DT": "t", "T": "t", "THY": "t",
    "U": "u", "URA": "u",
}  # fmt: skip

POLYMERS = ("dna", "rna")
BASE_ORDER = {"dna": "acgt", "rna": "acgu"}
DEOXY_ONLY = {"DA", "DC", "DG", "DT", "T", "THY"}
RIBO_ONLY = {"U", "URA"}
RING = ["C1'", "C2'", "C3'", "C4'", "O4'"]
_TORSIONS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "chi")
SUGAR_TORSIONS = [
    ("delta", None),
    ("nu4", ["C3'", "C4'", "O4'", "C1'"]),
    ("nu0", ["C4'", "O4'", "C1'", "C2'"]),
    ("nu1", ["O4'", "C1'", "C2'", "C3'"]),
    ("chi", None),
]
N_SUGAR, N_PUCKER, MIN_TORSIONS = len(SUGAR_TORSIONS), 10, 15
PSEUDOCOUNT, NORTH_PUCKERS, MIN_CHI_TORSION = 0.01, (0, 1, 2, 3, 4), 120.0
SDEV_BACKBONE = [17.0, 30.0, 15.0, 0.0, 20.0, 30.0]
SDEV_SUGAR, SDEV_CHI = 4.0, 15.0
WEIGHT_BB, WEIGHT_CHI, WEIGHT_SUGAR = 0.46, 1.07, 0.16
PUCKER_TEMPERATURE, BIN_BLEND_SDEV = 0.05, 30.0
RCSB_SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_FILES = "https://files.rcsb.org/download/"


def _query_rcsb(resolution=2.3, seqid_cutoff=30):
    """Representative protein entities of protein-DNA X-ray structures."""
    info = "rcsb_entry_info."
    nodes = [
        {
            "type": "terminal",
            "service": "text",
            "parameters": {"attribute": a, "operator": op, "value": v},
        }
        for a, op, v in (
            (info + "resolution_combined", "less_or_equal", resolution),
            ("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            (info + "polymer_entity_count_DNA", "greater_or_equal", 1),
            ("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
        )
    ]
    query = {
        "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
        "return_type": "polymer_entity",
        "request_options": {
            "group_by": {
                "aggregation_method": "sequence_identity",
                "similarity_cutoff": seqid_cutoff,
            },
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": 10000},
            "results_verbosity": "compact",
        },
    }
    req = urllib.request.Request(
        RCSB_SEARCH,
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=300).read())["result_set"]
    return sorted(
        {
            (r if isinstance(r, str) else r["identifier"]).split("_")[0].lower()
            for r in res
        }
    )


def _fetch(code, pdb_dir):
    """Local path to a structure, downloading it if absent."""
    paths = [os.path.join(pdb_dir, code + ext) for ext in (".pdb.gz", ".cif.gz")]
    for p in paths:
        if os.path.exists(p) and os.path.getsize(p):
            return p
    os.makedirs(pdb_dir, exist_ok=True)
    for ext, p in zip((".pdb.gz", ".cif.gz"), paths):
        try:
            urllib.request.urlretrieve(RCSB_FILES + code.upper() + ext, p)
            if os.path.getsize(p):
                return p
        except Exception:
            if os.path.exists(p):
                os.remove(p)
    return None


def _norm(name):
    return name.strip().replace("*", "'")


def _read_pdb(path, max_b=None):
    """-> [(chain, resid, resname, {atom: xyz})] for NA residues, in order."""
    out, cur, key = [], None, None
    with (gzip.open if path.endswith(".gz") else open)(
        path, "rt", errors="replace"
    ) as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if (
                not line.startswith("ATOM")
                or (rn := line[17:20].strip()) not in NA_RESNAMES
            ):
                continue
            name, k = _norm(line[12:16]), (line[21], line[22:27])
            if k != key:
                cur, key = {}, k
                out.append((k[0], k[1], rn, cur))
            if name in cur:
                continue
            try:
                b = float(line[60:66])
            except ValueError:
                b = 0.0
            if max_b is not None and b > max_b:
                continue
            cur[name] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
    return out


def _read_cif(path, max_b=None):
    import biotite.structure.io.pdbx as pdbx

    with gzip.open(path, "rt", errors="replace") as f:
        block = pdbx.CIFFile.read(f)
    arr = pdbx.get_structure(
        block, model=1, extra_fields=["b_factor", "occupancy"], altloc="first"
    )
    arr = arr[np.isin(arr.res_name, list(NA_RESNAMES))]
    out, cur, key = [], None, None
    for i in range(arr.array_length()):
        k = (str(arr.chain_id[i]), str(arr.res_id[i]) + str(arr.ins_code[i]))
        if k != key:
            cur, key = {}, k
            out.append((k[0], k[1], str(arr.res_name[i]), cur))
        if max_b is not None and arr.b_factor[i] > max_b:
            continue
        cur.setdefault(_norm(str(arr.atom_name[i])), arr.coord[i].astype(float))
    return out


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)) % 360.0


def _subtract_degree_angles(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def _triple_bin(angle):
    angle %= 360.0
    return 1 if angle < 120.0 else (2 if angle < 240.0 else 3)


def _b1b2_bin(epsilon, zeta):
    return 1 if _subtract_degree_angles(epsilon, zeta) < 0 else 2


def _sugar_pucker(atoms):
    """Rosetta's discrete pucker index, 0-9."""
    xyz, names = [atoms[n] for n in RING], list(RING)
    mindot, apex, exxo = 1e9, None, False
    for _ in range(5):
        n12 = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[1])
        n12 = n12 / np.linalg.norm(n12)
        d = abs(n12 @ ((xyz[3] - xyz[2]) / np.linalg.norm(xyz[3] - xyz[2])))
        if d < mindot:
            v = xyz[4] - 0.5 * (xyz[3] + xyz[0])
            mindot, apex, exxo = d, names[4], (n12 @ (v / np.linalg.norm(v))) > 0.0
        xyz.append(xyz.pop(0))
        names.append(names.pop(0))
    i = RING.index(apex)
    return (i + 1 if i % 2 == (0 if exxo else 1) else i - 4) + 4


def _residue_torsions(prev, cur, nxt):
    p_, c_, n_ = (r[3] if r else {} for r in (prev, cur, nxt))

    def dih(pts):
        a, b, c, d = pts
        return (
            None
            if a is None or b is None or c is None or d is None
            else _dihedral(a, b, c, d)
        )

    bb = (
        [p_.get("O3'")]
        + [c_.get(a) for a in ("P", "O5'", "C5'", "C4'", "C3'", "O3'")]
        + [n_.get("P"), n_.get("O5'")]
    )
    t = {name: dih(bb[i : i + 4]) for i, name in enumerate(_TORSIONS[:6])}
    n1, c1 = ("N9", "C4") if cur[2] in PURINE else ("N1", "C2")
    t["chi"] = dih([c_.get(a) for a in ("O4'", "C1'", n1, c1)])
    for name, atoms in SUGAR_TORSIONS:
        if atoms is not None:
            t[name] = dih([c_.get(a) for a in atoms])
    return t


def _observations(codes, pdb_dir, max_b=None, verbose=False):
    obs, n_struct, n_skipped = [], 0, 0
    for code in codes:
        if (path := _fetch(code, pdb_dir)) is None:
            n_skipped += 1
            continue
        try:
            residues = (_read_cif if path.endswith(".cif.gz") else _read_pdb)(
                path, max_b
            )
        except Exception as err:
            if verbose:
                print(f"  {code}: unreadable ({err})")
            n_skipped += 1
            continue
        n_struct += 1
        for i, res in enumerate(residues):
            atoms, rn = res[3], res[2]
            if not all(a in atoms for a in RING):
                continue
            ribose = "O2'" in atoms
            if (ribose and rn in DEOXY_ONLY) or (not ribose and rn in RIBO_ONLY):
                continue
            prev = residues[i - 1] if i > 0 and residues[i - 1][0] == res[0] else None
            nxt = (
                residues[i + 1]
                if i + 1 < len(residues) and residues[i + 1][0] == res[0]
                else None
            )
            t = _residue_torsions(prev, res, nxt)
            if any(t[n] is None for n, _ in SUGAR_TORSIONS):
                continue
            obs.append(
                dict(
                    code=code,
                    poly="rna" if ribose else "dna",
                    base=BASE1[rn],
                    pucker=_sugar_pucker(atoms),
                    lower=t["alpha"] is None,
                    upper=t["epsilon"] is None or t["zeta"] is None,
                    tor=t,
                )
            )
    return obs, n_struct, n_skipped


def _circular_mean(values):
    values = sorted(values)
    median = values[(len(values) + 1) // 2 - 1]
    return (
        median + np.mean([_subtract_degree_angles(v, median) for v in values])
    ) % 360.0


def _interior(obs):
    return (o for o in obs if not o["lower"] and not o["upper"])


def _sugar_means(obs, bases):
    buckets = [
        {n: [] for n, _ in SUGAR_TORSIONS} | {"base": []} for _ in range(N_PUCKER)
    ]
    for o in _interior(obs):
        b = buckets[o["pucker"]]
        for name, _ in SUGAR_TORSIONS:
            b[name].append(o["tor"][name])
        b["base"].append(o["base"])

    offsets = [d for i in range(1, N_PUCKER + 1) for d in (-i, i)]
    table, counts = np.zeros((4, N_PUCKER, N_SUGAR)), np.zeros(
        (4, N_PUCKER, N_SUGAR), int
    )
    bases = tuple(bases)
    for slot, (name, _) in enumerate(SUGAR_TORSIONS):
        groups = enumerate(bases) if name == "chi" else [(slice(len(bases)), None)]
        for bi, dep in groups:
            values = [
                (
                    [
                        v
                        for v, b in zip(buckets[p][name], buckets[p]["base"])
                        if b == dep
                    ]
                    if dep is not None
                    else buckets[p][name]
                )
                for p in range(N_PUCKER)
            ]
            for p in range(N_PUCKER):
                vals = values[p].copy()
                counts[bi, p, slot] = len(vals)
                for d in offsets:
                    if len(vals) >= MIN_TORSIONS:
                        break
                    vals.extend(values[(p + d) % N_PUCKER][: MIN_TORSIONS - len(vals)])
                if name == "chi":
                    vals.sort()
                    while len(vals) > MIN_TORSIONS - 2 and vals[0] < MIN_CHI_TORSION:
                        vals.pop(0)
                table[bi, p, slot] = _circular_mean(vals) if vals else 0.0
    return table, counts


def _backbone_means(obs):
    table, counts, bins = np.zeros((7, 4)), np.zeros((7, 4), int), {}
    for o in _interior(obs):
        t = o["tor"]
        bins.setdefault((1, _triple_bin(t["alpha"])), []).append(t["alpha"])
        bins.setdefault((3, _triple_bin(t["gamma"])), []).append(t["gamma"])
        b = _b1b2_bin(t["epsilon"], t["zeta"])
        bins.setdefault((5, b), []).append(t["epsilon"])
        bins.setdefault((6, b), []).append(t["zeta"])
    for i in range(1, len(obs)):
        o, po = obs[i], obs[i - 1]
        p = po["tor"]
        if (
            not (o["lower"] or o["upper"] or po["lower"])
            and p["epsilon"] is not None
            and p["zeta"] is not None
        ):
            bins.setdefault((2, _b1b2_bin(p["epsilon"], p["zeta"])), []).append(
                o["tor"]["beta"]
            )
    for key, vals in bins.items():
        table[key], counts[key] = float(np.mean(vals)), len(vals)
    return table, counts


def _offsets(counts, axis=None):
    p = counts + PSEUDOCOUNT
    e = -np.log(p / (p.sum(axis=axis, keepdims=True) if axis is not None else p.sum()))
    return e - e.min()


def _well_tables(obs, bases):
    north = set(NORTH_PUCKERS)
    pucker, ag = np.zeros(N_PUCKER), np.zeros((3, 3))
    bibii_pk, anext_bi, chi_syn = (
        np.zeros((2, 2)),
        np.zeros((3, 2)),
        np.zeros((2, N_PUCKER, 4)),
    )
    for o in _interior(obs):
        t, pk = o["tor"], o["pucker"]
        pucker[pk] += 1
        ag[_triple_bin(t["alpha"]) - 1, _triple_bin(t["gamma"]) - 1] += 1
        bibii_pk[_b1b2_bin(t["epsilon"], t["zeta"]) - 1, 0 if pk in north else 1] += 1
        chi_syn[
            0 if t["chi"] % 360.0 >= MIN_CHI_TORSION else 1, pk, bases.index(o["base"])
        ] += 1
    for i in range(len(obs) - 1):
        o, no = obs[i], obs[i + 1]
        if (
            not (o["lower"] or o["upper"] or no["lower"])
            and (nxt := no["tor"]["alpha"]) is not None
        ):
            anext_bi[
                _triple_bin(nxt) - 1,
                _b1b2_bin(o["tor"]["epsilon"], o["tor"]["zeta"]) - 1,
            ] += 1
    return dict(
        pucker=(_offsets(pucker), pucker),
        alpha_gamma=(_offsets(ag), ag),
        bibii_given_pucker=(_offsets(bibii_pk, axis=0), bibii_pk),
        alphanext_given_bibii=(_offsets(anext_bi, axis=0), anext_bi),
        chi_syn_given_pucker=(_offsets(chi_syn, axis=0), chi_syn),
    )


def _observed_sdev(obs, sugar, bases):
    dev = {name: [] for name, _ in SUGAR_TORSIONS}
    for o in _interior(obs):
        b = bases.index(o["base"])
        for s, (name, _) in enumerate(SUGAR_TORSIONS):
            dev[name].append(
                _subtract_degree_angles(o["tor"][name], sugar[b, o["pucker"], s])
            )
    return {k: float(np.std(v)) for k, v in dev.items() if v}


def _emit_yaml(path, tables, provenance):
    fmt = lambda row: ", ".join(f"{v:7.4f}" for v in row)  # noqa: E731
    sections = (
        ("global_parameters", None),
        (
            "backbone_means",
            "mean backbone torsion by bin; alpha/gamma g+/t/g-, others BI/BII",
        ),
        ("sugar_means", "mean sugar torsion by pucker; only chi is base-dependent"),
        (
            "well_energies",
            "bin-population energies, -ln P shifted so the deepest well is 0.\n"
            "# Each bin assignment is charged once: the sugar torsions all read\n"
            "# pucker, and beta reads the previous residue's BI/BII.",
        ),
    )
    with open(path, "w") as out:
        for line in provenance:
            out.write(f"# {line}\n")
        for name, comment in sections:
            out.write(f"\n# {comment}\n{name}:\n" if comment else f"\n{name}:\n")
            for poly in POLYMERS:
                t, bases = tables[poly], BASE_ORDER[poly]
                out.write(f"  {poly}:\n")
                if name == "global_parameters":
                    sd = t["sdev_obs"]
                    vals = [v for k, v in sd.items() if k != "chi"]
                    out.write(
                        f"    sdev_sugar: {SDEV_SUGAR}  # observed spread {sum(vals) / len(vals):.1f}\n"
                        f"    sdev_chi: {SDEV_CHI}  # observed spread {sd['chi']:.1f}\n"
                        f"    sdev_backbone: {SDEV_BACKBONE}  # alpha beta gamma delta epsilon zeta\n"
                        f"    weight_bb: {WEIGHT_BB}\n"
                        f"    weight_chi: {WEIGHT_CHI}\n"
                        f"    weight_sugar: {WEIGHT_SUGAR}\n"
                        f"    pucker_temperature: {PUCKER_TEMPERATURE}\n"
                        f"    bin_blend_sdev: {BIN_BLEND_SDEV}\n"
                    )
                elif name == "backbone_means":
                    for tor in (1, 2, 3, 5, 6):
                        n_bins = 3 if tor in (1, 3) else 2
                        vs = ", ".join(
                            f"{t['backbone'][tor][b]:9.4f}"
                            for b in range(1, n_bins + 1)
                        )
                        out.write(f"    {_TORSIONS[tor - 1] + ':':10s} [{vs}]\n")
                elif name == "sugar_means":
                    for slot, (sname, _) in enumerate(SUGAR_TORSIONS):
                        out.write(f"    {sname}:\n")
                        for bi, base in enumerate(
                            bases if sname == "chi" else ("all",)
                        ):
                            vs = ", ".join(
                                f"{t['sugar'][bi, p, slot]:9.4f}"
                                for p in range(N_PUCKER)
                            )
                            out.write(f"      {base}: [{vs}]\n")
                else:
                    w = t["wells"]
                    out.write(f"    pucker: [{fmt(w['pucker'][0])}]\n")
                    for key, axes in (
                        ("alpha_gamma", "rows alpha g+/t/g-, columns gamma g+/t/g-"),
                        ("bibii_given_pucker", "rows BI/BII, columns north/south"),
                        (
                            "alphanext_given_bibii",
                            "rows alpha(i+1) g+/t/g-, columns BI/BII",
                        ),
                    ):
                        out.write(f"    {key}:  # {axes}\n")
                        for row in w[key][0]:
                            out.write(f"      - [{fmt(row)}]\n")
                    out.write(
                        "    chi_syn_given_pucker:  # anti/syn, by pucker, per base\n"
                    )
                    for si, state in enumerate(("anti", "syn")):
                        out.write(f"      {state}:\n")
                        for bi, base in enumerate(bases):
                            out.write(
                                f"        {base}: [{fmt(w['chi_syn_given_pucker'][0][si, :, bi])}]\n"
                            )


def _validate(obs, stats_path):
    rows = []
    with open(stats_path) as fh:
        for line in fh:
            if (f := line.split()) and f[0] == "DNA_DIHEDRALS":
                v = [float(x) for x in f[10:20]]
                rows.append(
                    dict(
                        base=f[2],
                        pucker=int(f[5]),
                        lower=f[6] == "--",
                        upper=f[8] == "--",
                        tor={name: v[i] for i, name in enumerate(_TORSIONS)},
                    )
                )
    by_fp: dict[float, list] = {}
    for o in obs:
        by_fp.setdefault(round(o["tor"]["delta"], 1), []).append(o)
    matched = pucker_agree = 0
    interior = list(_interior(rows))
    for row in interior:
        for o in by_fp.get(round(row["tor"]["delta"], 1), ()):
            if all(
                o["tor"][n] is not None
                and abs(_subtract_degree_angles(o["tor"][n], row["tor"][n])) < 0.25
                for n in _TORSIONS
            ):
                matched += 1
                pucker_agree += o["pucker"] == row["pucker"]
                break
    print(f"  Rosetta interior rows      {len(interior)}")
    print(f"  matched in our set         {matched}")
    if matched:
        print(f"  pucker index agreement     {pucker_agree}/{matched}")


def _main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structures", default=DNA_STRUCTURE_LIST)
    p.add_argument("--rna-structures", default=RNA_STRUCTURE_LIST)
    p.add_argument("--pdb-dir", default="na_structures")
    p.add_argument("--out")
    p.add_argument("--requery", action="store_true", help="rebuild the structure list")
    p.add_argument("--resolution", type=float, default=2.3)
    p.add_argument("--seqid", type=int, default=30)
    p.add_argument("--max-b", type=float, default=None, help="per-atom B cutoff")
    p.add_argument("--validate", metavar="BOUND_DNA_DIHEDRALS_TXT")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    if args.requery:
        codes = _query_rcsb(args.resolution, args.seqid)
        today = datetime.date.today().isoformat()
        with open(args.structures, "w") as f:
            f.write(
                f"# Protein-DNA X-ray structures <= {args.resolution} A, one"
                f" representative per {args.seqid}% seq-id cluster (protein entity).\n"
                f"# RCSB query {today}; regenerate with"
                f" na_torsion_param_import.py --requery\n" + "\n".join(codes) + "\n"
            )
        print(f"wrote {len(codes)} codes to {args.structures}")
        return

    obs, n_struct, n_skipped = [], 0, 0
    for path in (args.structures, args.rna_structures):
        with open(path) as fh:
            codes = [x.strip() for x in fh if x.strip() and not x.startswith("#")]
        o, ns, nk = _observations(codes, args.pdb_dir, args.max_b, args.verbose)
        obs += o
        n_struct += ns
        n_skipped += nk
    print(f"structures {n_struct} used, {n_skipped} skipped")

    if args.validate:
        _validate([o for o in obs if o["poly"] == "dna"], args.validate)

    tables, counts = {}, {}
    for poly in POLYMERS:
        sub = [o for o in obs if o["poly"] == poly]
        interior = list(_interior(sub))
        counts[poly] = (len(sub), len(interior))
        print(f"  {poly}: nucleotides {len(sub)} ({len(interior)} interior)")
        bases = BASE_ORDER[poly]
        sugar, sugar_n = _sugar_means(sub, bases)
        backbone, _ = _backbone_means(sub)
        sparse = sugar_n < MIN_TORSIONS
        print(f"  {poly}: sugar bins below {MIN_TORSIONS} observations: {sparse.sum()}")
        if args.verbose:
            for b, pk, s in np.argwhere(sparse).tolist():
                print("     ", (bases[b], pk, SUGAR_TORSIONS[s][0]))
        tables[poly] = dict(
            sugar=sugar,
            backbone=backbone,
            wells=_well_tables(sub, bases),
            sdev_obs=_observed_sdev(sub, sugar, bases),
        )

    if args.out:
        provenance = [
            "Nucleic acid torsion mean angles and well depths. Generated by",
            "tmol/support/scoring/na_torsion_param_import.py -- do not hand-edit.",
            f"DNA: {os.path.basename(args.structures)}, protein-DNA X-ray"
            f" <= {args.resolution} A, one per {args.seqid}% seq-id cluster;",
            f"     {counts['dna'][1]} interior nucleotides of {counts['dna'][0]}.",
            f"RNA: {os.path.basename(args.rna_structures)};",
            f"     {counts['rna'][1]} interior nucleotides of {counts['rna'][0]}.",
        ]
        _emit_yaml(args.out, tables, provenance)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    _main()
