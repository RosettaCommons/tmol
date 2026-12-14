"""Decide which atoms coordinate each metal, its geometry, and which site each fills.
Candidates are gathered geometry-free; only then is a geometry fitted.
"""

import logging
import math
from collections import Counter
from typing import Dict, Optional, Sequence, Tuple

import attr
import numpy

from tmol_core.chemical.metal_donors import _metal_donor_patch
from tmol_core.chemical import (
    GEOMETRY_NAMES,
    MAX_DEPROTONATED_BRIDGE,
    _ideal_distances,
    _is_metal_cluster,
    _metal_geometry_variant_index,
    _metal_leaving_hydrogen,
    _metal_table,
    _special_case_variant_index,
)
from tmol_core.io.metal_geometry import (
    _best_rotation,
    _choose_geometry,
    _fit_geometry,
    _unit,
)
from tmol_core.ligand._metal_deprotonation import _metal_bound_type

logger = logging.getLogger(__name__)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class MetalSiteAssignment:
    """One metal, the geometry chosen for it, and what fills its sites."""

    metal: int
    element: str
    oxidation_state: int
    # None when the ion is untemplated: distances are restrained, shape is not
    geometry: Optional[str]
    how_chosen: str
    # indices into the donor arrays, in site order
    donors: Tuple[int, ...]
    # the vertex each donor took; empty for an untemplated ion
    vertex_for_donor: Tuple[int, ...]
    n_open_sites: Optional[int]
    # candidates within range that no site could take
    rejected: Tuple[int, ...] = ()
    # (residue, canonical atom) of each donor, in site order
    donor_atoms: Tuple[Tuple[int, int], ...] = ()
    # carries the geometry's vertices onto the donors; None when nothing fixes it
    rotation: Optional[numpy.ndarray] = attr.ib(default=None, eq=False)
    # per cluster metal: row-vector map carrying its ideal atoms, about the
    #    metal, onto the observed ones; None where the metal was not fitted
    metal_rotations: Tuple[Optional[numpy.ndarray], ...] = attr.ib(default=(), eq=False)
    # given by the caller rather than inferred; its input virtuals are kept
    declared: bool = False

    @property
    def n_donors(self) -> int:
        return len(self.donors)


def _gather_candidates(
    metal_xyz: numpy.ndarray,
    donor_xyz: numpy.ndarray,
    donor_elements: Sequence[str],
    distances: Dict[str, float],
    tolerance: float,
    required: Sequence[int] = (),
) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Donors within ``tolerance`` A past their ideal distance, and how far past it.
    Geometry-free, as choosing a geometry needs this set; ``required`` ones always stay.
    """
    if len(donor_xyz) == 0:
        return numpy.zeros(0, dtype=int), numpy.zeros(0)
    deltas = numpy.asarray(donor_xyz, dtype=numpy.float64) - numpy.asarray(
        metal_xyz, dtype=numpy.float64
    )
    dist = numpy.linalg.norm(deltas, axis=1)
    ideal = numpy.array(
        [distances.get(e, distances["O"]) for e in donor_elements], dtype=numpy.float64
    )
    excess = dist - ideal
    is_required = numpy.zeros(len(dist), dtype=bool)
    is_required[list(required)] = True
    keep = numpy.flatnonzero(((excess <= tolerance) & (dist > 1e-6)) | is_required)
    return keep, excess[keep]


def _assign_one(
    metal_xyz: numpy.ndarray,
    ion: dict,
    donor_xyz: numpy.ndarray,
    donor_elements: Sequence[str],
    table: dict,
    metal_index: int = 0,
    geometry: Optional[str] = None,
    tolerance: float = 0.55,
    required: Sequence[int] = (),
) -> MetalSiteAssignment:
    """Gather, choose a geometry, then fill sites; required donors are always gathered
    and are the last dropped when there are more donors than sites.
    """
    vertices_for = {g["name"]: g["vertices"] for g in table["geometries"]}
    distances = _ideal_distances(ion, table["donor_radii"])
    element, ox = ion["element"], ion["oxidation_state"]

    keep, excess = _gather_candidates(
        metal_xyz, donor_xyz, donor_elements, distances, tolerance, required
    )
    directions = numpy.asarray(donor_xyz, dtype=numpy.float64)[keep] - numpy.asarray(
        metal_xyz, dtype=numpy.float64
    )

    if geometry is not None:
        how = "declared"
        verts = vertices_for[geometry]
        fit = _fit_geometry(directions, numpy.asarray(verts)) if verts else None
    else:
        fit, how = _choose_geometry(directions, ion["geometries"], vertices_for)
        geometry = fit.geometry if fit is not None else None

    if fit is None and how != "untemplated" and len(keep):
        # too crowded for any candidate geometry: take the roomiest, drop the excess
        geometry = max(
            (g for g in ion["geometries"] if vertices_for[g]),
            key=lambda g: len(vertices_for[g]),
            default=None,
        )
        if geometry is not None:
            return _assign_crowded(
                metal_index,
                element,
                ox,
                geometry,
                vertices_for[geometry],
                directions,
                keep,
                numpy.where(numpy.isin(keep, list(required)), -numpy.inf, excess),
            )

    if fit is None:
        # untemplated, or nothing in range: every candidate stands, and a declared
        #    geometry still holds
        declared = how == "declared" and vertices_for.get(geometry)
        return MetalSiteAssignment(
            metal=metal_index,
            element=element,
            oxidation_state=ox,
            geometry=geometry if declared else None,
            how_chosen=how,
            donors=tuple(int(i) for i in keep),
            vertex_for_donor=(),
            n_open_sites=len(declared) - len(keep) if declared else None,
        )

    return MetalSiteAssignment(
        metal=metal_index,
        element=element,
        oxidation_state=ox,
        geometry=geometry,
        how_chosen=how,
        donors=tuple(int(i) for i in keep),
        vertex_for_donor=fit.vertex_for_donor,
        n_open_sites=fit.n_open_sites,
        rotation=fit.rotation,
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CanonicalMetalTables:
    """Per-equivalence-class lookups detection needs before a block type is chosen,
    keyed on io equivalence class and canonical atom index.
    """

    # equivalence class index -> its entry in metals.yaml, for the metal ions
    ion_for_class: Dict[int, dict]
    # equivalence class index -> canonical index of the metal atom itself
    metal_atom_index: Dict[int, int]
    # [n_classes, max_n_canonical_atoms], "" where the atom cannot donate
    donor_element: numpy.ndarray
    # equivalence class index -> its cluster's metals, for multi-metal cofactors
    cluster_for_class: Dict[int, "ClusterSites"] = attr.Factory(dict)
    # [n_classes, max_n_canonical_atoms, k], the hydrogens any type of the
    #    class bonds to each donor atom, -1 padded
    donor_hydrogens: Optional[numpy.ndarray] = None
    # Nonempty bound-H patterns of donor-capable types. Shared hydrogen names
    # do not distinguish a neutral amine from its protonated, non-donating form.
    donor_hydrogen_patterns: Dict[Tuple[int, int], tuple] = attr.Factory(dict)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ClusterMetal:
    """One metal of a cluster: where it is, what fills it, and its free sites."""

    atom: int
    ion: dict
    satisfiers: Tuple[int, ...]
    # the cluster's global index of each free site
    sites: Tuple[int, ...]
    # ideal positions of the metal, its satisfiers, then its free-site virtuals
    ideal: numpy.ndarray = attr.ib(eq=False)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class ClusterSites:
    """A cofactor holding several metals, each with sites its own atoms fill."""

    geometry: str
    variant: int
    metals: Tuple[ClusterMetal, ...]
    # every metal atom, those without sites (a calcium among manganese) too
    metal_atoms: Tuple[int, ...] = ()

    @property
    def n_sites(self) -> int:
        return sum(len(m.sites) for m in self.metals)


def _build_canonical_metal_tables(
    canonical_ordering, chemical_db, table: dict
) -> CanonicalMetalTables:
    """Fold the chemical database down to what detection reads per atom, cached on the
    identity of its immutable inputs.
    """
    global _LAST_METAL_TABLES
    if _LAST_METAL_TABLES is not None:
        ordering, database, parameters, built = _LAST_METAL_TABLES
        if (
            ordering is canonical_ordering
            and database is chemical_db
            and parameters is table
        ):
            return built
    built = _build_canonical_metal_tables_impl(canonical_ordering, chemical_db, table)
    _LAST_METAL_TABLES = (canonical_ordering, chemical_db, table, built)
    return built


# one entry, compared by identity: id() can be reused once an object is collected
_LAST_METAL_TABLES: Optional[tuple] = None


def _build_canonical_metal_tables_impl(
    canonical_ordering, chemical_db, table: dict
) -> CanonicalMetalTables:
    """Fold the chemical database down to what detection reads per atom."""
    atom_type = {at.name: at for at in chemical_db.atom_types}
    ion_for_name3 = {ion["name3"]: ion for ion in table["ions"]}
    radii = table["donor_radii"]

    members = {}
    for res in chemical_db.residues:
        members.setdefault(res.io_equiv_class, []).append(res)

    classes = canonical_ordering.restype_io_equiv_classes
    n_atoms = canonical_ordering.max_n_canonical_atoms
    donor_element = numpy.full((len(classes), n_atoms), "", dtype=object)
    hydrogens_on = {}
    donor_hydrogen_patterns = {}
    ion_for_class, metal_atom_index, cluster_for_class = {}, {}, {}

    for i, equiv_class in enumerate(classes):
        index_of = canonical_ordering.restypes_atom_index_mapping[equiv_class]
        # an atom donates if any type in its class lets it: the residue's
        # hydrogens say which of those types it is
        for res in members.get(equiv_class, ()):
            for atom in res.atoms:
                at = atom_type.get(atom.atom_type)
                if at is None or not at.is_metal_donor:
                    continue
                j = index_of.get(atom.name)
                if j is not None:
                    donor_element[i, j] = at.name if at.name in radii else at.element
        # Observe every bound H, then compare the complete observed pattern
        # against individual donor-capable types. A neutral LYS NZ keeps HZ1/HZ2;
        # only the additional HZ3 makes it ammonium. Do not union allowed patterns.
        for res in members.get(equiv_class, ()):
            element_of = {
                a.name: getattr(atom_type.get(a.atom_type), "element", "")
                for a in res.atoms
            }
            donates = {
                a.name
                for a in res.atoms
                if getattr(atom_type.get(a.atom_type), "is_metal_donor", False)
            }
            attached = {}
            for a, b, *_ in res.bonds:
                for heavy, h in ((a, b), (b, a)):
                    if (
                        element_of.get(h) == "H"
                        and heavy in index_of
                        and h in index_of
                        and donor_element[i, index_of[heavy]]
                    ):
                        hydrogens_on.setdefault((i, index_of[heavy]), set()).add(
                            index_of[h]
                        )
                        attached.setdefault(heavy, set()).add(index_of[h])
            for heavy in donates:
                if heavy in index_of and heavy in attached:
                    donor_hydrogen_patterns.setdefault((i, index_of[heavy]), set()).add(
                        frozenset(attached[heavy])
                    )
        if equiv_class in ion_for_name3:
            sites = [r.metal_sites[0] for r in members[equiv_class] if r.metal_sites]
            ion_for_class[i] = ion_for_name3[equiv_class]
            metal_atom_index[i] = index_of[sites[0].metal_atom]
            continue
        cluster = next(
            (r for r in members.get(equiv_class, ()) if _is_metal_cluster(r)),
            None,
        )
        if cluster is not None:
            cluster_for_class[i] = _cluster_sites(cluster, index_of, atom_type, table)
    width = max((len(h) for h in hydrogens_on.values()), default=0)
    donor_hydrogens = numpy.full((len(classes), n_atoms, width), -1, dtype=numpy.int64)
    for (i, j), h in hydrogens_on.items():
        donor_hydrogens[i, j, : len(h)] = sorted(h)
    return CanonicalMetalTables(
        ion_for_class,
        metal_atom_index,
        donor_element,
        cluster_for_class,
        donor_hydrogens,
        {key: tuple(patterns) for key, patterns in donor_hydrogen_patterns.items()},
    )


def _cluster_sites(res, index_of, atom_type, table):
    """Detection's view of a cluster: each metal, its satisfiers and free sites."""
    from tmol_core.chemical.ideal_coords import full_ideal_coords as _full_ideal_coords

    ion_for_atom_type = {ion["atom_type"]: ion for ion in table["ions"]}
    types = {a.name: a.atom_type for a in res.atoms}
    ideal = _full_ideal_coords(res)
    metals, first = [], 0
    for site in res.metal_sites:
        names = (site.metal_atom, *site.internal_satisfiers, *site.site_virts)
        metals.append(
            ClusterMetal(
                atom=index_of[site.metal_atom],
                ion=ion_for_atom_type[types[site.metal_atom]],
                satisfiers=tuple(index_of[a] for a in site.internal_satisfiers),
                sites=tuple(range(first, first + len(site.site_connections))),
                ideal=numpy.array([ideal[n] for n in names]),
            )
        )
        first += len(site.site_connections)
    return ClusterSites(
        geometry=res.metal_sites[0].geometry,
        variant=_special_case_variant_index(res),
        metals=tuple(metals),
        metal_atoms=tuple(
            index_of[a.name] for a in res.atoms if a.atom_type in ion_for_atom_type
        ),
    )


def _pose_donor_table(pose, rt, xyz, excluded, tables, protonated_donors=None):
    """Every donor atom in one pose, in residue then atom order; built once per pose.

    Residues flagged in ``protonated_donors`` offer donors that still carry a
    hydrogen; elsewhere the input's protonation says which type of its class a
    residue is, and a donor holding its own hydrogen cannot coordinate.
    """
    types = rt[pose]
    live = (types >= 0) & ~excluded[pose]
    if not live.any():
        return numpy.zeros((0, 3)), [], [], numpy.zeros(0, dtype=int)

    # the per-class donor table indexed by residue, masked to observed coordinates
    n_atoms = min(tables.donor_element.shape[1], xyz.shape[2])
    element = tables.donor_element[types][:, :n_atoms].copy()
    element[~live] = ""
    finite = numpy.isfinite(xyz[pose]).all(-1)
    keep = (element != "") & finite[:, :n_atoms]
    residue, atom = numpy.nonzero(keep)
    hydrogens = tables.donor_hydrogens[types[residue], atom]
    present = (hydrogens >= 0) & finite[residue[:, None], hydrogens]
    held = present.any(-1)
    for row in numpy.flatnonzero(held):
        observed = frozenset(hydrogens[row, present[row]])
        patterns = tables.donor_hydrogen_patterns.get(
            (int(types[residue[row]]), int(atom[row])), ()
        )
        held[row] = not any(observed <= pattern for pattern in patterns)
    if protonated_donors is not None:
        held &= ~protonated_donors[pose][residue]
    residue, atom = residue[~held], atom[~held]
    return (
        numpy.ascontiguousarray(xyz[pose][residue, atom], dtype=numpy.float64).reshape(
            -1, 3
        ),
        [str(e) for e in element[residue, atom]],
        list(zip(residue.tolist(), atom.tolist())),
        residue.astype(int),
    )


def _donors_excluding(donor_table, res):
    """The pose's donors with residue ``res`` left out, order preserved."""
    donor_xyz, donor_elements, donor_atoms, donor_residue = donor_table
    if not len(donor_residue):
        return numpy.zeros((0, 3)), [], []
    keep = numpy.flatnonzero(donor_residue != res)
    return (
        donor_xyz[keep],
        [donor_elements[i] for i in keep],
        [donor_atoms[i] for i in keep],
    )


def _assign_cluster_site(
    pose,
    res,
    cluster,
    xyz,
    donor_table,
    table,
    declared_sites,
    required_donors,
    tolerance,
    find_additional,
):
    """A cluster's donors: as declared with their sites, or detected around it."""
    if (pose, res) in (declared_sites or {}):
        _, filled = declared_sites[(pose, res)]
        first = cluster.metals[0].ion
        rotations = []
        for m in cluster.metals:
            local = {site: k for k, site in enumerate(m.sites)}
            mine = [
                (local[int(site)], xyz[pose, int(r), int(a)])
                for site, r, a in filled
                if int(site) in local
            ]
            rotations.append(
                _metal_rotation(
                    m, xyz[pose, res], [p for _, p in mine], [k for k, _ in mine]
                )
            )
        return MetalSiteAssignment(
            metal=res,
            element=first["element"],
            oxidation_state=first["oxidation_state"],
            geometry=cluster.geometry,
            how_chosen="declared",
            donors=tuple(range(len(filled))),
            vertex_for_donor=tuple(int(site) for site, _, _ in filled),
            n_open_sites=cluster.n_sites - len(filled),
            donor_atoms=tuple((int(r), int(a)) for _, r, a in filled),
            metal_rotations=tuple(rotations),
            declared=True,
        )
    donor_xyz, donor_elements, donor_atoms = _donors_excluding(donor_table, res)
    wanted = (required_donors or {}).get((pose, res), set())
    return _cluster_assignment(
        res,
        cluster,
        xyz[pose, res],
        donor_xyz,
        donor_elements,
        donor_atoms,
        wanted,
        table,
        tolerance,
        find_additional,
    )


def _cluster_assignment(
    res,
    cluster,
    xyz,
    donor_xyz,
    donor_elements,
    donor_atoms,
    wanted,
    table,
    tolerance,
    find_additional,
):
    """Fill each metal's free sites, declared donors first, then the closest to ideal.
    A site takes the donor it faces best; a donor near several metals bridges them.
    """
    donor_xyz = numpy.asarray(donor_xyz, dtype=numpy.float64).reshape(-1, 3)
    sites, chosen, rotations = [], [], []
    metal_xyz = [xyz[a] for a in cluster.metal_atoms]
    for m in cluster.metals:
        center = xyz[m.atom]
        frame = numpy.array([center, *(xyz[a] for a in m.satisfiers)])
        if not numpy.isfinite(frame).all() or not len(m.sites):
            rotations.append(None)
            continue
        distances = _ideal_distances(m.ion, table["donor_radii"])
        reach = max(distances.values()) + tolerance + 1e-3
        near = numpy.linalg.norm(donor_xyz - center, axis=1) <= reach
        order = []
        for i, element in enumerate(donor_elements):
            # a donor out of reach of this metal takes a site only if wanted
            if not near[i] and donor_atoms[i] not in wanted:
                continue
            r = numpy.linalg.norm(donor_xyz[i] - center)
            nearest = numpy.argmin(
                [numpy.linalg.norm(donor_xyz[i] - c) for c in metal_xyz]
            )
            excess = r - distances.get(element, distances["O"])
            if donor_atoms[i] in wanted and (
                cluster.metal_atoms[nearest] == m.atom or excess <= tolerance
            ):
                order.append((-1.0, i))
            elif find_additional and excess <= tolerance:
                order.append((excess, i))
        order = [i for _, i in sorted(order)][: len(m.sites)]
        rotation = _metal_rotation(m, xyz, donor_xyz[order])
        rotations.append(rotation)
        n_frame = 1 + len(m.satisfiers)
        rays = _unit((m.ideal[n_frame:] - m.ideal[0]) @ rotation)
        free = list(range(len(m.sites)))
        for i in order:
            direction = _unit(donor_xyz[i] - center)
            best = max(free, key=lambda k: float(rays[k] @ direction))
            free.remove(best)
            sites.append(m.sites[best])
            chosen.append(i)
    first = cluster.metals[0].ion
    return MetalSiteAssignment(
        metal=res,
        element=first["element"],
        oxidation_state=first["oxidation_state"],
        geometry=cluster.geometry,
        how_chosen="cluster",
        donors=tuple(range(len(chosen))),
        vertex_for_donor=tuple(sites),
        n_open_sites=cluster.n_sites - len(chosen),
        donor_atoms=tuple(donor_atoms[i] for i in chosen),
        metal_rotations=tuple(rotations),
    )


def _metal_rotation(metal, xyz, donors, assigned=None):
    """Row-vector map about the metal carrying its ideal atoms onto ``xyz``: satisfiers
    fix what they can, donors (on their ``assigned`` site, else best) choose the rest.
    """
    n_frame = 1 + len(metal.satisfiers)
    center = numpy.asarray(xyz[metal.atom], dtype=numpy.float64)
    b = numpy.array([xyz[j] for j in metal.satisfiers], dtype=numpy.float64)
    b = b.reshape(-1, 3) - center
    if not numpy.isfinite(center).all() or not numpy.isfinite(b).all():
        return None
    donors = numpy.asarray(donors, dtype=numpy.float64).reshape(-1, 3)
    placed = numpy.isfinite(donors).all(axis=1)
    donors = _unit(donors[placed] - center)
    if assigned is not None:
        assigned = numpy.asarray(assigned, dtype=numpy.int64)[placed]
    a = metal.ideal[1:n_frame] - metal.ideal[0]
    free = _unit(metal.ideal[n_frame:] - metal.ideal[0])
    candidates = _frame_candidates(a, b, free, donors)
    if len(candidates) == 1 or not len(donors):
        return candidates[0]

    def score(rotation):
        dots = donors @ (free @ rotation).T
        if assigned is not None:
            return float(dots[numpy.arange(len(donors)), assigned].sum())
        return float(dots.max(axis=1).sum())

    return max(candidates, key=score)


def _frame_candidates(a, b, free, donors):
    """Maps carrying satisfiers ``a`` onto ``b``, spun toward unit ``donors``."""
    if len(a) == 0:
        # no satisfiers: some site faces the first donor, spun toward the rest
        if not len(donors):
            return [numpy.eye(3)]
        out = []
        for r in free:
            out += _spins(_aligning(r, donors[0]), donors[0], free, donors[1:])
        return out
    u, s, vt = numpy.linalg.svd(a.T @ b)
    if s[1] < 1e-6 * s[0]:
        # collinear satisfiers fix an axis only
        axis = _unit(b[0])
        return _spins(_aligning(_unit(a[0]), axis), axis, free, donors)
    if s[2] < 1e-6 * s[0]:
        # coplanar satisfiers leave a mirror through their plane: both sides are
        # candidates, and the caller scores them.
        return [u @ vt, u @ numpy.diag([1.0, 1.0, -1.0]) @ vt]
    # non-coplanar satisfiers fix the frame, reflection included: 2FDN names its
    #    SF4 atoms in the mirror sense of the template
    return [u @ vt]


def _spins(start, axis, free, donors):
    """``start``, and ``start`` spun about ``axis`` to put a site on each donor."""
    out = [start]
    for d in donors:
        q = d - (d @ axis) * axis
        for r in free @ start:
            p = r - (r @ axis) * axis
            theta = math.atan2(float(axis @ numpy.cross(p, q)), float(p @ q))
            out.append(start @ _about(axis, theta).T)
    return out


def _about(axis, theta):
    """Column-vector rotation by ``theta`` about unit ``axis``."""
    k = numpy.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return numpy.eye(3) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k)


def _aligning(u, v):
    """Row-vector rotation carrying unit ``u`` onto unit ``v``."""
    axis = numpy.cross(u, v)
    sin = numpy.linalg.norm(axis)
    if sin < 1e-9:
        if u @ v > 0:
            return numpy.eye(3)
        axis = numpy.cross(u, numpy.eye(3)[numpy.argmin(numpy.abs(u))])
        sin = 0.0
    return _about(_unit(axis), math.atan2(sin, float(u @ v))).T


def find_metal_geometries(
    canonical_ordering,
    chemical_db,
    res_types,
    coords,
    table: Optional[dict] = None,
    geometries: Optional[Dict[Tuple[int, int], str]] = None,
    tolerance: float = 0.55,
    excluded_donor_residues=None,
    declared_sites: Optional[Dict[Tuple[int, int], tuple]] = None,
    find_additional: bool = True,
    required_donors: Optional[Dict[Tuple[int, int], set]] = None,
    require_all_donors: bool = False,
    protonated_donors=None,
):
    """Each residue's res_type_variant (0 unless a metal) and each metal's assignment.
    ``geometries``/``declared_sites`` fix geometry/sites; ``required_donors`` stay.
    Imported graph requests retain the legacy hydrogen/protonation precedence.
    Set ``require_all_donors=True`` for an explicit required-coordination contract;
    it rejects a requested bond absent from the final assignments. Metadata bounds
    and conflicts are always validated, independently of this request policy.
    ``coords`` is a NumPy array or a zero-argument provider evaluated only when
    a metal is present, so frontends can avoid unnecessary device transfers.
    """
    table = _metal_table() if table is None else table
    rt = numpy.asarray(res_types)
    variants = numpy.zeros(rt.shape, dtype=numpy.int32)
    if not declared_sites and not required_donors and not geometries:
        classes = canonical_ordering.restype_io_equiv_classes
        present = {
            classes[int(c)] for c in numpy.unique(rt) if 0 <= int(c) < len(classes)
        }
        ion_names = {ion["name3"] for ion in table["ions"]}
        if not (present & ion_names) and not any(
            r.io_equiv_class in present and _is_metal_cluster(r)
            for r in chemical_db.residues
        ):
            if require_all_donors:
                validate_required_donors([], required_donors)
            return variants, []
    table_vertices = {g["name"]: g["vertices"] for g in table["geometries"]}
    tables = _build_canonical_metal_tables(canonical_ordering, chemical_db, table)
    _validate_metal_inputs(
        canonical_ordering,
        rt,
        tables,
        table_vertices,
        declared_sites,
        required_donors,
        geometries,
    )
    if not tables.ion_for_class and not tables.cluster_for_class:
        if require_all_donors:
            validate_required_donors([], required_donors)
        return variants, []

    is_metal_class = numpy.isin(rt, [*tables.ion_for_class, *tables.cluster_for_class])
    if not is_metal_class.any():
        if require_all_donors:
            validate_required_donors([], required_donors)
        return variants, []
    # the choice is discrete, so coordinates enter it without gradient
    xyz = numpy.asarray(coords() if callable(coords) else coords)
    excluded = (
        numpy.zeros(rt.shape, dtype=bool)
        if excluded_donor_residues is None
        else numpy.asarray(excluded_donor_residues)
    )
    assignments = []
    donor_tables = {}

    prot_donors = (
        None
        if protonated_donors is None
        else numpy.asarray(protonated_donors, dtype=bool)
    )
    for pose, res in zip(*numpy.nonzero(is_metal_class)):
        if int(pose) not in donor_tables:
            donor_tables[int(pose)] = _pose_donor_table(
                int(pose), rt, xyz, excluded, tables, prot_donors
            )
        donor_table = donor_tables[int(pose)]
        cls = int(rt[pose, res])
        if cls in tables.cluster_for_class:
            cluster = tables.cluster_for_class[cls]
            variants[pose, res] = cluster.variant
            got = _assign_cluster_site(
                int(pose),
                int(res),
                cluster,
                xyz,
                donor_table,
                table,
                declared_sites,
                required_donors,
                tolerance,
                find_additional,
            )
            assignments.append(((int(pose), int(res)), got))
            continue
        ion = tables.ion_for_class[cls]
        metal_xyz = xyz[pose, res, tables.metal_atom_index[cls]]
        if not numpy.all(numpy.isfinite(metal_xyz)):
            continue

        donor_xyz, donor_elements, donor_atoms = _donors_excluding(donor_table, res)

        if (int(pose), int(res)) in (declared_sites or {}):
            geometry, filled = declared_sites[(int(pose), int(res))]
            got = _declared_assignment(
                int(res), ion, geometry, filled, metal_xyz, xyz[pose], table_vertices
            )
            variants[pose, res] = _metal_geometry_variant_index(geometry)
            assignments.append(((int(pose), int(res)), got))
            continue
        wanted = (required_donors or {}).get((int(pose), int(res)), set())
        for missing in wanted - set(donor_atoms):
            logger.warning(
                "declared bond from residue %d to atom %d of residue %d is not "
                "to a resolved metal donor; ignored",
                res,
                missing[1],
                missing[0],
            )
        if not find_additional:
            kept = [i for i, atom in enumerate(donor_atoms) if atom in wanted]
            donor_xyz = [donor_xyz[i] for i in kept]
            donor_elements = [donor_elements[i] for i in kept]
            donor_atoms = [donor_atoms[i] for i in kept]
        required = [i for i, atom in enumerate(donor_atoms) if atom in wanted]

        declared = (geometries or {}).get((int(pose), int(res)))
        got = _assign_one(
            metal_xyz,
            ion,
            numpy.asarray(donor_xyz).reshape(-1, 3),
            donor_elements,
            table,
            metal_index=int(res),
            geometry=declared,
            tolerance=tolerance,
            required=required,
        )
        # an untemplated ion, or one with nothing in range, still needs a block
        # type: fall back on the ion's most common geometry
        geometry = got.geometry or ion["geometries"][0]
        n_sites = len(table_vertices[geometry])
        if got.geometry is None and n_sites:
            got = attr.evolve(
                got,
                geometry=geometry,
                how_chosen=got.how_chosen + "; default geometry",
                n_open_sites=n_sites - got.n_donors,
            )
        variants[pose, res] = _metal_geometry_variant_index(geometry)
        got = attr.evolve(got, donor_atoms=tuple(donor_atoms[i] for i in got.donors))
        assignments.append(((int(pose), int(res)), got))
    if require_all_donors:
        validate_required_donors(assignments, required_donors)
    return variants, assignments


def _declared_assignment(metal, ion, geometry, filled, metal_xyz, xyz, vertices_for):
    """The caller's sites for one metal, with the fan fitted to its donors."""
    sites = tuple(int(site) for site, _, _ in filled)
    donor_atoms = tuple((int(res), int(atom)) for _, res, atom in filled)
    verts = numpy.asarray(vertices_for[geometry], dtype=numpy.float64)
    rotation = None
    if len(verts) and donor_atoms:
        directions = _unit(numpy.array([xyz[r, a] for r, a in donor_atoms]) - metal_xyz)
        rotation = _best_rotation(directions, _unit(verts[list(sites)]))
    return MetalSiteAssignment(
        metal=metal,
        element=ion["element"],
        oxidation_state=ion["oxidation_state"],
        geometry=geometry,
        how_chosen="declared",
        donors=tuple(range(len(donor_atoms))),
        vertex_for_donor=sites,
        n_open_sites=len(verts) - len(sites) if len(verts) else None,
        donor_atoms=donor_atoms,
        rotation=rotation,
        declared=True,
    )


def _donor_patches(canonical_ordering, chemical_db, res_types, assignments):
    """One patch per (base type, atom, metal count) an assigned donor needs, on every
    base type of the class where that atom donates (the residue's is chosen later).
    """
    atom_type = {at.name: at for at in chemical_db.atom_types}
    bases = {name: [] for name in canonical_ordering.restype_io_equiv_classes}
    donors_by_base = {}
    for res in chemical_db.residues:
        if res.name == res.base_name:
            bases.setdefault(res.io_equiv_class, []).append(res)
        donors_by_base.setdefault(res.base_name, set()).update(
            a.name for a in res.atoms if atom_type[a.atom_type].is_metal_donor
        )
    classes = canonical_ordering.restype_io_equiv_classes
    n_metals = Counter(
        (pose, res, atom)
        for (pose, _), got in assignments
        for res, atom in got.donor_atoms
    )
    patches = {}
    for (pose, res, atom), n in n_metals.items():
        equiv_class = classes[int(res_types[pose, res])]
        name = canonical_ordering.restypes_ordered_atom_names[equiv_class][atom]
        for base in bases[equiv_class]:
            atoms = [
                *base.atoms,
                *(
                    a
                    for v in chemical_db.variants
                    if v.applies_to.matches(base)
                    for a in v.add_atoms
                ),
            ]
            if name in donors_by_base[base.name] or any(
                a.name == name and atom_type[a.atom_type].is_metal_donor for a in atoms
            ):
                patches[(base.name, name, n)] = _metal_donor_patch(
                    base.name, name, n, *_conjugate_base(base, name, n, atom_type)
                )
    return tuple(patches.values())


def _conjugate_base(base, atom, n_metals, atom_type):
    """(leaving hydrogen, new atom type or None) for a donor binding as its conjugate
    base, else (None, None); past MAX_DEPROTONATED_BRIDGE metals no charges exist."""
    if n_metals > MAX_DEPROTONATED_BRIDGE:
        return None, None
    leaving = _metal_leaving_hydrogen(base, atom, atom_type)
    if leaving is None:
        return None, None
    bound = _metal_bound_type(base, atom_type.values(), atom, leaving)
    current = next(a.atom_type for a in base.atoms if a.name == atom)
    return leaving, (bound if bound != current else None)


def _metal_atom_indices(canonical_ordering, chemical_db, res_type):
    """Canonical indices of a metal residue's metal atoms."""
    equiv_class = canonical_ordering.restype_io_equiv_classes[int(res_type)]
    index = canonical_ordering.restypes_atom_index_mapping[equiv_class]
    is_metal = {at.name for at in chemical_db.atom_types if at.is_metal}
    return sorted(
        {
            index[a.name]
            for res in chemical_db.residues
            if res.io_equiv_class == equiv_class
            for a in res.atoms
            if a.atom_type in is_metal and a.name in index
        }
    )


def hydrogens_facing_metals_swaps(
    canonical_ordering, chemical_db, res_types, coords_np, assignments
):
    """Return [(pose, res, leaving_idx, nearest_idx), ...] swaps for conjugate-base donors."""
    if not assignments:
        return []
    atom_type = {at.name: at for at in chemical_db.atom_types}
    bases = {name: [] for name in canonical_ordering.restype_io_equiv_classes}
    for res in chemical_db.residues:
        if res.name == res.base_name:
            bases.setdefault(res.io_equiv_class, []).append(res)
    classes = canonical_ordering.restype_io_equiv_classes
    metals_of = {}
    for (pose, metal), got in assignments:
        for res, atom in got.donor_atoms:
            metals_of.setdefault((pose, res, atom), []).append(metal)

    swaps = []
    for (pose, res, atom), metals in metals_of.items():
        if len(metals) > MAX_DEPROTONATED_BRIDGE:
            continue
        equiv_class = classes[int(res_types[pose, res])]
        name = canonical_ordering.restypes_ordered_atom_names[equiv_class][atom]
        index = canonical_ordering.restypes_atom_index_mapping[equiv_class]
        base = next(
            (b for b in bases[equiv_class] if any(a.name == name for a in b.atoms)),
            None,
        )
        leaving = (
            None if base is None else _metal_leaving_hydrogen(base, name, atom_type)
        )
        if leaving is None:
            continue
        type_of = {a.name: a.atom_type for a in base.atoms}
        hydrogens = [
            index[other]
            for a, b, *_ in base.bonds
            for this, other in ((a, b), (b, a))
            if this == name and atom_type[type_of[other]].element == "H"
        ]
        if len(hydrogens) < 2:
            continue
        metal_xyz = numpy.concatenate(
            [
                coords_np[pose, m][
                    _metal_atom_indices(
                        canonical_ordering, chemical_db, res_types[pose, m]
                    )
                ]
                for m in metals
            ],
            axis=0,
        )
        h_xyz = coords_np[pose, res, hydrogens]
        diff = h_xyz[:, None, :] - metal_xyz[None, :, :]
        dist = numpy.linalg.norm(diff, axis=-1)
        dist = numpy.where(numpy.isfinite(dist), dist, numpy.inf).min(axis=1)
        nearest = hydrogens[int(numpy.argmin(dist))]
        if bool(numpy.isfinite(dist).any()) and nearest != index[leaving]:
            swaps.append((pose, res, index[leaving], nearest))
    return swaps


def _metal_connection_rows(assignments):
    """(pose, metal, site, donor, donor canonical atom) per filled site; an
    untemplated ion's donors fill its sites in order.
    """
    rows = []
    for (pose, metal), got in assignments:
        sites = got.vertex_for_donor or range(len(got.donor_atoms))
        for site, (res, atom) in zip(sites, got.donor_atoms):
            rows.append((pose, metal, int(site), int(res), int(atom)))
    return rows


def _assign_crowded(
    metal_index, element, ox, geometry, vertices, directions, keep, excess
):
    """More candidates than sites: keep those closest to ideal and drop the rest."""
    n_sites = len(vertices)
    order = numpy.argsort(excess)
    chosen = numpy.sort(order[:n_sites])
    dropped = numpy.sort(order[n_sites:])
    fit = _fit_geometry(directions[chosen], numpy.asarray(vertices))
    logger.info(
        "%s%d+ has %d candidates for %d sites; dropped %d beyond ideal",
        element,
        ox,
        len(keep),
        n_sites,
        len(dropped),
    )
    return MetalSiteAssignment(
        metal=metal_index,
        element=element,
        oxidation_state=ox,
        geometry=geometry,
        how_chosen="directions, crowded",
        donors=tuple(int(keep[i]) for i in chosen),
        vertex_for_donor=fit.vertex_for_donor if fit else (),
        n_open_sites=fit.n_open_sites if fit else None,
        rejected=tuple(int(keep[i]) for i in dropped),
        rotation=fit.rotation if fit else None,
    )


def cluster_virtual_placements(bt, missing, rotations):
    """(virtual, metal, float64 offset, wide addition) for a fixed cluster fit."""
    ideal = bt.ideal_coords
    for site, rotation in zip(bt.metal_sites, rotations):
        virts = [bt.atom_to_idx[v] for v in site.site_virts]
        if rotation is None or not virts or not numpy.any(missing[virts]):
            continue
        metal = bt.atom_to_idx[site.metal_atom]
        template = ideal[bt.icoors_index[site.metal_atom]]
        for atom in virts:
            offset = ideal[bt.icoors_index[bt.atoms[atom].name]] - template
            yield atom, metal, offset @ rotation, True


def metal_virtual_placements(
    active_types, block_types, missing, assignments, table=None
):
    """Fixed-fit site placements, independent of coordinate execution.

    Yields (pose, residue, virtual, metal, offset, wide addition). A cluster's
    legacy geometry adds in float64 then casts; a free ion casts its offset
    first. The frontend keeps the metal translation differentiable.
    """
    table = _metal_table() if table is None else table
    vertices_for = {g["name"]: g["vertices"] for g in table["geometries"]}
    for (pose, res), got in assignments:
        index = int(block_types[pose, res])
        if index < 0:
            continue
        bt = active_types[index]
        if _is_metal_cluster(bt):
            for atom, metal, offset, wide in cluster_virtual_placements(
                bt, missing[pose, res], got.metal_rotations
            ):
                yield pose, res, atom, metal, offset, wide
            continue
        site = bt.metal_sites[0]
        if not site.site_virts or site.internal_satisfiers:
            continue
        if {a.name for a in bt.atoms} != {site.metal_atom, *site.site_virts}:
            continue
        virts = [bt.atom_to_idx[name] for name in site.site_virts]
        if got.declared and not numpy.any(missing[pose, res, virts]):
            continue
        rotation = got.rotation if got.geometry == site.geometry else None
        rotation = numpy.eye(3) if rotation is None else rotation
        distance = {ic.name: ic.d for ic in bt.icoors}
        vertices = numpy.asarray(vertices_for[site.geometry], dtype=numpy.float64)
        vertices /= numpy.linalg.norm(vertices, axis=1, keepdims=True)
        metal = bt.atom_to_idx[site.metal_atom]
        for vertex, name in zip(vertices @ rotation.T, site.site_virts):
            yield pose, res, bt.atom_to_idx[name], metal, vertex * distance[name], False


def _integer_rows(rows, width, name):
    if rows is None:
        return ()
    rows = numpy.asarray(rows)
    if rows.size == 0:
        return ()
    if rows.ndim != 2 or rows.shape[1] != width or rows.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array with shape (N, {width})")
    return rows.tolist()


def declared_metal_sites(metal_sites, metal_coordination):
    """Validate and interpret geometry/site rows after frontend index compaction."""
    geometry_for = {}
    for pose, metal, geometry in _integer_rows(metal_sites, 3, "metal_sites"):
        if min(pose, metal, geometry) < 0 or geometry >= len(GEOMETRY_NAMES):
            raise ValueError("Invalid metal geometry or negative residue index")
        key = (pose, metal)
        name = GEOMETRY_NAMES[geometry]
        if key in geometry_for and geometry_for[key] != name:
            raise ValueError(f"Conflicting metal geometries at {key}")
        geometry_for[key] = name
    filled, required = {}, {}
    for pose, metal, site, donor, atom in _integer_rows(
        metal_coordination, 5, "metal_coordination"
    ):
        if min(pose, metal, donor, atom) < 0 or site < -1:
            raise ValueError("Invalid metal site or negative donor/residue index")
        key, identity = (pose, metal), (donor, atom)
        if key in geometry_for and site >= 0:
            sites = filled.setdefault(key, {})
            if site in sites and sites[site] != identity:
                raise ValueError(f"Conflicting donors at metal {key} site {site}")
            sites[site] = identity
        else:
            required.setdefault(key, set()).add(identity)
    declared = {
        key: (
            geometry,
            tuple((site, *donor) for site, donor in filled.get(key, {}).items()),
        )
        for key, geometry in geometry_for.items()
    }
    return declared, required


def _validate_metal_inputs(co, rt, tables, vertices, declared, required, geometries):
    if not (declared or required or geometries):
        return

    def residue(pose, res):
        if not (0 <= pose < rt.shape[0] and 0 <= res < rt.shape[1]):
            raise ValueError(
                f"Metal declaration residue {(pose, res)} is out of bounds"
            )
        cls = int(rt[pose, res])
        if not 0 <= cls < len(co.restype_io_equiv_classes):
            raise ValueError(
                f"Metal declaration refers to padded residue {(pose, res)}"
            )
        return cls

    def donor(pose, res, atom):
        cls = residue(pose, res)
        name = co.restype_io_equiv_classes[cls]
        if not 0 <= atom < len(co.restypes_ordered_atom_names[name]):
            raise ValueError(
                f"Canonical donor atom {(pose, res, atom)} is out of bounds"
            )

    for key in set(declared or {}) | set(required or {}) | set(geometries or {}):
        pose, metal = key
        cls = residue(pose, metal)
        cluster = tables.cluster_for_class.get(cls)
        if cls not in tables.ion_for_class and cluster is None:
            raise ValueError(f"Metal declaration refers to a non-metal residue {key}")
        geometry, filled = (declared or {}).get(key, ((geometries or {}).get(key), ()))
        if geometry is not None:
            if geometry not in vertices:
                raise ValueError(f"Unknown metal geometry {geometry!r}")
            if cluster is not None and geometry != cluster.geometry:
                raise ValueError(
                    f"Declared geometry {geometry!r} conflicts with cluster {key}"
                )
        capacity = (
            cluster.n_sites
            if cluster is not None
            else (len(vertices.get(geometry, ())) or None)
        )
        seen = {}
        for site, res, atom in filled:
            if site < 0 or (capacity is not None and site >= capacity):
                raise ValueError(f"Metal site {site} is out of bounds at {key}")
            donor(pose, res, atom)
            if site in seen and seen[site] != (res, atom):
                raise ValueError(f"Conflicting donors at metal {key} site {site}")
            seen[site] = (res, atom)
        for res, atom in (required or {}).get(key, ()):
            donor(pose, res, atom)


def validate_required_donors(assignments, required):
    """Reject unresolved explicit donor bonds instead of silently dropping them."""
    if not required:
        return
    observed = {key: set(got.donor_atoms) for key, got in assignments}
    missing = [
        (*key, *donor)
        for key in sorted(required)
        for donor in sorted(required[key] - observed.get(key, set()))
    ]
    if missing:
        raise ValueError(
            "Explicit metal coordination could not be resolved "
            "(pose, metal, donor residue, donor atom): " + str(missing)
        )


def plan_metal_redetection(
    pose_stack,
    co,
    *,
    protonated_donors=None,
    tolerance: float = 0.55,
    only_donor_blocks=None,
    drop_existing=False,
):
    """Host metal-coordination redetection shared by Torch and JAX frontends.

    Returns ``None`` when no metals are present or coordination is unchanged,
    otherwise ``(geometries, rows, cf_coords)`` with updated site rows and
    canonical coordinates (site virtuals cleared to NaN on re-coordinated metals).
    """
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping
    from tmol_core.runtime import to_numpy

    pbt = pose_stack.packed_block_types
    geometry_of = {
        i: bt.metal_sites[0].geometry
        for i, bt in enumerate(pbt.active_block_types)
        if bt.metal_sites
    }
    if not geometry_of:
        return None
    bti = to_numpy(pose_stack.block_type_ind, numpy.int64)
    present_metals = [
        (int(p), int(b))
        for p, b in zip(*numpy.nonzero(numpy.isin(bti, list(geometry_of))))
    ]
    if not present_metals:
        return None

    geometries = {pm: geometry_of[int(bti[pm])] for pm in present_metals}
    n_poses, max_n_res = pose_stack.n_poses, pose_stack.max_n_blocks
    bt_classes, can_map = _create_bt_to_canonical_atom_mapping(co, pbt)
    is_real = bti >= 0
    cf_res_types = numpy.full((n_poses, max_n_res), -1, dtype=numpy.int32)
    cf_res_types[is_real] = bt_classes[bti[is_real]]
    coords_np = to_numpy(pose_stack.coords, numpy.float32)
    offsets_np = to_numpy(pose_stack.block_coord_offset, numpy.int64)
    n_atoms_arr = to_numpy(pbt.n_atoms, numpy.int64)
    cf_coords = numpy.full(
        (n_poses, max_n_res, co.max_n_canonical_atoms, 3),
        numpy.nan,
        dtype=numpy.float32,
    )
    for p, b in zip(*numpy.nonzero(is_real)):
        bt_i = int(bti[p, b])
        off, na = int(offsets_np[p, b]), int(n_atoms_arr[bt_i])
        slots = can_map[bt_i, :na]
        valid = slots >= 0
        cf_coords[p, b, slots[valid]] = coords_np[p, off : off + na][valid]

    irc = to_numpy(pose_stack.inter_residue_connections, numpy.int64)
    held = []
    for p, m in present_metals:
        mbt = pbt.active_block_types[int(bti[p, m])]
        for k, name in enumerate(sorted({s.conn for s in mbt.metal_sites})):
            partner, pconn = irc[p, m, mbt.connection_to_cidx[name]]
            if partner >= 0:
                other = pbt.active_block_types[int(bti[p, partner])]
                atom_name = other.atoms[other.connections[int(pconn)].atom_index].name
                can_idx = co.restypes_atom_index_mapping[other.io_equiv_class][
                    atom_name
                ]
                held.append((p, m, k, int(partner), int(can_idx)))

    droppable = (
        None
        if drop_existing is True
        else (set() if drop_existing is False else {int(b) for b in drop_existing})
    )
    required = {}
    for p, m, _, donor, atom in held:
        if droppable is None or donor in droppable:
            continue
        required.setdefault((p, m), set()).add((donor, atom))

    excluded = None
    if only_donor_blocks is not None:
        excluded = numpy.ones((n_poses, max_n_res), dtype=bool)
        for blk in only_donor_blocks:
            excluded[:, int(blk)] = False

    _, assignments = find_metal_geometries(
        co,
        pbt.chem_db,
        cf_res_types,
        cf_coords,
        geometries=geometries,
        tolerance=tolerance,
        excluded_donor_residues=excluded,
        required_donors=required,
        protonated_donors=(
            None if protonated_donors is None else to_numpy(protonated_donors, bool)
        ),
    )
    sites_in = {g["name"]: len(g["vertices"]) for g in _metal_table()["geometries"]}
    rows = [
        tuple(map(int, row))
        for row in _metal_connection_rows(assignments)
        if row[2] < sites_in.get(geometries.get((int(row[0]), int(row[1])), ""), 0)
    ]
    if sorted(rows) == sorted(held):
        return None
    for p, m in {(r[0], r[1]) for r in rows}:
        mbt = pbt.active_block_types[int(bti[p, m])]
        idx_map = co.restypes_atom_index_mapping[mbt.io_equiv_class]
        for site in mbt.metal_sites:
            for vname in site.site_virts:
                if vname in idx_map:
                    cf_coords[p, m, idx_map[vname]] = numpy.nan
    return geometries, rows, cf_coords
