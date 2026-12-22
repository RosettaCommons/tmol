"""Ideal extended-chain geometry from chemical types and host topology arrays.

Coordinate assembly and junction geometry are shared; frontends execute torsion
measurement/updates and place the resulting arrays on their own devices.
"""

import numpy
from tmol_core.chemical.icoor_tree import _vertex_angle
from tmol_core.pose.sequence import (
    _resolve_block_type_names,
    _smiles_in_tokens,
    _tokenize_sequences,
)

EXTENDED_BACKBONE_TORSIONS = {
    "alpha_aa": {"phi": -135.0, "psi": 135.0, "omega": 180.0},
    "dna": {
        "alpha": -30.0,
        "beta": 136.0,
        "gamma": 31.0,
        "epsilon": -141.0,
        "zeta": -161.0,
        "chi1": -98.0,
    },
    "rna": {
        "alpha": -68.0,
        "beta": 178.0,
        "gamma": 54.0,
        "epsilon": -153.0,
        "zeta": -71.0,
        "chi1": -158.0,
    },
}


def ideal_chained_coords(
    active_types, block_type_ind, offsets, connections, coord_shape
):
    coords = numpy.zeros(coord_shape, dtype=numpy.float32)
    for pose, indices in enumerate(block_type_ind):
        placed = {}
        for block, bt_ind in enumerate(indices):
            if bt_ind == -1:
                continue
            bt = active_types[bt_ind]
            local = numpy.asarray(bt.ideal_coords, dtype=numpy.float64)
            prev = _bonded_predecessor(bt, connections[pose, block], placed)
            if prev is not None:
                rot, trans = _junction_transform(bt, local, *prev)
                local = local @ rot.T + trans
            # Keep full precision for the next junction, even for float32 output.
            placed[block] = bt, local
            offset = int(offsets[pose, block])
            coords[pose, offset : offset + bt.n_atoms] = local[bt.at_to_icoor_ind]
    return coords


def _bonded_predecessor(bt, connections, placed):
    if bt.down_connection_ind == -1:
        return None
    block, conn = connections[bt.down_connection_ind]
    if block not in placed:
        return None
    prev_bt, coords = placed[block]
    if conn != prev_bt.up_connection_ind:
        return None
    return prev_bt, coords


def _junction_atom(ref, anchor, hinge, dist, angle, torsion):
    """Place the next backbone atom without importing AtomWorks or its ML stack."""
    axis = hinge - anchor
    length = numpy.linalg.norm(axis, axis=-1)
    if not numpy.isfinite(length) or length <= 1e-8:
        raise numpy.linalg.LinAlgError(
            "A polymer junction must have a finite, nonzero bond length"
        )
    axis = axis / length
    other = ref - anchor
    span = numpy.linalg.norm(other, axis=-1)
    # Test the angle independently of the length of the reference bond.
    normal = numpy.cross(axis, other / span) if span > 1e-8 else numpy.zeros(3)
    if numpy.linalg.norm(normal, axis=-1) < 1e-8:
        # A straight junction leaves the plane free. Match AtomWorks' choice.
        normal = numpy.cross(axis, numpy.eye(3)[numpy.argmin(numpy.abs(axis))])
    normal = normal / numpy.linalg.norm(normal, axis=-1)
    tangent = numpy.cross(normal, axis)

    # Preserve the supplementary angle and operation order along long chains.
    theta = numpy.pi - angle
    radius = dist * numpy.sin(theta)
    return (
        hinge
        + (dist * numpy.cos(theta)) * axis
        + (radius * numpy.cos(torsion)) * tangent
        + (radius * numpy.sin(torsion)) * normal
    )


def _junction_transform(bt, local, prev_bt, prev_coords):
    prev_conn = prev_bt.up_connection_ind
    connection = prev_bt.connections[prev_conn]
    prev_mainchain = prev_bt.properties.polymer.mainchain_atoms
    ref_atom = prev_mainchain[prev_mainchain.index(connection.atom) - 1]

    ref = prev_coords[prev_bt.icoors_index[ref_atom]]
    anchor = prev_coords[prev_bt.icoors_index[connection.atom]]
    hinge = prev_coords[prev_bt.icoors_index[connection.name]]

    mainchain = bt.properties.polymer.mainchain_atoms
    src = numpy.array(
        [
            local[bt.icoors_index[bt.connections[bt.down_connection_ind].name]],
            local[bt.icoors_index[mainchain[0]]],
            local[bt.icoors_index[mainchain[1]]],
        ]
    )
    dist = numpy.linalg.norm(src[2] - src[1])
    angle = _vertex_angle(src[0], src[1], src[2])
    torsion = numpy.radians(_junction_torsion_value(prev_bt, prev_conn))

    next_atom = _junction_atom(ref, anchor, hinge, dist, angle, torsion)
    return _rigid_transform(src, numpy.array([anchor, hinge, next_atom]))


def _junction_torsion_value(prev_bt, prev_conn):
    targets = EXTENDED_BACKBONE_TORSIONS.get(
        prev_bt.properties.polymer.backbone_type, {}
    )
    for tor in prev_bt.torsions:
        uaids = prev_bt.torsion_to_uaids[tor.name]
        spans = (
            uaids[0][1] == -1
            and uaids[1][1] == -1
            and uaids[2][1] == prev_conn
            and uaids[3][1] == prev_conn
        )
        if spans:
            return targets.get(tor.name, 180.0)
    return 180.0


def _rigid_transform(src, dst):
    src_center = src.mean(axis=0)
    dst_center = dst.mean(axis=0)
    h = (src - src_center).T @ (dst - dst_center)
    u, _, vt = numpy.linalg.svd(h)
    d = numpy.sign(numpy.linalg.det(vt.T @ u.T))
    rot = vt.T @ numpy.diag([1.0, 1.0, d]) @ u.T
    return rot, dst_center - rot @ src_center


def extended_torsion_requests(active_types, block_type_ind):
    requests, values = [], []
    for pose in range(block_type_ind.shape[0]):
        for block in range(block_type_ind.shape[1]):
            bt_ind = int(block_type_ind[pose, block])
            if bt_ind == -1:
                continue
            bt = active_types[bt_ind]
            targets = EXTENDED_BACKBONE_TORSIONS.get(
                bt.properties.polymer.backbone_type
            )
            if targets is None:
                continue
            for j, tor in enumerate(bt.torsions):
                if tor.name in targets:
                    requests.append((pose, block, j, tor.name))
                    values.append(targets[tor.name])
    return requests, values


def chain_separation_shifts(active_types, block_type_ind, offsets, chain_ids, coords):
    """Pose/atom-index/x-shift updates that separate chains by six Angstroms.

    Shifts are host scalars, as in the mature builder; coordinate addition stays
    in the frontend so existing coordinate derivatives are preserved.
    """
    shifts = []
    for pose in range(block_type_ind.shape[0]):
        atoms_for_chain = {}
        for block in range(block_type_ind.shape[1]):
            bt_ind = int(block_type_ind[pose, block])
            if bt_ind == -1:
                continue
            offset = int(offsets[pose, block])
            n_atoms = active_types[bt_ind].n_atoms
            chain = int(chain_ids[pose, block])
            atoms_for_chain.setdefault(chain, []).append(
                numpy.arange(offset, offset + n_atoms)
            )
        if len(atoms_for_chain) < 2:
            continue
        next_x = 0.0
        for chain in sorted(atoms_for_chain):
            inds = numpy.concatenate(atoms_for_chain[chain])
            xs = coords[pose, inds, 0]
            shift = next_x - float(xs.min())
            shifts.append((pose, inds, shift))
            next_x = float(xs.max()) + shift + 6.0
    return shifts


def resolve_sequence_request(
    seqs,
    *,
    context,
    param_db,
    default_param_db,
    prepare_smiles,
    restype_set_for_db,
    termini: bool = True,
):
    """Tokenize sequences, prepare inline SMILES, and resolve block type names."""
    if context is not None and param_db is not None:
        raise ValueError("pass either context= or param_db=, not both")
    tokens, chain_lengths = _tokenize_sequences(seqs)
    if context is not None:
        param_db = context.parameter_database
        restype_set = context.restype_set
        ligand_names = context.ligand_names
    else:
        smiles = _smiles_in_tokens(tokens)
        if smiles:
            param_db, ligand_names = prepare_smiles(smiles, param_db=param_db)
        else:
            param_db = param_db or default_param_db
            ligand_names = {}
        restype_set = restype_set_for_db(param_db)
    names, chain_lengths = _resolve_block_type_names(
        tokens, chain_lengths, restype_set, ligand_names, termini
    )
    return names, chain_lengths, param_db, restype_set, ligand_names


def extended_torsion_deltas(active_types, block_type_ind, measure_torsions):
    """Return defined ``(requests, deltas)`` in radians for extended backbones."""
    from tmol_core.runtime import to_numpy

    requests, values = extended_torsion_requests(active_types, block_type_ind)
    if not requests:
        return [], numpy.empty((0,), dtype=numpy.float64)
    current = to_numpy(measure_torsions(requests))
    deltas = numpy.radians(numpy.asarray(values)) - current
    defined = ~numpy.isnan(deltas)
    return [r for r, keep in zip(requests, defined) if keep], deltas[defined]


def create_pose_stack_from_sequences(
    seqs,
    packed_block_types=None,
    device=None,
    param_db=None,
    termini: bool = True,
    context=None,
    return_context: bool = False,
    *,
    backend: str | None = None,
):
    """Construct a PoseStack with zero coordinates from sequence strings."""
    from tmol_core.io.build_context import PoseBuildContext
    from tmol_core.pose.builder import PoseStackBuilder
    from tmol_core.runtime import backend_name_for_object, get_runtime

    be_name = (
        backend
        or backend_name_for_object(packed_block_types)
        or (
            backend_name_for_object(context.packed_block_types)
            if context is not None
            else None
        )
        or backend_name_for_object(device)
    )
    be = get_runtime(be_name)
    ctx_dev = (
        None
        if context is None
        else (
            getattr(context.packed_block_types, "device", None)
            or be.device_of(context.packed_block_types.n_atoms)
        )
    )
    device = be.same_device(("device", device), ("context", ctx_dev))
    default_db = be.default_param_db()
    names, chain_lengths, param_db, restype_set, ligand_names = (
        resolve_sequence_request(
            seqs,
            context=context,
            param_db=param_db,
            default_param_db=default_db,
            prepare_smiles=be.prepare_ligands_from_smiles,
            restype_set_for_db=be.restype_set_for_db,
            termini=termini,
        )
    )
    canonical_ordering = context.canonical_ordering if context is not None else None
    if packed_block_types is None:
        if context is not None:
            packed_block_types = context.packed_block_types
        else:
            packed_block_types = be.packed_block_types_for_db(
                restype_set,
                device=device,
                default_db=(restype_set.chem_db is default_db.chemical),
            )
    with be.device_scope(device):
        pose_stack = PoseStackBuilder.from_block_type_names(
            packed_block_types, names, chain_lengths
        )
    if not return_context:
        return pose_stack
    if canonical_ordering is None:
        canonical_ordering = be.canonical_ordering_cls().from_chemdb(param_db.chemical)
    return pose_stack, PoseBuildContext(
        parameter_database=param_db,
        packed_block_types=packed_block_types,
        canonical_ordering=canonical_ordering,
        restype_set=restype_set,
        ligand_names=ligand_names,
    )


def extended_pose_stack_from_sequences(
    seqs,
    context=None,
    param_db=None,
    *,
    termini: bool = True,
    return_context: bool = False,
    device=None,
    backend: str | None = None,
):
    """Build a PoseStack from sequences with ideal geometry and extended torsions."""
    from tmol_core.pose.query import _measure_torsions
    from tmol_core.runtime import backend_for_pose

    pose_stack, build_context = create_pose_stack_from_sequences(
        seqs,
        device=device,
        param_db=param_db,
        termini=termini,
        context=context,
        return_context=True,
        backend=backend,
    )
    be = backend_for_pose(pose_stack)
    types = pose_stack.packed_block_types.active_block_types
    kinds = be.to_numpy(pose_stack.block_type_ind)
    offsets = be.to_numpy(pose_stack.block_coord_offset)
    coords_np = ideal_chained_coords(
        types,
        kinds,
        offsets,
        be.to_numpy(pose_stack.inter_residue_connections),
        pose_stack.coords.shape,
    )
    pose_stack = pose_stack.replace(
        coords=be.from_numpy(
            coords_np, device=pose_stack.device, dtype=be.dtype("float32")
        )
    )
    requests, deltas = extended_torsion_deltas(
        types, kinds, lambda reqs: _measure_torsions(pose_stack, reqs, degrees=False)
    )
    if requests:
        pose_stack = be.apply_torsion_deltas(pose_stack, requests, deltas)
    shifts = chain_separation_shifts(
        types,
        kinds,
        offsets,
        be.to_numpy(pose_stack.chain_id),
        be.to_numpy(pose_stack.coords),
    )
    if shifts:
        shift_xyz = numpy.zeros(pose_stack.coords.shape, dtype=numpy.float32)
        for pose, indices, shift in shifts:
            shift_xyz[pose, indices, 0] += shift
        shift_dev = be.from_numpy(
            shift_xyz, device=pose_stack.device, dtype=pose_stack.coords.dtype
        )
        pose_stack = pose_stack.replace(coords=pose_stack.coords + shift_dev)
    return (pose_stack, build_context) if return_context else pose_stack
