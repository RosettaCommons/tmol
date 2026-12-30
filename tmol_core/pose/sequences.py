"""Logical chain labels for ragged, optionally multichain sequences."""

import numpy


def chain_ids_from_lengths(residue_counts, max_n_residues, chain_lengths=None):
    if chain_lengths is not None and len(chain_lengths) == 0:
        chain_lengths = None
    counts = numpy.asarray(residue_counts)
    result = numpy.full((len(counts), max_n_residues), -1, dtype=numpy.int32)
    if numpy.any(counts < 0) or numpy.any(counts > max_n_residues):
        raise ValueError("Sequence residue counts exceed the padded extent")
    if chain_lengths is not None and len(chain_lengths) != len(counts):
        raise ValueError("Provide chain lengths for every pose")
    for pose, count in enumerate(counts):
        lengths = [int(count)] if chain_lengths is None else chain_lengths[pose]
        if any(length < 0 for length in lengths) or sum(lengths) != count:
            raise ValueError("Chain lengths must partition each pose's residues")
        start = 0
        for chain, length in enumerate(lengths):
            result[pose, start : start + length] = chain
            start += length
    return result


def find_connections_in_sequences(sequences):
    """Trim paired NAME--connection-label annotations in encounter order."""
    ps_conns, trimmed_seqs = [], [list(seq) for seq in sequences]
    for i, seq in enumerate(sequences):
        labels, p_conns = {}, []
        for j, resname in enumerate(seq):
            if len(resname) < 6 or "--" not in resname:
                continue
            head, *conns = resname.split("--")
            trimmed_seqs[i][j] = head
            for conn in conns:
                conn_name, conn_label = conn.split("-")
                if conn_label in labels:
                    partner, info = labels[conn_label]
                    if partner == -1:
                        r0, c0, r1, c1 = info
                        raise ValueError(
                            "Fatal error: found more than two residue-connections "
                            f'with the same connection label: "{conn_label}"\n'
                            f"Previously encountered between residues {r0}, "
                            f"conn {c0} and {r1}, conn {c1} and now "
                            f"found again for {j} as part of the residue {resname}\n"
                        )
                    pair = (partner, info, j, conn_name)
                    labels[conn_label] = (-1, pair)
                    p_conns.append(pair)
                else:
                    labels[conn_label] = (j, conn_name)
        ps_conns.append(p_conns)
    return trimmed_seqs, ps_conns


def resolve_connection_pairs(
    active_types, sequences, block_type_indices, residue_connections
):
    """Resolve named inter-residue connections (such as disulfides) to indices."""
    ps_conn_inds = []
    for i, pose_conns in enumerate(residue_connections):
        pose_conn_inds = []
        for r1, c_name1, r2, c_name2 in pose_conns:
            c1 = None
            try:
                bt1, bt2 = block_type_indices[i, r1], block_type_indices[i, r2]
                c1 = active_types[bt1].connection_to_cidx[c_name1]
                c2 = active_types[bt2].connection_to_cidx[c_name2]
                pose_conn_inds.append((r1, c1, r2, c2))
            except KeyError:
                c_miss, r_miss, bt_miss, c_other, r_other = (
                    (c_name1, r1, bt1, c_name2, r2)
                    if c1 is None
                    else (c_name2, r2, bt2, c_name1, r1)
                )
                valid = "', '".join(
                    x for x in active_types[bt_miss].connection_to_cidx if x is not None
                )
                raise ValueError(
                    f"Failed to find connection '{c_miss}' on residue type "
                    f"'{sequences[i][r_miss]}' which is listed as forming a chemical "
                    f"bond to connection '{c_other}' on residue type "
                    f"'{sequences[i][r_other]}'\n"
                    f"Valid connection names on '{sequences[i][r_miss]}' are: '{valid}'"
                )
        ps_conn_inds.append(pose_conn_inds)
    return ps_conn_inds
