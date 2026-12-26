"""Compact inter-block lookup tables for generic-bonded torsions and impropers.

Encodes the database-wide torsion and improper lookup tables into the existing
native table shapes ``(N, 6)`` / ``(M, 5)`` int32 so GPU and CPU kernels resolve
inter-block parameters in a few L1-resident bitmask/nibble checks instead of
nested hierarchy hash probes. Falls back to the legacy open-addressed hash
table layout whenever a synthetic database exceeds compact encoding limits.
"""

from itertools import permutations
from typing import Any, Callable
import numpy

from tmol_core.scoring.hash_util import _add_to_hashtable, _make_hashtable_keys_values

COMPACT_TABLE_MAGIC = -2
MAX_COMPACT_END_TYPES = 64
MAX_COMPACT_IMPROPER_NEIGHBORS = 32
MAX_COMPACT_HIER_DEPTH = 5
MAX_COMPACT_TORSION_SLOTS = 65536
_NUM_BOND_BINS = 8
_MAX_TORSION_RANK = (1 << 19) - 1
_MAX_TABLE_OFFSET = (1 << 16) - 1
_MAX_RULE_COUNT = (1 << 15) - 1


def _u32_to_i32(value: int) -> int:
    return int(numpy.uint32(value & 0xFFFFFFFF).view(numpy.int32))


def _validated_hierarchies(
    gen_database: Any, type_to_idx: dict[str, int]
) -> list[tuple[int, ...]] | None:
    """Return encoded hierarchies indexed by type_id, or None if non-canonical."""
    all_names = list(type_to_idx)
    hierarchies: list[tuple[int, ...]] = []
    for idx, name in enumerate(all_names):
        if type_to_idx[name] != idx:
            return None
        hier = gen_database.hierarchy_for(name)
        if not hier or hier[0] != name or len(hier) > MAX_COMPACT_HIER_DEPTH:
            return None
        encoded: list[int] = []
        for h_name in hier:
            h_idx = type_to_idx.get(h_name)
            if h_idx is None:
                return None
            encoded.append(h_idx)
        hierarchies.append(tuple(encoded))
    return hierarchies


def _build_hash_torsion_tables(
    gen_database: Any,
    type_to_idx: dict[str, int],
    ranked: list[tuple[Any, Any]],
    ranks: dict[Any, int],
    torsion_values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    keys: dict[tuple[int, int, int, int, int], int] = {}
    for types, bucket in gen_database._torsion_index.items():
        encoded = tuple(type_to_idx[t] for t in types)
        for _, bins, entry in bucket:
            for bond_bin in bins:
                key = (*encoded, bond_bin)
                keys.setdefault(key, ranks[entry])
    scale = 2
    hash_keys = numpy.full((max(len(keys) * scale, 2), 6), -1, dtype=numpy.int32)
    for key, rank in keys.items():
        _add_to_hashtable(hash_keys, torsion_values, rank, key, torsion_values[rank])
    return hash_keys, torsion_values


def _collect_mid_pair_rules(
    gen_database: Any,
    type_to_idx: dict[str, int],
    ranks: dict[Any, int],
) -> (
    tuple[
        set[int],
        set[int],
        dict[tuple[int, int, int], dict[tuple[int, int], int]],
        int,
    ]
    | None
):
    end_type_set: set[int] = set()
    mid_type_set: set[int] = set()
    mid_pair_rules: dict[tuple[int, int, int], dict[tuple[int, int], int]] = {}
    n_legacy_keys = 0
    for (t1, t2, t3, t4), bucket in gen_database._torsion_index.items():
        i1 = type_to_idx[t1]
        i2 = type_to_idx[t2]
        i3 = type_to_idx[t3]
        i4 = type_to_idx[t4]
        end_type_set.add(i1)
        end_type_set.add(i4)
        mid_type_set.add(i2)
        mid_type_set.add(i3)
        covered_bins: set[int] = set()
        for _, bins, entry in bucket:
            rank = ranks[entry]
            for bond_bin in bins:
                if bond_bin < 1 or bond_bin > _NUM_BOND_BINS:
                    return None
                covered_bins.add(bond_bin)
                slot_rules = mid_pair_rules.setdefault((i2, i3, bond_bin), {})
                prev = slot_rules.get((i1, i4))
                if prev is None or rank < prev:
                    slot_rules[(i1, i4)] = rank
        n_legacy_keys += len(covered_bins)
    return end_type_set, mid_type_set, mid_pair_rules, n_legacy_keys


def _encode_type_masks_and_mid_sigs(
    hierarchies: list[tuple[int, ...]],
    end_bit: dict[int, int],
    mid_type_set: set[int],
) -> tuple[list[int], list[int], list[tuple[int, ...]]]:
    n_types = len(hierarchies)
    type_end_mask = [0] * n_types
    mid_sig_map: dict[tuple[int, ...], int] = {}
    type_mid_sig = [-1] * n_types
    for t, hier in enumerate(hierarchies):
        mask = 0
        mid_sig: list[int] = []
        for h_idx in hier:
            bit = end_bit.get(h_idx)
            if bit is not None:
                mask |= 1 << bit
            if h_idx in mid_type_set:
                mid_sig.append(h_idx)
        type_end_mask[t] = mask
        if mid_sig:
            key = tuple(mid_sig)
            sig_id = mid_sig_map.get(key)
            if sig_id is None:
                sig_id = len(mid_sig_map)
                mid_sig_map[key] = sig_id
            type_mid_sig[t] = sig_id

    mid_sigs: list[tuple[int, ...]] = [() for _ in range(len(mid_sig_map))]
    for sig, sig_id in mid_sig_map.items():
        mid_sigs[sig_id] = sig
    return type_end_mask, type_mid_sig, mid_sigs


def _prune_ordered_rules(
    ordered: list[tuple[int, int, int]],
    cov_mask: list[int],
) -> list[tuple[int, int, int]]:
    pruned: list[tuple[int, int, int]] = []
    pruned_cov: list[tuple[int, int]] = []
    for rank, b1, b4 in ordered:
        c1 = cov_mask[b1]
        c4 = cov_mask[b4]
        covered = False
        for pc1, pc4 in pruned_cov:
            if (c1 & ~pc1) == 0 and (c4 & ~pc4) == 0:
                covered = True
                break
        if covered:
            continue
        pruned.append((rank, b1, b4))
        pruned_cov.append((c1, c4))
    return pruned


def _pruned_slot_rules(
    mid_sigs: list[tuple[int, ...]],
    mid_pair_rules: dict[tuple[int, int, int], dict[tuple[int, int], int]],
    end_bit: dict[int, int],
    cov_mask: list[int],
    m2: int,
    m3: int,
    bond_bin: int,
) -> list[tuple[int, int, int]]:
    best_for_ends: dict[tuple[int, int], int] = {}
    for e2 in mid_sigs[m2]:
        for e3 in mid_sigs[m3]:
            rules = mid_pair_rules.get((e2, e3, bond_bin))
            if not rules:
                continue
            for ends, rank in rules.items():
                prev = best_for_ends.get(ends)
                if prev is None or rank < prev:
                    best_for_ends[ends] = rank
    if not best_for_ends:
        return []
    ordered = sorted(
        (rank, end_bit[t1], end_bit[t4]) for (t1, t4), rank in best_for_ends.items()
    )
    return _prune_ordered_rules(ordered, cov_mask)


def _pack_torsion_slot_entries(
    n_types: int,
    mid_sigs: list[tuple[int, ...]],
    mid_pair_rules: dict[tuple[int, int, int], dict[tuple[int, int], int]],
    end_bit: dict[int, int],
    cov_mask: list[int],
) -> tuple[list[int], list[list[int]]] | None:
    n_mid = len(mid_sigs)
    all_types_mask = (1 << n_types) - 1
    mid_entries = [-1] * (n_mid * n_mid * _NUM_BOND_BINS)
    rule_rows: list[list[int]] = []
    dedup_rows: dict[tuple[int, ...], int] = {}

    # Pre-index by (e2, bond_bin) -> {e3: [((b1, b4), rank), ...]} so empty
    # (m2, bond_bin) slices skip all m3 and end_bit is resolved once per rule.
    by_e2_bin: dict[tuple[int, int], dict[int, list[tuple[tuple[int, int], int]]]] = {}
    for (e2, e3, bond_bin), rules in mid_pair_rules.items():
        translated = [
            ((end_bit[t1], end_bit[t4]), rank) for (t1, t4), rank in rules.items()
        ]
        by_e2_bin.setdefault((e2, bond_bin), {})[e3] = translated

    for m2 in range(n_mid):
        e2_sig = mid_sigs[m2]
        m2_base = m2 * n_mid
        for bond_bin in range(1, _NUM_BOND_BINS + 1):
            e2_tables = [
                by_e2_bin[(e2, bond_bin)]
                for e2 in e2_sig
                if (e2, bond_bin) in by_e2_bin
            ]
            if not e2_tables:
                continue
            bin_off = bond_bin - 1
            for m3 in range(n_mid):
                best_for_ends: dict[tuple[int, int], int] = {}
                for e3 in mid_sigs[m3]:
                    for tbl in e2_tables:
                        items = tbl.get(e3)
                        if items is None:
                            continue
                        for ends, rank in items:
                            prev = best_for_ends.get(ends)
                            if prev is None or rank < prev:
                                best_for_ends[ends] = rank
                if not best_for_ends:
                    continue
                ordered = sorted(
                    (rank, b1, b4) for (b1, b4), rank in best_for_ends.items()
                )
                pruned = _prune_ordered_rules(ordered, cov_mask)
                slot = (m2_base + m3) * _NUM_BOND_BINS + bin_off
                if (
                    len(pruned) == 1
                    and cov_mask[pruned[0][1]] == all_types_mask
                    and cov_mask[pruned[0][2]] == all_types_mask
                ):
                    mid_entries[slot] = -(pruned[0][0] + 2)
                    continue

                packed = tuple((rank << 12) | (b1 << 6) | b4 for rank, b1, b4 in pruned)
                entry = dedup_rows.get(packed)
                if entry is None:
                    start_row = len(rule_rows)
                    for i in range(0, len(packed), 6):
                        chunk = list(packed[i : i + 6])
                        if len(chunk) < 6:
                            chunk.extend([-1] * (6 - len(chunk)))
                        rule_rows.append(chunk)
                    n_rows = len(rule_rows) - start_row
                    if start_row > _MAX_TABLE_OFFSET or n_rows > _MAX_RULE_COUNT:
                        return None
                    entry = (n_rows << 16) | start_row
                    dedup_rows[packed] = entry
                mid_entries[slot] = entry
    return mid_entries, rule_rows


def _build_compact_torsion_keys(
    gen_database: Any,
    type_to_idx: dict[str, int],
    ranks: dict[Any, int],
    hierarchies: list[tuple[int, ...]] | None,
) -> numpy.ndarray | None:
    if hierarchies is None or not ranks or max(ranks.values()) > _MAX_TORSION_RANK:
        return None
    collected = _collect_mid_pair_rules(gen_database, type_to_idx, ranks)
    if collected is None:
        return None
    end_type_set, mid_type_set, mid_pair_rules, n_legacy_keys = collected
    if len(end_type_set) > MAX_COMPACT_END_TYPES:
        return None

    end_types = sorted(end_type_set)
    end_bit = {t: bit for bit, t in enumerate(end_types)}
    type_end_mask, type_mid_sig, mid_sigs = _encode_type_masks_and_mid_sigs(
        hierarchies, end_bit, mid_type_set
    )
    n_mid = len(mid_sigs)
    if n_mid == 0:
        return None

    n_types = len(hierarchies)
    n_slots = n_mid * n_mid * _NUM_BOND_BINS
    mid_table_row = 1 + n_types
    n_mid_rows = (n_slots + 5) // 6
    rules_row = mid_table_row + n_mid_rows
    legacy_rows = max(n_legacy_keys * 2, 2)
    if n_slots > MAX_COMPACT_TORSION_SLOTS or rules_row > legacy_rows:
        return None

    cov_mask = [0] * len(end_types)
    for t, mask in enumerate(type_end_mask):
        for bit in range(len(end_types)):
            if (mask >> bit) & 1:
                cov_mask[bit] |= 1 << t

    packed_slots = _pack_torsion_slot_entries(
        n_types, mid_sigs, mid_pair_rules, end_bit, cov_mask
    )
    if packed_slots is None:
        return None
    mid_entries, rule_rows = packed_slots

    total_rows = rules_row + len(rule_rows)
    if total_rows > legacy_rows:
        return None

    table = numpy.full((total_rows, 6), -1, dtype=numpy.int32)
    table[0] = (COMPACT_TABLE_MAGIC, n_types, n_mid, mid_table_row, rules_row, 0)
    for t in range(n_types):
        mask = type_end_mask[t]
        table[1 + t] = (
            type_mid_sig[t],
            _u32_to_i32(mask),
            _u32_to_i32(mask >> 32),
            0,
            0,
            0,
        )
    mid_flat = numpy.full(n_mid_rows * 6, -1, dtype=numpy.int32)
    mid_flat[:n_slots] = mid_entries
    table[mid_table_row:rules_row] = mid_flat.reshape(n_mid_rows, 6)
    if rule_rows:
        table[rules_row:] = numpy.asarray(rule_rows, dtype=numpy.int32)
    return table


def _build_hash_improper_tables(
    gen_database: Any, type_to_idx: dict[str, int]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    n_improper_entries = len(gen_database.impropers) * 6
    if not n_improper_entries:
        return (
            numpy.full((2, 5), -1, dtype=numpy.int32),
            numpy.zeros((1, 5), dtype=numpy.float32),
        )
    scale = 2
    improper_hash_keys, improper_hash_values = _make_hashtable_keys_values(
        n_improper_entries, scale, key_len=5, value_len=5
    )
    improper_val_idx = 0
    for entry in gen_database.impropers:
        center, n1, n2, n3 = entry.atoms
        if any(atom_type not in type_to_idx for atom_type in (center, n1, n2, n3)):
            continue
        for neighbors in permutations((n1, n2, n3)):
            key = (
                type_to_idx[center],
                *(type_to_idx[neighbor] for neighbor in neighbors),
            )
            values = (entry.k, entry.delta, 0.0, 0.0, 0.0)
            _add_to_hashtable(
                improper_hash_keys,
                improper_hash_values,
                improper_val_idx,
                key,
                values,
            )
            improper_val_idx += 1
    return improper_hash_keys, improper_hash_values


def _deduplicate_impropers(
    gen_database: Any, type_to_idx: dict[str, int]
) -> list[tuple[int, tuple[int, int, int], float, float]]:
    dedup_entries: list[tuple[int, tuple[int, int, int], float, float]] = []
    seen_keys: set[tuple[int, tuple[int, int, int]]] = set()
    for entry in gen_database.impropers:
        center, n1, n2, n3 = entry.atoms
        if any(atom_type not in type_to_idx for atom_type in (center, n1, n2, n3)):
            continue
        c_idx = type_to_idx[center]
        nbrs = tuple(sorted((type_to_idx[n1], type_to_idx[n2], type_to_idx[n3])))
        key = (c_idx, nbrs)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        dedup_entries.append((c_idx, nbrs, entry.k, entry.delta))
    return dedup_entries


def _pack_improper_center_rules(
    hierarchies: list[tuple[int, ...]],
    rules_by_center_atom: dict[int, list[tuple[int, int, int, int]]],
) -> tuple[list[int], list[tuple[int, int, int, int, int]]] | None:
    center_entries = [-1] * len(hierarchies)
    rule_rows: list[tuple[int, int, int, int, int]] = []
    dedup_rule_lists: dict[tuple[tuple[int, int, int, int, int], ...], int] = {}

    for tc, hier in enumerate(hierarchies):
        rules: list[tuple[int, int, int, int, int]] = []
        for ic, ac in enumerate(hier):
            for u1, u2, u3, val_idx in rules_by_center_atom.get(ac, ()):
                rules.append((ic, u1, u2, u3, val_idx))
        if not rules:
            continue
        rules_key = tuple(rules)
        entry = dedup_rule_lists.get(rules_key)
        if entry is None:
            start_row = len(rule_rows)
            rule_rows.extend(rules)
            n_rules = len(rules)
            if start_row > _MAX_TABLE_OFFSET or n_rules > _MAX_RULE_COUNT:
                return None
            entry = (n_rules << 16) | start_row
            dedup_rule_lists[rules_key] = entry
        center_entries[tc] = entry
    return center_entries, rule_rows


def _pack_depth_words(depths: list[int]) -> tuple[int, int, int, int]:
    words: list[int] = []
    for w in range(4):
        word = 0
        base = w * 8
        for k in range(8):
            word |= (depths[base + k] & 0xF) << (4 * k)
        words.append(_u32_to_i32(word))
    return words[0], words[1], words[2], words[3]


def _build_compact_improper_tables(
    gen_database: Any,
    type_to_idx: dict[str, int],
    hierarchies: list[tuple[int, ...]] | None,
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    if hierarchies is None:
        return None
    dedup_entries = _deduplicate_impropers(gen_database, type_to_idx)
    if not dedup_entries:
        return (
            numpy.full((2, 5), -1, dtype=numpy.int32),
            numpy.zeros((1, 5), dtype=numpy.float32),
        )

    nbr_types = sorted({u for _, nbrs, _, _ in dedup_entries for u in nbrs})
    if len(nbr_types) > MAX_COMPACT_IMPROPER_NEIGHBORS:
        return None
    nbr_id = {t: idx for idx, t in enumerate(nbr_types)}

    n_types = len(hierarchies)
    legacy_rows = max(len(gen_database.impropers) * 12, 2)
    rules_row = 1 + n_types
    if rules_row > legacy_rows:
        return None

    type_depths = [[15] * MAX_COMPACT_IMPROPER_NEIGHBORS for _ in range(n_types)]
    nbr_coverage = [0] * len(nbr_types)
    for t, hier in enumerate(hierarchies):
        row = type_depths[t]
        for depth, h_idx in enumerate(hier):
            u = nbr_id.get(h_idx)
            if u is not None and row[u] == 15:
                row[u] = depth
                nbr_coverage[u] += 1

    rules_by_center_atom: dict[int, list[tuple[int, int, int, int]]] = {}
    for val_idx, (c_idx, nbrs, _, _) in enumerate(dedup_entries):
        # Order unordered neighbor types rarest-first so fast-path rejection skips
        # non-matching rules on the first nibble check.
        ordered_u = sorted(
            (nbr_id[n] for n in nbrs), key=lambda u: (nbr_coverage[u], u)
        )
        rules_by_center_atom.setdefault(c_idx, []).append(
            (ordered_u[0], ordered_u[1], ordered_u[2], val_idx)
        )

    packed_rules = _pack_improper_center_rules(hierarchies, rules_by_center_atom)
    if packed_rules is None:
        return None
    center_entries, rule_rows = packed_rules

    total_rows = rules_row + len(rule_rows)
    if total_rows > legacy_rows:
        return None
    table = numpy.full((total_rows, 5), -1, dtype=numpy.int32)
    table[0] = (COMPACT_TABLE_MAGIC, n_types, rules_row, 0, 0)
    for t in range(n_types):
        w0, w1, w2, w3 = _pack_depth_words(type_depths[t])
        table[1 + t] = (w0, w1, w2, w3, center_entries[t])
    if rule_rows:
        table[rules_row:] = numpy.asarray(rule_rows, dtype=numpy.int32)

    values = numpy.zeros((len(dedup_entries), 5), dtype=numpy.float32)
    for val_idx, (_, _, k, delta) in enumerate(dedup_entries):
        values[val_idx, 0] = k
        values[val_idx, 1] = delta
    return table, values


def build_inter_tables(
    gen_database: Any,
    type_to_idx: dict[str, int],
    torsion_row_fn: Callable[[Any], tuple[float, float, float, float, float]],
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Build database-wide torsion and improper lookup tables for native kernels."""
    index = gen_database._torsion_index
    ranked = sorted(
        {
            (priority, entry)
            for bucket in index.values()
            for priority, _, entry in bucket
        },
        key=lambda row: row[0],
    )
    ranks: dict[Any, int] = {}
    for rank, (_, entry) in enumerate(ranked):
        ranks.setdefault(entry, rank)
    torsion_values = numpy.zeros((max(len(ranked), 1), 5), dtype=numpy.float32)
    for rank, (_, entry) in enumerate(ranked):
        torsion_values[rank] = torsion_row_fn(entry)

    hierarchies = _validated_hierarchies(gen_database, type_to_idx)
    torsion_keys = _build_compact_torsion_keys(
        gen_database, type_to_idx, ranks, hierarchies
    )
    if torsion_keys is None:
        torsion_keys, torsion_values = _build_hash_torsion_tables(
            gen_database, type_to_idx, ranked, ranks, torsion_values
        )

    compact_impropers = _build_compact_improper_tables(
        gen_database, type_to_idx, hierarchies
    )
    if compact_impropers is not None:
        improper_keys, improper_values = compact_impropers
    else:
        improper_keys, improper_values = _build_hash_improper_tables(
            gen_database, type_to_idx
        )

    return torsion_keys, torsion_values, improper_keys, improper_values
