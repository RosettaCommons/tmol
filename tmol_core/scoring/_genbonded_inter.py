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


def _validated_hierarchies(
    gen_database: Any, type_to_idx: dict[str, int]
) -> list[tuple[int, ...]] | None:
    """Return encoded hierarchies indexed by type_id, or None if non-canonical."""
    hierarchies: list[tuple[int, ...]] = []
    for idx, name in enumerate(type_to_idx):
        if type_to_idx[name] != idx:
            return None
        hier = gen_database.hierarchy_for(name)
        if not hier or hier[0] != name or len(hier) > MAX_COMPACT_HIER_DEPTH:
            return None
        encoded = tuple(map(type_to_idx.get, hier))
        if None in encoded:
            return None
        hierarchies.append(encoded)
    return hierarchies


def _build_hash_torsion_tables(
    gen_database: Any,
    type_to_idx: dict[str, int],
    ranked: list[tuple[Any, Any]],
    ranks: dict[Any, int],
    torsion_values: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    del ranked
    keys: dict[tuple[int, int, int, int, int], int] = {}
    for types, bucket in gen_database._torsion_index.items():
        encoded = tuple(type_to_idx[t] for t in types)
        for _, bins, entry in bucket:
            for bond_bin in bins:
                key = (*encoded, bond_bin)
                keys.setdefault(key, ranks[entry])
    hash_keys = numpy.full((max(len(keys) * 2, 2), 6), -1, dtype=numpy.int32)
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
    for (a, b, c, d), bucket in gen_database._torsion_index.items():
        i1, i2, i3, i4 = map(type_to_idx.__getitem__, (a, b, c, d))
        end_type_set.update((i1, i4))
        mid_type_set.update((i2, i3))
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
    type_end_mask = []
    mid_sig_map = {}
    type_mid_sig = []
    for hier in hierarchies:
        mask = 0
        for h in hier:
            if h in end_bit:
                mask |= 1 << end_bit[h]
        type_end_mask.append(mask)
        sig = tuple(h for h in hier if h in mid_type_set)
        type_mid_sig.append(
            mid_sig_map.setdefault(sig, len(mid_sig_map)) if sig else -1
        )
    return type_end_mask, type_mid_sig, list(mid_sig_map)


def _prune_ordered_rules(
    ordered: list[tuple[int, int, int]],
    cov_mask: list[int],
) -> list[tuple[int, int, int]]:
    pruned: list[tuple[int, int, int]] = []
    pruned_cov: list[tuple[int, int]] = []
    for rank, b1, b4 in ordered:
        c1 = cov_mask[b1]
        c4 = cov_mask[b4]
        for pc1, pc4 in pruned_cov:
            if (c1 & ~pc1) == 0 and (c4 & ~pc4) == 0:
                break
        else:
            pruned.append((rank, b1, b4))
            pruned_cov.append((c1, c4))
    return pruned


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

    # Expand only the middle-type signatures that match a rule. Different
    # bond bins and overlapping hierarchies often select the same rule sets.
    signatures = {}
    for i, sig in enumerate(mid_sigs):
        for t in sig:
            signatures.setdefault(t, []).append(i)
    slots = [None] * len(mid_entries)
    groups = {}
    for (e2, e3, bond_bin), rules in mid_pair_rules.items():
        group = tuple(
            sorted((rank, end_bit[a], end_bit[b]) for (a, b), rank in rules.items())
        )
        group_id = groups.setdefault(group, len(groups))
        for m2 in signatures.get(e2, ()):
            start = (m2 * _NUM_BOND_BINS + bond_bin - 1) * n_mid
            for m3 in signatures.get(e3, ()):
                slot = start + m3
                if slots[slot] is None:
                    slots[slot] = []
                slots[slot].append(group_id)

    rule_groups = list(groups)
    compiled = {}
    # Scan in first-encounter order (m2, bond bin, m3), then write in native order.
    for slot, group_ids in enumerate(slots):
        if group_ids is None:
            continue
        pair, m3 = divmod(slot, n_mid)
        m2, bin_index = divmod(pair, _NUM_BOND_BINS)
        key = tuple(group_ids)
        if key not in compiled:
            ordered = sorted(rule for group in key for rule in rule_groups[group])
            # Pruning also drops higher ranks for identical end types.
            pruned = _prune_ordered_rules(ordered, cov_mask)
            rank, b1, b4 = pruned[0]
            if len(pruned) == 1 and cov_mask[b1] == cov_mask[b4] == all_types_mask:
                entry = -(rank + 2)
            else:
                packed = tuple((r << 12) | (a << 6) | b for r, a, b in pruned)
                entry = dedup_rows.get(packed)
                if entry is None:
                    start = len(rule_rows)
                    rows = (len(packed) + 5) // 6
                    if start > _MAX_TABLE_OFFSET or rows > _MAX_RULE_COUNT:
                        return None
                    padded = packed + (-1,) * (-len(packed) % 6)
                    rule_rows.extend(
                        list(padded[i : i + 6]) for i in range(0, len(padded), 6)
                    )
                    entry = dedup_rows[packed] = (rows << 16) | start
            compiled[key] = entry
        mid_entries[(m2 * n_mid + m3) * _NUM_BOND_BINS + bin_index] = compiled[key]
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
    masks = numpy.asarray(type_end_mask, dtype=numpy.uint64)
    types = table[1:mid_table_row]
    types[:, 0] = type_mid_sig
    types[:, 1] = masks
    types[:, 2] = masks >> 32
    types[:, 3:] = 0
    table[mid_table_row:rules_row].reshape(-1)[:n_slots] = mid_entries
    if rule_rows:
        table[rules_row:] = numpy.asarray(rule_rows, dtype=numpy.int32)
    return table


def _build_hash_improper_tables(
    gen_database: Any, type_to_idx: dict[str, int]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    keys, values = _make_hashtable_keys_values(
        max(1, len(gen_database.impropers) * 6), 2, key_len=5, value_len=5
    )
    index = 0
    for center, neighbors, entry in _improper_entries(gen_database, type_to_idx):
        for order in permutations(neighbors):
            _add_to_hashtable(
                keys, values, index, (center, *order), (entry.k, entry.delta)
            )
            index += 1
    return keys, values


def _improper_entries(gen_database, type_to_idx):
    for entry in gen_database.impropers:
        center, n1, n2, n3 = entry.atoms
        if all(t in type_to_idx for t in (center, n1, n2, n3)):
            yield type_to_idx[center], tuple(
                map(type_to_idx.__getitem__, (n1, n2, n3))
            ), entry


def _deduplicate_impropers(
    gen_database: Any, type_to_idx: dict[str, int]
) -> list[tuple[int, tuple[int, int, int], float, float]]:
    entries = {}
    for center, neighbors, entry in _improper_entries(gen_database, type_to_idx):
        entries.setdefault((center, tuple(sorted(neighbors))), entry)
    return [
        (center, neighbors, entry.k, entry.delta)
        for (center, neighbors), entry in entries.items()
    ]


def _pack_improper_center_rules(
    hierarchies: list[tuple[int, ...]],
    rules_by_center_atom: dict[int, list[tuple[int, int, int, int]]],
) -> tuple[list[int], list[tuple[int, int, int, int, int]]] | None:
    center_entries = [-1] * len(hierarchies)
    rule_rows: list[tuple[int, int, int, int, int]] = []
    dedup_rule_lists: dict[tuple[tuple[int, int, int, int, int], ...], int] = {}

    for tc, hier in enumerate(hierarchies):
        rules_key = tuple(
            (depth, *rule)
            for depth, atom in enumerate(hier)
            for rule in rules_by_center_atom.get(atom, ())
        )
        if not rules_key:
            continue
        entry = dedup_rule_lists.get(rules_key)
        if entry is None:
            start_row = len(rule_rows)
            rule_rows.extend(rules_key)
            n_rules = len(rules_key)
            if start_row > _MAX_TABLE_OFFSET or n_rules > _MAX_RULE_COUNT:
                return None
            entry = (n_rules << 16) | start_row
            dedup_rule_lists[rules_key] = entry
        center_entries[tc] = entry
    return center_entries, rule_rows


def _build_compact_improper_tables(
    gen_database: Any,
    type_to_idx: dict[str, int],
    hierarchies: list[tuple[int, ...]] | None,
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    if hierarchies is None:
        return None
    dedup_entries = _deduplicate_impropers(gen_database, type_to_idx)
    if not dedup_entries:
        return _make_hashtable_keys_values(1, 2, key_len=5, value_len=5)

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
    # Each native word stores eight four-bit hierarchy depths, least significant first.
    depths = numpy.asarray(type_depths, dtype=numpy.uint32).reshape(n_types, 4, 8)
    shifts = 4 * numpy.arange(8, dtype=numpy.uint32)
    table[1:rules_row, :4] = numpy.bitwise_or.reduce(depths << shifts, axis=-1)
    table[1:rules_row, 4] = center_entries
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

    impropers = _build_compact_improper_tables(gen_database, type_to_idx, hierarchies)
    if impropers is None:
        impropers = _build_hash_improper_tables(gen_database, type_to_idx)
    return torsion_keys, torsion_values, *impropers
