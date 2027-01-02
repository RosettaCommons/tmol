"""Score-function configuration, term lifetime and native channel order."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Sequence
from enum import Enum
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, SupportsFloat

from tmol_core._yaml import _safe_load
from tmol_core.data import default_directory
from .channels import FUSED_PAIR_TERMS, TERM_CHANNELS, ScoreTerm, coerce_score_type

if TYPE_CHECKING:
    from tmol_core.database.context import ParameterDatabase

SFXN_FORMAT_VERSION = "1.0"


def load_score_function_record(path, *, logger=None):
    """Read weights/options, preserving the mature format-version contract."""
    if logger is None:
        logger = logging.getLogger(__name__)
    with open(path) as f:
        data = _safe_load(f)

    # --- .sfxn format version check ---
    file_version = data.get("version")
    if file_version is None:
        raise ValueError(
            f"{path}: no 'version' field found in .sfxn file. "
            f"Current format version is {SFXN_FORMAT_VERSION}. "
            f"Regenerate the file with the current version."
        )
    else:
        file_version = str(file_version)
        file_major = file_version.split(".")[0]
        current_major = SFXN_FORMAT_VERSION.split(".")[0]
        if file_major != current_major:
            raise ValueError(
                f"{path}: .sfxn format version {file_version} is incompatible "
                f"with the current format version {SFXN_FORMAT_VERSION}. "
                f"Regenerate the file with the current writer."
            )
        if file_version != SFXN_FORMAT_VERSION:
            logger.info(
                "%s: .sfxn format version %s differs from current %s "
                "(backward-compatible minor version change)",
                path,
                file_version,
                SFXN_FORMAT_VERSION,
            )

    return data


@cache
def beta2016_weights():
    """Immutable preset weights for native host plans."""
    data = load_score_function_record(
        default_directory() / "score_functions/beta2016.sfxn"
    )
    return MappingProxyType(data["weights"])


def apply_score_function_record(score_fn, data, score_type_enum):
    """Apply loaded ``weights`` and optional ``options`` onto a ScoreFunction."""
    for name, weight in data["weights"].items():
        score_fn.set_weight(getattr(score_type_enum, name), weight)
    if "options" in data:
        score_fn.set_options(data["options"])
    return score_fn


def _index_term(by_channel, term, channels):
    entry = term, channels
    for channel in channels:
        by_channel[channel.value] = entry


def sorted_score_terms(term_list, n_score_types, score_types):
    """Order terms by their earliest global channel, retaining native lane order."""
    by_channel = [None] * n_score_types
    for term in term_list:
        _index_term(by_channel, term, score_types(term))
    return _terms_in_channel_order(by_channel)


def _terms_in_channel_order(by_channel):
    """Emit each active term once, in the order of its first channel."""
    covered = set()
    result, channels = [], []
    for entry in by_channel:
        if entry is None:
            continue
        term, lanes = entry
        if covered.isdisjoint(lanes):
            result.append(term)
            channels.extend(lanes)
            covered.update(lanes)
    return result, channels


class ScoreTermLifecycle:
    """Shared score configuration. Adapters supply a ScoreType, storage and dispatch.

    Removing a term releases the scorer's reference. Already rendered modules
    retain their own term and weight snapshots.
    """

    _score_type: type

    def __init__(self, param_db, *, offload: bool | None = None):
        if offload is not None and not isinstance(offload, bool):
            raise TypeError("offload must be a bool or None")
        self._offload = offload
        self._param_db = param_db
        self.term_options = {}
        self._options_version = 0
        # Each covered channel points at the same (term, native channels) pair.
        self._by_channel = [None] * self._score_type.n_score_types.value
        self._terms_version = 0
        self._ordered = None
        self._by_body = None
        self._retain_zero_weight_terms = False

    @property
    def offload(self) -> bool | None:
        """Allow CPU acceleration, disable it with False or select automatically."""
        return self._offload

    @property
    def param_db(self) -> ParameterDatabase:
        return self._param_db

    def clone(self) -> Self:
        """Copy the score configuration while sharing immutable prepared data."""
        cloned = self._clone_weights()
        cloned.set_options(copy.deepcopy(self.term_options))
        for term in self.all_terms():
            other = copy.copy(term)
            if hasattr(term, "_preparations"):
                other._preparations = term._preparations.copy()
            cloned._add_term(self._term_score_types(term)[0], other)
        return cloned

    def _load_weights(self, path):
        data = load_score_function_record(
            path, logger=logging.getLogger(type(self).__module__)
        )
        return apply_score_function_record(self, data, self._score_type)

    def set_option(self, key: str, value: object) -> None:
        """Set one term option, keeping the others for the next render."""
        self.set_options({**self.term_options, key: value})

    def set_options(self, options: dict) -> None:
        """Replace all term options for the next render."""
        self.term_options = options
        self._options_version += 1

    def configured_terms(self) -> list[ScoreTerm]:
        """Apply the current options before a frontend prepares topology."""
        terms = self.all_terms()
        for term in terms:
            term.set_options(self.term_options)
        return terms

    def _fused_nonbonded_terms(self):
        """Return the active LJ/LK and electrostatic terms in native pair order."""
        ljlk, elec = (
            self._term_for_channel(self._score_type[TERM_CHANNELS[key][0]])
            for key in FUSED_PAIR_TERMS
        )
        return (ljlk, elec) if ljlk is not None and elec is not None else ()

    def _weight_channel(self, score_type):
        channel = coerce_score_type(score_type, self._score_type)
        if channel is self._score_type.n_score_types:
            raise NotImplementedError(
                "n_score_types is a sentinel, not a score channel"
            )
        return channel

    def set_weight(self, score_type: Enum, weight: float) -> None:
        """Set a finite weight for one score channel.

        The first nonzero weight activates its term. Setting the last active
        channel of a term to zero removes it. Render again to use the new weights.
        """
        channel = self._weight_channel(score_type)
        weight, value = self._prepare_weight(weight)
        if not math.isfinite(value):
            raise ValueError("score weights must be finite")
        self.update_term_membership(channel, value)
        self._store_weight(channel, weight)

    def _prepare_weight(self, weight):
        """Return the weight to store and its scalar value for membership checks."""
        raise NotImplementedError

    def _store_weight(self, channel, weight):
        raise NotImplementedError

    def get_weight(self, score_type: Enum) -> SupportsFloat:
        """Return the current weight for one score channel."""
        return self._read_weight(self._weight_channel(score_type))

    def _read_weight(self, channel):
        raise NotImplementedError

    @staticmethod
    def _term_score_types(term):
        return term.score_types()

    @classmethod
    def get_sorted_terms(
        cls, term_list: Sequence[ScoreTerm]
    ) -> tuple[list[ScoreTerm], list[Enum]]:
        return sorted_score_terms(
            term_list, cls._score_type.n_score_types.value, cls._term_score_types
        )

    def _create_term_for_score_type(self, score_type):
        raise NotImplementedError

    def _term_membership_changed(self):
        """Frontend hook for invalidating device weight layouts or executors."""

    def update_term_membership(self, score_type: Any, weight: float) -> None:
        """Create a term on its first nonzero weight and drop it on its last zero."""
        if not self.score_type_covered_by_contained_term(score_type):
            if weight != 0:
                self.retrieve_term_for_score_type(score_type)
        elif (
            not self._retain_zero_weight_terms
            and weight == 0
            and self.term_for_score_type_has_no_other_non_zero_weights(score_type)
        ):
            self.remove_term_for_score_type(score_type)

    def score_type_covered_by_contained_term(self, score_type: Any) -> bool:
        """Return whether an active term provides this channel, even at zero weight."""
        return self._by_channel[score_type.value] is not None

    def _term_for_channel(self, score_type):
        entry = self._by_channel[score_type.value]
        return None if entry is None else entry[0]

    def _invalidate_terms(self):
        self._ordered = self._by_body = None
        self._terms_version += 1
        self._term_membership_changed()

    def retrieve_term_for_score_type(self, score_type: Any) -> None:
        self._add_term(score_type, self._create_term_for_score_type(score_type))

    def _add_term(self, score_type, term):
        channels = self._term_score_types(term)
        assert score_type in channels
        _index_term(self._by_channel, term, channels)
        self._invalidate_terms()

    def term_for_score_type_has_no_other_non_zero_weights(
        self, score_type: Any
    ) -> bool:
        _, channels = self._by_channel[score_type.value]
        return not any(
            self.get_weight(other) != 0 for other in channels if other != score_type
        )

    def remove_term_for_score_type(self, score_type: Any) -> None:
        """Release the term and all of its sibling channels together."""
        entry = self._by_channel[score_type.value]
        if entry is None:
            return
        _, channels = entry
        for covered in channels:
            self._by_channel[covered.value] = None
        self._invalidate_terms()

    def _ordered_terms(self):
        if self._ordered is None:
            self._ordered = _terms_in_channel_order(self._by_channel)
        return self._ordered

    def all_terms(self) -> list[Any]:
        """Return the active terms in score-type order. Do not mutate the list."""
        return self._ordered_terms()[0]

    def all_score_types(self) -> list[Any]:
        """Channels in term order, preserving each term's native subterm order."""
        return self._ordered_terms()[1]

    def _body_terms(self, count):
        if self._by_body is None:
            groups = {1: [], 2: [], None: []}
            for term in self.all_terms():
                groups.get(term.n_bodies(), groups[None]).append(term)
            self._by_body = groups
        return self._by_body[count]

    def one_body_terms(self) -> list[Any]:
        """Return active terms that score individual blocks."""
        return self._body_terms(1)

    def two_body_terms(self) -> list[Any]:
        """Return active terms that score pairs of blocks."""
        return self._body_terms(2)

    def multi_body_terms(self) -> list[Any]:
        """Return active terms outside the one-body and two-body groups."""
        return self._body_terms(None)


def _normalized_movable_blocks_np(
    pose_stack: Any, movable_blocks: Any, *, collapse_all_movable: bool = False
) -> Any:
    """Return int32 NumPy ``[n_poses, max_n_blocks]`` movable mask, or ``None``."""
    import numpy as np
    from tmol_core.runtime import backend_for_array

    if movable_blocks is None:
        return None
    b = backend_for_array(pose_stack.coords)
    raw = b.to_numpy(movable_blocks)
    types = b.to_numpy(pose_stack.block_type_ind)
    block_shape = tuple(types.shape)
    real = types >= 0
    if raw.shape == block_shape:
        mask = (raw != 0).astype(np.int32)
    elif raw.shape == tuple(pose_stack.coords.shape[:2]):
        offsets = b.to_numpy(pose_stack.block_coord_offset)
        pbt = pose_stack.packed_block_types
        n_atoms = (
            pbt._host_data.n_atoms
            if getattr(pbt, "_host_data", None) is not None
            else b.to_numpy(pbt.n_atoms)
        )
        prefix = np.zeros((raw.shape[0], raw.shape[1] + 1), dtype=np.int32)
        np.cumsum(raw != 0, axis=1, out=prefix[:, 1:])
        starts = np.where(real, offsets, 0)
        ends = starts + np.where(real, n_atoms[np.maximum(types, 0)], 0)
        rows = np.arange(block_shape[0])[:, None]
        mask = (real & ((prefix[rows, ends] - prefix[rows, starts]) > 0)).astype(
            np.int32
        )
    else:
        raise ValueError(
            f"movable_blocks must be shaped [n_poses, max_n_blocks] or like the pose's atoms; got {raw.shape}"
        )
    if collapse_all_movable and bool(np.all(mask[real] != 0)):
        return None
    return mask


def normalized_movable_blocks(
    pose_stack: Any, movable_blocks: Any, *, collapse_all_movable: bool = False
) -> Any:
    """Return int32 ``[n_poses, max_n_blocks]`` movable mask, or ``None`` if collapsed."""
    from tmol_core.runtime import backend_for_array

    mask = _normalized_movable_blocks_np(
        pose_stack, movable_blocks, collapse_all_movable=collapse_all_movable
    )
    if mask is None:
        return None
    b = backend_for_array(pose_stack.coords)
    return b.from_numpy(mask, device=pose_stack.device, dtype=b.dtype("int32"))
