"""Shared versioned score-function weights and options file contract."""

import logging
from typing import Any
from tmol_core._yaml import _safe_load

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


def apply_score_function_record(score_fn, data, score_type_enum):
    """Apply loaded ``weights`` and optional ``options`` onto a ScoreFunction."""
    for name, weight in data["weights"].items():
        score_fn.set_weight(getattr(score_type_enum, name), weight)
    if "options" in data:
        score_fn.set_options(data["options"])
    return score_fn


def sorted_score_terms(term_list, n_score_types, score_types):
    """Order terms by their earliest global channel, retaining native lane order."""
    result, channels = [], []
    covered = [False] * n_score_types
    by_channel = [None] * n_score_types
    for term in term_list:
        for channel in score_types(term):
            by_channel[channel.value] = term
    for term in by_channel:
        if term is not None and not any(covered[st.value] for st in score_types(term)):
            result.append(term)
            for st in score_types(term):
                covered[st.value] = True
                channels.append(st)
    return result, channels


def _term_score_types(term):
    return term.score_types()


def _term_n_bodies(term):
    return term.n_bodies()


class ScoreTermLifecycle:
    """Shared lazy term ownership and channel ordering, without weight storage.

    Adapters supply term construction, scalar weight lookup and cache invalidation.
    Removing a term releases this registry's reference; existing rendered scorers
    keep their term objects and immutable weight snapshots.
    """

    def __init__(
        self, n_score_types, *, score_types=_term_score_types, n_bodies=_term_n_bodies
    ):
        self._n_score_types = n_score_types
        self._term_score_types = score_types
        self._term_n_bodies = n_bodies
        self._term_for_st = [None] * n_score_types
        self._terms_version = 0
        self._all_score_types = []
        for group in ("all", "one_body", "two_body", "multi_body"):
            setattr(self, f"_{group}_terms", [])
            setattr(self, f"_{group}_terms_unordered", [])
            setattr(self, f"_{group}_terms_out_of_date", False)

    def _create_term_for_score_type(self, score_type):
        raise NotImplementedError

    def _term_membership_changed(self):
        """Frontend hook for invalidating device weight layouts or executors."""

    def get_weight(self, score_type):
        raise NotImplementedError

    def update_term_membership(self, score_type: Any, weight: float) -> None:
        """Apply the mature lazy-create/final-zero-remove policy before storing weight."""
        present = self.score_type_covered_by_contained_term(score_type)
        if weight == 0 and not present:
            return
        if not present:
            self.retrieve_term_for_score_type(score_type)
        if weight == 0 and self.term_for_score_type_has_no_other_non_zero_weights(
            score_type
        ):
            self.remove_term_for_score_type(score_type)

    def score_type_covered_by_contained_term(self, score_type: Any) -> bool:
        return self._term_for_st[score_type.value] is not None

    def _body_group(self, term):
        n = self._term_n_bodies(term)
        return "one_body" if n == 1 else "two_body" if n == 2 else "multi_body"

    def _change_membership(self, term, operation):
        for group in ("all", self._body_group(term)):
            getattr(getattr(self, f"_{group}_terms_unordered"), operation)(term)
            setattr(self, f"_{group}_terms_out_of_date", True)
        self._terms_version += 1
        self._term_membership_changed()

    def retrieve_term_for_score_type(self, score_type: Any) -> None:
        term = self._create_term_for_score_type(score_type)
        assert score_type in self._term_score_types(term)
        for provided in self._term_score_types(term):
            self._term_for_st[provided.value] = term
        self._change_membership(term, "append")

    def term_for_score_type_has_no_other_non_zero_weights(
        self, score_type: Any
    ) -> bool:
        term = self._term_for_st[score_type.value]
        return not any(
            self.get_weight(other) != 0
            for other in self._term_score_types(term)
            if other != score_type
        )

    def remove_term_for_score_type(self, score_type: Any) -> None:
        """Release the term covering score_type; shared channels lose coverage together."""
        term = self._term_for_st[score_type.value]
        if term is None:
            return
        for covered in self._term_score_types(term):
            self._term_for_st[covered.value] = None
        self._change_membership(term, "remove")

    def _ordered_terms(self, group):
        if getattr(self, f"_{group}_terms_out_of_date"):
            terms, channels = sorted_score_terms(
                getattr(self, f"_{group}_terms_unordered"),
                self._n_score_types,
                self._term_score_types,
            )
            setattr(self, f"_{group}_terms", terms)
            setattr(self, f"_{group}_terms_out_of_date", False)
            if group == "all":
                self._all_score_types = channels
        return getattr(self, f"_{group}_terms")

    def all_terms(self) -> list[Any]:
        """Return the active terms in score-type order; do not mutate the list."""
        return self._ordered_terms("all")

    def all_score_types(self) -> list[Any]:
        """Channels in term order, preserving each term's native subterm order."""
        self.all_terms()
        return self._all_score_types

    def one_body_terms(self) -> list[Any]:
        return self._ordered_terms("one_body")

    def two_body_terms(self) -> list[Any]:
        return self._ordered_terms("two_body")

    def multi_body_terms(self) -> list[Any]:
        return self._ordered_terms("multi_body")


def normalized_movable_blocks(
    pose_stack: Any, movable_blocks: Any, *, collapse_all_movable: bool = False
) -> Any:
    """Return int32 ``[n_poses, max_n_blocks]`` movable mask, or ``None`` if collapsed."""
    import numpy as np
    from tmol_core.runtime import backend_for_array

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
    return b.from_numpy(mask, device=pose_stack.device, dtype=b.dtype("int32"))
