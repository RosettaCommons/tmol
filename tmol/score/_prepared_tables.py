"""Version-bound, topology-only score setup for trusted application archives."""

import copy

import attr
import torch

from tmol.utility.weak_identity_cache import (
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)


def snapshot_scoring_tables(score, pose):
    """Capture packed setup after restoring this score function's annotations.

    Serialize together with the pose and parameter database to retain shared
    identities. This is not a standalone or cross-version file format. The
    application must bind the archive to its exact runtime and move packed
    tensors/device cache keys consistently. Coordinates and native scorers are
    not captured. Pose-specific setup still runs when a scorer is rendered.
    """
    score.pre_work_initialization(pose)
    pbt = pose.packed_block_types
    names = score._prepared_packed_annotation_names
    weights = score._weights.detach().clone()
    annotations = tuple((name, getattr(pbt, name)) for name in names)
    return {
        "protocol": "tmol_packed_score_tables_v1",
        "parameter_database": score._param_db,
        "packed_block_types": pbt,
        "block_types": tuple(pbt.active_block_types),
        "terms": tuple(
            (type(term).__module__, type(term).__qualname__)
            for term in score.all_terms()
        ),
        "options": copy.deepcopy(score.term_options),
        "weights": weights,
        "annotations": annotations,
        # CPU archives have no process-local events. In-memory CUDA snapshots
        # must wait for the stream that produced their tensors, not a newly
        # recorded event on the consumer stream.
        "readiness": _record_cuda_readiness((weights, annotations)),
    }


def restore_scoring_tables(score, pose, snapshot):
    """Bind qualified static tables to a fresh scorer without residue loops.

    Requires the exact deserialized topology/parameter owners and score
    settings. Another score function or packing task can overwrite the setup
    token normally; the ordinary initialization then restores its own tables.
    Existing rendered modules retain their independent coordinate graphs.
    """
    pbt = pose.packed_block_types
    terms = score.all_terms()
    _wait_for_cuda_readiness(snapshot["readiness"])
    if (
        snapshot.get("protocol") != "tmol_packed_score_tables_v1"
        or snapshot["parameter_database"] is not score._param_db
        or snapshot["packed_block_types"] is not pbt
        or len(snapshot["block_types"]) != len(pbt.active_block_types)
        or any(
            a is not b for a, b in zip(snapshot["block_types"], pbt.active_block_types)
        )
        or snapshot["terms"]
        != tuple((type(term).__module__, type(term).__qualname__) for term in terms)
        or snapshot["options"] != score.term_options
        or score._device != pose.device
        or snapshot["weights"].shape != score._weights.shape
        or snapshot["weights"].dtype != score._weights.dtype
        or not torch.equal(snapshot["weights"].to(score._device), score._weights)
    ):
        raise ValueError(
            "Packed scoring tables differ in topology, parameters or score settings"
        )
    for term in terms:
        term.set_options(score.term_options)
    annotations = snapshot["annotations"]
    names = tuple(name for name, _ in annotations)
    reserved = {field.name for field in attr.fields(type(pbt))} | set(vars(type(pbt)))
    if len(names) != len(set(names)) or any(
        not isinstance(name, str) or name in reserved for name in names
    ):
        raise ValueError("Invalid packed scoring annotation names")
    for name, value in annotations:
        setattr(pbt, name, value)
    score._prepared_packed_block_types = pbt
    score._prepared_block_type_ids = tuple(id(bt) for bt in pbt.active_block_types)
    score._prepared_packed_annotation_names = names
    score._prepared_versions = (score._terms_version, score._options_version)
    pbt._score_setup_token = score._setup_token
