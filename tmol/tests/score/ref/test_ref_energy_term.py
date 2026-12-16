import torch

from tmol.score import RefEnergyTerm

from tmol.tests.score.common import EnergyTermGradChecks


def test_smoke(default_database, torch_device: torch.device):
    ref_energy = RefEnergyTerm(param_db=default_database, device=torch_device)

    assert ref_energy.device == torch_device


def test_reused_key_observes_override_edits_and_resets(
    fresh_default_packed_block_types, default_database, torch_device
):
    term = RefEnergyTerm(default_database, device=torch_device)
    block = fresh_default_packed_block_types.active_block_types[0]
    original = term.setup_block_type(block)
    original_key = term._annotation_key()
    assert term._annotation_key() is original_key

    override = {block.base_name: 123.0}
    term.set_options({"ref_weights": override})
    assert term.setup_block_type(block) == 123.0
    first_key = term._annotation_key()
    assert first_key is term._annotation_key()
    assert first_key is not original_key

    # Callers can mutate the same mapping without calling set_options again.
    override[block.base_name] = -456.0
    assert term.setup_block_type(block) == -456.0
    changed_key = term._annotation_key()
    assert changed_key is not first_key
    assert not changed_key.matches(first_key)

    # Equal settings on a different override still have distinct ownership.
    term.set_options({"ref_weights": dict(override)})
    replacement_key = term._annotation_key()
    assert not replacement_key.matches(changed_key)
    assert changed_key.sources[0]() is None
    assert term.setup_block_type(block) == -456.0

    term.set_options({})
    assert term.setup_block_type(block) == original
    assert term._annotation_key().matches(original_key)


def test_annotate_block_types(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    ref_energy = RefEnergyTerm(param_db=default_database, device=torch_device)

    pbt = fresh_default_packed_block_types
    bt_list = pbt.active_block_types

    for bt in bt_list:
        ref_energy.setup_block_type(bt)
        assert hasattr(bt, "ref_weight")
    ref_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "ref_weights")
    ref_weights = pbt.ref_weights
    ref_energy.setup_packed_block_types(pbt)

    assert pbt.ref_weights.device == torch_device
    assert (
        pbt.ref_weights is ref_weights
    )  # Test to make sure the parameters remain the same instance


class TestRefEnergyTerm(EnergyTermGradChecks):
    energy_term_class = RefEnergyTerm
    grad_resnums = None
