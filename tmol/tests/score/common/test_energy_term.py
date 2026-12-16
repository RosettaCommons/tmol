import functools
import importlib

import numpy
import pandas
import pytest
import torch

from tests.data import term_baseline
from tmol import pose_stack_from_file, PoseStackBuilder
from tmol.io._canonical_ordering import (
    _default_canonical_ordering,
    _default_packed_block_types,
    _canonical_form_from_atom_records,
    _select_atom_records_res_subset,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.io._pdb_parsing import _parse_pdb
from tmol.score import RefEnergyTerm


# monkeypatch function to give more sane output from torch gradcheck
def _get_notallclose_msg(
    analytical,
    numerical,
    output_idx,
    input_idx,
    complex_indices,
    test_imag=False,
    is_forward_ad=False,
    atol=None,
    rtol=None,
) -> str:
    # original code from torch:
    """
    out_is_complex = (not is_forward_ad) and complex_indices and output_idx in complex_indices
    inp_is_complex = is_forward_ad and complex_indices and input_idx in complex_indices
    part = "imaginary" if test_imag else "real"
    element = "inputs" if is_forward_ad else "outputs"
    prefix = "" if not (out_is_complex or inp_is_complex) else \
        f"While considering the {part} part of complex {element} only, "
    mode = "computed with forward mode " if is_forward_ad else ""
    results['numerical'] = numerical.cpu()
    results['analytical'] = analytical.cpu()
    return prefix + 'Jacobian %smismatch for output %d with respect to input %d,\n' \
        'numerical:%s\nanalytical:%s\n' % (mode, output_idx, input_idx, numerical, analytical)
    """

    # custom code:
    analytical = analytical.cpu().numpy()
    numerical = numerical.cpu().numpy()

    return get_notallclose_msg(analytical, numerical, atol, rtol)


def get_notallclose_msg(analytical, numerical, atol, rtol):
    resstr = "Difference between analytical and numerical tensors exceeds tolerances:\n"
    close = numpy.isclose(analytical, numerical, atol=atol, rtol=rtol)
    badvals = numpy.argwhere(close == False)  # noqa: E712
    maxval = 0.0
    table = [("index", "analytical", "numerical", "difference")]
    table += [
        (
            bv,
            analytical[tuple(bv)],
            numerical[tuple(bv)],
            abs(analytical[tuple(bv)] - numerical[tuple(bv)]),
        )
        for bv in badvals
    ]
    for bv in badvals:
        ind = tuple(bv)
        diff = abs(analytical[ind] - numerical[ind])
        maxval = max(diff, maxval)
    resstr += print_table(table)

    resstr += "Tolerances: atol=%f, rtol=%f\n" % (atol, rtol)
    resstr += "Measured: atol=%f" % (maxval)

    return resstr


def assert_allclose(baseline, measured, atol, rtol):
    try:
        numpy.testing.assert_allclose(baseline, measured, atol=atol, rtol=rtol)
    except AssertionError as err:
        raise AssertionError(
            get_notallclose_msg(measured, baseline, atol, rtol)
        ) from err


def print_table(table):
    col_width = [max(len(str(x)) for x in col) for col in zip(*table, strict=False)]
    retstr = ""
    for line in table:
        retstr += (
            " | ".join("{:{}}".format(str(x), col_width[i]) for i, x in enumerate(line))
            + "\n"
        )
    return retstr


def pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums=None):
    if resnums is None:
        return pose_stack_from_file(
            pdb,
            device=torch_device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )

    atom_records = _parse_pdb(pdb)
    atom_subsets = pandas.concat(
        [_select_atom_records_res_subset(atom_records, i, j) for i, j in resnums]
    )
    canonical_ordering = _default_canonical_ordering()
    packed_block_types = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_atom_records(
        canonical_ordering, atom_subsets, torch_device
    )

    res_not_connected = []
    for i, j in resnums:
        for k in range(i, j):
            if k == i:
                if k == 0:
                    res_not_connected.append((False, False))
                else:
                    res_not_connected.append((True, False))
            elif k == j - 1:
                res_not_connected.append((False, True))
            else:
                res_not_connected.append((False, False))
    canonical_form.res_not_connected = torch.tensor(
        [res_not_connected], dtype=torch.bool, device=torch_device
    )

    pose_stack = _pose_stack_from_canonical_form(
        canonical_ordering, packed_block_types, *canonical_form
    )
    return pose_stack


class EnergyTermTestBase:
    energy_term_class = None

    @classmethod
    def _setup_term(cls, pose_stack, param_db, device):
        term = cls.energy_term_class(param_db=param_db, device=device)
        for bt in pose_stack.packed_block_types.active_block_types:
            term.setup_block_type(bt)
        term.setup_packed_block_types(pose_stack.packed_block_types)
        term.setup_poses(pose_stack)
        return term

    @classmethod
    def get_whole_pose_scorer(cls, pose_stack, param_db, device):
        term = cls._setup_term(pose_stack, param_db, device)
        return term.render_whole_pose_scoring_module(pose_stack)

    @classmethod
    def get_block_pair_scorer(cls, pose_stack, param_db, device):
        term = cls._setup_term(pose_stack, param_db, device)
        return term.render_block_pair_scoring_module(pose_stack)

    @classmethod
    def check_whole_pose_scoring_10(
        cls,
        pdb,
        default_database,
        torch_device,
        resnums=None,
        edit_pose_stack_fn=None,
        update_baseline=False,
        atol=1e-5,
        rtol=1e-3,
    ):
        n_poses = 10

        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums)
        pn = PoseStackBuilder.from_poses([p1] * n_poses, device=torch_device)

        if edit_pose_stack_fn is not None:
            pn = edit_pose_stack_fn(pn)

        pose_scorer = cls.get_whole_pose_scorer(pn, default_database, torch_device)

        coords = torch.nn.Parameter(pn.coords.clone())
        scores = pose_scorer(coords).cpu().detach().numpy()

        gold_vals = term_baseline(
            cls.energy_term_class.__name__,
            "test_whole_pose_scoring_10",
            update=scores if update_baseline else None,
        )
        assert_allclose(gold_vals, scores, atol, rtol)

    @classmethod
    def test_whole_pose_scoring_gradcheck(
        cls,
        pdb,
        default_database,
        torch_device,
        resnums=None,
        edit_pose_stack_fn=None,
        eps=1e-6,  # torch default
        atol=1e-5,  # torch default
        rtol=1e-3,  # torch default
        nondet_tol=0.0,  # torch default
    ):
        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums)

        if edit_pose_stack_fn is not None:
            p1 = edit_pose_stack_fn(p1)

        n_score_types = len(cls.energy_term_class.score_types())
        pose_scorer = cls.get_whole_pose_scorer(p1, default_database, torch_device)

        wt = torch.rand((n_score_types,), device=torch_device)

        def score(coords):
            scores = pose_scorer(coords)
            wtd_score = (wt * scores).sum()
            return wtd_score.sum()

        # monkeypatch more sane error reporting
        torchgrad = importlib.import_module("torch.autograd.gradcheck")
        torchgrad._get_notallclose_msg = functools.partial(
            _get_notallclose_msg, atol=atol, rtol=rtol
        )

        torchgrad.gradcheck(
            score,
            (p1.coords.double().requires_grad_(True),),
            eps=eps,
            atol=atol,
            rtol=rtol,
            nondet_tol=nondet_tol,
        )

    @classmethod
    def check_whole_pose_scoring_jagged(
        cls,
        pdb,
        default_database,
        torch_device: torch.device,
        edit_pose_stack_fn=None,
        update_baseline=False,
        atol=1e-5,
        rtol=1e-3,
    ):
        res_50 = [(0, 50)]
        res_30 = [(20, 50)]
        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device)
        p2 = pose_stack_from_pdb_and_resnums(pdb, torch_device, res_50)
        p3 = pose_stack_from_pdb_and_resnums(pdb, torch_device, res_30)
        pn = PoseStackBuilder.from_poses([p1, p2, p3], device=torch_device)

        if edit_pose_stack_fn is not None:
            pn = edit_pose_stack_fn(pn)

        pose_scorer = cls.get_whole_pose_scorer(pn, default_database, torch_device)
        scores = pose_scorer(pn.coords).cpu().detach().numpy()

        gold_vals = term_baseline(
            cls.energy_term_class.__name__,
            "test_whole_pose_scoring_jagged",
            update=scores if update_baseline else None,
        )
        assert_allclose(gold_vals, scores, atol, rtol)

    @classmethod
    def check_block_scoring_matches_whole_pose_scoring(
        cls,
        pdb,
        default_database,
        torch_device,
        resnums=None,
        edit_pose_stack_fn=None,
        atol=1e-5,
        rtol=1e-3,
    ):
        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums)

        if edit_pose_stack_fn is not None:
            p1 = edit_pose_stack_fn(p1)

        pose_scorer = cls.get_whole_pose_scorer(p1, default_database, torch_device)
        block_pair_scorer = cls.get_block_pair_scorer(
            p1, default_database, torch_device
        )

        coords = torch.nn.Parameter(p1.coords.clone())
        block_pair_scores = block_pair_scorer(coords).to_dense().cpu().detach().numpy()
        full_pose_scores = pose_scorer(coords).cpu().detach().numpy()

        assert_allclose(full_pose_scores, block_pair_scores.sum((2, 3)), atol, rtol)

    @classmethod
    def check_block_scoring(
        cls,
        pdb,
        default_database,
        torch_device,
        resnums=None,
        edit_pose_stack_fn=None,
        update_baseline=False,
        override_baseline_name=None,
        atol=1e-5,
        rtol=1e-3,
    ):
        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums)

        if edit_pose_stack_fn is not None:
            p1 = edit_pose_stack_fn(p1)

        block_pair_scorer = cls.get_block_pair_scorer(
            p1, default_database, torch_device
        )

        coords = torch.nn.Parameter(p1.coords.clone())
        scores = block_pair_scorer(coords).to_dense().cpu().detach().numpy()

        gold_vals = term_baseline(
            cls.energy_term_class.__name__,
            override_baseline_name or "test_block_scoring",
            update=scores if update_baseline else None,
        )
        assert_allclose(gold_vals, scores, atol, rtol)

    @classmethod
    def test_block_scoring_reweighted_gradcheck(
        cls,
        pdb,
        default_database,
        torch_device,
        resnums=None,
        edit_pose_stack_fn=None,
        eps=1e-6,  # torch default
        atol=1e-5,  # torch default
        rtol=1e-3,  # torch default
        nondet_tol=0.0,  # torch default
    ):
        p1 = pose_stack_from_pdb_and_resnums(pdb, torch_device, resnums)

        if edit_pose_stack_fn is not None:
            p1 = edit_pose_stack_fn(p1)

        block_pair_scorer = cls.get_block_pair_scorer(
            p1, default_database, torch_device
        )

        def score(coords):
            scores = block_pair_scorer(coords)
            scale = 0.01 * torch.arange(
                torch.numel(scores), device=scores.device
            ).reshape(scores.shape)
            return torch.sum(scale * scores)

        # monkeypatch more sane error reporting
        torchgrad = importlib.import_module("torch.autograd.gradcheck")
        torchgrad._get_notallclose_msg = functools.partial(
            _get_notallclose_msg, atol=atol, rtol=rtol
        )

        torchgrad.gradcheck(
            score,
            (p1.coords.double().requires_grad_(True),),
            eps=eps,
            atol=atol,
            rtol=rtol,
            nondet_tol=nondet_tol,
        )


class EnergyTermGradChecks(EnergyTermTestBase):
    """Torch autograd checks with term-specific residue ranges and tolerances."""

    grad_resnums = ((0, 4),)
    block_resnums = ((0, 4),)
    grad_nondet_tol = 0.0
    block_nondet_tol = 0.0

    @pytest.fixture
    def term_pdb(self, ubq_pdb):
        return ubq_pdb

    def test_whole_pose_scoring_gradcheck(
        self, term_pdb, default_database, torch_device
    ):
        super().test_whole_pose_scoring_gradcheck(
            term_pdb,
            default_database,
            torch_device,
            resnums=self.grad_resnums,
            nondet_tol=self.grad_nondet_tol,
        )

    def test_block_scoring_reweighted_gradcheck(
        self, term_pdb, default_database, torch_device
    ):
        super().test_block_scoring_reweighted_gradcheck(
            term_pdb,
            default_database,
            torch_device,
            resnums=self.block_resnums,
            nondet_tol=self.block_nondet_tol,
        )


# We use Ref as dummy for generic energy term tests. This new class ensures it gets its own test data directory
class DummyEnergyTerm(RefEnergyTerm):
    pass


class EnergyTermBaseTester(EnergyTermTestBase):
    energy_term_class = DummyEnergyTerm


def test_energy_term_base_write_baseline_smoke(
    ubq_pdb, default_database, torch_device, tmp_path, monkeypatch
):
    monkeypatch.setattr("tests.data.DATA", tmp_path)
    EnergyTermBaseTester.check_whole_pose_scoring_10(
        ubq_pdb, default_database, torch_device, update_baseline=True
    )


def test_energy_term_fail(ubq_pdb, default_database, torch_device):
    """The dummy term's jagged baseline is deliberately incorrect."""
    with pytest.raises(AssertionError):
        EnergyTermBaseTester.check_whole_pose_scoring_jagged(
            ubq_pdb, default_database, torch_device
        )
