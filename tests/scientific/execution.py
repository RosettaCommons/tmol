"""Minimal execution adapters for the common Torch/JAX scientific test contract."""

import os
from contextlib import nullcontext
from functools import cache, partial
from io import StringIO as _StringIO
from pathlib import Path as _Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import tmol_core.backend as _tmol_backend
import tmol_core.runtime as _tmol_runtime
import tmol_core.scoring.channels as _tmol_channels
from tmol_core.runtime import backend_for_array, to_numpy
from tmol_core.scoring import elec as _elec_params

_RESTYPE_SET_CACHE = {}


def unit_direction(shape, seed, *, dtype=None, mask=None):
    """Deterministic unit-norm Gaussian perturbation direction."""
    direction = np.random.default_rng(seed).normal(size=shape)
    if mask is not None:
        direction = np.where(mask, direction, 0.0)
    if dtype is not None:
        direction = direction.astype(dtype)
    return direction / max(float(np.linalg.norm(direction)), 1e-12)


def assert_fd(fn, x, grad, *, seed, step, device, mask=None, rtol=3e-2, atol=5e-2):
    """Compare analytic gradient projection against central finite differences."""
    g_np = to_numpy(grad)
    d = unit_direction(g_np.shape, seed, dtype=g_np.dtype, mask=mask)
    d_dev = backend_for_array(x).from_numpy(d, device=device)
    fd = (float(fn(x + step * d_dev)) - float(fn(x - step * d_dev))) / (2.0 * step)
    prod = g_np * d
    analytic = float(np.sum(np.where(mask, prod, 0.0) if mask is not None else prod))
    np.testing.assert_allclose(analytic, fd, rtol=rtol, atol=atol)


def both_backends(lanes):
    """Return (torch, t_mod, t_dev, jax, tj, j_dev) when both frontends are installed."""
    torch, tmol, jax = (pytest.importorskip(m) for m in ("torch", "tmol", "jax"))
    import tmol_jax as tj

    if not hasattr(tmol, "get_backend"):
        pytest.skip("tmol Torch frontend unavailable")
    t_dev = torch.device(
        "cuda" if "torch-cuda" in lanes and torch.cuda.is_available() else "cpu"
    )
    j_dev = jax.devices()[0] if "jax-cuda" in lanes else jax.devices("cpu")[0]
    return torch, tmol.get_backend("torch"), t_dev, jax, tj, j_dev


def score_and_minimize(pose, context, max_iter=10, fixed_iterations=False):
    """Check finite gradients and strict per-pose energy descent with Armijo."""
    framework = _tmol_runtime.backend_name_for_object(pose)
    api = _tmol_backend.get_backend(framework)
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    score = api.beta2016_score_function(
        device=pose.device, param_db=context.parameter_database
    )
    options = dict(max_iter=max_iter, fixed_iterations=fixed_iterations)
    if framework == "jax":
        evaluate = score.render_whole_pose_scoring_module(pose).value_and_grad()
        initial, grad = evaluate(pose.coords)
        assert np.isfinite(to_numpy(grad)).all()
        relaxed = api.run_cart_min(pose, score, optimizer_kwargs=options)
        final, grad = evaluate(relaxed.coords)
        assert np.isfinite(to_numpy(grad)).all()
    else:
        initial, final, relaxed = _minimize_torch(pose, score, options)
    assert np.isfinite(to_numpy(initial)).all() and np.isfinite(to_numpy(final)).all()
    assert np.all(to_numpy(final) < to_numpy(initial))
    return initial, relaxed


def _minimize_torch(pose, score, options):
    """Check every Torch optimizer evaluation, including line search trials."""
    import torch
    from tmol.optimization._lbfgs_armijo import LBFGS_Armijo
    from tmol.optimization._minimizers import CartesianSfxnNetwork

    net = CartesianSfxnNetwork(score, pose)
    initial = net().detach()
    opt = LBFGS_Armijo(net.parameters(), segment_ids=net.segment_ids, **options)

    def closure():
        opt.zero_grad()
        energy = net()
        energy.sum().backward()
        assert torch.isfinite(energy).all()
        assert torch.isfinite(net.masked_coords.grad).all()
        return energy

    opt.step(closure)
    return initial, closure().detach(), net.pose_stack_from_dofs()


def _torch_pdb_input(pdb, device):
    from tmol.io import _canonical as canon

    co = canon._default_canonical_ordering()
    fields = canon._canonical_form_from_pdb(co, pdb, device).as_dict()
    pbt = canon._default_packed_block_types(device)
    return fields, SimpleNamespace(canonical_ordering=co, packed_block_types=pbt)


def torch_pdb_pose(pdb, device):
    from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

    fields, ctx = _torch_pdb_input(pdb, device)
    return _pose_stack_from_canonical_form(
        ctx.canonical_ordering, ctx.packed_block_types, **fields
    )


def setup_torch_term(name, database, pose):
    """Set up a raw Torch term, including all pose and palette annotations."""
    from tmol import score

    return prepare_torch_term(getattr(score, name)(database, device=pose.device), pose)


def prepare_torch_term(term, pose):
    for block in pose.packed_block_types.active_block_types:
        term.setup_block_type(block)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    return term


class Execution:
    def __init__(self, name):
        self.framework, device = name.split("-")
        self.name = name
        self.requested_device = device
        self._is_torch = self.framework == "torch"
        if self._is_torch:
            self.native_error = RuntimeError
            torch = self.module = pytest.importorskip("torch")
            if device == "cpu":
                pass
            elif device == "cuda":
                if not torch.cuda.is_available():
                    pytest.skip(f"{name} device unavailable")
            elif device == "mps":
                if not torch.backends.mps.is_available():
                    pytest.skip(f"{name} device unavailable")
            else:
                pytest.skip(f"{name} device unavailable")
            if device == "mps":
                from tmol._cpp_lib import has_mps

                if not has_mps():
                    raise RuntimeError(
                        "torch-mps lane requires a native TMol Metal build"
                    )
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if device == "cuda"
                else torch.device("cpu")
            )
        elif self.framework == "jax":
            self.native_error = ValueError
            self.module = pytest.importorskip("jax")
            try:
                self.device = self.module.devices(device)[0]
            except RuntimeError:
                pytest.skip(f"{name} device unavailable")
        else:
            raise ValueError(f"unknown scientific test backend: {name}")

    def _put(self, coords):
        if self._is_torch:
            return self.module.as_tensor(coords, device=self.device)
        return self.module.device_put(coords, self.device)

    def _torch_grad(
        self, val, x, weights=None, *, allow_constant=False, retain_graph=False
    ):
        if allow_constant and not val.requires_grad:
            return self.module.zeros_like(x)
        target = val.sum() if weights is None else val
        return self.module.autograd.grad(
            target,
            x,
            grad_outputs=weights,
            retain_graph=retain_graph,
            materialize_grads=allow_constant,
        )[0]

    def api(self):
        return _tmol_backend.get_backend(self.framework)

    def device_ctx(self, device=None):
        device = self.device if device is None else device
        return device if self._is_torch else self.module.default_device(device)

    def _render_torch(self):
        from tmol.score._mps_offload import WHOLE_POSE_SCORE_TYPES

        self.scorer = self.score_function.render_whole_pose_scoring_module(self.pose)
        if self.requested_device == "mps":
            plan = getattr(self.scorer, "plan", None)
            channels = self.score_function.all_score_types()
            gpu = {channels[i] for i in plan.gpu_lanes} if plan else set()
            expected = set(channels) & WHOLE_POSE_SCORE_TYPES
            if expected != gpu:
                raise AssertionError(
                    f"requested Metal terms were not offloaded: {expected - gpu}"
                )

    def coords(self):
        return self.numpy(self.pose.coords)

    @property
    def xp(self):
        return self.module if self._is_torch else self.module.numpy

    def erfc(self, x):
        return (
            self.module.erfc(x) if self._is_torch else self.module.scipy.special.erfc(x)
        )

    def dunbrack_tables(self, database):
        if self._is_torch:
            from tmol.score.dunbrack._params import DunbrackParamResolver

            return DunbrackParamResolver.from_database(
                database.scoring.dun, self.device
            )
        from tmol_jax.score.terms import prepare_dunbrack_parameters

        return prepare_dunbrack_parameters(database)

    def sample_dunbrack(self, resolver, coords, *request):
        """Run the same prepared chi request through the selected native sampler."""
        if self._is_torch:
            sampler = self.api().pack.DunbrackChiSampler(resolver)
            return sampler.launch_rotamer_building(coords, *request)
        from tmol_jax.pack._native import sample_chi

        return sample_chi(resolver, coords, *request)

    def double_precision(self):
        return nullcontext() if self._is_torch else self.module.enable_x64()

    def array(self, values, dtype=None):
        """Transfer fixture values without narrowing 64-bit inputs on JAX."""
        host = np.asarray(values, dtype=dtype)
        wide = not self._is_torch and host.dtype.itemsize == 8
        with self.module.enable_x64() if wide else nullcontext():
            return _tmol_runtime.get_runtime().from_numpy(host, device=self.device)

    numpy = staticmethod(to_numpy)

    def assert_close(self, actual, expected, *, atol=0, rtol=0):
        """Check device, dtype and shape as well as values. Exact by default."""
        if self._is_torch:
            self.module.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            return
        assert actual.device == expected.device
        np.testing.assert_allclose(
            actual, expected, atol=atol, rtol=rtol, strict=True, equal_nan=False
        )

    def charge_lookup(self, elec, chem_db=None):
        """Resolve host charges from a parameter database."""
        table = _elec_params.partial_charge_table(elec)
        return lambda block: _elec_params.partial_charges_for_block(
            block, table, chem_db=chem_db
        )

    def count_pair_reps(self, elec, block):
        return _elec_params.representative_mapping_for_block(
            block, _elec_params.count_pair_table(elec)
        )

    def prepare_term(self, name, database):
        """Reuse the term across repeated setups of a pose and its palette."""
        cls = getattr(self.term_classes(), _tmol_channels.TERM_CLASSES[name])
        if self._is_torch:
            term = cls(database, device=self.device)
            return lambda pose: term.setup_packed_block_types(pose.packed_block_types)
        return cls(database).setup_for_pose_stack

    def kinematics(self, pose, edges=None):
        """Plan the same directed fold forest in the selected frontend."""
        api = self.api()
        ff = api.FoldForest
        forest = (
            ff.reasonable_fold_forest(pose) if edges is None else ff.from_edges(edges)
        )
        kin = api.kinematics
        cls = (
            kin.PoseStackKinematicsModule if self._is_torch else kin.PoseStackKinematics
        )
        return cls(pose, forest)

    def forest_coordinates(self, pose, edges=None):
        """Return frame indices, coordinates in tree order and a native round trip."""
        kin = self.kinematics(pose, edges)
        if self._is_torch:
            forest, atom_ids = kin.kmd.forest, kin.kmd.forest.id

            def refold(x):
                dofs = forest.inverse(x)
                assert dofs is not None
                return kin(dofs)

        else:
            forest, atom_ids = kin.forest._indices, kin.atom_ids

            def refold(x):
                bound = kin.forest.bind(kin.forest.inverse(x))
                return bound(bound.initial_dofs)

        xyz = np.zeros((len(atom_ids), 3), dtype=np.float32)
        xyz[1:] = to_numpy(pose.coords).reshape(-1, 3)[to_numpy(atom_ids)[1:]]
        return forest, xyz, refold

    def bind_kinematics(self, pose, moves):
        """Return the movable DOFs, their mask and the transform back to pose order."""
        kin = self.kinematics(pose)
        if not self._is_torch:
            bound = kin.bind()
            return bound.initial_dofs, kin.resolve_move_map(moves), bound

        from tmol.kinematics._kinematics import MinimizerMap
        from tmol_core.kinematics import n_movable_jump_dof_types as width

        forest = kin.kmd.forest
        ids = forest.id[1:].long()
        coords = pose.coords.reshape(-1, 3)
        initial = forest.inverse(
            self.module.cat((coords.new_zeros((1, 3)), coords[ids]))
        )
        mask = MinimizerMap(pose, kin.kmd, moves).dof_mask

        def bound(dofs):
            xyz = kin(self.module.cat((dofs, initial[:, width:]), dim=1))
            return coords.index_copy(0, ids, xyz[1:]).reshape_as(pose.coords)

        return initial[:, :width], mask[:, :width], bound

    def scalar_value_and_grad(self, fn, x):
        """Evaluate a scalar objective through PyTorch autograd or compiled JAX AD."""
        if self._is_torch:
            return self.scorer_value_and_grad(fn, x)
        return tuple(map(to_numpy, self.module.jit(self.module.value_and_grad(fn))(x)))

    def minimizer_map(self, pose, edges, moves):
        """Return the resolved mask and its atom, jump and root indices."""
        if self._is_torch:
            from tmol.kinematics._kinematics import (
                MinimizerMap,
                _construct_kin_module_data_for_pose,
            )

            data = _construct_kin_module_data_for_pose(
                pose, self.module.from_numpy(edges)
            )
            items = (
                MinimizerMap(pose, data, moves).dof_mask,
                data.forest.id,
                data.pose_stack_atom_for_jump,
                data.pose_stack_atom_for_root_jump,
            )
        else:
            kin = self.kinematics(pose, edges)
            items = (
                kin.resolve_move_map(moves),
                kin.atom_ids,
                kin.atom_for_jump,
                kin.atom_for_root_jump,
            )
        return tuple(map(to_numpy, items))

    def atomworks_metadata(self):
        if self._is_torch:
            from tmol.io import _pose_stack_from_biotite as io

            return (
                io._paramdb_for_atomworks(),
                io._canonical_ordering_for_atomworks(),
                io._packed_block_types_for_atomworks(self.device),
            )
        from tmol_jax.io.atom37 import _protein_context

        ctx = _protein_context(self.device)
        return ctx.parameter_database, ctx.canonical_ordering, ctx.packed_block_types

    def atomworks_canonical(self, coords, types, chains):
        if self._is_torch:
            from tmol.io._pose_stack_from_biotite import _canonical_form_from_atomworks

            form = _canonical_form_from_atomworks(coords, types, chains)
            return form.res_types, form.coords
        plan = self.api().io.prepare_canonical_aa_atom37_builder(
            types, chains, device=self.device
        )
        return plan.template["res_types"], plan._canonical_coords(coords)

    def atomworks_coordinates(self, coords, types, chains):
        io = self.api().io
        if self._is_torch:
            return lambda x: io.pose_stack_from_canonical_aa_atom37(
                x, types, chains, packer_seed=0
            ).coords
        builder = io.prepare_canonical_aa_atom37_builder(
            types, chains, device=self.device
        )
        return builder.prepare(coords, seed=0).coordinates

    def atom37_covalent_bonds(self, builder, coords):
        if self._is_torch:
            return builder._canonical_form(
                builder._canonical_coords(coords)
            ).covalent_bonds
        from tmol_core.io.atom37 import expand_host_canonical_template

        return expand_host_canonical_template(builder.template, len(coords))[
            "covalent_bonds"
        ]

    def atom37_pose(
        self,
        coords,
        structure,
        context,
        *,
        builder=None,
        tensor=None,
        optimize=False,
        backprop=True,
        seed=None,
    ):
        """Construct an eager pose and a pullback for its packed coordinates."""
        io, torch = self.api().io, self._is_torch
        x = coords.detach().requires_grad_() if torch else coords
        opts = dict(optimize_hydrogens=optimize, backprop_compatible_rebuild=backprop)
        prep = dict(opt_h=optimize, backprop_compatible_rebuild=backprop)
        if seed is not None:
            if torch:
                self.module.manual_seed(seed)
            else:
                opts["packer_seed"] = prep["seed"] = seed
        if tensor is not None:
            pack, topo = tensor
            packed = pack(x)
            pose = io.pose_stack_from_atom37(packed, **topo, **opts)
        elif builder is not None:
            pose = builder(x, **(opts if torch else prep))
        else:
            pose = io.pose_stack_from_atom37_and_topology(x, structure, context, **opts)

        @cache
        def jax_pullback():
            if tensor is None:
                plan = builder or io.prepare_atom37_pose_builder(structure, context)
                replay = plan.prepare(x, **prep).coordinates
            else:
                plan = io.prepare_atom37_tensor_builder(
                    n_slots=packed.shape[-2], **topo
                )
                bound = plan.prepare(packed, **prep)
                replay = lambda y: bound.coordinates(pack(y))  # noqa: E731
            actual, vjp = self.module.vjp(replay, x)
            np.testing.assert_allclose(
                to_numpy(actual),
                to_numpy(pose.coords),
                rtol=1.3e-6,
                atol=1e-5,
                equal_nan=False,
            )
            return vjp

        def pullback(weights=None, *, retain_graph=False):
            if weights is None:
                weights = np.broadcast_to(
                    to_numpy(pose.real_atoms)[..., None], pose.coords.shape
                ).copy()
            weights = self.array(weights, np.float32)
            if torch:
                assert pose.coords.requires_grad
                grad = self._torch_grad(
                    pose.coords, x, weights, retain_graph=retain_graph
                )
            else:
                (grad,) = jax_pullback()(weights)
            grad = to_numpy(grad)
            assert np.isfinite(grad).all()
            return grad

        return pose, pullback

    def na_sampler(self, database, *, chi_sample_level=0):
        opts = {"device": self.device} if self._is_torch else {}
        return self.api().pack.NaChiRotamerSampler.from_database(
            database, chi_sample_level=chi_sample_level, **opts
        )

    def merge_samples(self, samples):
        """Torch also returns per-sampler masks. JAX consumes the host plan."""
        if self._is_torch:
            from tmol.pack.rotamer._build_rotamers import _merge_conformer_samples

            return _merge_conformer_samples(samples)
        from tmol_core.pack.conformer_merge import (
            prepare_conformer_merge,
            validate_conformer_samples,
        )

        validate_conformer_samples(samples, (self.xp.int32, self.xp.int64))
        plan = prepare_conformer_merge(samples)
        return plan.counts, plan.sampler, plan.considered, None, plan.destinations

    def forbid_conformer_merge(self, monkeypatch):
        """Fail if either builder starts merging before checking the task budget."""

        def premature_merge(*args, **kwargs):
            raise AssertionError(
                "The aggregate limit must be checked before merging rows"
            )

        if self._is_torch:
            from tmol.pack.rotamer import _build_rotamers as builder

            target = "_merge_conformer_samples"
        else:
            from tmol_jax.pack import rotamers as builder

            target = "prepare_conformer_merge"
        monkeypatch.setattr(builder, target, premature_merge)

    def canonical_pdb_input(self, pdb):
        if self._is_torch:
            return _torch_pdb_input(pdb, self.device)
        from tmol_jax.io import structure as s

        fields = s.canonical_form_from_pdb(pdb, missing_density_distance_threshold=0.0)
        return fields, SimpleNamespace(
            canonical_ordering=s.default_canonical_ordering(),
            packed_block_types=s.default_packed_block_types(self.device),
        )

    def canonical_pdb_pose(self, pdb):
        """Use each frontend's PDB parser and canonical pose constructor."""
        return self.canonical_pose(*self.canonical_pdb_input(pdb))

    def pdb_atom_ids(self, pdb):
        """Read chain, residue number, residue name and atom name in file order."""
        if self._is_torch:
            from tmol.io._canonical import _parse_pdb

            records, fields = _parse_pdb(pdb), ("chain", "resi", "resn", "atomn")
        else:
            records = self.api().io.parse_pdb(pdb)
            fields = ("chain_id", "res_num", "res_name", "atom_name")
        return zip(*(records[key] for key in fields), strict=True)

    def pdb_text(self, pose):
        if self._is_torch:
            from tmol.io._canonical import _atom_records_from_pose_stack, _to_pdb

            return _to_pdb(_atom_records_from_pose_stack(pose))
        out = _StringIO()
        self.api().io.write_pose_stack_pdb(
            pose, out, pose_index=0 if pose.n_poses == 1 else None
        )
        return out.getvalue()

    def canonical_form(self, atoms, **options):
        """Read prepared canonical fields using the active frontend's I/O path."""
        io = self.api().io
        if self._is_torch:
            return io.canonical_form_from_biotite(
                atoms, device=self.device, **options
            ).as_dict()
        fields = io.canonical_form_from_biotite(atoms, prepare_input=True, **options)
        fields["res_not_connected"] = fields.pop("res_gap")
        return fields

    def canonical_pose(self, fields, context, **options):
        """Build from canonical fields using the context's own atom ordering."""
        co, pbt = context.canonical_ordering, context.packed_block_types
        if self._is_torch:
            from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form

            return _pose_stack_from_canonical_form(co, pbt, **fields, **options)
        return self.api().io.pose_stack_from_canonical_form(
            dict(fields, canonical_ordering=co), pbt, **options
        )

    def molecule(self, case, terms=("gen_torsions",)):
        mod = self.api()
        db = case.database(mod.ParameterDatabase.get_default())
        if self._is_torch:
            from tmol.chemical._restypes import ResidueTypeSet

            cached = _RESTYPE_SET_CACHE.get(id(db.chemical))
            if cached is None or cached[0] is not db.chemical:
                cached = (db.chemical, ResidueTypeSet.from_database(db.chemical))
                _RESTYPE_SET_CACHE[id(db.chemical)] = cached
            restypes = cached[1]
            by_name = {rt.name: rt for rt in restypes.residue_types}
            names = dict.fromkeys(name for row in case.sequences for name in row)
            pbt = mod.PackedBlockTypes.from_restype_list(
                db.chemical, restypes, [by_name[n] for n in names], device=self.device
            )
            seqs = [list(row) for row in case.sequences]
            for row, edges in zip(seqs, case.extra_connections()):
                for i, (l_i, l_p, r_i, r_p) in enumerate(edges):
                    row[l_i] += f"--{l_p}-edge{i}"
                    row[r_i] += f"--{r_p}-edge{i}"
            self.pose = mod.PoseStackBuilder.from_block_type_names(
                pbt, seqs, [list(r) for r in case.chain_lengths]
            )
            coords = np.zeros(self.pose.coords.shape, np.float32)
            for p, row in enumerate(case.blocks(db)):
                xyz = np.concatenate([r[2] for r in row])
                coords[p, : len(xyz)] = xyz
            self.pose.coords = self.module.as_tensor(coords, device=self.device)
            self.score_function = mod.ScoreFunction(db, device=self.device)
        else:
            blocks = [[mod.ResidueBlock(*b) for b in row] for row in case.blocks(db)]
            self.pose = mod.pose_stack_from_residue_blocks(
                blocks, parameter_database=db, connections=case.connections()
            ).to(self.device)
            self.score_function = mod.ScoreFunction(db)
        self.parameter_database = db
        for term in terms:
            self.score_function.set_weight(mod.ScoreType[term], 1.0)
        if self._is_torch:
            self._render_torch()
        return self

    def use_beta2016(self):
        kwargs = {"device": self.device} if self._is_torch else {}
        self.score_function = self.api().beta2016_score_function(
            self.parameter_database, **kwargs
        )
        if self._is_torch:
            self._render_torch()
        ch = self.score_function.all_score_types()
        return tuple(st.name for st in ch), np.array(
            [float(self.score_function.get_weight(st)) for st in ch]
        )

    def score_from_file(self, name, database):
        """Load a weight file from the selected frontend's installed data."""
        if self._is_torch:
            import tmol.database

            root = _Path(tmol.database.__file__).parent
        else:
            from tmol_jax.database import default_directory

            root = default_directory()
        return self.api().ScoreFunction.from_sfxn_file(
            root / "score_functions" / f"{name}.sfxn", database, device=self.device
        )

    def term_classes(self):
        if self._is_torch:
            return self.api().score
        from tmol_jax.score import terms

        return terms

    def term_renderer(self, term, database, pose, *, block_pairs=False, rotamers=None):
        """Set up once so the test can render the same term again after a database switch."""
        from tests.scientific.score import single_term

        torch = self._is_torch
        owner = (
            setup_torch_term(_tmol_channels.TERM_CLASSES[term], database, pose)
            if torch
            else single_term(self.api(), database, self.device, term)
        )
        raw = dict(sum_terms=False, apply_weights=False)
        if rotamers is not None:
            opts = {} if torch else raw
            return partial(owner.render_rotamer_scoring_module, pose, rotamers, **opts)
        render = (
            owner.render_block_pair_scoring_module
            if block_pairs
            else owner.render_whole_pose_scoring_module
        )

        def render_pose(*, refresh=False, target=pose):
            if torch:
                if refresh or target is not pose:
                    prepare_torch_term(owner, target)
                return render(target)
            return partial(render(target), **raw)

        return render_pose

    def ligand_interface(self, pose, database, score, name, *, sum_terms=True):
        """Score both orientations of ligand-to-receptor pairs in one complex."""
        assert pose.n_poses == 1
        types = pose.packed_block_types.active_block_types
        names = [
            types[i].name3 if i >= 0 else None for i in to_numpy(pose.block_type_ind)[0]
        ]
        mask = np.array([block == name for block in names])
        assert mask.any(), (name, names)
        values = self.interface_scores(
            pose, score, mask, sum_terms=sum_terms, database=database
        )
        return to_numpy(values), mask

    def interface_scores(
        self, pose, score, mask, partners=None, *, sum_terms=False, database=None
    ):
        """Weighted interactions between disjoint block sets in one pose."""
        assert pose.n_poses == 1
        if self._is_torch:
            from tmol.ops import calculate_block_pair_ddg

            p_arr = None if partners is None else self.array(partners[None])
            return calculate_block_pair_ddg(
                pose,
                self.array(mask[None]),
                p_arr,
                sfxn=score,
                param_db=database,
                minimize=False,
                pack=False,
                sum_terms=sum_terms,
            )
        cross = mask[:, None] & (~mask if partners is None else partners)[None, :]
        scorer = score.render_block_pair_scoring_module(pose, interaction_only=True)
        pairs = self.array(np.argwhere(cross | cross.T), np.int32)
        return scorer.score_interactions(pose.coords, pairs, sum_terms=sum_terms)

    def compile_reference(self, fn):
        """Keep a long array reference in a single JAX computation."""
        return fn if self._is_torch else self.module.jit(fn)

    def na_torsion_inputs(self, score, pose):
        """Read the actual palette, topology and tables passed to the native scorer."""
        pbt = pose.packed_block_types
        (term,) = score.all_terms()
        if self._is_torch:
            return (
                to_numpy(pbt.na_torsion_base),
                term.get_score_term_attributes(pose)[1:],
            )
        from tmol_core.scoring.na_torsion_params import NA_SCALAR_ATTRIBUTE_FIELDS
        from tmol_jax.score.terms import na_block_parameters

        state = term.setup_for_pose_stack(pose)
        scalars = [float(state.attributes[k]) for k in NA_SCALAR_ATTRIBUTE_FIELDS]
        return na_block_parameters(pbt)["base"], (*state.parameters, *scalars)

    def sparse_scores(self, scorer, coords, *, split=False):
        """Return weighted sparse entries, checking the Torch CUDA inference path."""
        if not self._is_torch:
            values, indices = scorer(coords)
        else:
            fn = scorer.forward_split if split else scorer
            sparse = fn(coords).coalesce()
            values, indices = sparse.values(), sparse.indices()
            if self.device.type == "cuda":
                eager = fn(coords.detach().clone().requires_grad_()).coalesce()
                self.module.testing.assert_close(indices, eager.indices())
                self.module.testing.assert_close(
                    values, eager.values(), rtol=2e-5, atol=2e-3
                )
        return to_numpy(values), to_numpy(indices)

    def single_channel_rotamer_scores(self, term, database, pose, rotamers):
        """Return one value per sparse (pose, rotamer, rotamer) entry."""
        scorer = self.term_renderer(term, database, pose, rotamers=rotamers)()
        values, indices = self.sparse_scores(scorer, rotamers.coords, split=True)
        if self._is_torch:
            assert np.all(indices[0] == 0)
            indices = indices[1:]
        else:
            (values,) = values
        assert indices.shape == (3, len(values))
        return values, indices

    def rotamer_channels(self, score, pose, rotamers):
        """Iterate unweighted sparse entries from the full rotamer scorer."""
        render, coords = score.render_rotamer_scoring_module, rotamers.coords
        if not self._is_torch:
            scorer = render(pose, rotamers, sum_terms=False, apply_weights=False)
            values, indices = map(to_numpy, scorer(coords))
            for name, lane in zip(score.all_score_types(), values, strict=True):
                yield name, lane, indices
            return

        scorer = render(pose, rotamers)
        plan = getattr(scorer, "plan", None)
        gpu_coords = coords.to("mps") if plan else None
        for i, (term, mod) in enumerate(
            zip(score.all_terms(), scorer.term_modules, strict=True)
        ):
            x = gpu_coords if plan and i in plan.gpu_indices else coords
            with self.module.no_grad():
                values, indices = map(to_numpy, mod(x))
            for name, lane in zip(term.score_types(), values, strict=True):
                yield name, lane, indices

    def rotamer_value_and_grad(
        self, scorer, coords, *, weight_end=1.7, pair_weights=None, allow_constant=False
    ):
        """Keep sparse pair identities while differentiating a weighted sum."""
        if self._is_torch:
            x = coords.detach().requires_grad_()
            values, indices = scorer(x)
        else:
            values, pullback, indices = self.module.vjp(
                scorer.prepare(coords), coords, has_aux=True
            )
        if pair_weights is not None:
            weights = self.array(pair_weights(to_numpy(indices), values.shape))
        else:
            n = int(np.prod(values.shape))
            weights = self.xp.linspace(
                0.3, weight_end, n, dtype=self.xp.float32, device=self.device
            ).reshape(values.shape)
        if self._is_torch:
            (grad,) = self.module.autograd.grad(
                (values * weights).sum(), x, materialize_grads=allow_constant
            )
        else:
            (grad,) = pullback(weights.astype(values.dtype))
        return tuple(map(to_numpy, (values, indices, grad, weights)))

    def gradcheck(
        self,
        score,
        coords,
        *,
        dtype=np.float64,
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
        nondet_tol=0.0,
    ):
        """Check every coordinate against a central difference in the requested precision."""
        with self.double_precision():
            x = self.array(to_numpy(coords), dtype)
            if self._is_torch:
                self.module.autograd.gradcheck(
                    score,
                    (x.requires_grad_(True),),
                    eps=eps,
                    atol=atol,
                    rtol=rtol,
                    nondet_tol=nondet_tol,
                )
                return

            jax = self.module
            value, pullback = jax.vjp(score, x)
            unit = self.xp.ones_like(value)
            (actual,) = pullback(unit)
            np.testing.assert_allclose(
                pullback(unit)[0], actual, atol=nondet_tol, rtol=0, equal_nan=False
            )
            np.testing.assert_array_equal(pullback(self.xp.zeros_like(value))[0], 0)

            def difference(i):
                def shifted(step):
                    return score(x.ravel().at[i].add(step).reshape(x.shape))

                return (shifted(eps) - shifted(-eps)) / (2 * eps)

            numeric = jax.lax.map(difference, self.xp.arange(x.size)).reshape(x.shape)
            np.testing.assert_allclose(
                actual, numeric, atol=atol, rtol=rtol, equal_nan=False, strict=True
            )

    def inference(self, scorer, coords, optimized):
        """Use eager or compiled JAX evaluation and both untracked Torch modes."""
        if not self._is_torch:
            return self.module.jit(scorer)(coords) if optimized else scorer(coords)
        coords.requires_grad_(True)
        with self.module.inference_mode() if optimized else self.module.no_grad():
            result = scorer(coords)
        assert coords.requires_grad and not result.requires_grad
        return result

    def synchronize(self, result):
        """Wait for timed work without copying the output to the host."""
        if not self._is_torch:
            self.module.block_until_ready(result)
        elif self.device.type == "cuda":
            self.module.cuda.synchronize(self.device)

    def record_benchmark_resources(self, benchmark, run):
        """PyTorch exposes thread count and resettable peak allocation counters."""
        if self._is_torch:
            benchmark.extra_info["threads"] = self.module.get_num_threads()
            if self.device.type == "cuda":
                cuda = self.module.cuda
                run()
                cuda.reset_peak_memory_stats(self.device)
                run()
                benchmark.extra_info["peak_memory_mib"] = (
                    cuda.max_memory_allocated(self.device) / 2**20
                )

    def score_pass(self, scorer, coords, mode):
        """Bind one synchronized benchmark pass. Backward reuses a saved forward."""
        if not self._is_torch:
            jax = self.module
            if mode == "backward":
                scores, pullback = jax.vjp(scorer.jitted(), coords)
                weights = jax.numpy.ones_like(scores)
                return lambda: jax.block_until_ready(pullback(weights))
            if mode == "full":
                evaluate = scorer.value_and_grad()
                return lambda: jax.block_until_ready(evaluate(coords))
            return lambda: (scorer(coords).sum().block_until_ready(),)

        x = coords.detach().requires_grad_(mode != "forward")
        cached = scorer(x).sum() if mode == "backward" else None

        def run():
            scores = scorer(x).sum() if cached is None else cached
            if not x.requires_grad:
                return (scores.cpu(),)
            x.grad = None
            scores.backward(retain_graph=cached is not None)
            return scores.cpu(), x.grad

        return run

    def score_and_grad(self, pose, sfxn, **options):
        return self.scorer_value_and_grad(
            sfxn.render_whole_pose_scoring_module(pose, **options), pose.coords
        )

    def scorer_value_and_grad(
        self, scorer, coords, *, allow_constant=False, weights=None
    ):
        """Return all outputs and the gradient of their optional weighted sum."""
        if self._is_torch:
            x = coords.detach().requires_grad_()
            val = scorer(x)
            grad = self._torch_grad(val, x, weights, allow_constant=allow_constant)
        elif weights is None and hasattr(scorer, "value_and_grad"):
            val, grad = scorer.value_and_grad()(coords)
        else:
            val, pullback = self.module.vjp(scorer, coords)
            (grad,) = pullback(self.xp.ones_like(val) if weights is None else weights)
        assert val.device == grad.device == coords.device
        assert grad.shape == coords.shape and grad.dtype == coords.dtype
        return to_numpy(val), to_numpy(grad)

    def assert_ligand_minimizes(self, pose, database):
        """Check gradients and energy descent with strong Wolfe line search."""
        api = self.api()
        sfxn = api.beta2016_score_function(device=self.device, param_db=database)
        score = sfxn.render_whole_pose_scoring_module(pose)
        energy, gradient = self.scorer_value_and_grad(score, pose.coords)
        assert np.isfinite(energy.sum()) and np.isfinite(gradient).all()
        coords = api.run_cart_min(pose, sfxn, **self.strong_wolfe()).coords
        assert np.isfinite(to_numpy(coords)).all()
        assert to_numpy(score(coords)).sum() <= energy.sum() + 1e-3

    def strong_wolfe(self, max_iter=10):
        """Options for the same L-BFGS line search on both frontends."""
        if not self._is_torch:
            return dict(max_iter=max_iter, optimizer="strong_wolfe")
        return dict(
            optimizer_cls=self.module.optim.LBFGS,
            optimizer_kwargs=dict(max_iter=max_iter, line_search_fn="strong_wolfe"),
        )

    def value_and_grad(self, coords):
        x = self._put(coords)
        if self._is_torch:
            return self.scorer_value_and_grad(self.scorer, x)
        vals, grad = self.score_function.jitted_value_and_grad(self.pose)(x)
        return self.numpy(vals), self.numpy(grad)

    def _unweighted_whole_pose(self):
        return self.score_function.render_whole_pose_scoring_module(
            self.pose, sum_terms=False, apply_weights=False
        )

    def channel_values_and_gradients(self, coords, *, scorer=None, weights=None):
        """Unweighted term values and each channel's weighted coordinate gradient."""
        x = self._put(coords)
        if self._is_torch:
            x = x.detach().requires_grad_()
            vals = (self.scorer if scorer is None else scorer).unweighted_scores(x)
            grads = self.module.stack(
                [self._torch_grad(v, x, weights, retain_graph=True) for v in vals]
            )
            return self.numpy(vals), self.numpy(grads)
        score = (
            self._unweighted_whole_pose()
            if scorer is None
            else scorer.unweighted_scores
        )

        def totals(c):
            values = score(c)
            if weights is not None:
                values = values * weights
            return values.reshape(values.shape[0], -1).sum(axis=1)

        jit = self.module.jit
        return self.numpy(jit(score)(x)), self.numpy(jit(self.module.jacrev(totals))(x))

    def assert_directional_derivative(
        self, coords, gradients, *, seed, step=1e-4, rtol=3e-3, atol=3e-3
    ):
        direction = unit_direction(coords.shape, seed)
        x = np.asarray(coords, np.float64)
        delta = step * np.asarray(direction, np.float64)

        def score_f64(value):
            if not self._is_torch:
                return self.numpy(
                    self.module.jit(self._unweighted_whole_pose())(self._put(value))
                )
            if self.requested_device == "mps":
                with patch.dict(os.environ, {"TMOL_MPS_OFFLOAD": "0"}):
                    ref = self.score_function.render_whole_pose_scoring_module(
                        self.pose
                    )
                dev = "cpu"
            else:
                ref, dev = self.scorer, self.device
            t = self.module.as_tensor(value, device=dev)
            return self.numpy(ref(t, sum_terms=False, apply_weights=False))

        with self.double_precision():
            numeric = (score_f64(x + delta) - score_f64(x - delta)) / (2.0 * step)
        analytic = (gradients * direction).sum(axis=(-2, -1))
        np.testing.assert_allclose(analytic, numeric, rtol=rtol, atol=atol)
