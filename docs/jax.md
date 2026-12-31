# JAX frontend

`tmol-jax` provides a Torch-free JAX frontend for TMol scoring, coordinate
gradients, minimization, rotamer packing, FastRelax, and differentiable Atom37
construction. Chemistry, parameter preparation, topology, and native CPU/CUDA
kernels are shared with PyTorch through [`tmol-core`](shared_core.md) and
`tmol-jax-native`.

## Install

For **1.3 candidate wheels**, choose `tmol-jax`, `"tmol-jax[cu12]"` or
`"tmol-jax[cu13]"` from the [installation matrix](installation.md#choosing-a-frontend-in-1-3).
The CUDA extras select JAX's matching GPU dependencies and the native CPU
and GPU adapters. PyTorch is optional. The
[shared wheel build](user_guide/development.md#testing-shared-runtime-wheels)
reproduces this layout locally.

### Source build with embedded kernels

Build from the repository root with Python 3.12+ and a C++17 compiler.
The core wheel contains the default chemistry, weights and portable arrays.
Building and running the JAX frontend requires no PyTorch installation.

```sh
python -m pip install build "setuptools>=77" wheel "jax>=0.11.2"
python scripts/build_packages.py jax --outdir dist/jax
```

The native wheel requires `jaxlib` at least as new as the one that supplied
its XLA headers. If you need JAX 0.11.2, use `jax==0.11.2` in the build
command above. For several environments, build with the oldest JAX version
you plan to use.

Install the three wheels together in a fresh environment for **JAX only**, or
in your PyTorch environment for **both**. Use the same platform and Python
version as the build environment.

```sh
python -m pip install dist/jax/tmol_core-*.whl dist/jax/tmol_jax-*.whl dist/jax/tmol_jax_native-*.whl
```

After switching branches, rebuild all three wheels from the same checkout.
If the version is unchanged, pip can keep the old builds. In an environment
that already has the dependencies, add `--force-reinstall --no-deps` after
`pip install` above, run `python -m pip check`, then restart Python.
Use exact filenames if `dist/jax` contains multiple versions.

`tmol-core` owns the data and `tmol-jax` provides the Python API. Scoring needs the
compiled kernels in `tmol-jax-native`. For CUDA, add `--cuda` to the build
command and install the matching JAX CUDA extra, such as `jax[cuda13]`.
To target specific GPUs, pass `--cuda-architectures "80;90"` with `--cuda`.

For a wheelhouse with separate GPU packages, build the three CPU wheels
first, then run one matching CUDA build per toolkit. The following example
uses CUDA 12 and targets an SM 86 GPU. Use a fresh environment and a
wheelhouse containing just one TMol version.

```sh
python scripts/build_packages.py jax-native-cu12 --cuda-architectures 86 --outdir dist/jax
python -m pip install --find-links dist/jax "tmol-jax[cu12]"
```

For CUDA 13 replace `cu12` with `cu13` in both commands.
Each extra selects JAX's matching
CUDA packages and one TMol CUDA adapter. A combined development build with
`--cuda` already contains its adapter. Installing a second adapter raises
an error. These builds are local until the wheels are published.

Source checkouts use `tmol_core/default` directly. To experiment with a
private copy of the tables, export them to a separate directory.

```sh
python scripts/build_packages.py export --outdir .venv/jax-db
export TMOL_JAX_DATABASE="$PWD/.venv/jax-db"
```

`TMOL_JAX_DATABASE` overrides the core defaults for JAX. After switching
branches or editing the database, compare the override with a fresh export.

```sh
python scripts/build_packages.py check-export --outdir "$TMOL_JAX_DATABASE"
```

The check lists files that differ byte for byte and leaves your tables intact.
To pick up changes, rerun the export, restart Python and rebuild any saved
plans or stores that should use the new parameters. You can keep a custom
override even when it differs.
Run `unset TMOL_JAX_DATABASE` before restarting Python to restore the core defaults.

## Switching between PyTorch and JAX

For JAX alone, use `import tmol_jax as tmol`. To switch frontends, install
matching versions of `tmol` (1.2.0 or newer) and the JAX packages from the
same release or checkout. The older `tmol` 1.1.0 wheel on PyPI predates
switching and ignores `TMOL_BACKEND=jax`, even if `python -m pip check` passes.

With both frontends installed, `import tmol` defaults to PyTorch.
`tmol.available_backends()` checks for the packages without importing them.
If a framework or frontend is missing, `set_backend()` raises
`ModuleNotFoundError`. A failed switch keeps the previous default.

```python
import tmol

# 1. Scoped switch (automatically restores previous backend)
with tmol.use_backend("jax"):
    pose = tmol.pose_stack_from_file("input.pdb", device="cpu")
    sfxn = tmol.beta2016_score_function(device="cpu")
    score = sfxn.render_whole_pose_scoring_module(pose)(pose.coords)

# 2. Process-wide switch
tmol.set_backend("jax")  # or set TMOL_BACKEND=jax before importing tmol

# 3. These handles stay bound to their frontend across later switches.
jax_tmol = tmol.get_backend("jax")
torch_tmol = tmol.get_backend("torch")
```

Setting `TMOL_BACKEND=jax` before `import tmol` routes top-level lookups to
`tmol_jax` without importing `torch`. Look up functions on `tmol` inside the
scope: a name imported earlier with `from tmol import ...` keeps its original
binding. For submodules, use explicit imports such as `import tmol_jax.score`
or use the handle returned by `tmol.get_backend("jax")`.

When loading a structure, pass a JAX device or a platform name such as
`device="cpu"` or `device="gpu:0"`. Indices start at zero. Omitting `device`
respects `jax.default_device`. Packing uses the pose device by default.
Pass `anneal_device="cpu"` to run the search on the CPU for a GPU pose.

## Scoring, minimization, packing, and FastRelax

```python
import jax
import tmol_jax as tmol

pose = tmol.pose_stack_from_file("input.pdb", device="cpu")
sfxn = tmol.beta2016_score_function(device="cpu")
scorer = sfxn.render_whole_pose_scoring_module(pose)

# Both frontends use the same molecular API.
energies = scorer(pose.coords)
energies, grad = tmol.score_and_grad(scorer, pose.coords)

# The existing JAX callable also uses the cached compiled executor.
value_and_grad = scorer.value_and_grad()
energies, grad = value_and_grad(pose.coords)

# Standard JAX transforms also trace cleanly.
grad = jax.jit(jax.grad(lambda x: scorer(x).sum()))(pose.coords)

# Repacking, Cartesian / kinematic minimization, and FastRelax
task = tmol.PackerTask(pose, tmol.PackerPalette())
task.restrict_to_repacking()
task.add_conformer_sampler(
    tmol.pack.DunbrackChiSampler.from_database(tmol.ParameterDatabase.get_default())
)
task.add_conformer_sampler(tmol.pack.FixedAAChiSampler())
task.add_conformer_sampler(tmol.pack.IncludeCurrentSampler())
packed = tmol.pack_rotamers(pose, sfxn, task, seed=0)

cart_pose = tmol.run_cart_min(pose, sfxn, optimizer_kwargs={"max_iter": 100})
ff = tmol.FoldForest.reasonable_fold_forest(pose)
mm = tmol.MoveMap.from_pose_stack(pose)
mm.move_all_sc = True
kin_pose = tmol.run_kin_min(pose, sfxn, ff, mm, optimizer_kwargs={"max_iter": 100})
relaxed = tmol.fast_relax(pose, sfxn, seed=0)
```

Key scoring notes:

- `beta2016_score_function()` retains all 25 beta2016 score channels and runs
  native CPU/CUDA kernels with first-order JVP and reverse gradients in
  `float32` and `float64`.
- Rendered scorers snapshot weights, term options, and topology. Reuse them as
  coordinates move, call `scorer.with_weights(sfxn)` for updated weights, and
  re-render after topology changes. If you edit residue types or connections
  in NumPy arrays, rebuild the packing task and rotamers too.
- For a custom whole-pose `EnergyTerm`, override `evaluate` and forward any
  `neighbors` or `movable_blocks` keywords so that movement masks still apply.
  Block-pair and rotamer scoring require [registered terms](shared_core.md#registering-a-native-score)
  because they use separate kernels for individual pairs.
- Pass `sum_terms=False` (and optionally `apply_weights=False`) or call
  `scorer.unweighted_scores(coords)` for per-term energies.
- `ScoreFunction` accepts `ScoreType` members from either `tmol` or `tmol_jax`.

## Differentiable Atom37 & optH

For canonical coordinates, call
`tmol_jax.io.canonical_form_from_biotite(atoms, atom37_coords=xyz)` and
read `result["coords"]`. The float32 array `xyz` has shape
`[poses, tokens, 37, 3]`. Set the integer annotations `token_id` and
`atom37_slot` on the Biotite structure. A mapped triplet of three NaNs
marks a missing atom. Only unmapped atoms use the reference coordinates.
Validate inputs eagerly before tracing. Invalid triplets or missing required
mainchain atoms raise an error in eager mode and yield NaNs under tracing.

`pose_stack_from_canonical_aa_atom37`, `pose_stack_from_atom37_and_topology`,
and `prepare_atom37_pose_builder` share the PyTorch defaults
(`optimize_hydrogens=True`, `backprop_compatible_rebuild=True`).

- Observed input atoms retain exact values and unit derivatives.
- Missing hydrogens are optimized without ASN/GLN/HIS flips and rebuilt
  differentiably through the shared native leaf-atom and hydrogen-completion
  kernels so gradients flow from optimized hydrogens back to heavy input atoms.
- Missing heavy atoms raise `ValueError` unless `backprop_compatible_rebuild=False`
  is explicitly passed.

## Structure I/O, ligands, and design

- Supports PDB, mmCIF/BCIF, MOL2, SDF, AtomWorks/Biotite `AtomArray`,
  noncanonical residues, D-amino acids, nucleic acids, metals, disulfides,
  cyclic peptides, and automatic/fragmented ligands via `tmol_core`.
- Public readers (`pose_stack_from_file`, `pose_stack_from_atom_array`,
  `pose_stack_from_pdb`, `io.pose_stack_from_biotite`,
  `io.canonical_form_from_biotite`, `io.canonical_form_from_pdb`) share
  PyTorch's `unknown_residues` policy: `"drop"` (default) omits unrecognized
  non-solvent residues with a `UserWarning` and `Unrecognized 3lc` log naming
  every omitted residue, while `"raise"` raises `ValueError`. Pass
  `prepare_ligands=True` or supplied residue parameters to retain them.
- `tmol_jax.ligand` exposes the shared SMILES/MOL2/structure ligand preparation
  pipeline. Pass the returned `context.parameter_database` into
  `ScoreFunction` / `beta2016_score_function`.
- `extended_pose_stack_from_sequences`, `mutate_residue`, `mutate_to_sequence`,
  and `pack_rotamers` share their task and topology policies with PyTorch.

## Shared PyTorch + JAX precompiled energy stores

Open the store from the [PyTorch example](workflows/tensor_energy.md#score-a-batch)
directly in Torch-free JAX. Use eager `jax.value_and_grad` on a scalar loss.
Enable x64 for float64 scoring. Store calls do not support `jax.jit`.

```python
import jax
from tmol_jax import extended_pose_stack_from_sequences
from tmol_jax.score import EnergyTensorStore

with jax.enable_x64(), EnergyTensorStore("store", device="cpu") as store:
    pose = extended_pose_stack_from_sequences("ASL", device=store.device)
    coords = store["example"].heavy_coords(pose)[None]
    loss, grads = jax.value_and_grad(
        lambda x: store.score_batch(["example"], x, seed=42).mean()
    )(coords)
```

To prepare the store in JAX instead, call
`EnergyTensorStore.from_poses("store", {"example": pose})` before opening it.
Both frontends also accept the same `.bin` files via `EnergyTensorPlan.load`.

## PyTorch and JAX parity at a glance

| Feature | PyTorch (`tmol`) | JAX (`tmol_jax`) |
| --- | --- | --- |
| Whole-pose and batched scoring + gradients | Yes (CPU, CUDA, Metal offload) | Yes (CPU, CUDA; first-order JVP and reverse AD) |
| Block-pair scoring + gradients | Yes (CPU, CUDA; no Metal offload) | Yes (CPU, CUDA; reverse AD) |
| Shared binary `EnergyTensorPlan` / `EnergyTensorStore` | Yes (default `float64`; `dtype=torch.float32` optional) | Yes (`float64` when x64 enabled, else `float32`) |
| Side-chain packing (`pack_rotamers`) & `fast_relax` | `create_dunbrack_sampler_from_database(param_db, device=device)` | `DunbrackChiSampler.from_database(param_db)` |
| Minimization (`run_cart_min`, `run_kin_min`) | Eager CPU; CUDA graphs by default on CUDA | CPU and CUDA (call the minimizer eagerly; the default Armijo loop is compiled internally) |
| `PreparedOptHTask` & ligand docking (`tmol.dock`) | Yes | PyTorch only |

## Validation and known limits

- Run `pytest tests/scientific --backend jax` for JAX or omit the option to
  [test both frontends](shared_core.md#writing-a-shared-test). Use
  `--backend jax-cpu` or `--backend jax-cuda` to select one device.
- Native scoring kernels provide first-order JVP and reverse gradients (not
  higher-order derivatives); fused nonbonded kernels support up to 12
  connection ports per residue.
- CUDA Atom37 zinc input-gradient validation has an open upstream JAX scatter
  issue on JAX 0.11.2–0.12.x; CPU execution is unaffected.
- Initial JAX implementation derived from
  [tudorcotet/jtmol](https://github.com/tudorcotet/jtmol); see `tmol_jax/NOTICE`.
