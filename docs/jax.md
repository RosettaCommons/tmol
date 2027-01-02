# JAX frontend

`tmol-jax` provides a Torch-free JAX frontend for TMol scoring, coordinate
gradients, minimization, rotamer packing, FastRelax, and differentiable Atom37
construction. [`tmol-core`](shared_core.md) provides chemistry, parameter
preparation and topology. In 1.3 release wheels the JAX and PyTorch adapters
use the same native runtime for whole-pose scoring on CPU and CUDA.

## Install

Run `pip install tmol-jax` for CPU.
For CUDA, use `pip install "tmol-jax[cu12]"` or `pip install "tmol-jax[cu13]"`.
Each CUDA extra installs the matching JAX dependencies and both CPU and
GPU adapters. See the [installation matrix](installation.md#choosing-a-frontend-in-1-3)
to include PyTorch or [build shared runtime wheels](user_guide/development.md#testing-shared-runtime-wheels)
to reproduce the release layout locally.

### Source build with embedded kernels

Use Python 3.12–3.14 and a C++17 compiler. PyTorch is optional. From the
repository root, build into an empty directory. For JAX alone, start with a
fresh environment. For both frontends, use the environment where you built
the PyTorch frontend from the same checkout.

```sh
pip install build "setuptools>=77" wheel "jax>=0.11.2"
python scripts/build_packages.py jax --outdir dist/jax
pip install dist/jax/*.whl
```

This installs `tmol-core`, `tmol-jax` and `tmol-jax-native`. The native wheel
requires the build's Python version and platform, and a `jaxlib` at least as
new as the one that supplied its XLA headers. If you need JAX 0.11.2,
build with `jax==0.11.2`.

After switching branches, rebuild all three wheels. If their versions are
unchanged and dependencies are already installed, run
`pip install --force-reinstall --no-deps dist/jax/*.whl`, then `pip check`
and restart Python.

### CUDA source builds

Use the matching CUDA toolkit and choose one of the following builds.
Start each build with an empty output directory and the build dependencies
above. These examples target an SM 86 GPU with CUDA 12.

For development, compile CPU and CUDA kernels into a single adapter.

```sh
python scripts/build_packages.py jax --cuda --cuda-architectures 86 --outdir dist/jax
pip install "jax[cuda12]" dist/jax/*.whl
```

To distribute the GPU adapter separately, build it alongside the CPU wheels.

```sh
python scripts/build_packages.py jax --outdir dist/jax
python scripts/build_packages.py jax-native-cu12 --cuda-architectures 86 --outdir dist/jax
pip install "jax[cuda12]" dist/jax/*.whl
```

For CUDA 13 use `jax[cuda13]` and, for the separate adapter, `jax-native-cu13`.
Adjust `--cuda-architectures` for your GPUs, for example `"80;90"`.
Installing a separate adapter alongside a combined build raises an error.

### Custom scoring tables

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
both from the same release or checkout. Use the **Both** column in the
[installation matrix](installation.md#choosing-a-frontend-in-1-3) for 1.3 wheels.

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

## Rigid receptor grids

For a single complex, prepare the receptor once and score a batch of ligand
coordinates shaped `[pose, atom, 3]`. Supply the ligand atom types and partial
charges in coordinate order. The default ligand residue name is `LG1`.

```python
import jax
from tmol_jax.score.gridscore import GridScorer, build_grid

grids = build_grid(pose, ligand_atom_types, context.parameter_database)
scorer = GridScorer(grids, ligand_atom_types, ligand_charges)
energies, gradients = jax.jit(scorer.value_and_grad)(ligand_coords)
```

To search for placements, pass one ligand conformation or a batch of conformers
and its heavy-atom indices to the [ligand aligner](workflows/ligand_docking.md#rigid-placement).
Use [`tmol_jax.dock.LigandTorsions`](workflows/ligand_docking.md#sampling-ligand-torsions)
to sample named ligand torsions or differentiate grid scores with respect to them.

JAX builds the four receptor grids in float64 on CPU. CPU and CUDA scoring
use float32 by default and support reverse differentiation through
`scorer(ligand_coords)`. The grids cover Lennard-Jones attraction and
repulsion, Lazaridis-Karplus solvation and electrostatics. Use
[`ExactLigandScorer`](workflows/ligand_docking.md#exact-rescoring) to rerank
a shortlist with the full beta2016 complex energy and compute ligand gradients.
Live terms during grid search and genetic-algorithm docking require PyTorch.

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
| Whole-pose and batched scoring + gradients | Yes (CPU, CUDA, Metal offload) | Yes (CPU, CUDA and Metal offload, first-order JVP and reverse AD) |
| Block-pair scoring + gradients | Yes (CPU, CUDA; no Metal offload) | Yes (CPU, CUDA; reverse AD) |
| Shared binary `EnergyTensorPlan` / `EnergyTensorStore` | Yes (default `float64`; `dtype=torch.float32` optional) | Yes (`float64` when x64 enabled, else `float32`) |
| Side-chain packing (`pack_rotamers`) & `fast_relax` | `create_dunbrack_sampler_from_database(param_db, device=device)` | `DunbrackChiSampler.from_database(param_db)` |
| Minimization (`run_cart_min`, `run_kin_min`) | Eager CPU; CUDA graphs by default on CUDA | CPU and CUDA (call the minimizer eagerly; the default Armijo loop is compiled internally) |
| Rigid receptor grids and gradients | CPU, CUDA and Metal offload | CPU, CUDA and Metal offload, with grid construction on CPU |
| [Repeated hydrogen packing](workflows/prepared_opth.md) | `tmol.pack.PreparedOptHTask` | `tmol_jax.pack.PreparedOptHTask` (eager) |
| Rigid ligand placement (`LigandAligner.dock`) | Yes | Yes |
| Ligand torsion sampling and gradients (`LigandTorsions`) | Yes | Yes |
| Exact fixed-receptor rescoring (`ExactLigandScorer`) | Yes | Yes |
| Genetic-algorithm docking (`run_docking`) | Yes | PyTorch only |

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
