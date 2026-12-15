# JAX frontend

`tmol-jax` provides a Torch-free JAX frontend for TMol scoring, coordinate
gradients, minimization, rotamer packing, FastRelax, and differentiable Atom37
construction. Chemistry, parameter preparation, topology, and native CPU/CUDA
kernels are shared with PyTorch through [`tmol-core`](shared_core.md) and
`tmol-jax-native`.

## Install

Requires Python 3.12+ and JAX 0.11.2+. Build from an editable TMol development
environment with `build` installed. The exporter uses PyTorch to read legacy
tables and builds both the core and JAX wheels. The installed JAX packages run
without PyTorch.

```sh
python scripts/build_jax.py --outdir dist/jax
python scripts/build_jax_native.py --outdir dist/jax
pip install dist/jax/tmol_core-*.whl dist/jax/tmol_jax-*.whl dist/jax/tmol_jax_native-*.whl
```

For CUDA support:

```sh
python scripts/build_jax_native.py --cuda --cuda-architectures "80;90" --outdir dist/jax
```

For source development without building wheels, export the scoring tables once
and set `TMOL_JAX_DATABASE`:

```sh
python scripts/build_jax.py --export-data .venv/jax-db
export TMOL_JAX_DATABASE="$PWD/.venv/jax-db"
```

## Switching between PyTorch and JAX

A JAX-only install selects JAX automatically. When both frontends are
installed, TMol defaults to PyTorch. You can switch frontends in a scope
or change the process default.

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
`tmol_jax` without importing `torch`.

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

# Concrete calls use the cached JIT-compiled executor automatically.
energies = scorer(pose.coords)
value_and_grad = scorer.value_and_grad()
energies, grad = value_and_grad(pose.coords)

# Standard JAX transforms also trace cleanly.
grad = jax.jit(jax.grad(lambda x: scorer(x).sum()))(pose.coords)

# Cartesian / kinematic minimization and FastRelax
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
- Rendered scorers snapshot weights, term options, and topology; reuse them as
  coordinates move and re-render if weights or topology change.
- Pass `sum_terms=False` (and optionally `apply_weights=False`) or call
  `scorer.unweighted_scores(coords)` for per-term energies.
- `ScoreFunction` accepts `ScoreType` members from either `tmol` or `tmol_jax`.

## Differentiable Atom37 & optH

`pose_stack_from_canonical_aa_atom37`, `pose_stack_from_atom37_and_topology`,
and `prepare_atom37_pose_builder` share the PyTorch defaults
(`optimize_hydrogens=True`, `backprop_compatible_rebuild=True`):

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

## Validation and known limits

- Run shared scientific parity tests across frontends with
  `TMOL_TEST_BACKENDS=torch-cpu,jax-cpu pytest tests/scientific` (also accepts
  `torch-cuda`, `torch-mps`, and `jax-cuda`). Core tests live in `tests/core`.
- Native scoring kernels provide first-order JVP and reverse gradients (not
  higher-order derivatives); fused nonbonded kernels support up to 12
  connection ports per residue.
- CUDA Atom37 zinc input-gradient validation has an open upstream JAX scatter
  issue on JAX 0.11.2–0.12.x; CPU execution is unaffected.
- Initial JAX implementation derived from
  [tudorcotet/jtmol](https://github.com/tudorcotet/jtmol); see `tmol_jax/NOTICE`.
