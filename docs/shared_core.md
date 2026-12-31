# Shared chemistry and execution boundaries

TMol shares framework-independent chemistry, parameter preparation, topology,
structure I/O, and native C++/CUDA kernels across the PyTorch (`tmol`) and JAX
(`tmol_jax`) frontends via `tmol_core` and shared headers under `tmol/`. Neither
`tmol-core` nor `tmol-jax` requires PyTorch at runtime.

The 1.3 wheel layout separates portable data in `tmol-core` from native
execution in `tmol-native` and a matching CUDA runtime when requested.
The [release adapters](user_guide/development.md#testing-shared-runtime-wheels)
load the same native libraries in a dual install. Some operations still
compile shared headers into each adapter. Custom C++ and CUDA callers can
execute prepared plans through the same-revision private interface.

| Layer | Shared (`tmol_core` + native C++/CUDA headers) | Frontend (`tmol` / `tmol_jax`) |
| --- | --- | --- |
| Backend | `tmol_core.backend` registry (`TMOL_BACKEND`, `set_backend`, `use_backend`) | Lazy namespace dispatch |
| Chemistry | Default chemistry, records, YAML/units, patching, `RefinedResidueType`, `PackedBlockTypesData`, aliases, ideal coordinates | Device transfer |
| Parameters | Default weights, NumPy tables, overlays, lookup/validation, `channels.ScoreType` coercion, table preparation | Tensor storage, device caches, legacy Torch archive compatibility |
| Topology | Packed metadata, connections, graph distances, canonical construction, pose concatenation | Coordinate storage and device execution |
| Scoring | Whole-pose and sparse native kernels, scalar physics, coordinate derivatives, `ScoreTermLifecycle` | Allocations, registration, AD rules |
| Packing | Sampler plans, native interaction graphs, bump bounds, annealing, coordinate imposition | Task APIs and execution scheduling |
| Optimization | Native segmented Armijo transitions, L-BFGS / strong-Wolfe policies, `tmol_core.relax` FastRelax protocol | Array storage and framework objectives |
| Structure I/O | Biotite/AtomWorks readers & writers, protonation, ligand prep/fragmentation, Atom37 routing, optH planning, `py3Dmol` view | Tensor assembly and differentiable replay |

## Using the core without a frontend

Install `tmol-core` for the host database, preparation and structure readers.
The following code loads the patched chemistry and the default scoring
parameters with neither framework installed.

```python
from tmol_core.database import ParameterDatabase

parameters = ParameterDatabase.get_default()
residue_types = parameters.chemical.residues
tables = parameters.scoring.rama.rama_tables
```

`tmol_core/default` is the canonical source for all three installations.
Treat the returned records as read-only. Torch makes independent tensor
storage when adapting statistical tables. Its explicit directory loader
also accepts older parameter sets containing Torch archives. Use the
[JAX override](jax.md#install) for a separate JAX parameter directory.

The shared runtime identity now covers the portable arrays, lookup tables
and weights independently of which frontend is installed. **Regenerate
saved EnergyTensorPlan and EnergyTensorStore data** when upgrading from
the previous layout. A stale record fails validation even when the
molecular inputs have stayed the same.

For applications with prepared buffers, the [native execution example](user_guide/development.md#standalone-whole-pose-pilot)
uses C++ or CUDA without Python. Molecular preparation and the private
binary interface have different compatibility requirements. Generate
the inputs and build the consumer from the same checkout.

## Changing a score term

Start in `tmol_core/scoring/<term>.py` for parameter lookup, validation,
topology and native argument order. For example, change the LJ/LK coefficient
calculation in `ljlk.py` once. PyTorch, JAX and grid scoring use the same
formula and keep the precision of their input arrays.

- For an energy or derivative, edit the shared kernel in
  `tmol/score/<term>/potentials/`. Check both whole-pose and rotamer scoring
  when the term supports both. See the [kernel guide](style_guide.md#native-kernels-and-backend-architecture).
- Append new terms to `_TERMS` in `tmol_core/scoring/channels.py`. List
  outputs in kernel order. Both frontends derive public score indices from
  this registry, so keep existing terms and channels in place. The backbone
  term uses `public_order=(1, 0)` to preserve the original index of `omega`
  before `rama`.
- For changes to term metadata, update `ScoreTerm` and the registry in
  `channels.py`. Both frontends use `ScoreTermLifecycle` in `score_function.py`
  to load weights, apply options and manage active terms. A single channel
  index determines term order and body-count groups. Both frontends check
  weights at storage precision before changing the active terms. Nonfinite
  weights raise `ValueError`. Setting the last nonzero weight of a term to
  zero removes it from the scorer.
- For hydrogen bonds and water generation, `native_bond_inputs` in
  `tmol_core/chemical/bonds.py` orders the bond tables. Use `hbond_tables`
  and `hbond_base_inputs` in `tmol_core/scoring/hbond.py` to pack the tile
  metadata and select the geometric fields for base generation.

### Registering a constant per residue type

For a coordinate-independent one-body term, implement
`block_type_value(self, block)` on a `ResidueValue` subclass in
`tmol_core/scoring/`. The method returns a scalar for a residue type.
By default, `self.param_db` holds the parameter database.
Append a single entry to `_TERMS`. Reference scoring uses this pattern.

```python
"ref": TermSpec(
    "RefEnergyTerm", 1, ("ref",),
    residue_value="ref.ReferenceEnergy", options=("ref_weights",),
),
```

Both frontends use the values for whole poses, block diagonals and
rotamers. Coordinate derivatives are zero. This pattern needs no native
code. For configurable values, declare the option names, implement
`set_options` and include the settings in `value_source`. Both frontends check
these settings when rendering. For mutable weights, return an immutable
tuple of entries as in `ReferenceEnergy` in `ref.py`. After editing the
`ref_weights` mapping passed to `set_options`, render again to pick up the
new weights. Previously rendered scorers keep their original values.

### Registering a native score

For an existing execution pattern, register the potential once in
`tmol_core/scoring/channels.py`. Append a `TermSpec` to `_TERMS`.
The Torch build, Metal shaders, JIT extensions and JAX native wheel
derive their entry points from that same row. Rebuild the native packages
you use after changing it. Keep existing rows in order to preserve score
indices in weight tensors. Terms can reuse a kernel with different parameters.
Give each term its own key, class name and public channels.

#### Radial atom pairs

For example, define `SolPotential` in `tmol/score/sol/potentials/sol.hh`
under `tmol::score::sol::potentials` and add this row to `_TERMS`.

```python
"sol": TermSpec("SolEnergyTerm", 2, ("fa_sol",), LJLK_PAIR, kernel="SolPotential"),
```

The term key determines the potential's header and C++ namespace.
The layout selects the chemistry, parameter tables and neighbor search.
Use `CHARGE_PAIR` for partial charges and electrostatic bond paths.

List one name in `channels` for each output, in kernel order. Implement
`evaluate<Derivatives, Real>(distance, separation, first, second, globals)`
with the layout's atom parameters. Return an `AtomPairResult` with
energies and, when requested, derivatives with respect to distance in
the declared channel order. The shared traversal handles the cutoff,
excludes paths shorter than four bonds, applies backward weights and
converts radial derivatives to Cartesian gradients. The potential owns
any further separation weighting and atom eligibility rules.

Only the original LJ/LK and electrostatic terms use their fused shortcut.

#### Hydrogen bonds

Use `HBOND_PAIR` for one channel over the existing donor and acceptor
types. Set `kernel` to the name of the potential template in
`tmol/score/hbond/potentials/hbond.hh`. Follow `hbond_score<Real, Int>`
for the energy (`V`) and energy with derivatives (`V_dV`). The traversal
finds the donor, hydrogen, acceptor and two base atoms and distributes
the five Cartesian derivatives. Both frontends reuse the hydrogen-bond
tables, base indices, neighbor cutoff and sparse rotamer search.

#### Water-mediated pairs

Use `WATER_PAIR` for four channels over LK-Ball's polar atoms and
generated waters. Set `kernel` to the template name in `tmol/score/lk_ball/potentials/lk_ball.hh`.
Follow `lk_ball_score<Real, MAX_WATER>` for the four energies (`V`)
and weighted energy and gradients (`weighted_dV`). Return derivatives
for both atoms and both sets of water positions. The shared traversal
generates the waters and propagates those derivatives to the atoms
that define each water. The same potential handles block pairs and
sparse rotamers.

#### Bonded and single-channel connection scores

In the same `TermSpec` row, set `kernel` to the C++ type in
`tmol::kernels` and `native` to a `NativeScore` with the family and
preparation class relative to `tmol_core.scoring`. For example, generic
bonded scoring pairs `kernel="GenBonded"` with
`NativeScore("bonded", "genbonded.GenBondedPreparation")`. Connection terms
use their term key for the pose symbol unless `pose_name` overrides it.

For bonded terms, `prepare_native(pbt)` returns a tuple of host arrays.
The adapters supply the connection paths. The native type declares the
table and channel counts, accumulation policy and table binder. See
`GenBonded` for the native side.

For connections, `prepare_native(pbt)` returns named arrays. Use
`native_inputs` to place shared topology arrays in kernel order and
`validate` for chemistry checks. Match the identity row count, mobility
mask and gradient requirements to the native type. For example, disulfide
uses two identity rows and a forward gradient buffer. Metal coordination
uses three rows and accepts a mobility mask.

All connection scores start with the connection table. Block types come
from the common pose or rotamer inputs.

For terms that support `movable_blocks`, share the native dependency check
between whole-pose and block-pair scoring. A torsion can depend on a movable
neighbor even if both blocks in its output pair are frozen. Compare the sum
of the block pairs with `include_frozen_energy=False` on the whole-pose scorer.

For a bonded or connection term, an optional `applies(types, indices)`
method receives the palette and the current block type indices as a NumPy
array. Return false when the term is zero for this pose. Whole-pose and
block-pair scoring preserve its output channels and return zero coordinate
gradients, even if it is the only term. Packing considers the full rotamer
set because a substitution can activate the term.

For configurable bonded or connection tables, declare the option names
in `TermSpec.options`. Implement `set_options` on your `PalettePreparation`
subclass and store the resolved values in `self.preparation_settings` as
a tuple of immutable scalars. Both frontends include this tuple in their
table and pose cache keys. For example, a term with an optional energy
shift can use the following method.

```python
def set_options(self, options):
    self.shift = float(options.get("shift", 0.0))
    self.preparation_settings = (self.shift,)
```

`bind_score_terms` supplies the public classes. Existing Torch overrides
preserve annotation identity and mutable parameters. A new execution
family needs an adapter for its calling convention.

[Tensor modules and plans](workflows/tensor_energy.md) use the same registry.
`tmol_core/scoring/score_record.py` derives the portable topology and shared
tables from each execution pattern. A new term using an existing pattern
works alongside fused terms. Only a change to fusion requires updating the
fixed layout in `tmol_core/scoring/plan.py`. The shared `test_individual_native_module`
in `tests/scientific/test_shared_tensor_energy_store.py` compares each registered
native term's energy and coordinate gradient with its portable module.
It selects a test structure by preparation class. If your new preparation
needs chemistry absent from the default ubiquitin fragment, add a case
that exercises the term.

Rebuild both native extensions and run the stock term contract in
`tests/scientific/test_scoring_and_ad.py` on both frontends. Check the
new term against independent energies and gradients, including empty
inputs and asymmetric block-pair weights.

### Which scoring paths share the math?

The two frontends use the same CPU/CUDA energies and first coordinate
derivatives for the 25 channels in `beta2016.sfxn`. Reference energies come
from `tmol_core/scoring/ref.py`.

For nucleic-acid torsions, both frontends use the native kernel for
whole-pose energies and first coordinate derivatives. Torch also uses it
with one row per block or rotamer. Scoring, packing, minimization and
FastRelax need at most first derivatives.

Keep the array reference in `tmol_core/scoring/na_torsion_reference.py`
and the native potential in sync. The reference takes the same topology
and tables. Both samplers use its sugar-pucker weights. Torch uses it for
trainable tables, devices without a native kernel, and higher derivatives
when differentiating block-pair or rotamer scores with `create_graph=True`.
The native whole-pose path is first-order on both frontends. JAX treats the
tables as constants there. Tests compare the reference with native energies
and gradients, and check a Torch Hessian-vector product against finite
differences of native gradients.

For a built-in constraint, define the formula and declare its atom and
parameter counts in `tmol_core/scoring/constraints.py`. Both frontends inherit
`ConstraintFunctions`. For example, `harmonic_angle` takes three atoms, with
the second at the vertex, and a target and standard deviation in radians.
A collapsed arm gives zero angle and zero coordinate derivative.

Add a [shared scientific test](#writing-a-shared-test) for a new term. Run
`pytest tests/scientific/test_scoring_and_ad.py` to check the stock terms,
energies and gradients on the available backends.

## Changing FastRelax

Edit the default samplers, weight schedule, minimizer settings and per-pose
acceptance in `tmol_core/relax.py`. The pose selects the backend even inside
a different `tmol.use_backend(...)` scope. The frontend adapters supply
packing random streams, synchronization and optimizer execution. Test
changes with `tests/scientific/test_kinematics_and_optimization.py` and
`tests/scientific/test_runtime_and_switching.py`.

## Core invariants

- Shared C++/CUDA kernels accept typed views (`TView`) and caller-owned
  workspaces. The Torch and JAX adapters live in `tmol/backends/torch/` and
  `tmol/backends/jax/`. See the [kernel guide](style_guide.md#native-kernels-and-backend-architecture)
  for the directory layout and review checks.
- **Chemistry & parameter identity**: Parameter lookup, missing-parameter
  validation, reference-energy float64 accumulation, Dunbrack log-probability
  prefiltering, and `atan2` torsions are shared so both frontends see the same
  chemical semantics.
- **Differentiable optH & Atom37**: `tmol_core.io.optimize_hydrogens` shares
  proton-chi masks, UAD resolution, missing-heavy-atom diagnostics, and dihedral
  planning; both frontends rebuild moved hydrogens through the same native
  `gen_pose_leaf_atoms` + hydrogen-completion kernels.
- **Torch-free JAX execution**: Plain PDB loading (`pose_stack_from_pdb`),
  polymer sequence construction (`extended_pose_stack_from_sequences`) and
  `TMOL_BACKEND=jax` import neither `torch` nor `atomworks`.
  Full mmCIF/AtomWorks preparation uses `biotite==2.0.0` and
  `atomworks>=3.1.2`. AtomWorks can import PyTorch if it is installed.
- **Bounded host caches**: `PreparationCache(max_entries=32)` retains prepared
  host metadata under weak source identity without owning device synchronization.

## Building and testing

The [PyTorch installation guide](installation.md#build-from-source) covers the core
and root package. The [JAX guide](jax.md#install) covers both JAX-only and
combined environments. Both builds use `scripts/build_packages.py` to stage
the same core package.

## Writing a shared test

Put scientific checks under `tests/scientific/`. Each pytest case runs on
every selected frontend and device. Request `api` for the active frontend and
`default_database` for its parameter database. For example, this check runs
unchanged on PyTorch and JAX.

```python
def test_rama_weight(api, default_database, device):
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.rama, 0.5)
    assert float(score.get_weight(api.ScoreType.rama)) == 0.5
```

Tests without fixture arguments also run on each backend. Resolve
`tmol_core.backend.get_backend()` inside helpers so they follow the active
frontend. Put shared setup in fixtures or helper modules instead of importing
one test file from another. For direct calls into core conformer generation,
request the `conformer_execution` fixture. Under `tests/scientific/io/`,
`build_context(atoms, **options)` prepares a reusable context on the selected
device. Use `build_pose(atoms, context=context)` to build a pose on that
device with hydrogen optimization off by default.

For array or gradient checks, request `backend`. Use `backend.array(values)`
to place inputs on the selected device, `backend.numpy(value)` to compare
results and `backend.score_and_grad(pose, score)` to get NumPy energies and
coordinate gradients. Pass renderer options such as `movable_blocks=mask`
to the same helper. The term regression tests in
`tests/scientific/test_term_baselines.py` use the same reference files for
both frontends. Keep framework imports and autodiff details in
`tests/scientific/execution.py`.

```bash
pytest tests/core tests/scientific --backend torch
pytest tests/core tests/scientific --backend jax
pytest tests/core tests/scientific --backend torch-cpu,jax-cpu -v
```

The default matrix includes `torch-cpu`, `torch-cuda`, `torch-mps`, `jax-cpu`
and `jax-cuda`. Unavailable runtimes and devices skip. Metal uses CPU tensors
with offload enabled. The command-line option overrides `TMOL_TEST_BACKENDS`.
Use `--collect-only -q` to inspect case IDs and `-rs` to see skipped cases.

Use `@pytest.mark.jax_only` for JAX internals such as JIT tracing and
`@pytest.mark.cross_backend` for comparisons that load both frameworks in
one test. Comparisons run once when both frameworks are selected. Keep
PyTorch internals in `tmol/tests/`, host-only tests in `tests/core/` and
packaging checks in `tests/release/`. A JAX-only selection excludes the
Torch suite from repository-wide discovery.

In a source checkout, `pytest tests/native` checks shared kernel headers,
dispatch limits and scalar interpolation without either frontend. Building
the native probes uses a C++17 compiler and the `pybind11` headers from the
development dependencies.
Keep probes that need Torch headers in
`tmol/tests/utility/test_cpp_extension.py`. Installed wheels omit the
source-tree probes.

Core code is BSD-3-Clause; vendored PySMILES retains Apache-2.0 attribution.
