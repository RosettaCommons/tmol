# Packing

Start with a prepared `PoseStack` and a score function from the same parameter database.

Fixed-sequence repacking changes conformations while preserving block identities.
Create a `PackerTask`, restrict it to repacking, and attach samplers. Pass
`ParameterDatabase.get_default()` for canonical proteins or
`context.parameter_database` when the pose includes prepared ligands:

```python
from tmol import ParameterDatabase, PackerPalette, PackerTask, pack_rotamers
from tmol.pack import (
    FixedAAChiSampler,
    IncludeCurrentSampler,
    create_dunbrack_sampler_from_database,
)

param_db = ParameterDatabase.get_default()  # or context.parameter_database for ligands
task = PackerTask(pose_stack, PackerPalette())
task.restrict_to_repacking()
task.add_conformer_sampler(
    create_dunbrack_sampler_from_database(param_db, device=pose_stack.device)
)
task.add_conformer_sampler(FixedAAChiSampler())
task.add_conformer_sampler(IncludeCurrentSampler())

packed_pose_stack = pack_rotamers(pose_stack, sfxn, task)
```

For repeated hydrogen optimization (`OptH`) on changing coordinates with a fixed
topology, use {doc}`PreparedOptHTask <prepared_opth>` to skip rebuilding topology
setup on every call.

To keep a subset of residues fixed, build a boolean block mask and disable
packing for those blocks:

```python
task.disable_packing_by_block_mask(fixed_block_mask)
```

For mutation or design, construct a task with the allowed identities instead
of calling `restrict_to_repacking()`. Construct the masks explicitly.
See {ref}`FastRelax </tutorial/01_tmol_tutorial.ipynb#2.-scoring-and-optimization>`
to combine packing with minimization, or {doc}`DNA/RNA <nucleic_acids>` for
nucleic-acid samplers.

## Reproducible packing

Keep the seed, batch order, annealing device and thread count fixed.
The CPU annealer uses a single trajectory below eight threads. With eight
or more, it runs multiple trajectories and keeps the best candidates at
each stage. The same seed can give different results across that boundary.

PyTorch uses `torch.get_num_threads()`. JAX uses the host CPU count capped by
`OMP_NUM_THREADS` when set. To compare the two, set `OMP_NUM_THREADS` before
starting Python and confirm the PyTorch thread count matches. On Apple
Silicon, set `TMOL_MPS_OFFLOAD=0` to keep PyTorch annealing on the CPU.

CUDA's streaming interaction graph accumulates float32 score contributions in
float64 scratch tables, then rounds once to the float32 tables consumed by the
annealer. This reduces scheduling-dependent summation errors that can change
nearly tied hydrogen assignments. Score terms, candidate conformers, annealing
trajectories and RNG behavior are unchanged. The accumulation scratch uses twice
the bytes of float32 graph energies; sparse score layouts remain streamed one
at a time. A seed alone does not guarantee identical results across devices or
different numerical implementations.

## Native side-chain sampling and rotamers from NumPy

The private CPU interface below uses matching `tmol-core` and `tmol-native`
builds. It runs without Torch or JAX. From a checkout, prepare a repacking
task once and supply coordinates in the same atom order, shape and dtype.

```python
from tmol_core._native import Host
from tmol_core.database import ParameterDatabase
from tmol_core.io._host import prepare_pose
from tmol_core.pack._host import PreparedDunbrackSampler

host = Host()
db = ParameterDatabase.get_default()
pose = prepare_pose("tmol/tests/data/pdb/1ubq.pdb", db, host)
sampler = PreparedDunbrackSampler(pose, db, host)
samples = sampler.sample(pose.coords)
residues = sampler.rows.cons_bt_block[samples.owners]
angles = samples.chi[samples.defining_atoms >= 0]  # radians

# To sample and build Cartesian coordinates in one call
rotamers = sampler.build_rotamers(pose.coords)
xyz = rotamers.coords  # packed [atom, 3] in Angstroms
offsets = rotamers.coord_offset_for_rot
```

An optional boolean `block_mask` shaped like `pose.block_type_ind` selects
residues at preparation time. Each call recomputes backbone-dependent chi
samples. Counts refer to task choices, including unsampled choices.
`samples.owners` maps each conformer to a choice. The number of conformers
can change with the coordinates.

This path accepts unpadded host poses and uses the default Dunbrack
repacking policy. Use `sample` for angles alone or `build_rotamers` for
coordinates and NumPy indices. The latter keeps one copy of the input
coordinates at each masked or unsampled residue. It reuses the native
backbone transfer, torsion correction and kinematics kernels that run in
the CPU adapters.

To repack a structure, run the sampler, score the resulting rotamers with
beta2016 and anneal in one call. Use the returned pose for subsequent scoring.
Repacking can select another histidine tautomer and change the atom layout.

```python
from tmol_core._host_relax import fast_relax
from tmol_core._native import CpuPlan
from tmol_core.scoring._host import prepare_score

packed = sampler.pack(pose.coords, seed=12, include_current=True)
relaxed = fast_relax(packed, db, host, seed=12, num_repeats=1, max_iter=20)
with CpuPlan(host, prepare_score(relaxed, db, host)) as score:
    energy, gradient = score.value_and_grad(relaxed.coords)
```

The private host path uses unpadded float32 poses and supports repacking
with Dunbrack and optional input conformations. Small jobs and jobs with
`bump_check=True` use a complete sparse energy table. For larger unpruned
jobs the sampler automatically streams spatial candidates and scores into
the native interaction graph. The score pages are bounded. The prepared
bonded topology, coordinates and final graph still scale with the input.

Cartesian relaxation takes one pose, uses the shared FastRelax
schedule and runs strong-Wolfe L-BFGS. The minimizer and sampler choices
can lead to different endpoints from the frontend defaults. For design,
constraints or kinematic minimization, use a frontend.
Pass `offload=False` to keep the corresponding operation on CPU.

## Native packing from sparse energies

The private C++17 example in `tests/native/anneal_consumer.cpp` starts with
1UBQ one- and two-body rotamer energies computed by the NumPy host workflow.
It builds the interaction
graph, runs seeded annealing twice, maps assignments to the original residues,
and independently sums the selected sparse entries. It checks both the full
and bump-pruned graph. Rotamer generation and coordinate imposition are
outside this example.

Run these commands from one source checkout with the matching core
dependencies installed. The executable runs without Python, Torch or JAX.

```bash
cmake -S native -B build/pack -DCMAKE_BUILD_TYPE=Release \
  -DTMOL_PACK_FIXTURE="$PWD/build/pack/1ubq.bin"
cmake --build build/pack --target anneal_consumer
ext=so
if [ "$(uname)" = Darwin ]; then ext=dylib; fi
PYTHONPATH=. python tests/native/prepare_fixture.py build/pack/score.bin \
  --library "build/pack/libtmol_plan.$ext" --packing build/pack/1ubq.bin
ctest --test-dir build/pack -R 'prepared_annealing|packing_1ubq' -V
```

For CUDA, reuse the exported file in a separate build directory with
`-DTMOL_PLAN_CUDA=ON` and
your GPU architecture, for example `-DCMAKE_CUDA_ARCHITECTURES=86`.
The example uploads the inputs once per graph and uses a nondefault stream.

For custom callers, `PackingLayout` in `native/packing.hh` takes counts in
pose-major block order. Each column of the `int32[3, N]` sparse indices is
`(pose, left_rotamer, right_rotamer)`, with zero-based global rotamer IDs
and one `float32` energy per column. Diagonal entries supply one-body energies.
Supply each pair once. Place all eight input arrays on the selected device,
then construct `PreparedPacking` once and reuse it for different seeds. CPU
uses one 64-bit seed and CUDA uses three phase seeds per run or per pose.
Keep buffers alive on the same stream until their last use. Build the client
and runtime from the same revision.

For example, given host `TensorRef` values for the indices, energies and seed,
the CPU call is

```cpp
using namespace tmol::kernels;
PackingLayout layout(1, counts);
auto inputs = layout.inputs(indices, energies);
PreparedPacking<Device::CPU> graph({inputs.data(), inputs.size()}, 16);
auto [scores, assignments] = graph.anneal(seed);
```

On Apple silicon with macOS 15 or newer, `graph.anneal(seed, 128, true)`
requests the native Metal annealer for 128 initial trajectories. The graph,
seed and outputs stay in host memory. The runtime keeps the working
assignments on the GPU between rounds. CPU and Metal use different proposal
streams, so a fixed seed gives reproducibility within a schedule.

Assignments are local to the retained rotamers of each variable residue.
Include `graph.table.background` when reporting total energies. The example
uses the retained offsets, inverse rotamer map and fixed assignments to
recover the original rotamer IDs.

## Examples and reference

{ref}`Scoring and optimization tutorial </tutorial/01_tmol_tutorial.ipynb#2.-scoring-and-optimization>` · {ref}`Packer extensions </tutorial/01_tmol_tutorial.ipynb#8.-advanced-topics>` · {doc}`Packing API </api/pack>`
