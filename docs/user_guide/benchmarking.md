# Benchmarking

Use the developer harness to measure implementation regressions. For application
throughput, batch size, and memory use, see {doc}`GPU batching
</workflows/gpu_batching>`. Both require a {doc}`development installation
<development>`.

## Run benchmarks

Use `dev/bin/benchmark` with pytest selectors:

```bash
dev/bin/benchmark tmol/tests/score -k cuda-full-lk_ball
```

The wrapper enables pytest benchmarks, prints a summary, and writes JSON results
under `dev/benchmark/`.

## Compare Torch and JAX

For release qualification, build embedded and linked adapters from the
same revision with the same compiler, architecture list and framework
versions. Use a reserved device, identical thread counts and the same
saved coordinates. Alternate builds in separate processes at least three
times. Save each run of `benchmark_scoring.py --shared-api` to a separate
log. Choose a tolerance from repeat measurements of the control before
running the comparison. For example, with a 5% noise allowance, run

```bash
python scripts/check_runtime_benchmarks.py --reference embedded-*.log \
    --candidate linked-*.log --tolerance-percent 5
```

Run this separately for each frontend and device. It fails on unmatched
cases or increases in median latency or reported peak memory beyond the
allowance. Inspect every slowdown and rerun outliers before promoting a
target. Include CUDA graph replay and the separate preparation, packing,
minimization and FastRelax benchmarks in the qualification run.

From the checkout root, use each frontend's Python environment on the same
device. The first run saves a single pose's coordinates, energy and gradient.
The second scores those coordinates and checks every batch member against
the saved results. The default input is `1ubq` with hydrogen optimization off.

```bash
python scripts/benchmark_scoring.py torch-cuda --save-reference /tmp/ubq.npz
JAX_ENABLE_X64=true python scripts/benchmark_scoring.py jax-cuda --reference /tmp/ubq.npz
```

Use `torch-cpu`, `torch-mps`, `jax-cpu` or `jax-mps` for local
measurements. Set `OMP_NUM_THREADS` before launching Torch. Choose the input
with `--pdb` and the batch sizes with `--batches 1 8 32`.
The MPS choices use CPU arrays and request Metal offload. With the native
runtime the benchmark verifies actual command submissions before timing.

Each row reports median batch latency, interquartile range and poses per
second over 50 synchronized calls after 10 warmups. Rendering and compilation
are outside the timer. Torch CUDA graph replay has its own row. Torch reports
the additional peak allocation of a warmed CUDA call. JAX reports the device
allocator's process peak including setup when available. These memory figures
have different scopes.

## Compare FastRelax outcomes

Score the input and every relaxed structure with the same full weights.
Different score functions can give different energy decreases even for
identical coordinates.

```bash
python scripts/benchmark_scoring.py torch-cpu --pdb start.pdb --relaxed run1.pdb run2.pdb
```

This reports the initial and final beta2016 energies for each run and the
mean decrease (initial minus final). The command checks residue names,
chain layout and inter-residue connections, including disulfides. It renders
each structure separately so that repacked residue variants use the correct
topology. It disables hydrogen optimization.

For repeatable inputs, set `ligand_seed` when generating ligand conformers and
`packer_seed` when loading a pose with missing atoms or optimizing hydrogens.
The `seed` passed to `pack_rotamers()` or `fast_relax()` controls the subsequent
search. Keep the schedule and score weights fixed.

To compare scoring across devices, evaluate the same complete coordinates
on both devices before PDB rounding. Independent packing runs can choose
different hydrogen orientations even with the same seed.

## JAX packing adapter builds

Record the native adapter's source revision alongside the JAX frontend version.
[Rebuild `tmol-jax-native` with the frontend](../jax.md#install). ABI 17
unifies all whole-pose plan modalities (disulfide, metal coordination,
nucleic-acid torsions, and constraints), resolves named torsions through the
exact KinForest central-bond invariant in `create_minimizer_map`, and uses the
shared dihedral plane taper, compact inter-block generic bonded lookups, and
hybrid CUDA kinematic scans. It retains the shared LJ/LK and electrostatics
table order with Torch, selected hydrogen coordinates, batched finiteness
checks, per-pose seeds for CUDA annealing, sparse mobility masks, eager packing
and paging, and support for double-precision accumulation buffers larger than
2 GiB in FastRelax.

## Compare revisions

`dev/bin/compare_benchmark` compares benchmark results across revisions. Put
pytest arguments first, then revisions after `--`.

```bash
dev/bin/compare_benchmark tmol/tests/score -k cuda-full-lk_ball -- origin/master
```

The meta-revision `TREE` means the current working tree:

```bash
dev/bin/compare_benchmark tmol/tests/score -k cuda-full-lk_ball -- TREE HEAD
```

Run the wrapper from an activated development environment with the required
build dependencies, PyTorch, and `tmol[dev]` dependencies installed. Each revision
gets an isolated source checkout, virtual environment, native build, and JIT
cache. Installed dependencies are shared from the calling environment, but its
editable-install hooks are not loaded. Dependency changes between revisions
therefore require a separate matched dependency environment.

`TREE` includes staged and unstaged tracked edits, tracked deletions, and
non-ignored untracked files. Ignored build products are excluded. The caller's
branch, index, local changes, and stash are never modified. Revisions run in the
requested order; reverse the order on a second run to check for machine drift.
Without revision arguments the comparison is `TREE HEAD`; one revision argument
compares `TREE` with that revision.

The tool prints a results directory containing per-revision JSON, build/test
logs, a source manifest, and `comparison.txt`. These files remain available after
failure; temporary source checkouts and environments are removed. Choose a new
output directory with `--benchmark-outdir` before the pytest selectors:

```bash
dev/bin/compare_benchmark --benchmark-outdir /tmp/tmol-comparison \
  tmol/tests/score -k cuda-full-lk_ball -- TREE HEAD
```

Build and test failures, including runs with no recorded benchmark samples,
stop the comparison with a nonzero exit status. The manifest records commit IDs
and a digest of `TREE` edits; logs include the installed dependencies and PyTorch build configuration. Keep input, dtype,
thread counts, device, and benchmark settings fixed between revisions. CUDA
benchmarks must warm up and synchronize timed work. These rebuilds can take
substantial time; use the ordinary benchmark wrapper for repeated runs of an
already-built checkout.

Ancillary benchmark plots live near the tests as `_plot_*.py` scripts.

## Profiling

`dev/bin/profile_benchmark` runs a short pytest benchmark under Nsight Systems
by default:

```bash
dev/bin/profile_benchmark --output profile/ljlk \
  tmol/tests/score -k cuda-full-ljlk
```

Use Nsight Compute when kernel-level counters are needed; arguments after `--`
are forwarded to the profiler:

```bash
dev/bin/profile_benchmark --tool ncu --output profile/ljlk-kernels \
  tmol/tests/score -k cuda-forward-ljlk-100 -- \
  --kernel-name regex:ljlk --launch-count 20
```

The output prefix defaults to `dev/profile/<host>/<UTC timestamp>`. Keep pytest
selectors narrow: profiling every parametrized benchmark produces a very large
trace and makes hardware-counter collection unnecessarily slow. If the wrapper
is not launched from the development environment, pass its interpreter with
`--python /path/to/venv/bin/python` or set `TMOL_PROFILE_PYTHON`.
