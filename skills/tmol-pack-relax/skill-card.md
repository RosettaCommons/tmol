# Skill Card

## Description

`tmol-pack-relax` configures side-chain/nucleic conformer sampling, reusable
OptH (`PreparedOptHTask`), coordinate or kinematic minimization, constraints,
ligand docking (`tmol.dock`), and FastRelax while keeping large CPU or CUDA
packing workloads within bounded native work units.

## Owner and license

TMol maintainers. BSD-3-Clause; see the repository `LICENSE`.

## Requirements

A working TMol installation, a prepared `PoseStack`, and a score function made
from the same parameter database. CUDA is optional.

## Risks and mitigations

- Repacking and design have different identity semantics. The skill never treats
  `restrict_to_repacking()` as a design task.
- Packing can change topology, invalidating a rendered scorer. The skill requires
  rerendering after layout changes.
- Large batches can exceed memory or native dispatch limits. The skill relies on
  automatic chunking, permits a lower explicit bound, and retains checked native
  failures.
- Energy can plateau with a large gradient. Check the mobile gradient and
  verify the reference geometry of repaired ligands.
- Relax is stochastic and scores are modeling objectives, not experimental
  validation. The skill seeds regression runs and reports that limitation.

## References and output

References: `docs/workflows/packing.md`, `docs/workflows/prepared_opth.md`,
`docs/workflows/ligand_docking.md`, `docs/user_guide/optimization.md`,
`docs/workflows/nucleic_acids.md`, `docs/api/pack.rst`, and `docs/api/relax.rst`.

Output: a new packed, docked, minimized, or relaxed `PoseStack`, plus validation
of task masks, finite coordinates/scores, and relevant memory/timing metadata.

## Skill version

1.3.0 (2026-12)
