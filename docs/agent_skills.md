# Agent skills

The `skills/` directory contains instructions for coding agents. Each
`SKILL.md` covers one task and links to the corresponding docs and APIs.

| Skill | Use it for |
| --- | --- |
| `tmol-setup` | Select a wheel or source/JIT install for PyTorch or JAX, verify CPU/CUDA support, and diagnose extension loading. |
| `tmol-score` | Load a structure, render a scorer in PyTorch or JAX, inspect terms, compute gradients, precompile `EnergyTensorPlan`/`EnergyTensorStore` batches, and choose CPU or CUDA execution. |
| `tmol-pack-relax` | Configure repacking or design, reuse `PreparedOptHTask`, dock ligands with `tmol.dock`, minimize coordinates, and run FastRelax with bounded CPU/GPU memory. |
| `tmol-develop` | Build extensions, run focused CPU/CUDA tests, profile kernels, and prepare a reviewable performance change. |

## Install or vendor a skill

Install a skill from GitHub or copy `skills/<name>/` into your agent's skill
search path. See
[`skills/README.md`](https://github.com/RosettaCommons/tmol/tree/master/skills) for the
catalog and artifact conventions.

Skills do not authorize external jobs, compute spending, pushes, or merges;
those require user authorization.
