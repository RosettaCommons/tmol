Live ligand scoring reuses weights across batches and evaluates energies and gradients together when every term supports it. Receptor grids reuse the same atom-type parameters as whole-pose scoring and avoid computing desolvation twice when LK-Ball is enabled.

Tensor plans now place hydrogens from one neighbor table in a fixed order. Rebuild plans and stores created with earlier development versions.
