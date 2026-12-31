# TMol for JAX

`tmol-jax` provides molecular scoring, coordinate gradients, minimization,
rotamer packing and FastRelax. The frontend requires matching versions of
`tmol-core` and `tmol-jax-native`. Install `tmol-jax` for CPU or choose
`tmol-jax[cu12]` or `tmol-jax[cu13]` for CUDA. The shared runtime,
matching adapters and JAX dependencies are selected automatically.

Follow the [JAX guide](https://rosettacommons.github.io/tmol/latest/jax.html#install)
to build from source and score a structure. Core supplies the default
tables. Both building and running the JAX packages work without PyTorch.
