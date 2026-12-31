# TMol for JAX

`tmol-jax` provides molecular scoring, coordinate gradients, minimization,
rotamer packing and FastRelax. The frontend requires matching versions of
`tmol-core` and `tmol-jax-native`. In a split wheelhouse the `cu12` and
`cu13` extras add the matching CUDA adapter and JAX dependencies.

Follow the [JAX guide](https://rosettacommons.github.io/tmol/latest/jax.html#install)
to build all three wheels and score a structure. Core supplies the default
tables. Both building and running the JAX packages work without PyTorch.
