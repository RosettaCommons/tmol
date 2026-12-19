# TMol for JAX

`tmol-jax` provides molecular scoring, coordinate gradients, minimization,
rotamer packing and FastRelax. Install matching versions of `tmol-core`,
`tmol-jax` and `tmol-jax-native` for CPU or CUDA scoring.

Follow the [JAX guide](https://rosettacommons.github.io/tmol/latest/jax.html#install)
to build all three wheels and score a structure. Exporting the parameter tables
requires PyTorch. The installed JAX packages run without it.
