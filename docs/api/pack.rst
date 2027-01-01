Packing
-------

Packing tasks select which blocks may repack or design. Rotamer samplers define
the conformations considered by the packer. :class:`tmol.PackerTask`,
:class:`tmol.PackerPalette`, and :func:`tmol.pack_rotamers` are imported from
the top-level package and documented in :doc:`top_level`. The samplers,
rotamer construction, :class:`tmol.pack.SetPackerTask`, and
:class:`tmol.pack.PreparedOptHTask` are exported by :mod:`tmol.pack`.

.. automodule:: tmol.pack
   :members:
   :imported-members:
   :inherited-members:
   :show-inheritance:
   :exclude-members: PackerPalette, PackerTask, pack_rotamers, mutate_residue, mutate_to_sequence
