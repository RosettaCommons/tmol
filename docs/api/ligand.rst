Ligands
-------

Ligand detection, preparation, parameter I/O, and fragmentation are available
from the public :mod:`tmol.ligand` package. :class:`tmol.LigandFragmentDefinition`
and :func:`tmol.recombine_fragmented_ligands` are imported from the top-level
package and documented in :doc:`top_level`.

An attachment whose atom mapping does not match its patched residue raises
:class:`tmol.ligand.AttachmentMappingError`, a subclass of :class:`ValueError`.
Callers can catch this specific error without inspecting a traceback.

.. automodule:: tmol.ligand
   :members:
   :imported-members:
   :show-inheritance:
