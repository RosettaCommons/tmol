TMol documentation
==================

.. container:: tmol-lead

   TMol provides all-atom scoring, packing, minimization, and FastRelax in
   PyTorch and JAX, plus ligand docking in PyTorch. Run batches on CPU or CUDA
   and differentiate scores with respect to atom coordinates. On Apple silicon,
   PyTorch can offload work to Metal.

Choose a frontend and device in :doc:`installation`.
Start with the :doc:`PyTorch quickstart <quickstart>` or the :doc:`JAX guide <jax>`
to load, score, pack, and relax a protein.
For preparation without a framework or native execution of prepared inputs,
see :doc:`shared_core`.
For fixed-topology heavy-atom scoring datasets and preprocessing recipes, see
:doc:`Fixed-topology energy batches <workflows/tensor_energy>` and
:doc:`Reusing OptH preparation <workflows/prepared_opth>`.
For ligand placement and pocket refinement, see :doc:`Ligand docking <workflows/ligand_docking>`.
Explore the :doc:`Glossary <terminology>` for visual explanations, or try the
:doc:`score playground <playground>` without installing anything.
The tutorials contain runnable notebooks for more detailed workflows.
For methods and benchmarks, see the `TMol manuscript (arXiv:2611.21857) <https://arxiv.org/abs/2611.21857>`_.

.. toctree::
   :maxdepth: 1

   Installation <installation>
   Quickstart <quickstart>
   JAX frontend <jax>
   Shared core <shared_core>
   Glossary <terminology>
   Tutorials <examples_index>
   API reference <api_reference>
   Contributing <contributor_guide>
   Release notes <release_notes/index>
