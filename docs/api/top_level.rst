Top-level API
=============

The most common TMol objects and workflows are imported directly from the
top-level package, for example ``from tmol import PoseStack``. They are
documented in full on this page. More specialized functionality is exported by
the sub-packages documented in the other API pages, such as :mod:`tmol.io`,
:mod:`tmol.pose`, and :mod:`tmol.score`.

Core objects
------------

.. currentmodule:: tmol

.. autosummary::
   :nosignatures:

   CanonicalOrdering
   CartesianMoveMap
   CartesianRelaxMinimizer
   ConstraintSet
   EdgeType
   FoldForest
   KinematicRelaxMinimizer
   LigandFragmentDefinition
   MoveMap
   PDBInfo
   PackedBlockTypes
   PackerPalette
   PackerTask
   ParameterDatabase
   PatchedChemicalDatabase
   PoseStack
   PoseStackBuilder
   ScoreFunction
   ScoreType

Structure input, output, and visualization
------------------------------------------

.. autosummary::
   :nosignatures:

   atom_array_from_file
   atom_array_from_pose_stack
   extended_pose_stack_from_sequences
   file_from_atom_array
   file_from_pose_stack
   overlay_view
   pose_stack_from_atom_array
   pose_stack_from_file
   selection_gallery
   switchable_view
   view

Pose queries and editing
------------------------

.. autosummary::
   :nosignatures:

   atom_for_residue_label
   block_for_residue_label
   blocks_for_residue_labels
   constraint_atoms_for_labels
   get_ligand_mask
   get_sequence
   get_torsion_names
   mutate_residue
   mutate_to_sequence
   recombine_fragmented_ligands
   redetect_metal_coordination

Scoring, packing, and optimization
----------------------------------

.. autosummary::
   :nosignatures:

   beta2016_score_function
   calculate_fragment_interactions
   fast_relax
   pack_rotamers
   run_cart_min
   run_kin_min

Environment
-----------

.. autosummary::
   :nosignatures:

   active_backend
   available_backends
   get_backend
   has_cuda
   set_backend
   use_backend

Reference
---------

.. automodule:: tmol
   :members:
   :imported-members:
   :inherited-members: Enum, int, Generic
   :exclude-members: native_arguments, scoring_sources, configured_terms, update_term_membership, BoundEnergyTensors, EnergyTensorPlan, EnergyTensorStore, RelaxMinimizer, ScoringTensorParameters, atom37_slot_map_for_ordering, atom_label, atomworks_from_pose_stack, build_context_from_atom_array, get_named_torsions, get_polymer_type_mask, metal_blocks, pose_stack_from_atom37, pose_stack_from_atom37_and_topology, pose_stack_from_canonical_aa_atom37, prepare_atom37_pose_builder, residue_label, set_named_torsions
   :show-inheritance:
