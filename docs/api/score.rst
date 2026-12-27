Scoring
-------

Use :func:`tmol.beta2016_score_function` for the standard configured score
function, or construct :class:`tmol.ScoreFunction` and set individual
:class:`tmol.ScoreType` weights. These, and
:func:`tmol.calculate_fragment_interactions`, are imported from the top-level
package and documented in :doc:`top_level`. The energy-term classes,
constraint helpers, and :class:`tmol.score.ScoreTermFactory` exported by
:mod:`tmol.score` are documented in :doc:`score_terms`.

.. automodule:: tmol.score

Precompiled Tensor Energy Plans & Stores
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

See :doc:`../workflows/tensor_energy` for runnable examples.

.. autofunction:: tmol.score.render_leaf_atom_module
.. autofunction:: tmol.score.render_opt_h_module
.. autofunction:: tmol.score.render_scoring_module

.. autoclass:: tmol.score.TensorModule
   :members: load, save, to
   :inherited-members:

.. autoclass:: tmol.score.EnergyTensorStore
   :members:
   :inherited-members:

.. autoclass:: tmol.score.EnergyTensorPlan
   :members:
   :inherited-members:

.. autoclass:: tmol.score.BoundEnergyTensors
   :members:
   :inherited-members:

.. autoclass:: tmol.score.ScoringTensorParameters
   :members:
   :inherited-members:

Rigid-receptor grid scoring
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. automodule:: tmol.score.gridscore
   :members:
   :imported-members:
   :show-inheritance:
