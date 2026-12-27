Tutorials
=========

Choose a notebook
-----------------

- **TMol How-To Guide** covers loading structures, scoring, packing,
  minimization, metals and nucleic acids, ligands and noncanonical amino acids,
  selections, constraints, advanced kinematics, differentiable loss, and ligand
  docking.
  `Open the guide in Colab <https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/tutorial/01_tmol_tutorial.ipynb>`_.
- **Model inputs** shows how to score predicted coordinates and pass gradients
  back to your model. See :doc:`model_inputs` or
  `open the model example in Colab <https://colab.research.google.com/github/RosettaCommons/tmol/blob/master/docs/model_input_example.ipynb>`_.

In Colab, choose **Runtime → Change runtime type → GPU**, then **Run all**.
The setup cell installs a published TMol wheel matching the runtime's PyTorch
CUDA version and downloads example data. Some examples also fetch live
structures from the Protein Data Bank.

For local execution, follow :doc:`installation` and open the notebooks
in a source checkout so the example files are available.

.. nbgallery::

   tutorial/01_tmol_tutorial
