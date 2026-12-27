Bayaml for tabular machine learning
===================================

Bayaml is a Python library for training and testing machine learning models.
Give it a CSV and tell it which column to predict. It trains a scikit-learn
model and checks its predictions against rows the model has never seen.

.. button-ref:: quickstart
   :color: primary

   Train your first classifier

.. button-ref:: automode
   :color: secondary
   :outline:

   Explore English instructions

.. image:: ../../media/intro.png
   :alt: Bayaml trains a random forest from a short instruction and estimates a sale price for a home in Ames.
   :target: housing.html

`Explore the historical predictions <housing.html>`_ or
`compare both Python scripts <https://github.com/adityassarode/bayaml/tree/main/examples/housing>`_.

Choose a starting point
-----------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Translate an instruction
      :link: automode
      :link-type: doc

      Preview the task, estimator, holdout fraction and output paths.

   .. grid-item-card:: Compare candidates
      :link: automl
      :link-type: doc

      Tune parameters on training folds and reserve a separate test set.

   .. grid-item-card:: Repeat a run
      :link: cli
      :link-type: doc

      Save model settings in YAML and inspect the resulting tracking files.

   .. grid-item-card:: Extend the workflow
      :link: developer
      :link-type: doc

      Register a model or supply your own split and preprocessing.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   installation
   quickstart
   introduction
   case_study

.. toctree::
   :maxdepth: 1
   :caption: Workflows

   automode
   thresholds
   cli
   automl
   output_styles
   deployment

.. toctree::
   :maxdepth: 1
   :caption: Reference

   developer
   api
   architecture
   troubleshooting
