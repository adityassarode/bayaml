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

.. image:: ../../media/bikes.webp
   :alt: An English instruction trains a random forest to estimate bike rentals from a CSV in Python.
   :target: bikes.html

`Switch models in the bike demo <bikes.html>`_ · :doc:`Browse code examples <gallery>`

Chart based on `Hadi Fanaee-T's Bike Sharing dataset <https://doi.org/10.24432/C5W894>`_,
`CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`_. We grouped test predictions by month and hour.

With and without Bayaml
-----------------------

.. image:: ../../media/homes-compare.png
   :alt: Two Python scripts return the same estimates for 586 held-out home sales in Ames.
   :target: gallery.html#sale-prices

`Browse the historical predictions <housing.html>`_ or
`compare both scripts <https://github.com/adityassarode/bayaml/tree/main/examples/housing>`_.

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
   gallery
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
