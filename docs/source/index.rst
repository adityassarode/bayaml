:og:title: Bayaml | Machine learning experiments with scikit-learn
:og:description: Compare models, trace individual errors, and tune decisions with Bayaml. Define experiments in Python, YAML, or English.

.. meta::
   :description: Compare scikit-learn models, inspect prediction errors, and tune decision thresholds on tabular data. Run experiments in Python, YAML, or English.

Bayaml
======

Bayaml is a Python library for building, comparing, and evaluating
scikit-learn models on tabular data. Use it to find out which rows a model
gets wrong, compare candidates on the same validation folds, and decide
when a prediction should trigger an action.

.. code-block:: bash

   pip install bayaml

.. container:: guide-links

   .. button-ref:: quickstart
      :color: primary

      Run your first experiment

   .. button-ref:: gallery
      :color: secondary
      :outline:

      Browse examples

Choose how to work
------------------

Use the Python API for direct control, preview an English instruction, or
save a job in YAML. The three examples below train a random forest on the
same handwritten digits. They run locally with Bayaml 0.2.0 or later.
See the :doc:`installation guide <installation>` for virtual environments and optional dependencies.

.. tab-set::

   .. tab-item:: Python

      .. literalinclude:: ../../examples/gallery/digits.py
         :language: python
         :end-before: _, X_test

      Inspect the fitted estimator with ``project.context.get_model()``.
      The :doc:`quickstart <quickstart>` pairs each prediction with its original row.

   .. tab-item:: English

      .. code-block:: python

         from sklearn.datasets import load_digits
         from bayaml import Project

         digits = load_digits(as_frame=True).frame
         digits = digits.rename(columns={"target": "digit"})
         project = Project(digits, workspace="runs")
         plan = project.plan_workflow(
             "Classify digit with a random forest, "
             "hold out 20%, seed 42, evaluate as dict"
         )
         for step in plan.steps:
             print(step.name, step.params)

      Review the steps, then run ``result = project.execute_workflow(plan)``.
      The :doc:`rule-based parser <automode>` works offline and accepts a
      specific vocabulary.

   .. tab-item:: YAML

      Run this Python snippet once to create the input file.

      .. code-block:: python

         from sklearn.datasets import load_digits

         digits = load_digits(as_frame=True).frame
         digits = digits.rename(columns={"target": "digit"})
         digits.to_csv("digits.csv", index=False)

      Save the following as ``digits.yaml`` beside the CSV.

      .. literalinclude:: ../../examples/gallery/digits.yaml
         :language: yaml

      Run ``bayaml run digits.yaml`` in that directory. The
      :doc:`CLI guide <cli>` shows how to find the recorded metrics.

What do you want to learn?
--------------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Which model should I use?
      :link: automl
      :link-type: doc

      Compare a linear model and a forest, tune tree depth, and test the
      selected model on untouched rows.

   .. grid-item-card:: When should I raise an alert?
      :link: thresholds
      :link-type: doc

      Weigh missed truck faults against extra inspections and change
      the cost ratio without another fit.

   .. grid-item-card:: How do I use my own pipeline?
      :link: developer
      :link-type: doc

      Supply a custom split, register preprocessing with an estimator,
      and add a metric to the run.

   .. grid-item-card:: What did Bayaml save?
      :link: architecture
      :link-type: doc

      Find the run record and leaderboard, then decide which data,
      settings, and model files to keep.

Explore recorded experiments
-----------------------------

* `Bike rentals <bikes.html>`_ — switch between models to see how each captures rush hour.
* `Home sales <housing.html>`_ — compare estimates with recorded prices for 586 test homes.
* `Iris report <bayaml-report.html>`_ — follow a model from validation scores to a misclassified flower.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   Installation <installation>
   First experiment <quickstart>
   Prepare your data <introduction>
   Examples and comparisons <gallery>

.. toctree::
   :maxdepth: 1
   :caption: Define an experiment

   English instructions <automode>
   YAML and the CLI <cli>
   Custom pipelines <developer>

.. toctree::
   :maxdepth: 1
   :caption: Evaluate models

   Compare models <automl>
   Decision thresholds <thresholds>
   Metrics and reports <output_styles>
   Iris case study <case_study>

.. toctree::
   :maxdepth: 1
   :caption: Save and reuse results

   Experiment tracking <architecture>
   FastAPI and ONNX <deployment>

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
   Troubleshooting <troubleshooting>
