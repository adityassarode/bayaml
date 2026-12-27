Run a job from YAML or JSON
============================

A configuration file records choices you want to repeat. Use ``bayaml run``
for one estimator and a test split, or ``bayaml automl`` to compare
candidates across validation folds. Both accept YAML and JSON. Relative
paths resolve from the directory where you start the command.

Repeat the quickstart
---------------------

Install Bayaml with ``pip install bayaml``. In a new directory, create
the input file using the data that ships with scikit-learn.

.. code-block:: python

   from sklearn.datasets import load_digits

   digits = load_digits(as_frame=True).frame.rename(columns={"target": "digit"})
   digits.to_csv("digits.csv", index=False)

Save the following configuration as ``digits.yaml`` beside ``digits.csv``,
or :download:`download digits.yaml <../../examples/gallery/digits.yaml>`.

.. literalinclude:: ../../examples/gallery/digits.yaml
   :language: yaml

.. code-block:: bash

   bayaml registry list-models
   bayaml run digits.yaml

The command prints a run ID. Open ``runs/tracking/<run_id>/run.json`` and
look at row 8 of ``metrics.confusion_matrix`` to compare it with the
:doc:`quickstart <quickstart>`. To inspect the estimator in the same Python process,
load the file programmatically.

.. code-block:: python

   from bayaml import Project

   project = Project.from_config("digits.yaml")
   scores = project.run()
   print(scores["confusion_matrix"][8])

``from_config`` loads the data, creates the split and prepares the estimator.
``run()`` fits the model and records a new run.

Configure a single model
------------------------

The required keys are ``data_path``, ``target``, and ``model``. Choose a
name from ``bayaml registry list-models``. The optional ``task`` can be
``classification`` or ``regression``. If omitted, the target dtype decides.
The defaults are a 20% test split, seed 42, and workspace ``bayaml/``.

For a second example, use the Iris data to create ``flowers.csv``.

.. code-block:: python

   from sklearn.datasets import load_iris

   load_iris(as_frame=True).frame.to_csv("flowers.csv", index=False)

Save this configuration as ``train.yaml`` beside the CSV, or
:download:`download train.yaml <../../examples/gallery/train.yaml>`.

.. literalinclude:: ../../examples/gallery/train.yaml
   :language: yaml

.. code-block:: bash

   bayaml run train.yaml

.. image:: ../../media/yaml-code.png
   :alt: The Iris configuration trains a random forest and prints a tracker ID.
   :width: 100%

The YAML job writes its record under ``bayaml/tracking/``. To change the forest,
add a mapping to your copy of the configuration.

.. code-block:: yaml

   workspace: experiments/iris
   model_params:
     n_estimators: 150
     max_depth: 4

Compare candidates
------------------

This example uses the generated ``flowers.csv`` for validation. Save the
following as ``compare.yaml``. For your own evaluation, reserve a final
test set first and put only the training rows in the comparison file.

.. code-block:: yaml

   data_path: flowers.csv
   target: target
   task: classification
   workspace: experiments/iris
   folds: 3
   seed: 42
   models: [random_forest_classifier, svm_classifier]
   search_type: grid
   param_grids:
     random_forest_classifier:
       max_depth: [3, 6]
     svm_classifier:
       C: [0.5, 1.0]

.. code-block:: bash

   bayaml automl compare.yaml
   bayaml leaderboard --workspace experiments/iris

The comparison uses ``models``, ``folds`` and ``param_grids``. It fits
each candidate on training folds, so a single-model ``test_size`` does
not create a separate holdout here. The leaderboard command reads the
most recent comparison in ``experiments/iris/leaderboard.json``. See
:doc:`automl` to refit the selected model.

Preview without training
-------------------------

.. code-block:: bash

   bayaml plan "Use flowers.csv and classify target with an SVM, hold out 20%"

The JSON shows ordered steps, model name, and plan and dataset hashes.
A pending dataset hash stands in for an unread file. Use the
:doc:`Python API <automode>` to execute a reviewed plan. The ``run``
command expects a training configuration with the required keys above.
