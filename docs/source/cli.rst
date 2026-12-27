Run a workflow from the terminal
================================

Generate ``flowers.csv`` with the :doc:`quickstart`. Stay in the directory
containing that file. Relative data paths resolve from the working directory.
Both commands accept YAML or JSON.

Train one model
---------------

Save this as ``train.yaml``. Your run identifier will differ.

.. image:: ../../media/yaml-code.png
   :alt: A YAML file and a terminal run that returns a tracker identifier.
   :width: 100%

.. literalinclude:: ../../examples/gallery/train.yaml
   :language: yaml

.. code-block:: bash

   bayaml registry list-models
   bayaml run train.yaml

Look for ``Run completed`` and a run ID. Open
``bayaml/tracking/<run_id>/run.json`` to inspect the metrics. The required
keys are ``data_path``, ``target`` and ``model``. The split fraction and seed
above are the defaults. If you omit ``task``, Bayaml infers it from the target.
For a quantity such as units sold, use ``task: regression`` with
``model: linear_regression``.

Compare candidates
------------------

Save this as ``compare.yaml``.

.. code-block:: yaml

   data_path: flowers.csv
   target: target
   task: classification
   folds: 3
   seed: 42
   models: [random_forest_classifier, svm_classifier]

.. code-block:: bash

   bayaml automl compare.yaml
   bayaml leaderboard

The first command prints the best model and score. The second reads the
latest comparison from ``bayaml/leaderboard.json``. Run both commands from the
same directory. AutoML uses ``models`` and ``folds`` in place of a single
``model`` and holdout fraction. See :doc:`automl` for parameter grids.

Preview without training
-------------------------

.. code-block:: bash

   bayaml plan "Use flowers.csv and classify target with an SVM, hold out 20%"

The JSON contains ordered steps, model name, dataset hash, and plan hash.
File previews leave the dataset unread. The command accepts a single
quoted instruction. Use the Python API to execute a reviewed plan.

Set estimator options and workspace
------------------------------------

Add these optional lines to the single-model training YAML above.

.. code-block:: yaml

   workspace: experiments/iris
   model_params:
     n_estimators: 150
     max_depth: 4

Estimator parameters must match the selected model's constructor.
For a comparison, put the workspace in the comparison YAML and supply
a grid of candidate values for each model.

.. code-block:: yaml

   workspace: experiments/iris
   search_type: grid
   param_grids:
     random_forest_classifier:
       max_depth: [3, 6]
     svm_classifier:
       C: [0.5, 1.0]

Read those results with ``bayaml leaderboard --workspace experiments/iris``.
Avoid simultaneous writes to the same workspace. Use separate directories
for independent jobs.
