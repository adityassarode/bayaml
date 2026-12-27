Python API
==========

Start with :class:`bayaml.Project` for access to the split, fitted estimator,
predictions, and metrics. Use :func:`bayaml.compare_models` to rank
candidates. The :doc:`tracking guide <architecture>` lists which calls
write run records.

Built-in estimators
-------------------

.. list-table::
   :header-rows: 1

   * - Family
     - Classification
     - Regression
   * - Linear
     - ``logistic_regression``
     - ``linear_regression``
   * - Random forest
     - ``random_forest_classifier``
     - ``random_forest_regressor``
   * - Support vector machine
     - ``svm_classifier``
     - ``svm_regressor``

Use these names in Python and YAML. For example,
``project.train_and_evaluate("svm_classifier", model_params={"C": 2})``
uses scikit-learn’s SVC with the specified regularization parameter.
See :doc:`automode` for phrases the language parser understands.

Short training calls
--------------------

``quick_train`` returns metrics directly. ``Bayaml`` lets you chain
training calls and access the project afterward. Both examples below
use the same regression data.

.. code-block:: python

   from sklearn.datasets import load_diabetes
   from bayaml import Bayaml, quick_train

   data = load_diabetes(as_frame=True).frame
   metrics = quick_train(data, target="target", model="linear_regression")
   print(metrics["mae"])

   run = Bayaml(data, target="target").train("linear_regression")
   print(run.evaluate()["r2"])
   print(run.project.context.get_predictions()[:3])

Training and comparison
-----------------------

.. autofunction:: bayaml.quick_train

.. autoclass:: bayaml.Bayaml
   :members: train, evaluate, project
   :undoc-members:

Use ``compare_models`` with keyword settings or pass a configuration
mapping to ``bayaml``. Both return a dictionary containing ``run_id``,
``task``, ``best_model``, ``best_score``, ``leaderboard``, and
``cv_results``. See :doc:`automl` to fit the selected configuration.

.. autofunction:: bayaml.compare_models

.. autofunction:: bayaml.bayaml

.. autofunction:: bayaml.cv.run_cv

Project lifecycle
-----------------

For a new project, choose ``train_and_evaluate`` or a pair of
``plan_workflow`` and ``execute_workflow`` calls. If your application
already prepared a split and created an estimator, use ``run``.

.. autoclass:: bayaml.Project
   :members: from_config, train_and_evaluate, tune_threshold, plan_workflow, execute_workflow, run, auto, deploy, guardian, stability
   :undoc-members:

Workflow plans
--------------

A preview contains ordered ``steps`` with a name and parameter dictionary
for each operation. See :doc:`automode` for how to review a plan.

.. autoclass:: bayaml.automation.ExecutionPlan

.. autoclass:: bayaml.automation.PlanStep

Decision policies
-----------------

``tune_threshold`` returns a fitted policy. Use its ``curve`` DataFrame
for validation counts, ``threshold`` for the selected score cutoff,
and ``estimator`` for the fitted classifier. See :doc:`thresholds`.

.. autoclass:: bayaml.threshold.ThresholdPolicy
   :members: predict, evaluate, with_costs

Context and modules
-------------------

``project.context`` holds the working state. The split order is
``X_train, X_test, y_train, y_test``. Predictions have scope ``test``
or ``external``. Only test predictions can be used for evaluation.

.. autoclass:: bayaml.context.Context
   :members: get_split_data, set_split_data, get_model, get_predictions, get_prediction_scope, get_metrics, get_task_type, set_task_type, get_workspace
   :undoc-members:

Data and transformations
------------------------

``project.data``, ``project.clean``, ``project.encode``, ``project.scale``,
and ``project.transform`` operate on the current table before splitting.
Use :doc:`a registered pipeline <developer>` for any transformation that
needs to learn from training rows alone.

.. autoclass:: bayaml.core.data.DataModule
   :members: load, set_target, preview, from_dict
   :undoc-members:

.. autoclass:: bayaml.core.clean.CleanModule
   :members: drop_nulls, fill_missing, drop_duplicates, filter_rows
   :undoc-members:

.. autoclass:: bayaml.core.encode.EncodeModule
   :members: one_hot, label, tfidf
   :undoc-members:

.. autoclass:: bayaml.core.scale.ScaleModule
   :members: standard, minmax
   :undoc-members:

.. autoclass:: bayaml.core.transform.TransformModule
   :members: drop, log
   :undoc-members:

Training and evaluation modules
-------------------------------

``project.split`` prepares the split and ``project.model`` manages the
estimator. Read the cached metrics or use ``project.evaluate`` to
recompute them in a :doc:`different format <output_styles>`.

.. autoclass:: bayaml.core.split.SplitModule
   :members: train_test
   :undoc-members:

.. autoclass:: bayaml.core.model.ModelModule
   :members: create, train, predict
   :undoc-members:

.. autoclass:: bayaml.core.evaluate.EvaluateModule
   :members: classification, regression, custom_metric
   :undoc-members:

Tracking and registration
-------------------------

Use ``project.tracker`` for a single run. The model registry applies to
the current Python process. Register custom constructors before use.

.. autoclass:: bayaml.tracking.Tracker
   :members: log_param, log_metric, log_metrics, finalize
   :undoc-members:

.. autofunction:: bayaml.register_model

.. autofunction:: bayaml.list_models
