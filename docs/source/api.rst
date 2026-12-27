Python API
==========

For a single result use ``quick_train``. For chained calls use ``Bayaml``.
Both examples below train on the same regression dataset.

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

.. autofunction:: bayaml.compare_models

.. autofunction:: bayaml.bayaml

.. autofunction:: bayaml.cv.run_cv

Project lifecycle
-----------------

.. autoclass:: bayaml.Project
   :members: from_config, train_and_evaluate, tune_threshold, plan_workflow, execute_workflow, run, auto, deploy, guardian, stability
   :undoc-members:

See :doc:`quickstart` for the split and model steps required before
``run()``. ``Project.from_config(path)`` prepares those steps for you.

.. autoclass:: bayaml.threshold.ThresholdPolicy
   :members: predict, evaluate, with_costs

Context and modules
-------------------

These objects are available as attributes of a project. For example,
``project.model.create`` is the creation method of the model module.

.. autoclass:: bayaml.context.Context
   :members: get_split_data, set_split_data, get_model, get_predictions, get_metrics, get_task_type, set_task_type, get_workspace
   :undoc-members:

.. autoclass:: bayaml.core.data.DataModule
   :members: load, set_target, preview, from_dict
   :undoc-members:

.. autoclass:: bayaml.core.clean.CleanModule
   :members: drop_nulls, fill_missing, drop_duplicates, filter_rows
   :undoc-members:

.. autoclass:: bayaml.core.encode.EncodeModule
   :members: one_hot, label, tfidf
   :undoc-members:

.. autoclass:: bayaml.core.split.SplitModule
   :members: train_test
   :undoc-members:

.. autoclass:: bayaml.core.model.ModelModule
   :members: create, train, predict
   :undoc-members:

.. autoclass:: bayaml.core.evaluate.EvaluateModule
   :members: classification, regression, custom_metric
   :undoc-members:

.. autoclass:: bayaml.tracking.Tracker
   :members: log_param, log_metric, log_metrics, finalize
   :undoc-members:

.. autofunction:: bayaml.register_model

.. autofunction:: bayaml.list_models
