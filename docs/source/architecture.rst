Track experiments and recover results
=====================================

A project keeps working data in memory. A run record saves selected settings
and metrics on disk. A comparison also appends a ranked list to the workspace
leaderboard. Choose which files to keep based on what you need to recover.

What gets saved?
----------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Operation
     - Result
   * - ``project.train_and_evaluate(...)``, ``project.run()``, or ``bayaml run``
     - A run record with the task, seed, target, estimator class, and metrics.
   * - ``compare_models(...)`` or ``bayaml automl``
     - A run record with fold results and chosen parameters, plus an entry in ``leaderboard.json``.
   * - ``project.execute_workflow(plan)`` or ``project.auto(text)``
     - Results in memory and files requested by the plan. Save a tracker record explicitly if needed.
   * - ``quick_train(...)`` or ``Bayaml(...).train(...).evaluate()``
     - Metrics in memory. No automatic run record.
   * - ``project.tune_threshold(...)``
     - A policy with its own fitted estimator, cutoff, and validation curve. The project stays unfitted.

Find a run by ID
----------------

The default workspace is ``bayaml/`` under the current working directory.
Set ``workspace="runs"`` to keep experiments outside the package directory.
The following example reads back a completed run.

.. code-block:: python

   import json
   from pathlib import Path
   from sklearn.datasets import load_diabetes
   from bayaml import Project

   workspace = Path("runs")
   project = Project(load_diabetes(as_frame=True).frame,
                     target="target", workspace=workspace)
   scores = project.train_and_evaluate("linear_regression")
   path = workspace / "tracking" / project.tracker.run_id / "run.json"
   record = json.loads(path.read_text(encoding="utf-8"))
   print(record["completed_at"], record["params"])
   assert record["metrics"]["mae"] == scores["mae"]

After a comparison, use ``bayaml leaderboard --workspace runs`` for the
latest ranking. Read ``runs/leaderboard.json`` to inspect earlier comparisons.
Use separate workspaces for concurrent jobs.

Record a reviewed plan
----------------------

The tracker can also save details that matter to your experiment. This
example records the plan identifier and the actual estimator selected.

.. code-block:: python

   from sklearn.datasets import load_iris
   from bayaml import Project

   flowers = load_iris(as_frame=True).frame
   run = Project(flowers, workspace="runs")
   plan = run.plan_workflow("Classify target with an SVM, evaluate as dict")
   result = run.execute_workflow(plan)
   run.tracker.log_param("plan_hash", result["plan_hash"])
   run.tracker.log_param("model", result["model_used"])
   run.tracker.log_metrics(result["metrics"])
   print(run.tracker.finalize())

Each project has one tracker ID. Finalizing again replaces that record.
Use a new project for a separate experiment. A tracker directory can
exist before a call to ``finalize()`` creates its ``run.json``.

How a run works
---------------

#. ``Project(data, target=...)`` loads a copy of the table and infers the task.
#. ``project.split.train_test()`` separates features and labels into training
   and test sets. Changing the table, target, or seed now requires a new project.
#. ``project.model.create(name)`` builds an estimator and clears previous
   model results in the context.
#. ``project.model.train()`` fits that estimator and caches test predictions.
#. ``project.evaluate.classification()`` or ``project.evaluate.regression()``
   computes metrics from the cached test predictions.

With a prepared split and estimator, ``project.run()`` performs the last
two steps and finalizes the tracker. Use ``train_and_evaluate`` to start
from an unsplit project.

Keep enough to repeat the experiment
-------------------------------------

Keep the input snapshot, row selection, feature order, preprocessing,
estimator parameters, random seeds, and package versions. Save the exact
configuration or instruction alongside the run. A run ID identifies a
record. Reusing a model for predictions requires the fitted estimator
and all preprocessing needed to interpret new rows. See :doc:`deployment`.
