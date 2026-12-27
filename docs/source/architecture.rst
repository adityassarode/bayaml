How a run works
===============

A ``Project`` owns a context shared by the data, split, model, evaluation
and export modules. Use that context to inspect intermediate results.

.. list-table::
   :header-rows: 1

   * - Operation
     - State available afterward
   * - ``Project(data, target=...)``
     - Input table, target, inferred task and seed
   * - ``project.split.train_test()``
     - Training and test features and labels
   * - ``project.model.create(name)``
     - An unfitted estimator from the backend registry
   * - ``project.model.train()``
     - Fitted estimator and predictions for the test split
   * - ``project.evaluate.classification()`` or ``regression()``
     - Metrics for reporting and export

After model creation, ``project.run()`` trains, evaluates and finalizes the
tracker. Manual evaluation updates the context. To persist a manual run,
call ``project.tracker.log_metrics(project.context.get_metrics())`` followed
by ``project.tracker.finalize()``.

Files and reproducibility
-------------------------

The default workspace is ``bayaml/`` under the working directory. Pass
``workspace="runs"`` to a project to move its tracking files. Explicit
relative report paths resolve from the current working directory.

Auto Mode builds a plan and executes its steps. A plan hash helps compare
instructions. File-based previews can use a pending dataset hash before
loading. Keep the input snapshot, seed, package versions and parameters
with each experiment to make it reproducible.
