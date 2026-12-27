Troubleshoot a run
==================

Check the interpreter first, then find the stage where the result differs
from what you expected. These commands use the same Python interpreter
for package checks and CLI commands.

.. code-block:: bash

   python -m pip check
   python -m bayaml info
   python -m bayaml registry list-models
   python -c "import bayaml; print(bayaml.__file__)"

An example uses a missing method
--------------------------------

Check the version with ``python -m bayaml info``. For ``plan_workflow``
or ``compare_models``, install Bayaml 0.2.0 or later using the
:doc:`installation guide <installation>`. Restart any notebook kernel
using the old module. Check for a local file named ``bayaml.py`` that
hides the package.

A file preview worked but execution fails
-----------------------------------------

``bayaml plan`` can preview a path without opening it. At execution time,
verify the working directory, file name, and column names. Relative data
paths start in the directory where you run the command, even when the
YAML file is elsewhere.

The target or task is wrong
----------------------------

Inspect ``df.columns.tolist()`` and ``df.dtypes``. Column names are
case-sensitive. Specify ``task="regression"`` when predicting integer amounts.
For classification with float labels, confirm they represent discrete
classes before selecting classification. Use ``project.plan_workflow``
to see how an instruction was interpreted.

The project already has a split
--------------------------------

Start a new project to change the input table, target, seed, or holdout.
If you used ``Project.from_config(...)``, the split and estimator are
already prepared. Call ``project.run()``. For threshold tuning, pass a
fresh project containing training rows only.

A fold has too few examples
----------------------------

Check ``df[target].value_counts(dropna=False)``. A class represented by
only one row cannot occur in both train and validation sets. Collect more
observations or redesign the evaluation. Threshold tuning needs at least
as many examples of each class as folds. For a valid regression R²,
each validation fold needs at least two rows. A one-row holdout still
supports absolute error.

A string cannot be converted to a number
----------------------------------------

Manual training expects estimator-compatible features. Remove free-form
identifiers and encode categories. A fitted training pipeline can also
handle new categories. See :doc:`developer` for the registration pattern.

Evaluation asks for test predictions
-------------------------------------

``project.model.predict(new_rows)`` replaces the cached test predictions.
Call ``project.model.predict()`` without an argument to restore them before
evaluation. To leave the cache untouched, use
``project.context.get_model().predict(new_rows)``.

A report is empty or shows unexpected rows
-------------------------------------------

Evaluate the model before exporting a PDF or DOCX. CSV, Excel and JSON
table exporters write the current DataFrame, which may include the target
and personal information. Review the columns before sharing any export.
Use ``project.context.get_metrics()`` for evaluation values.

A prediction request fails
---------------------------

Verify the request contains a two-dimensional numeric array under
``features``. Check the training column order, preprocessing, and feature
count. A successful health request only confirms the server responds.
Send a known observation to the prediction endpoint as well.

There is no leaderboard
------------------------

Run a model comparison first. Single-model runs create tracker records.
Use the same working directory and ``--workspace`` as the comparison.
Each workspace has its own ``leaderboard.json``. If you used
``execute_workflow``, save the metrics explicitly as shown in :doc:`architecture`.

If an issue remains, submit a minimal example with synthetic inputs,
the complete error, and package versions to the
`issue tracker <https://github.com/adityassarode/bayaml/issues>`_.
Remove credentials and private data before sharing.
