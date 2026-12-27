Troubleshoot a run
==================

Check which installation is active, confirm the model name, and inspect
the split before changing training or evaluation settings.

.. code-block:: bash

   python -m pip check
   python -m bayaml info
   python -m bayaml registry list-models
   python -c "import bayaml; print(bayaml.__file__)"

An example uses a missing method
--------------------------------

The source guides track the repository. If your installed release predates
``plan_workflow`` or ``compare_models``, install the checkout with
``python -m pip install -e .``. Restart any notebook kernel using the old
module. Check for a local file named ``bayaml.py`` that hides the package.

The target or task is wrong
----------------------------

Inspect ``df.columns.tolist()`` and ``df.dtypes``. Column names are
case-sensitive. Specify ``task="regression"`` when predicting integer amounts.
For classification with float labels, confirm they represent discrete
classes before selecting classification. Use ``project.plan_workflow``
to see how an instruction was interpreted.

A fold has too few examples
----------------------------

Check ``df[target].value_counts(dropna=False)``. A class represented by
only one row cannot occur in both train and validation sets. Collect more
observations or redesign the evaluation. For a valid regression R²,
each validation fold needs at least two rows. A one-row holdout still
supports absolute error.

A string cannot be converted to a number
----------------------------------------

Manual training expects estimator-compatible features. Remove free-form
identifiers and encode categories. A fitted training pipeline can also
handle new categories. See :doc:`developer` for the registration pattern.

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
Each workspace has its own ``leaderboard.json``.

If an issue remains, submit a minimal example with synthetic inputs,
the complete error, and package versions to the
`issue tracker <https://github.com/adityassarode/bayaml/issues>`_.
Remove credentials and private data before sharing.
