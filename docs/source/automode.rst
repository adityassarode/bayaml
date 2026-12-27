Plan a workflow in plain English
=================================

Auto Mode recognizes a local, rule-based vocabulary for tabular model training.
Previewing an instruction returns ordered steps without opening a source file,
fitting a model, or exporting a report.

.. code-block:: python

   from bayaml import Project
   from sklearn.datasets import load_iris

   flowers = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
   project = Project(flowers)
   plan = project.plan_workflow(
       "Classify species with a random forest, hold out 25%, seed 7, report as pretty",
       model_params={"n_estimators": 80, "max_depth": 4},
   )
   for step in plan.steps:
       print(step.name, step.params)

   result = project.execute_workflow(plan)
   print(result["metrics"]["accuracy"])

Check the target, task, model, split and paths before execution. To change a
plan, call ``plan_workflow`` again. Passing ``seed=0`` or ``test_size=0.3``
overrides the corresponding instruction. Estimator options belong in
``model_params``. A fresh project is required after the split has run.

.. image:: ../../media/plan-code.png
   :alt: An instruction names the late column, a random forest and a test split.
   :width: 100%

See the :ref:`flight plan <flight-plan>` for the runnable example.

Two instructions, two tasks
---------------------------

To try these examples, follow the
`dataset preparation instructions <https://github.com/adityassarode/bayaml/tree/main/examples/nlp>`_
and run the code in the directory containing the CSV files.
The short form, ``Project().auto()``, plans and runs the instruction in one call.

**Which customers will leave?** The churn column contains yes/no labels.
Bayaml selects a random forest classifier and tests it on 20% of the rows.

.. literalinclude:: ../../examples/nlp/auto.py
   :language: python

The IBM Telco sample produced 77.9% accuracy, compared with 73.5% for always
predicting that a customer stays. Of 374 customers who left, the model flagged
183. That gives 48.9% recall for churn. The full report's ``recall`` averages
across both classes by support. Use the confusion matrix for a single class.

.. image:: ../../media/churn.png
   :alt: Python plan and full output, including 183 detected cancellations and 191 missed.
   :width: 100%

**How many bikes will people rent?** The word ``estimate`` tells Bayaml
to use regression even though the rental count is an integer.

.. literalinclude:: ../../examples/nlp/auto_bikes.py
   :language: python

On UCI Bike Sharing, the mean absolute error was 25.8 rentals per hour over
4,345 randomly held-out hours. We used recorded weather. To evaluate a
forecast, hold out a later period and use only features available at prediction time.

Instruction vocabulary
----------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Intent
     - Example phrases
   * - Input
     - ``use flowers.csv``, ``use "sales data.csv"``, a direct HTTPS CSV URL, or an existing DataFrame
   * - Target
     - ``predict "sale price"``, ``treat y as target``, ``target: species``, ``treat last column as target``
   * - Classification
     - ``classify species``, ``train classification model``, ``logistic regression``, ``SVC``
   * - Regression
     - ``estimate price``, ``forecast sales``, ``linear regression``, ``SVR``
   * - Model family
     - ``random forest`` or ``RF``, ``SVM`` or ``support vector machine``, ``logreg``
   * - Split
     - ``80/20 split``, ``hold out 20%``, ``25% for testing``, ``test size 0.25``
   * - Randomness
     - ``seed 42`` or ``random state 7``
   * - Cleaning
     - ``drop missing values``, ``remove duplicates``, ``fill Age with median``
   * - Evaluation
     - ``evaluate as dict``, ``report as pretty``, ``show results as table``
   * - Output
     - ``export report.pdf``, ``save to rows.csv``, ``deploy as rest``

Defaults and limitations
------------------------

* An explicit target overrides the project target. Without either, the last
  column becomes the target. Quote names with spaces. Column names are case-sensitive.
* The default holdout is 20%. An unspecified task follows the target dtype.
  A file preview can show ``auto`` or an unresolved estimator family until
  the target is read. Specify the task when predicting integer quantities.
* The parser rejects conflicting recognized tasks and negative instructions.
  It can ignore unknown wording. Use positive instructions and check each step.
  It cannot infer business intent, causality, or time-series validation rules.
* Auto Mode applies cleaning and one-hot encoding to the full table before
  splitting. For unbiased estimates with learned preprocessing, follow
  :doc:`developer`. Only execute trusted instructions. They can read URLs,
  export data, or replace files.
* A plan digest can catch accidental edits. It does not authenticate a plan
  or verify the contents of a file or URL loaded later.

Compatibility
-------------

``project.auto(text, preview=True)`` returns a plan. ``project.auto(text)``
executes immediately. The ``mode`` keyword on ``auto`` controls execution,
while phrases such as ``evaluate as json`` control formatting. See
:doc:`output_styles` for the return types.
