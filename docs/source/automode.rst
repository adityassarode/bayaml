Plan a run with English instructions
====================================

Bayaml’s natural language interface, called Auto Mode, turns recognized
phrases into a sequence of Python operations. Use it to specify the
target, task, model family, split, and output format. The parser runs
locally using rules. It can ignore unfamiliar words, so read the plan
before you run it.

Preview a file you have yet to receive
--------------------------------------

Suppose you want to predict whether flights will arrive late. The data
team will deliver a file called ``jfk.csv`` with a column named ``late``.
You can already check the plan.

.. literalinclude:: ../../examples/comparison/inspect_plan.py
   :language: python

.. code-block:: text

   random_forest_classifier
   {'target': 'late'}
   {'test_size': 0.2, 'seed': 42}

The preview reads the **instruction**. Opening the file and validating
its columns happen during execution. By contrast, ``Project("jfk.csv")``
opens the file immediately. See :ref:`the flight comparison <flight-plan>`
for the dataset and the equivalent scikit-learn code.

Run a reviewed plan
-------------------

This example uses an in-memory DataFrame. You can run it without any files.
Pass estimator settings as Python keyword arguments to keep exact values
visible alongside the instruction.

.. code-block:: python

   from sklearn.datasets import load_iris
   from bayaml import Project

   flowers = load_iris(as_frame=True).frame.rename(columns={"target": "species"})
   project = Project(flowers, workspace="runs")
   plan = project.plan_workflow(
       "Classify species with a random forest, hold out 25%, "
       "seed 7, evaluate as dict",
       model_params={"n_estimators": 80, "max_depth": 4},
   )
   for step in plan.steps:
       print(step.name, step.params)

Check the source, target, task, split, model parameters, and any paths
that the plan will write. Once satisfied, continue in the same session.

.. code-block:: python

   result = project.execute_workflow(plan)
   print(result["model_used"])
   print(result["metrics"]["confusion_matrix"])
   print(result["steps_executed"])

The result also includes ``exports_generated``, ``deployment_status``,
and ``plan_hash``. Use ``project.context.get_model()`` for the fitted
estimator. To save the metrics as a run record, follow :doc:`architecture`.

To change settings, call ``plan_workflow`` again before execution.
Explicit ``test_size`` and ``seed`` arguments override text. Changing
the steps or the in-memory data can invalidate a plan. After execution
use a fresh project for another split.

Instruction vocabulary
----------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Intent
     - Recognized examples
   * - Input
     - ``use flights.csv``, ``use "sales data.csv"``, ``use "sales.json"``, ``use homes.xlsx``, a direct HTTPS CSV URL
   * - Target
     - ``predict "sale price"``, ``treat y as target``, ``target: species``, ``treat last column as target``
   * - Classification
     - ``classify species``, ``logistic regression``, ``SVC``
   * - Regression
     - ``estimate price``, ``forecast sales``, ``linear regression``, ``SVR``
   * - Model family
     - ``random forest``, ``RF``, ``SVM``, ``support vector machine``, ``logreg``
   * - Holdout
     - ``80/20 split``, ``hold out 20%``, ``25% for testing``, ``test size 0.25``
   * - Seed
     - ``seed 42``, ``random state 7``
   * - Cleaning
     - ``drop missing values``, ``remove duplicates``, ``fill Age with median``
   * - Display
     - ``evaluate as dict``, ``report as pretty``, ``show results as table``
   * - Plot
     - ``show confusion matrix``, ``plot histogram of Age``, ``scatter age vs income``
   * - Write files
     - ``export report.pdf``, ``save to rows.csv``, ``deploy as rest``

Defaults and limitations
------------------------

* **Target.** Quote column names with spaces and match their case. An
  explicit target wins. Without one, Bayaml uses the project target for
  existing data or the last column for a new source.
* **Task and estimator.** Specify ``classify`` or ``estimate`` to remove
  ambiguity. Otherwise Bayaml uses the :doc:`target dtype <introduction>`.
  The default classifier is logistic regression and the default regressor
  is linear regression. A file preview can show ``auto`` or a model family
  until Bayaml reads the target.
* **Split.** Bayaml holds out 20% and uses the project seed (42 by default).
  The verb ``forecast`` selects regression. It still uses a random split.
  For time-ordered data, :doc:`supply your own split <developer>`.
* **Preprocessing.** Cleaning and one-hot encoding run on the entire
  table before splitting. Put learned transformations in a registered
  pipeline to fit them on training rows only.
* **Safety.** Avoid negative instructions and conflicting choices. Check
  the plan for ignored phrases. Execute only trusted instructions, as
  they can read URLs or write files. The plan hash cannot authenticate
  an instruction or verify a file that has yet to be opened.

Shortcuts and output
--------------------

``project.auto(text, preview=True)`` returns a plan. ``project.auto(text)``
executes immediately. With ``auto_confirm=False``, the call returns
a plan and ``status="confirmation_required"``. To proceed, pass that plan
to ``execute_workflow``.

The ``mode`` argument on ``auto`` controls execution. The default
``safe`` mode also executes immediately. ``production`` adds guardian
and stability checks. For the :doc:`metrics format <output_styles>`,
put ``evaluate as dict`` or another supported format in the instruction.

Two instructions, two tasks
---------------------------

Follow the `data preparation instructions <https://github.com/adityassarode/bayaml/tree/main/examples/nlp>`_
and run these examples beside the prepared files.

**Which customers will leave?** The classifier flagged 183 of 374
customers who left. The weighted recall in the report combines both
classes. Inspect the confusion matrix for the 191 missed cancellations.

.. literalinclude:: ../../examples/nlp/auto.py
   :language: python

.. image:: ../../media/churn.png
   :alt: The churn classifier detected 183 cancellations and missed 191.
   :width: 100%

**How many bikes will people rent?** The verb ``estimate`` selects
regression even though the target contains whole numbers.

.. literalinclude:: ../../examples/nlp/auto_bikes.py
   :language: python

Here a 25% holdout gave a mean absolute error of 25.8 rentals per hour
over 4,345 hours. The :doc:`model comparison <gallery>` uses a separate
20% holdout. Both experiments use recorded weather.
