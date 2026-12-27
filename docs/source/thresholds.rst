Tune a classifier’s decision threshold
=======================================

When should a truck go in for inspection? A classifier gives each truck
a score. A cutoff turns that score into a decision. Lowering the cutoff
can catch faults sooner, at the cost of more unnecessary inspections.

The `Scania APS benchmark <https://doi.org/10.24432/C51S51>`_ assigns
500 penalty points to a missed fault and 10 to a false alarm. Bayaml
chooses the cutoff with the lowest validation penalty, then lets you
compare both rules on the same test rows.

.. image:: ../../media/policy-code.png
   :alt: On Scania test data, the default forest missed 106 faults. The tuned rule missed 9 and raised 534 false alarms.
   :width: 100%

Reproduce the maintenance example
------------------------------------

Follow the `setup and data instructions <https://github.com/adityassarode/bayaml/tree/main/examples/maintenance>`_.
Use only the official 60,000 training records for fitting. Keep the 16,000
test records separate until evaluation.

.. literalinclude:: ../../examples/maintenance/with_bayaml.py
   :language: python

Read the results against the inspection budget
-----------------------------------------------

.. list-table::
   :header-rows: 1

   * - Rule
     - Faults found
     - Misses
     - False alarms
     - Inspections
     - Penalty
   * - Forest default
     - 269
     - 106
     - 15
     - 284
     - 53,150
   * - Tuned cutoff
     - 366
     - 9
     - 534
     - 900
     - 9,840

The tuned rule caught 97 more faults and triggered 519 more false alarms.
If every alert leads to an inspection, the team needs capacity for 616
additional inspections. The penalty is lower because
``9 × 500 + 534 × 10 = 9,840``. These are benchmark points. To evaluate
a real maintenance policy, use your own costs and staffing limits.

How fitting works
-----------------

#. Provide a fresh project with a labeled training table. The instruction
   selects the target and a random forest or logistic regression. The built-in
   path requires numeric features. It fits a median imputer inside each fold.
   Use ``model_params`` to configure the classifier.
#. By default, five shuffled stratified folds produce one out-of-fold score
   per training row. The project seed controls the fold split. Each class must
   have at least as many rows as folds.
#. The search considers every distinct score and an infinite threshold for
   flagging nothing. A score equal to the threshold counts as positive. Equal
   costs favor the highest threshold. The estimator is refitted on all training
   rows. A forest vote share need not be a calibrated probability.
#. Use ``policy.predict(features)`` for predictions, retaining the training
   columns in their original order and omitting the target. Use
   ``policy.evaluate(labeled_test)`` to compare the estimator's native
   decisions with the new rule. The fitted model belongs to ``policy.estimator``.

Change costs without another fit
--------------------------------

Suppose a missed fault costs ten inspections. Reuse the validation counts
to find a new cutoff without fitting another forest.

.. code-block:: python

   revised = policy.with_costs(miss_cost=100, false_alarm_cost=10)
   print(revised.threshold)
   assert revised.estimator is policy.estimator
   print(revised.curve.nsmallest(3, "cost"))

.. image:: ../../media/threshold-costs.png
   :alt: The cost explorer shows validation penalties at each cutoff using the 50 to 1 ratio.
   :width: 100%

The curve records missed positives and false alarms for every candidate.
A new cost ratio changes their weights. The original rule remains available.
Both costs must be finite and nonnegative, with at least one above zero.
Choose penalties based on the application before evaluating a holdout.

Bring your own estimator
------------------------

To control scaling, imputation, and the estimator together, pass a
scikit-learn pipeline. This example uses the training table from the
maintenance example. Keep the test set separate while selecting a rule.

.. code-block:: python

   from bayaml import Project
   from sklearn.impute import SimpleImputer
   from sklearn.linear_model import LogisticRegression
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   pipeline = make_pipeline(
       SimpleImputer(strategy="median"),
       StandardScaler(),
       LogisticRegression(max_iter=1000, random_state=42),
   )
   policy = Project(train, target="failure").tune_threshold(
       estimator=pipeline, positive_label=1, folds=5,
       miss_cost=500, false_alarm_cost=10,
   )

Bayaml clones the supplied classifier. It must implement ``predict_proba``.
Set ``positive_label`` explicitly for string targets. Configure custom
estimators and preprocessing directly in the pipeline.

This API assumes independent rows and fixed per-error costs. Grouped or
time-ordered data needs a suitable validation split. Changing the policy
after inspecting test results calls for a new evaluation set.
See scikit-learn's `decision threshold guide <https://scikit-learn.org/stable/modules/classification_threshold.html>`_
and `cost-sensitive learning example <https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html>`_.
