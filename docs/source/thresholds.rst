Choose a cutoff by the cost of errors
=====================================

For a binary classifier, the decision to act can depend on the relative cost
of two mistakes. ``Project.tune_threshold`` fits a classifier and chooses the
cutoff with the smallest total validation cost. ``policy.with_costs`` lets you
revise that decision without training again.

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

The `Scania APS benchmark <https://doi.org/10.24432/C51S51>`_ assigns
500 units to a missed fault and 10 to a false alarm. We multiply those
counts by their penalties and add them.

The tuned decision rule found 97 additional faults and generated 519 more
false alarms. The penalty fell from 53,150 to 9,840 units. This 81.5%
reduction depends on the cost ratio and dataset. Consider how many alerts
a team can investigate. The score does not measure financial savings.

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

.. code-block:: python

   revised = policy.with_costs(miss_cost=100, false_alarm_cost=10)
   print(revised.threshold)  # 0.20 on this run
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
